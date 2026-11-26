"""Small CPU-only end-to-end Tensor paging, COW, swap and retry tests."""
from __future__ import annotations

import pytest
import torch

from kachy import (
    CpuSwapSpace, SwappingBlockAllocator, SwappingPageTable,
    TorchKVBlockStore, TensorSwappingPageTable, TensorShapeError,
    SwapSlotError, SwapContentError, OutOfBlocksError,
)


def make_pt(num_blocks=3, block_size=3):
    alloc = SwappingBlockAllocator(num_blocks, block_size)
    store = TorchKVBlockStore(num_blocks, block_size, 2, 2, 3)
    return TensorSwappingPageTable(alloc, store), alloc, store


def kv(value):
    key = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3) + value * 20
    return key, key + 1000


def assert_kv(actual, value):
    for got, expected in zip(actual, kv(value)):
        assert torch.equal(got, expected)


def append(pt, seq, values):
    for value in values:
        pt.append_kv(seq, *kv(value))


def swapped_pair(num_blocks=1):
    pt, alloc, store = make_pt(num_blocks=num_blocks)
    a = pt.new_sequence()
    append(pt, a, [1, 2])
    others = []
    for i in range(num_blocks):
        b = pt.new_sequence()
        append(pt, b, [10 + i])
        others.append(b)
    assert pt.is_swapped(a, 0)
    return pt, alloc, store, a, others


def fail(*args, **kwargs):
    raise RuntimeError("injected Tensor failure")


class TestPaging:
    def test_multiblock_append_read_and_addresses(self):
        pt, alloc, store = make_pt(num_blocks=4)
        seq = pt.new_sequence()
        append(pt, seq, range(10))
        blocks = pt.blocks_of(seq)
        for i in range(10):
            assert pt.translate(seq, i) == (blocks[i // 3], i % 3)
            assert_kv(pt.read_kv(seq, i), i)
        assert alloc.num_active == 4
        assert pt.num_tokens_of(seq) == 10
        key, value = pt.read_kv(seq, 0)
        key.zero_()
        value.zero_()
        assert_kv(pt.read_kv(seq, 0), 0)

    @pytest.mark.parametrize("writer_is_parent", [True, False])
    def test_cow_prefix_and_owner_transfer(self, writer_is_parent):
        pt, alloc, store = make_pt(num_blocks=2)
        parent = pt.new_sequence()
        append(pt, parent, [1, 2])
        child = pt.fork(parent)
        original = pt.blocks_of(parent)[0]
        assert pt.blocks_of(child) == [original]
        assert alloc.block_ref_count(original) == 2
        for seq in (parent, child):
            for i in range(2):
                assert_kv(pt.read_kv(seq, i), i + 1)
        writer, other = (parent, child) if writer_is_parent else (child, parent)
        append(pt, writer, [3])
        assert pt.blocks_of(writer)[0] != original
        assert pt.blocks_of(other) == [original]
        assert alloc.block_ref_count(original) == 1
        assert alloc.num_cow_copies == 1
        for seq in (parent, child):
            assert_kv(pt.read_kv(seq, 0), 1)
            assert_kv(pt.read_kv(seq, 1), 2)
        assert_kv(pt.read_kv(writer, 2), 3)
        # Physical COW copies must not alias either K or V.
        private = pt.blocks_of(writer)[0]
        store.write_token(private, 0, *kv(99))
        assert_kv(pt.read_kv(other, 0), 1)
        # Read writer last so the old owner's block becomes the LRU victim.
        pt.read_kv(writer, 1)
        extra = pt.new_sequence()
        append(pt, extra, [9])
        assert pt.is_swapped(other, 0)
        assert_kv(pt.read_kv(other, 0), 1)
        assert_kv(pt.read_kv(writer, 0), 99)

    def test_lru_and_real_swap_roundtrip(self):
        pt, alloc, store = make_pt(num_blocks=2)
        a, b, c = [pt.new_sequence() for _ in range(3)]
        append(pt, a, [1, 2])
        append(pt, b, [10])
        pt.read_kv(a, 0)
        append(pt, c, [20])
        assert not pt.is_swapped(a, 0)
        assert pt.is_swapped(b, 0)
        assert alloc.num_swap_outs == 1
        assert_kv(pt.read_kv(b, 0), 10)
        assert pt.page_fault_count() == 1
        assert alloc.num_swap_ins == 1

    def test_append_to_swapped_tail(self):
        pt, alloc, store, a, _ = swapped_pair()
        append(pt, a, [3])
        assert pt.num_tokens_of(a) == 3
        assert not pt.is_swapped(a, 0)
        assert pt.page_fault_count() == 1
        for i in range(3):
            assert_kv(pt.read_kv(a, i), i + 1)

    def test_repeated_pressure_preserves_all_values(self):
        pt, alloc, store = make_pt(num_blocks=2, block_size=2)
        sequences = [pt.new_sequence() for _ in range(3)]
        for seq in sequences:
            append(pt, seq, range(seq * 10, seq * 10 + 5))
        for _ in range(2):
            for seq in reversed(sequences):
                for i in range(5):
                    assert_kv(pt.read_kv(seq, i), seq * 10 + i)
        assert pt.content_mismatch_count() == 0


class TestSharedSlotsAndLifecycle:
    def test_shared_slot_survives_first_restore(self, monkeypatch):
        pt, alloc, store, parent, _ = swapped_pair(num_blocks=2)
        freed = []
        original_free = store.free_swap_slot

        def track_free(slot):
            original_free(slot)
            freed.append(slot)

        monkeypatch.setattr(store, "free_swap_slot", track_free)
        slot = pt.swap_slot_of(parent, 0)
        child = pt.fork(parent)
        assert pt.swap_slot_of(child, 0) == slot
        assert pt.swap_space.slot_ref_count(slot) == 2
        assert_kv(pt.read_kv(parent, 0), 1)
        assert pt.swap_space.slot_ref_count(slot) == 1
        assert slot not in freed
        assert_kv(pt.read_kv(child, 0), 1)
        assert pt.swap_space.slot_ref_count(slot) == 0
        assert slot in freed
        with pytest.raises(SwapSlotError):
            store.swap_in(slot, 0)
        for seq in (parent, child):
            assert_kv(pt.read_kv(seq, 1), 2)

    @pytest.mark.parametrize("first_action", ["free", "restore"])
    def test_last_free_deletes_shared_tensor_slot(self, first_action):
        pt, alloc, store, parent, _ = swapped_pair()
        slot = pt.swap_slot_of(parent, 0)
        child = pt.fork(parent)
        if first_action == "free":
            pt.free(parent)
        else:
            assert_kv(pt.read_kv(parent, 0), 1)
        assert pt.swap_space.slot_ref_count(slot) == 1
        pt.free(child)
        assert pt.swap_space.slot_ref_count(slot) == 0
        with pytest.raises(SwapSlotError):
            store.swap_in(slot, 0)

    def test_free_resident_shared_owner(self):
        pt, alloc, store = make_pt(num_blocks=1)
        parent = pt.new_sequence()
        append(pt, parent, [1])
        child = pt.fork(parent)
        block = pt.blocks_of(parent)[0]
        pt.free(parent)
        assert alloc.block_ref_count(block) == 1
        assert_kv(pt.read_kv(child, 0), 1)
        extra = pt.new_sequence()
        append(pt, extra, [9])
        assert pt.is_swapped(child, 0)
        assert_kv(pt.read_kv(child, 0), 1)
        pt.free(child)
        pt.free(extra)
        assert alloc.num_free == 1
        assert pt.swap_space.num_resident_slots == 0

    def test_free_swapped_sequence(self):
        pt, alloc, store, a, others = swapped_pair()
        slot = pt.swap_slot_of(a, 0)
        pt.free(a)
        assert pt.swap_space.slot_ref_count(slot) == 0
        with pytest.raises(SwapSlotError):
            store.swap_in(slot, 0)
        assert_kv(pt.read_kv(others[0], 0), 10)

    def test_reset_clears_every_layer_and_statistics(self):
        pt, alloc, store, a, others = swapped_pair()
        assert_kv(pt.read_kv(a, 0), 1)
        slot = pt.swap_slot_of(others[0], 0)
        pt.reset()
        assert pt.num_sequences == 0
        assert alloc.num_free == 1
        assert alloc.num_allocations == alloc.num_frees == alloc.num_evictions == 0
        assert alloc.num_swap_ins == alloc.num_cow_copies == 0
        assert pt.page_fault_count() == pt.content_mismatch_count() == 0
        assert pt.swap_space.num_resident_slots == 0
        assert pt.swap_space.num_stores == pt.swap_space.num_loads == 0
        assert pt.swap_traffic_bytes() == (0, 0)
        assert pt.swap_stall_seconds() == 0
        assert not store.key_blocks.count_nonzero()
        assert not store.value_blocks.count_nonzero()
        with pytest.raises(SwapSlotError):
            store.swap_in(slot, 0)
        assert pt.new_sequence() == 0
        append(pt, 0, [99])
        assert_kv(pt.read_kv(0, 0), 99)


class TestFailures:
    @pytest.mark.parametrize("kind,error", [
        ("shape", TensorShapeError), ("dtype", TypeError),
        ("device", ValueError), ("layout", ValueError), ("type", TypeError),
    ])
    @pytest.mark.parametrize("which", [0, 1])
    def test_invalid_inputs_do_not_advance_or_fault(self, kind, error, which):
        pt, alloc, store, seq, _ = swapped_pair()
        before = pt.snapshot()
        slot = pt.swap_slot_of(seq, 0)
        pair = list(kv(9))
        pair[which] = {
            "shape": torch.zeros(1), "dtype": torch.zeros(2, 2, 3, dtype=torch.float64),
            "device": torch.empty(2, 2, 3, device="meta"),
            "layout": torch.zeros(2, 2, 3).to_sparse(), "type": None,
        }[kind]
        with pytest.raises(error):
            pt.append_kv(seq, *pair)
        assert pt.snapshot() == before
        assert pt.swap_slot_of(seq, 0) == slot
        assert pt.page_fault_count() == 0
        assert pt.swap_space.slot_ref_count(slot) == 1

    @pytest.mark.parametrize("mode,failure", [
        ("new", "write"), ("tail", "write"), ("boundary", "write"),
        ("cow", "write"), ("cow", "copy"),
    ])
    def test_append_failure_keeps_mapping_and_refs(self, monkeypatch, mode, failure):
        pt, alloc, store = make_pt(num_blocks=4)
        seq = pt.new_sequence()
        if mode != "new":
            append(pt, seq, [1] if mode != "boundary" else [1, 2, 3])
        if mode == "cow":
            child = pt.fork(seq)
        blocks = pt.blocks_of(seq)
        count = pt.num_tokens_of(seq)
        refs = [alloc.block_ref_count(b) for b in blocks]
        active = alloc.num_active
        with monkeypatch.context() as patch:
            patch.setattr(store, "write_token" if failure == "write" else "copy_block", fail)
            with pytest.raises(RuntimeError, match="injected"):
                append(pt, seq, [99])
        assert pt.blocks_of(seq) == blocks
        assert pt.num_tokens_of(seq) == count
        assert [alloc.block_ref_count(b) for b in blocks] == refs
        assert alloc.num_active == active
        assert alloc.num_cow_copies == 0
        for i in range(count):
            assert_kv(pt.read_kv(seq, i), i + 1)
        append(pt, seq, [99])
        assert_kv(pt.read_kv(seq, count), 99)

    def test_swap_out_failure_keeps_resident_data_and_slot_available(self, monkeypatch):
        pt, alloc, store = make_pt(num_blocks=1)
        a, b = pt.new_sequence(), pt.new_sequence()
        append(pt, a, [1])
        before = pt.snapshot()
        with monkeypatch.context() as patch:
            patch.setattr(store, "swap_out", fail)
            with pytest.raises(RuntimeError, match="injected"):
                append(pt, b, [2])
        assert pt.snapshot() == before
        assert not pt.is_swapped(a, 0)
        assert pt.swap_space.num_resident_slots == alloc.num_swap_outs == 0
        assert_kv(pt.read_kv(a, 0), 1)
        append(pt, b, [2])
        assert pt.swap_slot_of(a, 0) == 0
        assert_kv(pt.read_kv(a, 0), 1)

    def test_metadata_store_failure_discards_prepared_tensor_slot(self, monkeypatch):
        pt, alloc, store = make_pt(num_blocks=1)
        a, b = pt.new_sequence(), pt.new_sequence()
        append(pt, a, [1])
        with monkeypatch.context() as patch:
            patch.setattr(pt.swap_space, "store", fail)
            with pytest.raises(RuntimeError):
                append(pt, b, [2])
        assert not pt.is_swapped(a, 0)
        with pytest.raises(SwapSlotError):
            store.swap_in(0, 0)
        assert_kv(pt.read_kv(a, 0), 1)
        append(pt, b, [2])

    @pytest.mark.parametrize("failure", ["restore", "used", "tensor_corrupt", "metadata_corrupt", "append"])
    def test_restore_failure_preserves_shared_slot_and_allows_retry(self, monkeypatch, failure):
        pt, alloc, store, parent, _ = swapped_pair()
        slot = pt.swap_slot_of(parent, 0)
        child = pt.fork(parent)
        blocks = pt.blocks_of(parent)
        original_swap_in = store.swap_in
        original_peek = pt.swap_space.peek

        def wrong_restore(slot, block):
            used = original_swap_in(slot, block)
            if failure == "tensor_corrupt":
                store.write_token(block, 0, *kv(99))
            return used + 1 if failure == "used" else used

        def wrong_metadata(slot):
            payload, used = original_peek(slot)
            return b"corrupt", used

        with monkeypatch.context() as patch:
            if failure == "restore":
                patch.setattr(store, "swap_in", fail)
            elif failure in ("used", "tensor_corrupt"):
                patch.setattr(store, "swap_in", wrong_restore)
            elif failure == "metadata_corrupt":
                patch.setattr(pt.swap_space, "peek", wrong_metadata)
            else:
                patch.setattr(store, "write_token", fail)
            error = RuntimeError if failure in ("restore", "append") else SwapContentError
            with pytest.raises(error):
                if failure == "append":
                    append(pt, parent, [3])
                else:
                    pt.read_kv(parent, 0)
        assert pt.is_swapped(parent, 0)
        assert pt.is_swapped(child, 0)
        assert pt.blocks_of(parent) == blocks
        assert pt.num_tokens_of(parent) == 2
        assert pt.swap_slot_of(parent, 0) == slot
        assert pt.swap_space.slot_ref_count(slot) == 2
        assert pt.page_fault_count() == alloc.num_swap_ins == 0
        assert alloc.num_free == 1
        assert_kv(pt.read_kv(parent, 0), 1)
        assert pt.swap_space.slot_ref_count(slot) == 1
        assert_kv(pt.read_kv(child, 1), 2)
        assert pt.swap_space.slot_ref_count(slot) == 0

    def test_no_evictable_block_keeps_swap_and_retries(self):
        pt, alloc, store, a, others = swapped_pair()
        child = pt.fork(others[0])
        slot = pt.swap_slot_of(a, 0)
        with pytest.raises(OutOfBlocksError):
            pt.read_kv(a, 0)
        assert pt.swap_slot_of(a, 0) == slot
        assert pt.swap_space.slot_ref_count(slot) == 1
        pt.free(child)
        assert_kv(pt.read_kv(a, 0), 1)

    def test_reset_failure_keeps_metadata(self, monkeypatch):
        pt, alloc, store, a, _ = swapped_pair()
        before = pt.snapshot()
        with monkeypatch.context() as patch:
            patch.setattr(store, "reset", fail)
            with pytest.raises(RuntimeError):
                pt.reset()
        assert pt.snapshot() == before
        assert_kv(pt.read_kv(a, 0), 1)


class TestPublicExtensionsAndConstruction:
    def test_public_slot_reference_query(self):
        swap = CpuSwapSpace()
        assert swap.slot_ref_count(8) == 0
        swap.store(8, b"data", 1)
        assert swap.slot_ref_count(8) == 1
        swap.add_ref(8)
        assert swap.slot_ref_count(8) == 2
        swap.commit_load(8)
        assert swap.slot_ref_count(8) == 1
        swap.release(8)
        assert swap.slot_ref_count(8) == 0

    def test_public_slot_query_metadata_only(self):
        pt = SwappingPageTable(SwappingBlockAllocator(1, 2))
        a, b = pt.new_sequence(), pt.new_sequence()
        pt.append_token(a)
        assert pt.swap_slot_of(a, 0) is None
        pt.append_token(b)
        slot = pt.swap_slot_of(a, 0)
        assert pt.swap_space.slot_ref_count(slot) == 1

    @pytest.mark.parametrize("num_blocks,block_size", [(2, 3), (3, 2)])
    def test_mismatched_dimensions(self, num_blocks, block_size):
        with pytest.raises(ValueError, match="must match"):
            TensorSwappingPageTable(SwappingBlockAllocator(3, 3), TorchKVBlockStore(num_blocks, block_size, 1, 1, 1))

    @pytest.mark.parametrize("metadata_capacity,tensor_capacity", [(1, None), (None, 1), (1, 1)])
    def test_finite_capacity_explicitly_rejected(self, metadata_capacity, tensor_capacity):
        alloc = SwappingBlockAllocator(1, 2, CpuSwapSpace(capacity_slots=metadata_capacity))
        store = TorchKVBlockStore(1, 2, 1, 1, 1, swap_capacity=tensor_capacity)
        with pytest.raises(NotImplementedError, match="slot exchange"):
            TensorSwappingPageTable(alloc, store)
        assert not alloc.transactional_eviction

    def test_type_checks_and_nonempty_allocator(self):
        pt, alloc, store = make_pt()
        with pytest.raises(TypeError, match="allocator"):
            TensorSwappingPageTable(None, store)
        with pytest.raises(TypeError, match="tensor_store"):
            TensorSwappingPageTable(alloc, None)
        seq = pt.new_sequence()
        append(pt, seq, [1])
        with pytest.raises(ValueError, match="empty"):
            TensorSwappingPageTable(alloc, store)

    def test_metadata_only_append_rejected(self):
        pt, _, _ = make_pt()
        seq = pt.new_sequence()
        for method in (pt.append_token, pt.append_token_slow):
            with pytest.raises(TypeError, match="append_kv"):
                method(seq)
        assert pt.num_tokens_of(seq) == 0


def test_tensor_traffic_uses_actual_prefix_bytes():
    pt, alloc, store, a, _ = swapped_pair()
    # a has two valid float32 tokens, each with 2 layers * 2 heads * 3 dims.
    assert pt.swap_traffic_bytes() == (2 * 2 * 2 * 2 * 3 * 4, 0)
    assert pt.swap_traffic_bytes()[0] != pt.swap_space.bytes_out
    assert_kv(pt.read_kv(a, 0), 1)
    assert pt.swap_traffic_bytes() == (store.bytes_out, store.bytes_in)
    assert store.bytes_in == 192


def test_cpu_paging_never_calls_cuda(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("CPU paging called CUDA")

    for name in ("synchronize", "Stream", "Event", "is_available"):
        monkeypatch.setattr(torch.cuda, name, fail)
    pt, alloc, store, a, _ = swapped_pair()
    child = pt.fork(a)
    assert_kv(pt.read_kv(a, 0), 1)
    append(pt, child, [3])
    assert_kv(pt.read_kv(child, 2), 3)
    pt.free(a)
    pt.free(child)
    pt.reset()
