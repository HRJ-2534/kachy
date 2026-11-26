"""CUDA paging/COW/pinned swap integration, requiring no model or network."""
from __future__ import annotations

import pytest
import torch

from kachy import (
    TorchKVBlockStore, TensorSwappingPageTable, SwappingBlockAllocator,
    SwapSlotError, TensorShapeError, SwapContentError, CpuSwapSpace,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is not available",
)


def make_pt(blocks=2, dtype=torch.float16):
    store = TorchKVBlockStore(blocks, 3, 2, 2, 3, dtype=dtype, device="cuda")
    alloc = SwappingBlockAllocator(blocks, 3)
    return TensorSwappingPageTable(alloc, store), store


def kv(store, n):
    key = torch.arange(12, device=store.device, dtype=torch.float32).reshape(2, 2, 3).to(store.dtype) + n
    return key, key + 100


def append(pt, store, seq, n):
    pt.append_kv(seq, *kv(store, n))


def check(pt, store, seq, offset, n):
    for got, expected in zip(pt.read_kv(seq, offset), kv(store, n)):
        assert got.device == store.device
        assert torch.equal(got, expected)


def swapped():
    pt, store = make_pt(blocks=1)
    a, b = pt.new_sequence(), pt.new_sequence()
    append(pt, store, a, 1)
    append(pt, store, a, 2)
    append(pt, store, b, 9)
    assert pt.is_swapped(a, 0)
    return pt, store, a, b


def test_cuda_multiblock_append_read():
    pt, store = make_pt(blocks=4)
    seq = pt.new_sequence()
    for i in range(10):
        append(pt, store, seq, i)
    for i in range(10):
        assert pt.translate(seq, i) == (pt.blocks_of(seq)[i // 3], i % 3)
        check(pt, store, seq, i, i)


@pytest.mark.parametrize("parent_writes", [True, False])
def test_cuda_true_cow_and_parent_child_independence(parent_writes):
    pt, store = make_pt()
    parent = pt.new_sequence()
    append(pt, store, parent, 1)
    child = pt.fork(parent)
    writer, other = (parent, child) if parent_writes else (child, parent)
    append(pt, store, writer, 2)
    assert pt.blocks_of(parent) != pt.blocks_of(child)
    check(pt, store, parent, 0, 1)
    check(pt, store, child, 0, 1)
    check(pt, store, writer, 1, 2)
    store.write_token(pt.blocks_of(writer)[0], 0, *kv(store, 50))
    check(pt, store, other, 0, 1)
    check(pt, store, writer, 0, 50)


def test_cuda_lru_pinned_swap_and_page_fault():
    pt, store = make_pt()
    a, b, c = [pt.new_sequence() for _ in range(3)]
    append(pt, store, a, 1)
    append(pt, store, b, 2)
    check(pt, store, a, 0, 1)
    append(pt, store, c, 3)
    assert pt.is_swapped(b, 0) and not pt.is_swapped(a, 0)
    slot = pt.swap_slot_of(b, 0)
    info = store.swap_slot_info(slot)
    assert info["device"] == torch.device("cpu")
    assert info["key_pinned"] and info["value_pinned"]
    check(pt, store, b, 0, 2)
    assert pt.page_fault_count() == 1
    assert pt.swap_traffic_bytes() == (store.bytes_out, store.bytes_in)


def test_cuda_append_swapped_tail():
    pt, store, a, _ = swapped()
    append(pt, store, a, 3)
    for i in range(3):
        check(pt, store, a, i, i + 1)
    assert pt.num_tokens_of(a) == 3 and pt.page_fault_count() == 1


@pytest.mark.parametrize("last_action", ["restore", "free"])
def test_cuda_shared_slot_lifecycle(last_action):
    pt, store, parent, _ = swapped()
    slot = pt.swap_slot_of(parent, 0)
    child = pt.fork(parent)
    assert pt.swap_space.slot_ref_count(slot) == 2
    check(pt, store, parent, 0, 1)
    assert pt.swap_space.slot_ref_count(slot) == 1
    assert store.swap_slot_info(slot)["key_pinned"]
    if last_action == "restore":
        check(pt, store, child, 1, 2)
    else:
        pt.free(child)
    assert pt.swap_space.slot_ref_count(slot) == 0
    with pytest.raises(SwapSlotError):
        store.swap_slot_info(slot)


@pytest.mark.parametrize("kind,error", [
    ("shape", TensorShapeError), ("dtype", TypeError), ("device", ValueError),
])
@pytest.mark.parametrize("which", [0, 1])
def test_cuda_invalid_input_does_not_advance_metadata(kind, error, which):
    pt, store, seq, _ = swapped()
    before = pt.snapshot()
    slot = pt.swap_slot_of(seq, 0)
    pair = list(kv(store, 9))
    pair[which] = {
        "shape": torch.empty(1, device=store.device, dtype=store.dtype),
        "dtype": torch.empty(2, 2, 3, device=store.device, dtype=torch.float64),
        "device": torch.empty(2, 2, 3, device="cpu", dtype=store.dtype),
    }[kind]
    with pytest.raises(error):
        pt.append_kv(seq, *pair)
    assert pt.snapshot() == before
    assert pt.swap_slot_of(seq, 0) == slot and pt.page_fault_count() == 0


@pytest.mark.parametrize("failure", ["restore", "checksum", "append"])
def test_cuda_failed_restore_does_not_publish_and_can_retry(monkeypatch, failure):
    pt, store, parent, _ = swapped()
    child = pt.fork(parent)
    slot = pt.swap_slot_of(parent, 0)
    blocks = pt.blocks_of(parent)
    original = store.swap_in

    def fail(*args, **kwargs):
        raise RuntimeError("injected CUDA transfer failure")

    def corrupt(slot, block):
        used = original(slot, block)
        store.write_token(block, 0, *kv(store, 99))
        return used

    with monkeypatch.context() as patch:
        patch.setattr(store, "write_token" if failure == "append" else "swap_in",
                      corrupt if failure == "checksum" else fail)
        with pytest.raises(SwapContentError if failure == "checksum" else RuntimeError):
            if failure == "append":
                append(pt, store, parent, 3)
            else:
                pt.read_kv(parent, 0)
    assert pt.is_swapped(parent, 0) and pt.is_swapped(child, 0)
    assert pt.blocks_of(parent) == blocks and pt.num_tokens_of(parent) == 2
    assert pt.swap_space.slot_ref_count(slot) == 2
    assert store.swap_slot_info(slot)["value_pinned"]
    check(pt, store, parent, 0, 1)
    check(pt, store, child, 1, 2)


def test_cuda_reset_and_reuse():
    pt, store, a, _ = swapped()
    slot = pt.swap_slot_of(a, 0)
    pt.reset()
    assert pt.num_sequences == pt.page_fault_count() == 0
    assert store.bytes_out == store.bytes_in == 0
    assert store.num_swap_outs == store.num_swap_ins == 0
    assert not store.key_blocks.count_nonzero()
    assert not store.value_blocks.count_nonzero()
    with pytest.raises(SwapSlotError):
        store.swap_slot_info(slot)
    seq = pt.new_sequence()
    append(pt, store, seq, 20)
    check(pt, store, seq, 0, 20)


def test_cuda_finite_capacity_still_rejected():
    store = TorchKVBlockStore(1, 3, 1, 1, 2, device="cuda")
    alloc = SwappingBlockAllocator(1, 3, CpuSwapSpace(capacity_slots=1))
    with pytest.raises(NotImplementedError, match="slot exchange"):
        TensorSwappingPageTable(alloc, store)
