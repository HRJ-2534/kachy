"""CPU-only tests for real K/V storage and failure safety (no model required)."""
from __future__ import annotations

import pytest
import torch

from kachy import TorchKVBlockStore, TensorShapeError, SwapSlotError, SwapCapacityError


def make_store(**kwargs):
    params = dict(num_blocks=3, block_size=3, num_layers=2, num_kv_heads=2, head_dim=3)
    params.update(kwargs)
    return TorchKVBlockStore(**params)


@pytest.fixture
def store():
    return make_store()


def token(base=0):
    key = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3) + base
    return key, key + 100


def assert_pair(actual, expected):
    for result, wanted in zip(actual, expected):
        assert torch.equal(result, wanted)


def snapshot(store):
    return store.key_blocks.clone(), store.value_blocks.clone()


def assert_unchanged(store, before):
    assert_pair((store.key_blocks, store.value_blocks), before)


class TestInit:
    def test_layout_and_defaults(self, store):
        assert store.key_blocks.shape == (2, 3, 2, 3, 3)
        assert store.value_blocks.shape == store.key_blocks.shape
        assert store.key_blocks.dtype == torch.float32
        assert store.device == torch.device("cpu")
        assert not store.key_blocks.count_nonzero()
        assert not store.value_blocks.count_nonzero()

    @pytest.mark.parametrize("name", [
        "num_blocks", "block_size", "num_layers", "num_kv_heads", "head_dim", "swap_capacity",
    ])
    @pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
    def test_positive_integer_parameters(self, name, bad):
        with pytest.raises(ValueError, match=name):
            make_store(**{name: bad})

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
    def test_custom_dtype(self, dtype):
        store = make_store(dtype=dtype, device=torch.device("cpu"))
        pair = tuple(t.to(dtype) for t in token())
        store.write_token(0, 0, *pair)
        assert_pair(store.read_token(0, 0), pair)

    def test_invalid_dtype_and_meta_device(self):
        with pytest.raises(TypeError, match="dtype"):
            make_store(dtype="float32")
        with pytest.raises(ValueError, match="real storage"):
            make_store(device="meta")


class TestTokens:
    def test_round_trip_and_isolation(self, store):
        for block in range(3):
            for offset in range(3):
                store.write_token(block, offset, *token(block * 1000 + offset * 20))
        for block in range(3):
            for offset in range(3):
                assert_pair(store.read_token(block, offset), token(block * 1000 + offset * 20))

    def test_key_value_inputs_and_reads_are_independent(self, store):
        key, value = token()
        store.write_token(0, 0, key, value)
        key.fill_(-1)
        value.fill_(-2)
        result_key, result_value = store.read_token(0, 0)
        result_key.fill_(-3)
        assert torch.equal(result_value, token()[1])
        result_value.fill_(-4)
        assert_pair(store.read_token(0, 0), token())
        # Passing the same tensor as K and V must still create separate storage.
        store.write_token(1, 0, key, key)
        store.key_blocks[:, 1].fill_(9)
        assert torch.equal(store.read_token(1, 0)[1], key)

    def test_noncontiguous_and_autograd_inputs(self, store):
        pair = tuple(t.transpose(0, 1).requires_grad_() for t in token())
        assert not pair[0].is_contiguous()
        store.write_token(0, 0, *pair)
        assert_pair(store.read_token(0, 0), pair)
        assert not store.key_blocks.requires_grad
        assert not store.value_blocks.requires_grad


class TestCopy:
    @pytest.mark.parametrize("used", [0, 1, 3])
    def test_valid_prefix_only(self, store, used):
        for offset in range(3):
            store.write_token(0, offset, *token(offset))
            store.write_token(1, offset, *token(500 + offset))
        store.copy_block(0, 1, used)
        for offset in range(3):
            assert_pair(store.read_token(1, offset), token(offset if offset < used else 500 + offset))
            assert_pair(store.read_token(0, offset), token(offset))
        # Subsequent writes in the source must not affect its copy.
        store.write_token(0, 0, *token(999))
        if used:
            assert_pair(store.read_token(1, 0), token())

    def test_self_copy(self, store):
        store.write_token(0, 0, *token())
        before = snapshot(store)
        store.copy_block(0, 0, 2)
        assert_unchanged(store, before)


class TestSwap:
    @pytest.mark.parametrize("used", [0, 1, 3])
    def test_restore_after_source_overwrite(self, store, used):
        for offset in range(3):
            store.write_token(0, offset, *token(offset * 10))
        before = snapshot(store)
        store.swap_out(0, 42, used)
        assert_unchanged(store, before)
        store.clear_block(0)
        for offset in range(3):
            store.write_token(0, offset, *token(999))
        assert store.swap_in(42, 0) == used
        for offset in range(3):
            expected = token(offset * 10) if offset < used else (torch.zeros(2, 2, 3),) * 2
            assert_pair(store.read_token(0, offset), expected)
        # Swap-in retains the snapshot and never aliases its destination.
        store.clear_block(0)
        assert store.swap_in(42, 1) == used
        if used:
            assert_pair(store.read_token(1, 0), token())
        store.free_swap_slot(42)

    def test_slots_independent(self, store):
        store.write_token(0, 0, *token(1))
        store.swap_out(0, 0, 1)
        store.write_token(0, 0, *token(2))
        store.swap_out(0, 1, 2)
        store.clear_block(0)
        assert store.swap_in(0, 1) == 1
        assert store.swap_in(1, 2) == 2
        assert_pair(store.read_token(1, 0), token(1))
        assert_pair(store.read_token(2, 0), token(2))

    def test_capacity_duplicate_and_free(self):
        store = make_store(swap_capacity=1)
        store.write_token(0, 0, *token())
        store.swap_out(0, 999, 1)
        store.write_token(0, 0, *token(9))
        before = snapshot(store)
        with pytest.raises(SwapSlotError, match="occupied"):
            store.swap_out(0, 999, 2)
        with pytest.raises(SwapCapacityError, match="exhausted"):
            store.swap_out(0, 1000, 2)
        assert_unchanged(store, before)
        with pytest.raises(SwapSlotError, match="does not exist"):
            store.swap_in(1000, 1)
        assert store.swap_in(999, 1) == 1
        assert_pair(store.read_token(1, 0), token())
        store.free_swap_slot(999)
        with pytest.raises(SwapSlotError, match="does not exist"):
            store.free_swap_slot(999)
        with pytest.raises(SwapSlotError):
            store.swap_in(999, 0)
        store.swap_out(0, 1000, 1)


class TestValidation:
    @pytest.mark.parametrize("bad", [-1, 3, 1.5, True, "0", None])
    def test_block_ids_and_offsets(self, store, bad):
        store.write_token(0, 0, *token())
        before = snapshot(store)
        operations = [
            lambda: store.write_token(bad, 0, *token()),
            lambda: store.read_token(bad, 0),
            lambda: store.write_token(0, bad, *token()),
            lambda: store.read_token(0, bad),
            lambda: store.copy_block(bad, 0, 1),
            lambda: store.copy_block(0, bad, 1),
            lambda: store.swap_out(bad, 0, 1),
            lambda: store.swap_in(0, bad),
            lambda: store.clear_block(bad),
        ]
        for operation in operations:
            with pytest.raises(ValueError):
                operation()
            assert_unchanged(store, before)
        store.swap_out(0, 0, 1)  # failed operations never occupied the slot

    @pytest.mark.parametrize("bad", [-1, 1.5, True, "0", None])
    def test_slot_ids(self, store, bad):
        before = snapshot(store)
        for operation in (
            lambda: store.swap_out(0, bad, 1),
            lambda: store.swap_in(bad, 0),
            lambda: store.free_swap_slot(bad),
        ):
            with pytest.raises(SwapSlotError, match="nonnegative integer"):
                operation()
            assert_unchanged(store, before)

    @pytest.mark.parametrize("bad", [-1, 4, 1.5, True, "0", None])
    def test_used_slots(self, store, bad):
        store.write_token(0, 0, *token())
        before = snapshot(store)
        with pytest.raises(ValueError, match="used_slots"):
            store.copy_block(0, 1, bad)
        with pytest.raises(ValueError, match="used_slots"):
            store.swap_out(0, 0, bad)
        assert_unchanged(store, before)
        store.swap_out(0, 0, 1)

    @pytest.mark.parametrize("which", [0, 1])
    @pytest.mark.parametrize("kind,error", [
        ("shape", TensorShapeError), ("dtype", TypeError),
        ("device", ValueError), ("not_tensor", TypeError), ("layout", ValueError),
    ])
    def test_bad_token_preserves_both_tensors(self, store, which, kind, error):
        store.write_token(0, 0, *token())
        before = snapshot(store)
        bad = {
            "shape": torch.zeros(2, 2, 1),
            "dtype": torch.zeros(2, 2, 3, dtype=torch.float64),
            # meta exercises device rejection without requiring CUDA hardware.
            "device": torch.empty(2, 2, 3, device="meta"),
            "not_tensor": [[[0]]],
            "layout": torch.zeros(2, 2, 3).to_sparse(),
        }[kind]
        pair = list(token(999))
        pair[which] = bad
        with pytest.raises(error):
            store.write_token(0, 0, *pair)
        assert_unchanged(store, before)

    def test_missing_slot_preserves_destination(self, store):
        store.write_token(0, 0, *token())
        before = snapshot(store)
        with pytest.raises(SwapSlotError, match="does not exist"):
            store.swap_in(0, 0)
        assert_unchanged(store, before)


class TestLifecycleAndFailures:
    def test_clear_block(self, store):
        store.write_token(0, 0, *token())
        store.write_token(1, 1, *token(1))
        store.swap_out(0, 0, 1)
        store.clear_block(0)
        assert not store.key_blocks[:, 0].count_nonzero()
        assert not store.value_blocks[:, 0].count_nonzero()
        assert_pair(store.read_token(1, 1), token(1))
        store.swap_in(0, 2)
        assert_pair(store.read_token(2, 0), token())

    def test_reset(self, store):
        for block in range(3):
            store.write_token(block, block, *token(block))
            store.swap_out(block, block, block + 1)
        store.reset()
        assert not store.key_blocks.count_nonzero()
        assert not store.value_blocks.count_nonzero()
        for slot in range(3):
            with pytest.raises(SwapSlotError):
                store.swap_in(slot, 0)
            store.swap_out(0, slot, 0)
        store.reset()
        store.reset()

    def test_swap_out_staging_failure_does_not_reserve_slot(self, store, monkeypatch):
        store.write_token(0, 0, *token())
        before = snapshot(store)
        original = torch.Tensor.to
        calls = 0

        def fail_second(tensor, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected staging failure")
            return original(tensor, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "to", fail_second)
            with pytest.raises(RuntimeError, match="injected"):
                store.swap_out(0, 0, 1)
        assert_unchanged(store, before)
        with pytest.raises(SwapSlotError):
            store.swap_in(0, 1)
        store.swap_out(0, 0, 1)

    @pytest.mark.parametrize("operation", ["write", "span", "copy", "swap_in", "clear", "reset"])
    def test_failed_commit_rolls_back_both_tensors(self, store, monkeypatch, operation):
        store.write_token(0, 0, *token())
        store.write_token(1, 0, *token(5))
        store.swap_out(0, 0, 1)
        before = snapshot(store)
        original = torch.Tensor.copy_
        calls = 0
        # Swap-in stages two prefixes before its two commit copies.
        fail_at = 4 if operation == "swap_in" else 2

        def fail_once(tensor, source, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == fail_at:
                # Simulate a copy that changed some data before raising.
                tensor.fill_(-999)
                raise RuntimeError("injected copy failure")
            return original(tensor, source, *args, **kwargs)

        operations = {
            "span": lambda: store.write_span(1, 0, *(t.unsqueeze(2).expand(-1, -1, 2, -1) for t in token(999))),
            "write": lambda: store.write_token(1, 0, *token(999)),
            "copy": lambda: store.copy_block(0, 1, 1),
            "swap_in": lambda: store.swap_in(0, 1),
            "clear": lambda: store.clear_block(0),
            "reset": store.reset,
        }
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "copy_", fail_once)
            with pytest.raises(RuntimeError, match="injected"):
                operations[operation]()
        assert_unchanged(store, before)
        assert store.swap_in(0, 2) == 1
        assert_pair(store.read_token(2, 0), token())


class TestTransferQueriesAndBulkChecksum:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_real_prefix_bytes_and_reset(self, dtype):
        store = make_store(dtype=dtype)
        store.write_token(0, 0, *(t.to(dtype) for t in token()))
        for slot, used in enumerate((0, 1, 3)):
            store.swap_out(0, slot, used)
            assert store.swap_in(slot, 1) == used
        expected = 2 * 2 * 2 * (0 + 1 + 3) * 3 * store.key_blocks.element_size()
        assert store.bytes_out == store.bytes_in == expected
        assert store.num_swap_outs == store.num_swap_ins == 3
        # Restore retries are real copies and count again; deletion is not I/O.
        store.swap_in(1, 2)
        assert store.num_swap_ins == 4
        assert store.bytes_in == expected + 2 * 2 * 2 * 1 * 3 * store.key_blocks.element_size()
        store.free_swap_slot(1)
        assert store.bytes_out == expected
        store.reset()
        assert store.bytes_out == store.bytes_in == store.num_swap_outs == store.num_swap_ins == 0

    def test_slot_queries_expose_no_internal_aliases(self, store):
        store.write_token(0, 0, *token())
        store.swap_out(0, 12, 1)
        info = store.swap_slot_info(12)
        assert info["device"] == torch.device("cpu")
        assert info["key_shape"] == info["value_shape"] == (2, 2, 1, 3)
        assert info["nbytes"] == 96
        info["used_slots"] = 99
        key, value = store.read_swap_slot(12)
        key.zero_()
        value.zero_()
        assert store.swap_slot_info(12)["used_slots"] == 1
        assert store.swap_in(12, 1) == 1
        assert_pair(store.read_token(1, 0), token())
        for query in (store.read_swap_slot, store.swap_slot_info):
            with pytest.raises(SwapSlotError):
                query(999)
            with pytest.raises(SwapSlotError):
                query(-1)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_checksum_is_batched_and_checks_k_v_and_used(self, dtype, monkeypatch):
        store = make_store(dtype=dtype)
        store.write_token(0, 0, *(t.to(dtype) for t in token()))

        def fail(*args, **kwargs):
            raise AssertionError("checksum must not use token reads or tolist")

        with monkeypatch.context() as patch:
            patch.setattr(store, "read_token", fail)
            patch.setattr(torch.Tensor, "tolist", fail)
            initial = store.block_checksum(0, 1)
            assert initial != store.block_checksum(0, 0)
            assert initial != store.block_checksum(0, 2)
            store.copy_block(0, 1, 1)
            assert initial == store.block_checksum(1, 1)
            store.key_blocks[:, 1, :, 0].add_(1)
            assert initial != store.block_checksum(1, 1)
            store.copy_block(0, 1, 1)
            store.value_blocks[:, 1, :, 0].add_(1)
            assert initial != store.block_checksum(1, 1)

    def test_checksum_includes_dtype_and_shape(self):
        # Zero bytes of equal length, but different interpretations, must differ.
        a = TorchKVBlockStore(1, 2, 1, 1, 4, dtype=torch.float32)
        b = TorchKVBlockStore(1, 2, 1, 1, 8, dtype=torch.float16)
        c = TorchKVBlockStore(1, 2, 1, 2, 2, dtype=torch.float32)
        assert len({s.block_checksum(0, 1) for s in (a, b, c)}) == 3
        with pytest.raises(ValueError):
            a.block_checksum(1, 1)
        with pytest.raises(ValueError):
            a.block_checksum(0, 3)

    def test_cpu_path_never_uses_cuda(self, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError("CPU operation called CUDA")

        for name in ("synchronize", "current_stream", "Stream", "Event", "is_available"):
            monkeypatch.setattr(torch.cuda, name, fail)
        store = make_store()
        store.write_token(0, 0, *token())
        store.read_token(0, 0)
        store.copy_block(0, 1, 1)
        store.block_checksum(0, 1)
        store.swap_out(0, 0, 1)
        store.swap_slot_info(0)
        store.read_swap_slot(0)
        store.swap_in(0, 2)
        store.clear_block(0)
        store.reset()

    def test_failed_swap_does_not_count_or_reserve(self, store, monkeypatch):
        original = torch.Tensor.to
        calls = 0

        def fail_once(tensor, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected")
            return original(tensor, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "to", fail_once)
            with pytest.raises(RuntimeError):
                store.swap_out(0, 0, 1)
        assert store.bytes_out == store.num_swap_outs == 0
        with pytest.raises(SwapSlotError):
            store.swap_slot_info(0)
        with pytest.raises(SwapSlotError):
            store.swap_in(0, 1)
        assert store.bytes_in == store.num_swap_ins == 0
