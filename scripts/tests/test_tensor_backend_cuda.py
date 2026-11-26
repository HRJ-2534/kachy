"""CUDA-only real storage and synchronous pinned-host transfer tests."""
from __future__ import annotations

import pytest
import torch

from kachy import TorchKVBlockStore, SwapSlotError, TensorShapeError

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is not available",
)


def make_store(dtype=torch.float16):
    return TorchKVBlockStore(3, 4, 2, 2, 3, dtype=dtype, device="cuda")


def pair(store, base=0):
    key = torch.arange(12, dtype=torch.float32, device=store.device).reshape(2, 2, 3).to(store.dtype) + base
    return key, key + 100


def fill(store, block, base=0):
    for offset in range(4):
        store.write_token(block, offset, *pair(store, base + offset))


def assert_pair(actual, expected):
    for got, wanted in zip(actual, expected):
        assert torch.equal(got, wanted)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_layout_tokens_and_read_independence(dtype):
    store = make_store(dtype)
    assert store.key_blocks.device.type == store.value_blocks.device.type == "cuda"
    assert store.key_blocks.shape == (2, 3, 2, 4, 3)
    assert store.key_blocks.dtype == dtype
    fill(store, 0)
    for offset in range(4):
        assert_pair(store.read_token(0, offset), pair(store, offset))
    key, value = store.read_token(0, 0)
    key.zero_()
    value.zero_()
    assert_pair(store.read_token(0, 0), pair(store))


@pytest.mark.parametrize("used", [0, 2, 4])
def test_cuda_copy_valid_prefix_only(used):
    store = make_store()
    fill(store, 0)
    fill(store, 1, 50)
    store.copy_block(0, 1, used)
    for offset in range(4):
        assert_pair(store.read_token(1, offset), pair(store, offset if offset < used else 50 + offset))
    store.write_token(0, 0, *pair(store, 99))
    if used:
        assert_pair(store.read_token(1, 0), pair(store))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("used", [0, 2, 4])
def test_pinned_swap_roundtrip_sync_tail_and_bytes(dtype, used):
    store = make_store(dtype)
    fill(store, 0)
    expected = [tuple(t.cpu() for t in pair(store, offset)) for offset in range(used)]
    store.swap_out(0, 7, used)
    info = store.swap_slot_info(7)
    assert info["device"] == torch.device("cpu")
    assert info["key_shape"] == info["value_shape"] == (2, 2, used, 3)
    assert info["key_pinned"] and info["value_pinned"]
    assert info["used_slots"] == used
    size = 2 * 2 * 2 * used * 3 * torch.empty((), dtype=dtype).element_size()
    assert info["nbytes"] == store.bytes_out == size
    assert store.bytes_in == 0
    assert store.num_swap_outs == 1
    # These CPU copies are read immediately; no caller-side synchronize.
    host_key, host_value = store.read_swap_slot(7)
    for offset in range(used):
        assert_pair((host_key[:, :, offset], host_value[:, :, offset]), expected[offset])
    host_key.zero_()
    host_value.zero_()
    fill(store, 0, 99)
    assert store.swap_in(7, 0) == used
    # Consume on a different stream without an event or caller-side wait.
    consumer = torch.cuda.Stream(device=store.device)
    with torch.cuda.stream(consumer):
        result_key = store.key_blocks[:, 0] + 1
        result_value = store.value_blocks[:, 0] + 1
    consumer.synchronize()
    result_key, result_value = result_key.cpu(), result_value.cpu()
    for offset in range(used):
        assert_pair((result_key[:, :, offset] - 1, result_value[:, :, offset] - 1), expected[offset])
    assert torch.all(result_key[:, :, used:] == 1)
    assert torch.all(result_value[:, :, used:] == 1)
    assert store.bytes_in == size and store.num_swap_ins == 1
    assert store.swap_slot_info(7)["used_slots"] == used


def test_multiple_slots_clear_and_reset():
    store = make_store()
    fill(store, 0)
    store.swap_out(0, 0, 2)
    fill(store, 0, 50)
    store.swap_out(0, 1, 3)
    store.clear_block(0)
    assert not store.key_blocks[:, 0].count_nonzero()
    assert not store.value_blocks[:, 0].count_nonzero()
    assert store.swap_in(0, 1) == 2
    assert store.swap_in(1, 2) == 3
    assert_pair(store.read_token(1, 0), pair(store))
    assert_pair(store.read_token(2, 0), pair(store, 50))
    store.reset()
    assert not store.key_blocks.count_nonzero()
    assert not store.value_blocks.count_nonzero()
    assert store.bytes_out == store.bytes_in == store.num_swap_outs == store.num_swap_ins == 0
    for slot in (0, 1):
        with pytest.raises(SwapSlotError):
            store.swap_slot_info(slot)


@pytest.mark.parametrize("kind,error", [
    ("shape", TensorShapeError), ("dtype", TypeError), ("device", ValueError),
])
def test_validation_keeps_cuda_data(kind, error):
    store = make_store()
    store.write_token(0, 0, *pair(store))
    wrong = {
        "shape": torch.empty(1, dtype=store.dtype, device=store.device),
        "dtype": torch.empty(2, 2, 3, dtype=torch.float64, device=store.device),
        "device": torch.empty(2, 2, 3, dtype=store.dtype, device="cpu"),
    }[kind]
    with pytest.raises(error):
        store.write_token(0, 0, pair(store)[0], wrong)
    assert_pair(store.read_token(0, 0), pair(store))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_bulk_checksum_matches_cpu(dtype):
    gpu = make_store(dtype)
    cpu = TorchKVBlockStore(3, 4, 2, 2, 3, dtype=dtype)
    fill(gpu, 0)
    for offset in range(4):
        cpu.write_token(0, offset, *(t.cpu() for t in pair(gpu, offset)))
    for used in (0, 2, 4):
        assert gpu.block_checksum(0, used) == cpu.block_checksum(0, used)


def test_failed_cuda_commit_rolls_back_and_does_not_count(monkeypatch):
    store = make_store()
    fill(store, 0)
    store.swap_out(0, 0, 2)
    fill(store, 1, 50)
    original = torch.Tensor.copy_
    calls = 0

    def fail_once(tensor, source, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:  # two staging copies, then K and V commit
            tensor.fill_(-1)
            raise RuntimeError("injected CUDA copy failure")
        return original(tensor, source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", fail_once)
        with pytest.raises(RuntimeError, match="injected"):
            store.swap_in(0, 1)
    assert store.bytes_in == store.num_swap_ins == 0
    assert store.swap_slot_info(0)["used_slots"] == 2
    for offset in range(4):
        assert_pair(store.read_token(1, offset), pair(store, 50 + offset))
    assert store.swap_in(0, 1) == 2
