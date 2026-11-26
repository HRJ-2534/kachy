"""Bulk adapter regression tests: faults, COW, atomic failure and full checking."""
import pytest
import torch

from .test_hf_cache_adapter import make_adapter, cache, assert_cache_equal
from kachy import HFCacheFormatError


@pytest.mark.parametrize("blocks", [1, 8])
def test_export_with_more_pages_than_pool_and_independent_storage(blocks):
    adapter = make_adapter(num_blocks=blocks, block_size=4)
    seq = adapter.page_table.new_sequence()
    adapter.append_cache(seq, cache(19))
    actual = adapter.export_legacy_cache(seq)
    assert_cache_equal(actual, cache(19))
    actual[1][1].fill_(999)
    assert_cache_equal(adapter.export_legacy_cache(seq), cache(19))
    adapter.append_cache(seq, cache(21))
    assert_cache_equal(adapter.export_legacy_cache(seq), cache(21))


@pytest.mark.parametrize("position", [0, 3, 4, 10])
@pytest.mark.parametrize("bad_value", [99999., float("nan")])
def test_every_prefix_position_checked_before_any_append(position, bad_value):
    adapter = make_adapter(block_size=4)
    seq = adapter.page_table.new_sequence()
    adapter.append_cache(seq, cache(11))
    bad = cache(15)
    bad[1][1][0, 1, position, 2] = bad_value
    with pytest.raises(HFCacheFormatError, match=f"token {position}$"):
        adapter.append_cache(seq, bad)
    assert adapter.page_table.num_tokens_of(seq) == 11
    assert_cache_equal(adapter.export_legacy_cache(seq), cache(11))


@pytest.mark.parametrize("state", ["resident", "cow", "swapped"])
def test_span_failure_preserves_prefix_and_can_retry(monkeypatch, state):
    adapter = make_adapter(num_blocks=2, block_size=4)
    table, store = adapter.page_table, adapter.tensor_store
    parent = table.new_sequence()
    adapter.append_cache(parent, cache(1))
    seq = table.fork(parent) if state == "cow" else parent
    if state == "swapped":
        filler = table.new_sequence()
        adapter.append_cache(filler, cache(8, base=5000))
        assert table.is_swapped(seq, 0)
    before_blocks = table.blocks_of(seq)
    before_active = table.allocator.num_active
    def fail(*args, **kwargs):
        raise RuntimeError("span failure")
    with monkeypatch.context() as patch:
        patch.setattr(store, "write_span", fail)
        with pytest.raises(RuntimeError, match="span failure"):
            adapter.append_cache(seq, cache(4), verify_prefix=False)
    assert table.num_tokens_of(seq) == 1
    assert table.blocks_of(seq) == before_blocks
    assert table.allocator.num_active <= before_active
    assert_cache_equal(adapter.export_legacy_cache(seq), cache(1))
    adapter.append_cache(seq, cache(4))
    assert_cache_equal(adapter.export_legacy_cache(seq), cache(4))
    if state == "cow":
        assert_cache_equal(adapter.export_legacy_cache(parent), cache(1))


def test_prefill_failure_keeps_committed_pages_only(monkeypatch):
    adapter = make_adapter(block_size=4)
    table, store = adapter.page_table, adapter.tensor_store
    seq = table.new_sequence()
    write = store.write_span
    calls = 0
    def fail_second(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second page")
        return write(*args)
    with monkeypatch.context() as patch:
        patch.setattr(store, "write_span", fail_second)
        with pytest.raises(RuntimeError, match="second page"):
            adapter.append_cache(seq, cache(9))
    assert table.num_tokens_of(seq) == 4
    assert_cache_equal(adapter.export_legacy_cache(seq), cache(4))
    adapter.append_cache(seq, cache(9))
    assert_cache_equal(adapter.export_legacy_cache(seq), cache(9))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("blocks", [1, 8])
def test_cuda_bulk_roundtrip_and_append(blocks):
    from types import SimpleNamespace
    from kachy import HFKVCacheAdapter
    adapter = HFKVCacheAdapter.for_model_config(
        SimpleNamespace(num_hidden_layers=2, num_attention_heads=2, hidden_size=8),
        num_blocks=blocks, block_size=4, dtype=torch.float16, device='cuda')
    seq = adapter.page_table.new_sequence()
    def gpu_cache(n):
        return tuple(tuple(t.cuda().half() for t in layer) for layer in cache(n))
    adapter.append_cache(seq, gpu_cache(17))
    assert_cache_equal(adapter.export_legacy_cache(seq), gpu_cache(17))
    adapter.append_cache(seq, gpu_cache(19))
    assert_cache_equal(adapter.export_legacy_cache(seq), gpu_cache(19))
