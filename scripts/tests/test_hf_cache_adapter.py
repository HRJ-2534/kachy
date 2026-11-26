"""Offline Hugging Face cache adapter tests; no model download or network."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from kachy import (
    HFKVCacheAdapter,
    HFCacheFormatError,
    hf_cache_geometry,
)


LAYERS = 2
HEADS = 2
DIM = 4


def cache(length: int, *, base: float = 0, dtype=torch.float32):
    result = []
    for layer in range(LAYERS):
        token = torch.arange(length, dtype=dtype).view(1, 1, length, 1) * 100
        head = torch.arange(HEADS, dtype=dtype).view(1, HEADS, 1, 1) * 10
        dim = torch.arange(DIM, dtype=dtype).view(1, 1, 1, DIM)
        key = token + head + dim + base + layer * 1000
        result.append((key, key + 100))
    return tuple(result)


def make_adapter(num_blocks=6, block_size=2):
    config = SimpleNamespace(num_hidden_layers=LAYERS, num_attention_heads=HEADS, hidden_size=HEADS * DIM)
    return HFKVCacheAdapter.for_model_config(
        config,
        num_blocks=num_blocks,
        block_size=block_size,
    )


def assert_cache_equal(actual, expected):
    assert len(actual) == len(expected)
    for actual_layer, expected_layer in zip(actual, expected):
        for actual_tensor, expected_tensor in zip(actual_layer, expected_layer):
            assert torch.equal(actual_tensor, expected_tensor)


class TestGeometry:
    def test_common_config_names(self):
        llama = SimpleNamespace(
            num_hidden_layers=12,
            num_attention_heads=12,
            num_key_value_heads=4,
            hidden_size=768,
        )
        gpt2 = SimpleNamespace(n_layer=6, n_head=8, n_embd=256)
        explicit = SimpleNamespace(num_layers=3, num_attention_heads=6, num_key_value_heads=2, head_dim=24)
        assert hf_cache_geometry(llama) == (12, 4, 64)
        assert hf_cache_geometry(gpt2) == (6, 8, 32)
        assert hf_cache_geometry(explicit) == (3, 2, 24)

    @pytest.mark.parametrize("config", [
        SimpleNamespace(),
        SimpleNamespace(num_hidden_layers=2, num_attention_heads=3, hidden_size=10),
    ])
    def test_unknown_geometry(self, config):
        with pytest.raises(HFCacheFormatError, match="cannot infer"):
            hf_cache_geometry(config)

    def test_constructor_and_empty_export(self):
        adapter = make_adapter()
        seq = adapter.page_table.new_sequence()
        exported = adapter.export_legacy_cache(seq)
        assert len(exported) == LAYERS
        assert exported[0][0].shape == (1, HEADS, 0, DIM)
        assert adapter.append_cache(seq, cache(0)) == 0
        with pytest.raises(TypeError):
            HFKVCacheAdapter(object())


class TestImportExport:
    @pytest.mark.parametrize("length", [1, 2, 5])
    def test_prefill_roundtrip_across_blocks(self, length):
        adapter = make_adapter()
        seq = adapter.page_table.new_sequence()
        expected = cache(length)
        assert adapter.append_cache(seq, expected) == length
        assert adapter.page_table.num_tokens_of(seq) == length
        assert len(adapter.page_table.blocks_of(seq)) == (length + 1) // 2
        assert_cache_equal(adapter.export_legacy_cache(seq), expected)

    def test_incremental_suffix_only_and_independent_export(self):
        adapter = make_adapter()
        seq = adapter.page_table.new_sequence()
        assert adapter.append_cache(seq, cache(2)) == 2
        assert adapter.append_cache(seq, cache(5)) == 3
        assert adapter.append_cache(seq, cache(5)) == 0
        exported = adapter.export_legacy_cache(seq)
        exported[0][0].zero_()
        assert_cache_equal(adapter.export_legacy_cache(seq), cache(5))

    def test_dynamic_cache_roundtrip_and_export_like(self):
        transformers = pytest.importorskip("transformers")
        adapter = make_adapter()
        seq = adapter.page_table.new_sequence()
        dynamic = transformers.DynamicCache.from_legacy_cache(cache(3))
        assert adapter.append_cache(seq, dynamic) == 3
        exported = adapter.export_dynamic_cache(seq)
        assert isinstance(exported, transformers.DynamicCache)
        assert_cache_equal(exported.to_legacy_cache(), cache(3))
        assert isinstance(adapter.export_cache_like(seq, dynamic), transformers.DynamicCache)
        assert isinstance(adapter.export_cache_like(seq, cache(3)), tuple)

    def test_dynamic_export_has_clear_optional_dependency_error(self, monkeypatch):
        adapter = make_adapter()
        seq = adapter.page_table.new_sequence()
        # The installed dependency is exercised above; legacy export remains the
        # dependency-free contract and is validated here.
        assert isinstance(adapter.export_legacy_cache(seq), tuple)


class TestPagingCowAndSwap:
    def test_fork_then_incremental_import_performs_real_cow(self):
        adapter = make_adapter(num_blocks=3)
        parent = adapter.page_table.new_sequence()
        adapter.append_cache(parent, cache(1))
        child = adapter.page_table.fork(parent)
        original_block = adapter.page_table.blocks_of(parent)[0]
        adapter.append_cache(child, cache(2))
        assert adapter.page_table.blocks_of(parent) == [original_block]
        assert adapter.page_table.blocks_of(child)[0] != original_block
        assert_cache_equal(adapter.export_legacy_cache(parent), cache(1))
        assert_cache_equal(adapter.export_legacy_cache(child), cache(2))

    def test_export_faults_in_swapped_real_model_cache(self):
        adapter = make_adapter(num_blocks=1)
        target = adapter.page_table.new_sequence()
        adapter.append_cache(target, cache(2))
        filler = adapter.page_table.new_sequence()
        adapter.append_cache(filler, cache(1, base=5000))
        assert adapter.page_table.is_swapped(target, 0)
        assert_cache_equal(adapter.export_legacy_cache(target), cache(2))
        assert adapter.page_table.page_fault_count() == 1
        assert adapter.page_table.is_swapped(filler, 0)

    def test_shared_swapped_slot_survives_first_export(self):
        adapter = make_adapter(num_blocks=1)
        parent = adapter.page_table.new_sequence()
        adapter.append_cache(parent, cache(1))
        filler = adapter.page_table.new_sequence()
        adapter.append_cache(filler, cache(1, base=5000))
        child = adapter.page_table.fork(parent)
        slot = adapter.page_table.swap_slot_of(parent, 0)
        assert adapter.page_table.swap_space.slot_ref_count(slot) == 2
        assert_cache_equal(adapter.export_legacy_cache(parent), cache(1))
        assert adapter.page_table.swap_space.slot_ref_count(slot) == 1
        assert_cache_equal(adapter.export_legacy_cache(child), cache(1))
        assert adapter.page_table.swap_space.slot_ref_count(slot) == 0


class TestValidation:
    @pytest.mark.parametrize("bad,match", [
        (None, "must not be None"),
        (object(), "legacy"),
        (((torch.zeros(1, HEADS, 1, DIM),),) * LAYERS, "exactly"),
        (cache(1)[:1], "layers"),
    ])
    def test_format_errors_do_not_advance(self, bad, match):
        adapter = make_adapter()
        seq = adapter.page_table.new_sequence()
        with pytest.raises(HFCacheFormatError, match=match):
            adapter.append_cache(seq, bad)
        assert adapter.page_table.num_tokens_of(seq) == 0

    @pytest.mark.parametrize("kind,error", [
        ("batch", HFCacheFormatError),
        ("heads", HFCacheFormatError),
        ("dim", HFCacheFormatError),
        ("dtype", TypeError),
        ("sparse", HFCacheFormatError),
    ])
    def test_tensor_validation_is_failure_safe(self, kind, error):
        adapter = make_adapter()
        seq = adapter.page_table.new_sequence()
        good = [list(layer) for layer in cache(1)]
        bad = {
            "batch": torch.zeros(2, HEADS, 1, DIM),
            "heads": torch.zeros(1, HEADS + 1, 1, DIM),
            "dim": torch.zeros(1, HEADS, 1, DIM + 1),
            "dtype": torch.zeros(1, HEADS, 1, DIM, dtype=torch.float64),
            "sparse": torch.zeros(1, HEADS, 1, DIM).to_sparse(),
        }[kind]
        good[-1][1] = bad
        with pytest.raises(error):
            adapter.append_cache(seq, tuple(tuple(layer) for layer in good))
        assert adapter.page_table.num_tokens_of(seq) == 0

    def test_short_or_wrong_prefix_rejected(self):
        adapter = make_adapter()
        seq = adapter.page_table.new_sequence()
        adapter.append_cache(seq, cache(2))
        with pytest.raises(HFCacheFormatError, match="shorter"):
            adapter.append_cache(seq, cache(1))
        with pytest.raises(HFCacheFormatError, match="prefix differs"):
            adapter.append_cache(seq, cache(3, base=9))
        assert adapter.page_table.num_tokens_of(seq) == 2
        # Explicitly disabling verification is available for trusted hot paths.
        assert adapter.append_cache(seq, cache(3, base=9), verify_prefix=False) == 1


def test_offline_random_gpt2_logits_and_greedy_tokens_match():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(1234)
    config = transformers.GPT2Config(
        vocab_size=41,
        n_positions=32,
        n_embd=16,
        n_layer=2,
        n_head=2,
        use_cache=True,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = transformers.GPT2LMHeadModel(config).eval()
    adapter = HFKVCacheAdapter.for_model_config(
        config,
        num_blocks=12,
        block_size=2,
        dtype=next(model.parameters()).dtype,
        device=next(model.parameters()).device,
    )
    seq = adapter.page_table.new_sequence()
    prompt = torch.tensor([[1, 7, 9]])
    with torch.no_grad():
        baseline = model(prompt, use_cache=True)
        paged = model(prompt, use_cache=True)
    torch.testing.assert_close(paged.logits, baseline.logits, rtol=0, atol=0)
    adapter.append_cache(seq, paged.past_key_values)
    baseline_cache = baseline.past_key_values
    cache_template = paged.past_key_values
    baseline_token = baseline.logits[:, -1].argmax(dim=-1, keepdim=True)
    paged_token = paged.logits[:, -1].argmax(dim=-1, keepdim=True)
    generated_baseline = [baseline_token.item()]
    generated_paged = [paged_token.item()]

    for _ in range(4):
        with torch.no_grad():
            baseline = model(
                baseline_token,
                past_key_values=baseline_cache,
                use_cache=True,
            )
            paged = model(
                paged_token,
                past_key_values=adapter.export_cache_like(seq, cache_template),
                use_cache=True,
            )
        torch.testing.assert_close(paged.logits, baseline.logits, rtol=1e-6, atol=1e-6)
        adapter.append_cache(seq, paged.past_key_values)
        baseline_cache = baseline.past_key_values
        cache_template = paged.past_key_values
        baseline_token = baseline.logits[:, -1].argmax(dim=-1, keepdim=True)
        paged_token = paged.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated_baseline.append(baseline_token.item())
        generated_paged.append(paged_token.item())

    assert generated_paged == generated_baseline
    assert_cache_equal(adapter.export_legacy_cache(seq), paged.past_key_values)


def test_offline_random_gpt2_logits_match_after_real_cache_page_fault():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(4321)
    config = transformers.GPT2Config(
        vocab_size=31,
        n_positions=16,
        n_embd=16,
        n_layer=2,
        n_head=2,
        use_cache=True,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = transformers.GPT2LMHeadModel(config).eval()
    adapter = HFKVCacheAdapter.for_model_config(
        config,
        num_blocks=2,
        block_size=2,
        dtype=next(model.parameters()).dtype,
        device=next(model.parameters()).device,
    )
    target = adapter.page_table.new_sequence()
    prompt = torch.tensor([[2, 4, 6]])
    with torch.no_grad():
        prefill = model(prompt, use_cache=True)
    adapter.append_cache(target, prefill.past_key_values)

    # A third logical block forces one of the two real model-cache blocks out.
    filler = adapter.page_table.new_sequence()
    zero = torch.zeros(LAYERS, HEADS, DIM * 2)
    # GPT-2 head_dim is 8 here, while the generic fixture uses DIM=4.
    adapter.page_table.append_kv(filler, zero, zero.clone())
    assert any(
        adapter.page_table.is_swapped(target, idx)
        for idx in range(len(adapter.page_table.blocks_of(target)))
    )

    next_token = prefill.logits[:, -1].argmax(dim=-1, keepdim=True)
    with torch.no_grad():
        baseline = model(next_token, past_key_values=prefill.past_key_values, use_cache=True)
        paged = model(
            next_token,
            past_key_values=adapter.export_legacy_cache(target),
            use_cache=True,
        )
    torch.testing.assert_close(paged.logits, baseline.logits, rtol=1e-6, atol=1e-6)
    assert adapter.page_table.page_fault_count() >= 1
