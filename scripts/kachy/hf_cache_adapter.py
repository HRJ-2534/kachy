"""Hugging Face decoder cache adapter for Kachy's paged K/V store.

This correctness-first bridge accepts legacy ``past_key_values`` tuples and
objects exposing ``to_legacy_cache()`` (such as Transformers ``DynamicCache``).
It currently supports decoder-only, batch-size-one caches with the standard
layout [batch, kv_heads, sequence, head_dim]. Export reconstructs a contiguous
cache, so this validates Kachy's data semantics but is not a PagedAttention
performance path.
"""
from __future__ import annotations

from typing import Any

import torch

from .swap_manager import SwappingBlockAllocator
from .tensor_backend import TorchKVBlockStore
from .tensor_swap_manager import TensorSwappingPageTable

__all__ = ["HFKVCacheAdapter", "HFCacheFormatError", "hf_cache_geometry"]


class HFCacheFormatError(ValueError):
    """A Hugging Face cache does not match the supported decoder K/V layout."""


def _config_int(config: Any, *names: str) -> int | None:
    for name in names:
        value = getattr(config, name, None)
        if type(value) is int and value > 0:
            return value
    return None


def hf_cache_geometry(config: Any) -> tuple[int, int, int]:
    """Return ``(num_layers, num_kv_heads, head_dim)`` from a model config.

    The helper covers common decoder-only naming used by GPT-2, Llama and
    related architectures. Models with nonstandard cache geometry should build
    ``TorchKVBlockStore`` explicitly instead.
    """
    layers = _config_int(config, "num_hidden_layers", "n_layer", "num_layers")
    attention_heads = _config_int(config, "num_attention_heads", "n_head")
    kv_heads = _config_int(config, "num_key_value_heads") or attention_heads
    head_dim = _config_int(config, "head_dim")
    if head_dim is None:
        hidden = _config_int(config, "hidden_size", "n_embd", "d_model")
        if hidden is not None and attention_heads is not None and hidden % attention_heads == 0:
            head_dim = hidden // attention_heads
    if layers is None or kv_heads is None or head_dim is None:
        raise HFCacheFormatError(
            "cannot infer cache geometry; expected layer/head/hidden-size fields "
            "or construct TorchKVBlockStore explicitly"
        )
    return layers, kv_heads, head_dim


class HFKVCacheAdapter:
    """Import/export a single decoder sequence through ``TensorSwappingPageTable``.

    Import validates the complete cache before writing and commits each new page
    span atomically through the page table. A multi-token prefill can therefore leave
    a valid shorter prefix if a later allocation fails. Prefix verification is
    enabled by default to prevent appending a cache from the wrong sequence.
    """

    def __init__(self, page_table: TensorSwappingPageTable) -> None:
        if not isinstance(page_table, TensorSwappingPageTable):
            raise TypeError("page_table must be a TensorSwappingPageTable")
        self.page_table = page_table
        self.tensor_store = page_table.tensor_store

    @classmethod
    def for_model_config(
        cls,
        config: Any,
        *,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> "HFKVCacheAdapter":
        """Create an unlimited-swap adapter using a common HF model config."""
        layers, kv_heads, head_dim = hf_cache_geometry(config)
        allocator = SwappingBlockAllocator(num_blocks, block_size)
        store = TorchKVBlockStore(
            num_blocks=num_blocks,
            block_size=block_size,
            num_layers=layers,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )
        return cls(TensorSwappingPageTable(allocator, store))

    @staticmethod
    def _legacy(cache: Any) -> tuple:
        if cache is None:
            raise HFCacheFormatError("cache must not be None")
        if hasattr(cache, "to_legacy_cache"):
            cache = cache.to_legacy_cache()
        if not isinstance(cache, (tuple, list)):
            raise HFCacheFormatError(
                "cache must be a legacy tuple/list or expose to_legacy_cache()"
            )
        return tuple(cache)

    def _validate(self, cache: Any) -> tuple[tuple[tuple[torch.Tensor, torch.Tensor], ...], int]:
        legacy = self._legacy(cache)
        store = self.tensor_store
        if len(legacy) != store.num_layers:
            raise HFCacheFormatError(
                f"cache must contain {store.num_layers} layers, got {len(legacy)}"
            )
        normalized: list[tuple[torch.Tensor, torch.Tensor]] = []
        sequence_length: int | None = None
        expected_tail = (store.num_kv_heads, store.head_dim)
        for layer_idx, layer in enumerate(legacy):
            if not isinstance(layer, (tuple, list)) or len(layer) != 2:
                raise HFCacheFormatError(
                    f"layer {layer_idx} must be exactly (key, value); cross-attention caches are unsupported"
                )
            key, value = layer
            for name, tensor in (("key", key), ("value", value)):
                if not isinstance(tensor, torch.Tensor):
                    raise HFCacheFormatError(f"layer {layer_idx} {name} must be a torch.Tensor")
                if tensor.ndim != 4:
                    raise HFCacheFormatError(
                        f"layer {layer_idx} {name} must have [batch, heads, sequence, dim] layout"
                    )
                if tensor.shape[0] != 1:
                    raise HFCacheFormatError("only batch size 1 is currently supported")
                if (tensor.shape[1], tensor.shape[3]) != expected_tail:
                    raise HFCacheFormatError(
                        f"layer {layer_idx} {name} heads/dim must be {expected_tail}, "
                        f"got {(tensor.shape[1], tensor.shape[3])}"
                    )
                if tensor.dtype != store.dtype:
                    raise TypeError(
                        f"layer {layer_idx} {name} dtype must be {store.dtype}, got {tensor.dtype}"
                    )
                if tensor.device != store.device:
                    raise ValueError(
                        f"layer {layer_idx} {name} device must be {store.device}, got {tensor.device}"
                    )
                if tensor.layout != torch.strided:
                    raise HFCacheFormatError(f"layer {layer_idx} {name} must use strided layout")
            if key.shape != value.shape:
                raise HFCacheFormatError(f"layer {layer_idx} key/value shapes differ")
            if sequence_length is None:
                sequence_length = key.shape[2]
            elif key.shape[2] != sequence_length:
                raise HFCacheFormatError("all cache layers must have the same sequence length")
            normalized.append((key, value))
        return tuple(normalized), sequence_length or 0

    def append_cache(
        self,
        seq_id: int,
        cache: Any,
        *,
        verify_prefix: bool = True,
    ) -> int:
        """Append the suffix missing from ``seq_id`` and return its token count."""
        layers, cache_length = self._validate(cache)
        current = self.page_table.num_tokens_of(seq_id)
        if cache_length < current:
            raise HFCacheFormatError(
                f"cache length {cache_length} is shorter than sequence length {current}"
            )
        if verify_prefix:
            # Resident caches need only one device synchronization for the read.
            # Under memory pressure use bounded page snapshots instead.
            pages = (current + self.tensor_store.block_size - 1) // self.tensor_store.block_size
            if current and not any(self.page_table.is_swapped(seq_id, i) for i in range(pages)):
                key, value = self.page_table.read_kv_sequence(seq_id)
                snapshots = ((0, key, value),)
            else:
                snapshots = self.page_table.iter_kv_pages(seq_id)
            for start, actual_key, actual_value in snapshots:
                end = start + actual_key.shape[2]
                expected_key = torch.stack([layer[0][0, :, start:end, :] for layer in layers])
                expected_value = torch.stack([layer[1][0, :, start:end, :] for layer in layers])
                # Check every element, including NaNs (same semantics as equal).
                # One host decision per snapshot instead of two per token.
                matches = ((actual_key == expected_key) & (actual_value == expected_value)).all(dim=3).all(dim=1).all(dim=0)
                if not bool(matches.all()):
                    position = start + int((~matches).nonzero()[0, 0])
                    raise HFCacheFormatError(
                        f"cache prefix differs from sequence {seq_id} at token {position}"
                    )
        position = current
        size = self.tensor_store.block_size
        while position < cache_length:
            end = min(cache_length, position + size - position % size)
            key = torch.stack([layer[0][0, :, position:end, :] for layer in layers])
            value = torch.stack([layer[1][0, :, position:end, :] for layer in layers])
            self.page_table.append_kv_span(seq_id, key, value)
            position = end
        return cache_length - current

    def export_legacy_cache(self, seq_id: int) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Rebuild an independent contiguous HF legacy cache for one sequence."""
        length = self.page_table.num_tokens_of(seq_id)
        store = self.tensor_store
        if length == 0:
            shape = (1, store.num_kv_heads, 0, store.head_dim)
            return tuple(
                (
                    torch.empty(shape, dtype=store.dtype, device=store.device),
                    torch.empty(shape, dtype=store.dtype, device=store.device),
                )
                for _ in range(store.num_layers)
            )
        keys, values = self.page_table.read_kv_sequence(seq_id)
        key_layers, value_layers = keys.unsqueeze(1), values.unsqueeze(1)
        # The output buffers already own independent storage; no layer clones.
        return tuple(
            (key_layers[layer], value_layers[layer])
            for layer in range(store.num_layers)
        )

    def export_dynamic_cache(self, seq_id: int) -> Any:
        """Return a Transformers ``DynamicCache`` without importing it at package import."""
        try:
            from transformers import DynamicCache
        except ImportError as exc:
            raise ImportError(
                "DynamicCache export requires the optional Hugging Face dependencies; "
                "install requirements-hf.txt"
            ) from exc
        return DynamicCache.from_legacy_cache(self.export_legacy_cache(seq_id))

    def export_cache_like(self, seq_id: int, template: Any) -> Any:
        """Export DynamicCache when ``template`` is cache-like, otherwise legacy tuple."""
        if hasattr(template, "to_legacy_cache"):
            return self.export_dynamic_cache(seq_id)
        return self.export_legacy_cache(seq_id)
