"""CPU/CUDA Tensor data hooks for the swapping page-table state machine."""
from __future__ import annotations

import torch

from .swap_manager import SwappingBlockAllocator, SwappingPageTable, SwapContentError
from .tensor_backend import TorchKVBlockStore, TensorShapeError

__all__ = ["TensorSwappingPageTable"]


class TensorSwappingPageTable(SwappingPageTable):
    """Manage real K/V through the existing allocation, COW and residency logic.

    Both swap spaces must be unlimited. This CPU/CUDA adapter owns its allocator
    and store: do not mutate them outside this table or share them with another
    table. Like the underlying classes it requires external synchronization.
    Use append_kv, not metadata-only append_token. Free blocks may contain stale
    bytes; only mapped valid prefixes are readable. Failed temporary allocations
    are reclaimed, while unrelated successful evictions remain valid in swap.
    """

    def __init__(self, allocator: SwappingBlockAllocator, tensor_store: TorchKVBlockStore) -> None:
        if not isinstance(allocator, SwappingBlockAllocator):
            raise TypeError("allocator must be a SwappingBlockAllocator")
        if not isinstance(tensor_store, TorchKVBlockStore):
            raise TypeError("tensor_store must be a TorchKVBlockStore")
        if allocator.num_blocks != tensor_store.num_blocks:
            raise ValueError("allocator and tensor_store num_blocks must match")
        if allocator.block_size != tensor_store.block_size:
            raise ValueError("allocator and tensor_store block_size must match")
        if allocator.swap_space.capacity_slots is not None or tensor_store.swap_capacity is not None:
            raise NotImplementedError("finite-capacity slot exchange is deferred to the next stage; both capacities must be None")
        if tensor_store.device.type not in ("cpu", "cuda"):
            raise NotImplementedError("TensorSwappingPageTable supports CPU or CUDA storage")
        if allocator.num_active or allocator.swap_space.num_resident_slots:
            raise ValueError("allocator must be empty when attaching a Tensor page table")
        self.tensor_store = tensor_store
        self._checksums: dict[int, bytes] = {}
        super().__init__(allocator, transactional=True)

    def append_kv(self, seq_id: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """Validate and stage inputs, copy any COW prefix, write, then publish."""
        shape = (self.tensor_store.num_layers, self.tensor_store.num_kv_heads, self.tensor_store.head_dim)
        for name, tensor in (("key", key), ("value", value)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if tuple(tensor.shape) != shape:
                raise TensorShapeError(f"{name} shape must be {shape}")
            if tensor.dtype != self.tensor_store.dtype:
                raise TypeError(f"{name} dtype must be {self.tensor_store.dtype}")
            if tensor.device != self.tensor_store.device:
                raise ValueError(f"{name} device must be {self.tensor_store.device}")
            if tensor.layout != torch.strided:
                raise ValueError(f"{name} must have strided layout")
        key_copy, value_copy = key.detach().clone(), value.detach().clone()

        def write(source: int | None, destination: int, offset: int) -> None:
            if source is not None:
                self.tensor_store.copy_block(source, destination, offset)
            self.tensor_store.write_token(destination, offset, key_copy, value_copy)

        self.append_prepared(seq_id, write)

    def append_kv_span(self, seq_id: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """Commit up to the next page boundary, retaining COW/rollback semantics."""
        store = self.tensor_store
        offset = self.num_tokens_of(seq_id) % store.block_size
        for name, tensor in (("key", key), ("value", value)):
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
                raise TensorShapeError(f"{name} must have [L,H,T,D] layout")
            if not 1 <= tensor.shape[2] <= store.block_size - offset:
                raise TensorShapeError("span must fit in one page")
            store._check_token(name, tensor[:, :, 0, :])
        if key.shape != value.shape:
            raise TensorShapeError("key/value span shapes differ")
        key, value = key.detach().clone(), value.detach().clone()

        def write(source: int | None, destination: int, offset: int) -> None:
            if source is not None:
                store.copy_block(source, destination, offset)
            store.write_span(destination, offset, key, value)

        self.append_prepared(seq_id, write, count=key.shape[2])

    def append_token(self, seq_id: int) -> None:
        raise TypeError("use append_kv(seq_id, key, value) to append real K/V")

    def append_token_slow(self, seq_id: int) -> None:
        raise TypeError("use append_kv(seq_id, key, value) to append real K/V")

    def read_kv(self, seq_id: int, logical_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Touch LRU or fault in the page, then return independent token copies."""
        if type(logical_idx) is not int:
            raise TypeError("logical_idx must be an integer")
        block_id, offset = self.translate(seq_id, logical_idx)
        return self.tensor_store.read_token(block_id, offset)

    def iter_kv_pages(self, seq_id: int):
        """Yield (start, key, value) snapshots in logical order.

        Each page goes through translate, preserving faults, integrity checks
        and LRU access order. Snapshots remain valid even with a one-block pool.
        As with other operations, callers must exclude concurrent mutation.
        """
        length = self.num_tokens_of(seq_id)
        size = self.tensor_store.block_size
        for start in range(0, length, size):
            block_id, _ = self.translate(seq_id, start)
            key, value = self.tensor_store.read_prefix(block_id, min(size, length - start))
            yield start, key, value

    def read_kv_sequence(self, seq_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Independent [L,H,T,D] snapshot, with a batched resident fast path."""
        length = self.num_tokens_of(seq_id)
        store = self.tensor_store
        size = store.block_size
        count = (length + size - 1) // size
        shape = (store.num_layers, store.num_kv_heads, length, store.head_dim)
        if count and not any(self.is_swapped(seq_id, i) for i in range(count)):
            # No faults can evict a previously translated page on this path.
            ids = [self.translate(seq_id, i * size)[0] for i in range(count)]
            index = torch.tensor(ids, dtype=torch.long, device=store.device)
            def gather(blocks):
                selected = blocks.detach().index_select(1, index)
                return selected.permute(0, 2, 1, 3, 4).reshape(
                    store.num_layers, store.num_kv_heads, count * size, store.head_dim
                )[:, :, :length, :].contiguous()
            key, value = gather(store.key_blocks), gather(store.value_blocks)
        else:
            key = torch.empty(shape, dtype=store.dtype, device=store.device)
            value = torch.empty_like(key)
            for start, page_key, page_value in self.iter_kv_pages(seq_id):
                end = start + page_key.shape[2]
                key[:, :, start:end, :].copy_(page_key)
                value[:, :, start:end, :].copy_(page_value)
        store._synchronize()
        return key, value

    def _checksum(self, block_id: int, used: int) -> bytes:
        return self.tensor_store.block_checksum(block_id, used)

    def swap_traffic_bytes(self) -> tuple[int, int]:
        """Actual successful K/V prefix transfer bytes, excluding checksum I/O.

        Unlike metadata simulation traffic, these include successful backend
        transfers whose later page-table checksum validation failed.
        """
        return self.tensor_store.bytes_out, self.tensor_store.bytes_in

    def _store_data(self, block_id: int, slot: int, used: int) -> None:
        checksum = self._checksum(block_id, used)
        self.tensor_store.swap_out(block_id, slot, used)
        self._checksums[slot] = checksum

    def _restore_data(self, slot: int, block_id: int, used: int) -> None:
        restored_used = self.tensor_store.swap_in(slot, block_id)
        if restored_used != used or self._checksum(block_id, used) != self._checksums[slot]:
            raise SwapContentError(f"Tensor swap slot {slot}: K/V content or used_slots mismatch")

    def _discard_data(self, slot: int) -> None:
        self.tensor_store.free_swap_slot(slot)
        del self._checksums[slot]

    def reset(self) -> None:
        # A Tensor reset failure must leave all metadata valid.
        self.tensor_store.reset()
        super().reset()
        self._checksums.clear()
