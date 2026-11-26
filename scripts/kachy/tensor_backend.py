"""Real PyTorch K/V storage, independent of allocator and page-table metadata."""
from __future__ import annotations

import ctypes
import hashlib
import json

import torch

__all__ = ["TorchKVBlockStore", "TensorShapeError", "SwapSlotError", "SwapCapacityError"]


class TensorShapeError(ValueError):
    """A token tensor does not have the required layout."""


class SwapSlotError(ValueError):
    """A swap slot is invalid, already occupied, or missing."""


class SwapCapacityError(RuntimeError):
    """The maximum number of occupied swap slots has been reached."""


class TorchKVBlockStore:
    """Store real K/V tensors without managing block allocation or token validity.

    ``key_blocks`` and ``value_blocks`` are separate tensors with layout
    [num_layers, num_blocks, num_kv_heads, block_size, head_dim]. Token inputs
    and the independent, mutable copies returned by ``read_token`` have layout
    [num_layers, num_kv_heads, head_dim]. Inputs are detached from autograd.

    ``copy_block`` overwrites only [0:used_slots]; the destination tail stays
    unchanged. Swap snapshots contain only that valid prefix on CPU. Swap-in
    restores the prefix and zeros the destination tail, but retains the slot
    until ``free_swap_slot``. Slot IDs are arbitrary nonnegative integers;
    capacity limits occupied slots, not the largest slot ID. None is unlimited.

    CUDA swap prefixes use pinned CPU storage. Public operations are synchronous:
    device work is complete before returning, including both K/V commit copies.
    CPU stores never call CUDA APIs. Transfer counters count completed backend
    swap calls (including retries), not page-table commits or checksum transfers.

    Operations validate and stage data before committing, with rollback on a
    failed tensor copy. Instances require external synchronization if shared
    across threads. Direct mutation of the public storage tensors bypasses
    these guarantees; callers must not replace or resize them.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
        swap_capacity: int | None = None,
    ) -> None:
        for name, value in (
            ("num_blocks", num_blocks), ("block_size", block_size),
            ("num_layers", num_layers), ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
        ):
            self._positive_integer(name, value)
        if swap_capacity is not None:
            self._positive_integer("swap_capacity", swap_capacity)
        if not isinstance(dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype")
        device = torch.device(device)
        if device.type == "meta":
            raise ValueError("device must provide real storage, not meta")

        shape = (num_layers, num_blocks, num_kv_heads, block_size, head_dim)
        key_blocks = torch.zeros(shape, dtype=dtype, device=device)
        value_blocks = torch.zeros_like(key_blocks)
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = key_blocks.device
        self.swap_capacity = swap_capacity
        self.key_blocks = key_blocks
        self.value_blocks = value_blocks
        self._swap_slots: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
        self._bytes_out = self._bytes_in = 0
        self._num_swap_outs = self._num_swap_ins = 0
        self._synchronize()

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def bytes_out(self) -> int:
        """Valid K+V prefix bytes copied to CPU by successful swap_out calls."""
        return self._bytes_out

    @property
    def bytes_in(self) -> int:
        """Valid K+V prefix bytes restored by successful swap_in calls."""
        return self._bytes_in

    @property
    def num_swap_outs(self) -> int:
        return self._num_swap_outs

    @property
    def num_swap_ins(self) -> int:
        return self._num_swap_ins

    def _prefix_nbytes(self, used: int) -> int:
        return 2 * self.num_layers * self.num_kv_heads * used * self.head_dim * self.key_blocks.element_size()

    def _slot(self, slot: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        self._check_slot(slot)
        if slot not in self._swap_slots:
            raise SwapSlotError(f"swap slot {slot} does not exist")
        return self._swap_slots[slot]

    def swap_slot_info(self, slot: int) -> dict:
        """Return detached metadata only, with no mutable storage references."""
        key, value, used = self._slot(slot)
        return {
            "used_slots": used, "key_shape": tuple(key.shape),
            "value_shape": tuple(value.shape), "dtype": key.dtype,
            "device": key.device, "key_pinned": key.is_pinned(),
            "value_pinned": value.is_pinned(), "nbytes": self._prefix_nbytes(used),
        }

    def read_swap_slot(self, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return independent CPU snapshot copies, safe to read immediately."""
        key, value, _ = self._slot(slot)
        return key.clone(), value.clone()

    def block_checksum(self, block_id: int, used_slots: int) -> bytes:
        """SHA256 of layout, dtype, used_slots and the actual valid K/V bytes.

        Pack two contiguous uint8 prefixes on the resident device, then transfer
        the combined buffer to CPU once. ctypes copies the entire CPU byte span
        in bulk, avoiding per-element Python work and a NumPy dependency.
        Device identity is excluded so identical CPU/CUDA contents hash equally.
        """
        self._check_block(block_id)
        self._check_used(used_slots)
        prefixes = (
            self.key_blocks[:, block_id, :, :used_slots, :],
            self.value_blocks[:, block_id, :, :used_slots, :],
        )
        packed = torch.cat([
            tensor.detach().contiguous().view(torch.uint8).reshape(-1)
            for tensor in prefixes
        ]).to("cpu")  # blocking D2H; the buffer is CPU-readable on return
        header = json.dumps({
            "layout": "KV,L,H,T,D", "shape": list(prefixes[0].shape),
            "dtype": str(self.dtype), "used_slots": used_slots,
        }, sort_keys=True).encode("ascii")
        digest = hashlib.sha256(header + b"\0")
        digest.update(ctypes.string_at(packed.data_ptr(), packed.numel()))
        return digest.digest()

    @staticmethod
    def _positive_integer(name: str, value: int) -> None:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")

    def _check_block(self, block_id: int) -> None:
        if type(block_id) is not int or not 0 <= block_id < self.num_blocks:
            raise ValueError(f"block_id must be an integer in [0, {self.num_blocks}), got {block_id!r}")

    def _check_offset(self, offset: int) -> None:
        if type(offset) is not int or not 0 <= offset < self.block_size:
            raise ValueError(f"offset must be an integer in [0, {self.block_size}), got {offset!r}")

    @staticmethod
    def _check_slot(slot: int) -> None:
        if type(slot) is not int or slot < 0:
            raise SwapSlotError(f"slot must be a nonnegative integer, got {slot!r}")

    def _check_used(self, used_slots: int) -> None:
        if type(used_slots) is not int or not 0 <= used_slots <= self.block_size:
            raise ValueError(f"used_slots must be an integer in [0, {self.block_size}], got {used_slots!r}")

    def _check_token(self, name: str, tensor: torch.Tensor) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        shape = (self.num_layers, self.num_kv_heads, self.head_dim)
        if tuple(tensor.shape) != shape:
            raise TensorShapeError(f"{name} shape must be {shape}, got {tuple(tensor.shape)}")
        if tensor.dtype != self.dtype:
            raise TypeError(f"{name} dtype must be {self.dtype}, got {tensor.dtype}")
        if tensor.device != self.device:
            raise ValueError(f"{name} device must be {self.device}, got {tensor.device}")
        if tensor.layout != torch.strided:
            raise ValueError(f"{name} must have strided layout")

    @staticmethod
    @torch.no_grad()
    def _commit(
        key_dst: torch.Tensor, value_dst: torch.Tensor,
        key: torch.Tensor, value: torch.Tensor,
    ) -> None:
        # Both backups are ready before either destination is touched.
        old_key, old_value = key_dst.clone(), value_dst.clone()
        if key_dst.device.type == "cuda":
            # Surface staging/backup errors before touching the destination.
            torch.cuda.synchronize(key_dst.device)
        try:
            key_dst.copy_(key)
            value_dst.copy_(value)
            if key_dst.device.type == "cuda":
                torch.cuda.synchronize(key_dst.device)
        except Exception:
            key_dst.copy_(old_key)
            value_dst.copy_(old_value)
            if key_dst.device.type == "cuda":
                torch.cuda.synchronize(key_dst.device)
            raise

    def write_token(
        self, block_id: int, offset: int, key: torch.Tensor, value: torch.Tensor,
    ) -> None:
        """Write a token after checking both tensors; retain no input aliases."""
        self._check_block(block_id)
        self._check_offset(offset)
        self._check_token("key", key)
        self._check_token("value", value)
        key_copy, value_copy = key.detach().clone(), value.detach().clone()
        self._commit(
            self.key_blocks[:, block_id, :, offset, :],
            self.value_blocks[:, block_id, :, offset, :], key_copy, value_copy,
        )

    def write_span(self, block_id: int, offset: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """Atomically write a nonempty [L,H,T,D] span within one page."""
        self._check_block(block_id)
        self._check_offset(offset)
        for name, tensor in (("key", key), ("value", value)):
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
                raise TensorShapeError(f"{name} must have [L,H,T,D] layout")
            if not 1 <= tensor.shape[2] <= self.block_size - offset:
                raise TensorShapeError("span must fit in one page")
            self._check_token(name, tensor[:, :, 0, :])
        if key.shape != value.shape:
            raise TensorShapeError("key/value span shapes differ")
        end = offset + key.shape[2]
        self._commit(
            self.key_blocks[:, block_id, :, offset:end, :],
            self.value_blocks[:, block_id, :, offset:end, :],
            key.detach().clone(), value.detach().clone(),
        )

    def read_token(self, block_id: int, offset: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return independent copies; changing them cannot alter stored data."""
        self._check_block(block_id)
        self._check_offset(offset)
        result = (
            self.key_blocks[:, block_id, :, offset, :].detach().clone(),
            self.value_blocks[:, block_id, :, offset, :].detach().clone(),
        )
        self._synchronize()
        return result

    def read_prefix(self, block_id: int, used_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read an independent [L,H,T,D] page prefix with one synchronization.

        The copy completes before another page fault can reuse this block.
        """
        self._check_block(block_id)
        self._check_used(used_slots)
        result = (
            self.key_blocks[:, block_id, :, :used_slots, :].detach().clone(),
            self.value_blocks[:, block_id, :, :used_slots, :].detach().clone(),
        )
        self._synchronize()
        return result

    def copy_block(self, src_block_id: int, dst_block_id: int, used_slots: int) -> None:
        """Copy the valid prefix only, preserving the destination's unused tail."""
        self._check_block(src_block_id)
        self._check_block(dst_block_id)
        self._check_used(used_slots)
        key = self.key_blocks[:, src_block_id, :, :used_slots, :].detach().clone()
        value = self.value_blocks[:, src_block_id, :, :used_slots, :].detach().clone()
        self._commit(
            self.key_blocks[:, dst_block_id, :, :used_slots, :],
            self.value_blocks[:, dst_block_id, :, :used_slots, :], key, value,
        )

    def swap_out(self, block_id: int, slot: int, used_slots: int) -> None:
        """Snapshot a valid prefix to CPU without clearing the source block."""
        self._check_block(block_id)
        self._check_slot(slot)
        self._check_used(used_slots)
        if slot in self._swap_slots:
            raise SwapSlotError(f"swap slot {slot} is already occupied")
        if self.swap_capacity is not None and len(self._swap_slots) >= self.swap_capacity:
            raise SwapCapacityError(f"swap capacity {self.swap_capacity} is exhausted")
        key_prefix = self.key_blocks[:, block_id, :, :used_slots, :].detach()
        value_prefix = self.value_blocks[:, block_id, :, :used_slots, :].detach()
        if self.device.type == "cuda":
            # Keep a pinned storage pointer even for a zero-token snapshot.
            # Such a snapshot exposes zero elements and transfers zero bytes.
            count = key_prefix.numel()
            key = torch.empty(max(1, count), dtype=self.dtype, device="cpu", pin_memory=True)[:count].view(key_prefix.shape)
            value = torch.empty(max(1, count), dtype=self.dtype, device="cpu", pin_memory=True)[:count].view(value_prefix.shape)
            # Blocking copies deliberately favor correctness over overlap. Each
            # pinned buffer is fully ready before publication, even on error.
            key.copy_(key_prefix, non_blocking=False)
            value.copy_(value_prefix, non_blocking=False)
            self._synchronize()
        else:
            key = key_prefix.to("cpu", copy=True)
            value = value_prefix.to("cpu", copy=True)
        self._swap_slots[slot] = (key, value, used_slots)
        self._bytes_out += self._prefix_nbytes(used_slots)
        self._num_swap_outs += 1

    def swap_in(self, slot: int, block_id: int) -> int:
        """Restore a snapshot and return used_slots; the slot remains occupied."""
        self._check_slot(slot)
        self._check_block(block_id)
        if slot not in self._swap_slots:
            raise SwapSlotError(f"swap slot {slot} does not exist")
        key, value, used_slots = self._swap_slots[slot]
        key_copy = torch.zeros_like(self.key_blocks[:, block_id])
        value_copy = torch.zeros_like(self.value_blocks[:, block_id])
        if self.device.type == "cuda":
            key_copy[:, :, :used_slots, :].copy_(key, non_blocking=False)
            value_copy[:, :, :used_slots, :].copy_(value, non_blocking=False)
            self._synchronize()
        else:
            key_copy[:, :, :used_slots, :].copy_(key.to(self.device))
            value_copy[:, :, :used_slots, :].copy_(value.to(self.device))
        self._commit(self.key_blocks[:, block_id], self.value_blocks[:, block_id], key_copy, value_copy)
        self._bytes_in += self._prefix_nbytes(used_slots)
        self._num_swap_ins += 1
        return used_slots

    def free_swap_slot(self, slot: int) -> None:
        """Release an occupied slot; missing slots raise SwapSlotError."""
        self._check_slot(slot)
        if slot not in self._swap_slots:
            raise SwapSlotError(f"swap slot {slot} does not exist")
        del self._swap_slots[slot]

    def clear_block(self, block_id: int) -> None:
        """Zero both tensors of a physical block, leaving snapshots untouched."""
        self._check_block(block_id)
        key = torch.zeros_like(self.key_blocks[:, block_id])
        value = torch.zeros_like(self.value_blocks[:, block_id])
        self._commit(self.key_blocks[:, block_id], self.value_blocks[:, block_id], key, value)

    def reset(self) -> None:
        """Zero all resident blocks and release every swap slot."""
        key, value = torch.zeros_like(self.key_blocks), torch.zeros_like(self.value_blocks)
        self._commit(self.key_blocks, self.value_blocks, key, value)
        self._swap_slots.clear()
        self._bytes_out = self._bytes_in = 0
        self._num_swap_outs = self._num_swap_ins = 0
