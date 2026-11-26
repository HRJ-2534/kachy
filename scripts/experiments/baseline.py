"""朴素 KV Cache 基线（无分页、无共享、无换出）。

文件路径: experiments/baseline.py
依赖: 标准库

语义:
    每个序列创建时，一次性预留 R = ceil(max_seq_len / block_size) 个块。
    序列整个生命周期独占这些块；fork 时深拷贝全部块；无 LRU 换出。
    块池空 → BaselineOOMError。
"""
from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["BaselineKVStore", "BaselineSequence", "BaselineOOMError"]


class BaselineOOMError(RuntimeError):
    """基线在无法预分配时抛出。"""


@dataclass
class BaselineSequence:
    seq_id: int
    blocks: list[int] = field(default_factory=list)
    num_tokens: int = 0


class BaselineKVStore:
    """朴素 KV Cache 存储。接口与 PageTable 保持一致，便于统一 dispatch。"""

    def __init__(self, num_blocks: int, block_size: int, max_seq_len: int):
        if num_blocks <= 0:
            raise ValueError(f"num_blocks 必须 > 0，当前 {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size 必须 > 0，当前 {block_size}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len 必须 > 0，当前 {max_seq_len}")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_seq_len = max_seq_len
        # 每序列预留块数
        self.blocks_per_seq = (max_seq_len + block_size - 1) // block_size

        self._free: list[int] = list(range(num_blocks - 1, -1, -1))
        self._sequences: dict[int, BaselineSequence] = {}
        self._next_seq_id = 0
        self.num_oom_events = 0

    # ---------------------------------------------------------------- 契约
    def new_sequence(self) -> int:
        if len(self._free) < self.blocks_per_seq:
            self.num_oom_events += 1
            raise BaselineOOMError(
                f"new_sequence: 需要 {self.blocks_per_seq} 块，"
                f"当前仅 {len(self._free)} 空闲"
            )
        sid = self._next_seq_id
        self._next_seq_id += 1
        blocks = [self._free.pop() for _ in range(self.blocks_per_seq)]
        self._sequences[sid] = BaselineSequence(seq_id=sid, blocks=blocks)
        return sid

    def append_token(self, seq_id: int) -> None:
        seq = self._get(seq_id)
        if seq.num_tokens >= self.max_seq_len:
            raise ValueError(
                f"序列 {seq_id} 已达 max_seq_len={self.max_seq_len}"
            )
        seq.num_tokens += 1   # 块已在 new_sequence 时预留，零成本

    def translate(self, seq_id: int, logical_idx: int) -> tuple[int, int]:
        seq = self._get(seq_id)
        if not (0 <= logical_idx < seq.num_tokens):
            raise IndexError(
                f"seq {seq_id} 逻辑索引 {logical_idx} 越界"
                f"（num_tokens={seq.num_tokens}）"
            )
        return (
            seq.blocks[logical_idx // self.block_size],
            logical_idx % self.block_size,
        )

    def fork(self, src_seq: int) -> int:
        """朴素 fork：深拷贝父序列的**全部预留块**。"""
        src = self._get(src_seq)
        if len(self._free) < self.blocks_per_seq:
            self.num_oom_events += 1
            raise BaselineOOMError(
                f"fork: 需要 {self.blocks_per_seq} 块，"
                f"当前仅 {len(self._free)} 空闲"
            )
        sid = self._next_seq_id
        self._next_seq_id += 1
        new_blocks = [self._free.pop() for _ in range(self.blocks_per_seq)]
        self._sequences[sid] = BaselineSequence(
            seq_id=sid, blocks=new_blocks, num_tokens=src.num_tokens,
        )
        return sid

    def free(self, seq_id: int) -> None:
        seq = self._get(seq_id)
        self._free.extend(seq.blocks)
        del self._sequences[seq_id]

    # ---------------------------------------------------------------- 度量
    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_sequences(self) -> int:
        return len(self._sequences)

    def allocated_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    def allocated_slots(self) -> int:
        return self.allocated_blocks() * self.block_size

    def used_slots(self) -> int:
        return sum(s.num_tokens for s in self._sequences.values())

    def fragmentation_ratio(self) -> float:
        cap = self.allocated_slots()
        if cap == 0:
            return 0.0
        return 1.0 - self.used_slots() / cap

    def utilization(self) -> float:
        return self.allocated_blocks() / self.num_blocks

    # ---------------------------------------------------------------- 内部
    def num_tokens_of(self, seq_id: int) -> int:
        """查询序列当前 token 数（实验验证环节用）。"""
        return self._get(seq_id).num_tokens

    def _get(self, seq_id: int) -> BaselineSequence:
        try:
            return self._sequences[seq_id]
        except KeyError:
            raise KeyError(f"序列 {seq_id} 不存在") from None

    def __repr__(self) -> str:
        return (
            f"BaselineKVStore(num_blocks={self.num_blocks}, "
            f"block_size={self.block_size}, "
            f"reserved_per_seq={self.blocks_per_seq}, "
            f"free={self.num_free})"
        )