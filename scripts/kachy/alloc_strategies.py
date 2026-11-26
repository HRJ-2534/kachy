"""KV Cache 分页内存管理 —— 块分配策略变体（伙伴系统 / 位图）。

冻结层 BlockAllocator 使用栈式 LIFO 空闲池（为跨语言确定性而选择）。
本模块以**子类扩展**实现任务书要求的另外两种经典分配算法，复用父类的
引用计数 / COW / LRU 换出机制，只替换空闲块的取还策略：

    - BuddyAllocator:  伙伴系统。allocate(n) 返回**连续** n 块（LIFO 池做不到），
                       free 时伙伴合并（coalescing），外部碎片率有界。
    - BitmapAllocator: 位图 + first-fit 连续扫描。实现最简，小池开销低，
                       但外部碎片下连续分配退化明显。

两者均新增 external_fragmentation() 与 num_ext_frag_failures 计数，
用于实验中与 LIFO 池对比（见 experiments/allocator_comparison.py）。

确定性约定: 同阶多个候选时一律取最小起始块号，保证实验可复现。
"""
from __future__ import annotations

from typing import Optional

from .block_allocator import (
    BlockAllocator,
    BlockState,
    InvalidBlockError,
    OutOfBlocksError,
)

__all__ = ["BuddyAllocator", "BitmapAllocator"]


def _ceil_log2(n: int) -> int:
    """最小的 k 使 2^k >= n（n >= 1）。"""
    return max(0, (n - 1).bit_length())


class BuddyAllocator(BlockAllocator):
    """伙伴系统分配器。

    空闲块按阶（order，块数 = 2^order）组织；任意空闲区间都能分解为
    对齐的 2 幂块集合。allocate(n) 返回连续 n 块；free 时若伙伴（buddy =
    start ^ 2^order）同阶空闲则递归合并。

    说明: num_blocks 不要求 2 的幂——初始把 [0, num_blocks) 分解为对齐
    2 幂块（如 12 = 8 + 4），合并只会发生在真实存在的块之间。
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        super().__init__(num_blocks, block_size)
        self._max_order: int = _ceil_log2(num_blocks)
        self._orders: list[set[int]] = [set() for _ in range(self._max_order + 1)]
        self._decompose_into_free(0, num_blocks)
        # 有足够空闲块但无连续运行导致的换出次数（外部碎片度量）
        self.num_ext_frag_failures: int = 0

    # ---------------------------------------------------------------- 空闲结构
    def _decompose_into_free(self, start: int, length: int) -> None:
        """把任意区间 [start, start+length) 分解为对齐 2 幂块放入空闲表。"""
        while length > 0:
            # 最大阶受双重约束：2^k <= length 且 start 按 2^k 对齐
            max_k_by_len = length.bit_length() - 1
            if start == 0:
                k = max_k_by_len
            else:
                max_k_by_align = (start & -start).bit_length() - 1
                k = min(max_k_by_len, max_k_by_align)
            self._orders[k].add(start)
            start += 1 << k
            length -= 1 << k

    def _insert_free(self, bid: int) -> None:
        """回收单块并尽可能与伙伴合并。"""
        k, b = 0, bid
        while k < self._max_order:
            buddy = b ^ (1 << k)
            if buddy in self._orders[k]:
                self._orders[k].discard(buddy)
                b = min(b, buddy)
                k += 1
            else:
                break
        self._orders[k].add(b)

    def _find_contiguous(self, n: int) -> Optional[int]:
        """找连续 n 块的起始 id；找不到返回 None。成功即从空闲表摘除。"""
        k = _ceil_log2(n)
        j = k
        while j <= self._max_order and not self._orders[j]:
            j += 1
        if j > self._max_order:
            return None
        start = min(self._orders[j])
        self._orders[j].discard(start)
        # 逐阶分裂到目标阶
        while j > k:
            j -= 1
            self._orders[j].add(start + (1 << j))
        # 2^k 中超出 n 的尾部分解回空闲表
        if (1 << k) > n:
            self._decompose_into_free(start + n, (1 << k) - n)
        return start

    def _all_free_blocks(self) -> list[int]:
        return sorted(
            b + i
            for k, starts in enumerate(self._orders)
            for b in starts
            for i in range(1 << k)
        )

    # ---------------------------------------------------------------- 度量
    @property
    def num_free(self) -> int:
        return sum((1 << k) * len(s) for k, s in enumerate(self._orders))

    @property
    def num_active(self) -> int:
        return self.num_blocks - self.num_free

    def external_fragmentation(self) -> float:
        """外部碎片率 ∈ [0,1] = 1 − 最大连续空闲运行 / 总空闲块数。"""
        total = self.num_free
        if total == 0:
            return 0.0
        largest = max((1 << k) for k, s in enumerate(self._orders) if s)
        return 1.0 - largest / total

    # ---------------------------------------------------------------- 契约覆写
    def allocate(self, n: int) -> list[int]:
        """分配**连续** n 个物理块，返回升序 block_id 列表。"""
        if not isinstance(n, int):
            raise TypeError(f"n 必须为 int，当前为 {type(n).__name__}")
        if n < 0:
            raise ValueError(f"n 必须 >= 0，当前为 {n}")
        if n == 0:
            return []
        if n > self.num_blocks:
            raise OutOfBlocksError(
                f"请求 {n} 个块，但物理块总数只有 {self.num_blocks}"
            )

        start: Optional[int] = None
        while start is None:
            start = self._find_contiguous(n)
            if start is not None:
                break
            had_enough = self.num_free >= n
            if had_enough:
                # 空闲够但不连续 → 记一次外部碎片失败（无论换出能否补救）
                self.num_ext_frag_failures += 1
            victim = self.steal_for_eviction(now=float(self._clock))
            if victim is None:
                raise OutOfBlocksError(
                    f"请求 {n} 个连续块，当前空闲 {self.num_free}，"
                    f"且无可换出块（外部碎片或全部共享）"
                )

        now = self._tick()
        out = list(range(start, start + n))
        for bid in out:
            meta = self._blocks[bid]
            meta.state = BlockState.ACTIVE
            meta.ref_count = 1
            meta.last_access = now
            meta.used_slots = self.block_size
            meta.swap_slot = None

        self.num_allocations += 1
        return out

    def free(self, block_ids: list[int]) -> None:
        if not block_ids:
            return
        now = self._tick()
        for bid in block_ids:
            self._check_bid(bid)
            meta = self._blocks[bid]
            if meta.state == BlockState.FREE:
                raise InvalidBlockError(
                    f"块 {bid} 已处于 FREE 状态（double free？）"
                )
            if meta.ref_count <= 0:
                raise InvalidBlockError(
                    f"块 {bid} ref_count={meta.ref_count}，状态异常"
                )
            meta.ref_count -= 1
            meta.last_access = now
            if meta.ref_count == 0:
                meta.state = BlockState.FREE
                meta.used_slots = 0
                meta.swap_slot = None
                self._insert_free(bid)
        self.num_frees += 1

    def steal_for_eviction(self, now: float) -> Optional[int]:
        victim = None
        for meta in self._blocks:
            if meta.state != BlockState.ACTIVE or meta.ref_count != 1:
                continue
            if victim is None or meta.last_access < victim.last_access:
                victim = meta
        if victim is None:
            return None
        victim.state = BlockState.FREE
        victim.ref_count = 0
        victim.used_slots = 0
        victim.swap_slot = self._next_swap_slot
        self._next_swap_slot += 1
        self._insert_free(victim.block_id)
        self.num_evictions += 1
        return victim.block_id

    def snapshot(self) -> dict:
        snap = super().snapshot()
        snap["free"] = self._all_free_blocks()
        return snap

    def reset(self) -> None:
        super().reset()
        for s in self._orders:
            s.clear()
        self._decompose_into_free(0, self.num_blocks)
        self.num_ext_frag_failures = 0


class BitmapAllocator(BlockAllocator):
    """位图分配器：每块 1 bit（1=空闲），first-fit 连续扫描。"""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        super().__init__(num_blocks, block_size)
        self._bits: int = (1 << num_blocks) - 1   # 全空闲
        self.num_ext_frag_failures: int = 0

    # ---------------------------------------------------------------- 空闲结构
    def _find_run(self, n: int) -> Optional[int]:
        """first-fit：找首个连续 n 个空闲块的起始 id。"""
        run = 0
        start = 0
        for i in range(self.num_blocks):
            if (self._bits >> i) & 1:
                if run == 0:
                    start = i
                run += 1
                if run == n:
                    return start
            else:
                run = 0
        return None

    def _longest_run(self) -> int:
        best = run = 0
        for i in range(self.num_blocks):
            if (self._bits >> i) & 1:
                run += 1
                best = max(best, run)
            else:
                run = 0
        return best

    # ---------------------------------------------------------------- 度量
    @property
    def num_free(self) -> int:
        return self._bits.bit_count()

    @property
    def num_active(self) -> int:
        return self.num_blocks - self.num_free

    def external_fragmentation(self) -> float:
        """外部碎片率 ∈ [0,1] = 1 − 最长连续空闲运行 / 总空闲块数。"""
        total = self.num_free
        if total == 0:
            return 0.0
        return 1.0 - self._longest_run() / total

    # ---------------------------------------------------------------- 契约覆写
    def allocate(self, n: int) -> list[int]:
        """分配**连续** n 个物理块（first-fit），返回升序 block_id 列表。"""
        if not isinstance(n, int):
            raise TypeError(f"n 必须为 int，当前为 {type(n).__name__}")
        if n < 0:
            raise ValueError(f"n 必须 >= 0，当前为 {n}")
        if n == 0:
            return []
        if n > self.num_blocks:
            raise OutOfBlocksError(
                f"请求 {n} 个块，但物理块总数只有 {self.num_blocks}"
            )

        start: Optional[int] = None
        while start is None:
            start = self._find_run(n)
            if start is not None:
                break
            had_enough = self.num_free >= n
            if had_enough:
                # 空闲够但不连续 → 记一次外部碎片失败（无论换出能否补救）
                self.num_ext_frag_failures += 1
            victim = self.steal_for_eviction(now=float(self._clock))
            if victim is None:
                raise OutOfBlocksError(
                    f"请求 {n} 个连续块，当前空闲 {self.num_free}，"
                    f"且无可换出块（外部碎片或全部共享）"
                )

        now = self._tick()
        out = list(range(start, start + n))
        for bid in out:
            self._bits &= ~(1 << bid)
            meta = self._blocks[bid]
            meta.state = BlockState.ACTIVE
            meta.ref_count = 1
            meta.last_access = now
            meta.used_slots = self.block_size
            meta.swap_slot = None

        self.num_allocations += 1
        return out

    def free(self, block_ids: list[int]) -> None:
        if not block_ids:
            return
        now = self._tick()
        for bid in block_ids:
            self._check_bid(bid)
            meta = self._blocks[bid]
            if meta.state == BlockState.FREE:
                raise InvalidBlockError(
                    f"块 {bid} 已处于 FREE 状态（double free？）"
                )
            if meta.ref_count <= 0:
                raise InvalidBlockError(
                    f"块 {bid} ref_count={meta.ref_count}，状态异常"
                )
            meta.ref_count -= 1
            meta.last_access = now
            if meta.ref_count == 0:
                meta.state = BlockState.FREE
                meta.used_slots = 0
                meta.swap_slot = None
                self._bits |= 1 << bid
        self.num_frees += 1

    def steal_for_eviction(self, now: float) -> Optional[int]:
        victim = None
        for meta in self._blocks:
            if meta.state != BlockState.ACTIVE or meta.ref_count != 1:
                continue
            if victim is None or meta.last_access < victim.last_access:
                victim = meta
        if victim is None:
            return None
        victim.state = BlockState.FREE
        victim.ref_count = 0
        victim.used_slots = 0
        victim.swap_slot = self._next_swap_slot
        self._next_swap_slot += 1
        self._bits |= 1 << victim.block_id
        self.num_evictions += 1
        return victim.block_id

    def snapshot(self) -> dict:
        snap = super().snapshot()
        snap["free"] = [
            i for i in range(self.num_blocks) if (self._bits >> i) & 1
        ]
        return snap

    def reset(self) -> None:
        super().reset()
        self._bits = (1 << self.num_blocks) - 1
        self.num_ext_frag_failures = 0
