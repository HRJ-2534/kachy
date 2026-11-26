"""KV Cache 分页内存管理"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

__all__ = [
    "BlockAllocator",
    "BlockMeta",
    "BlockState",
    "OutOfBlocksError",
    "InvalidBlockError",
]

class OutOfBlocksError(RuntimeError):
    """物理块耗尽"""

class InvalidBlockError(ValueError):
    """非法块操作"""

class BlockState(str, Enum):
    FREE = "free"
    ACTIVE = "active"

@dataclass
class BlockMeta:
    block_id: int
    ref_count: int = 0
    state: BlockState = BlockState.FREE
    # 单调时钟，用于 LRU
    last_access: int = 0
    used_slots: int = 0
    # 曾换出到 CPU 的槽位 id
    swap_slot: Optional[int] = None

class BlockAllocator:
    """固定大小物理块的分配 / 回收 / 引用计数 / LRU 换出。

    使用示例::

        alloc = BlockAllocator(num_blocks=1024, block_size=16)
        ids = alloc.allocate(4)          # -> [0, 1, 2, 3]
        alloc.fork(ids[0])               # 共享 ids[0]，ref_count -> 2
        alloc.free(ids)                  # ref_count 归零的块回收到空闲池
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if not isinstance(num_blocks, int) or num_blocks <= 0:
            raise ValueError(
                "num_blocks 必须为正数，当前值：{num_blocks!r}"
            )
        if not isinstance(block_size, int) or block_size <= 0:
            raise ValueError(
                "block_size 必须为正数，当前值：{block_size!r}"
            )

        self.num_blocks: int = num_blocks
        self.block_size: int = block_size
        self._blocks: list[BlockMeta] = [
            BlockMeta(block_id=i, state=BlockState.FREE)
            for i in range(num_blocks)
        ]

        self._free: list[int] = list(range(num_blocks-1, -1, -1))

        self._clock: int = 0
        self._next_swap_slot: int = 0

        self.num_allocations: int = 0
        self.num_frees: int = 0
        self.num_evictions: int = 0
        self.num_cow_copies: int = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _check_bid(self, block_id: int) -> None:
        if not isinstance(block_id, int) or not (0 <= block_id < self.num_blocks):
            raise InvalidBlockError("非法 block_id: {block_id!r}")

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_active(self) -> int:
        return self.num_blocks - len(self._free)

    def block_ref_count(self, block_id: int) -> int:
        self._check_bid(block_id)
        return self._blocks[block_id].ref_count

    def allocate(self, n: int) -> list[int]:
        """分配 n 个物理块，返回 block_id 列表。

        空闲池不足时会尝试 LRU 换出；换出后仍不足则抛 OutOfBlocksError。
        对应 OS 中的 "内存不足 -> 触发页面置换 -> 仍不足则 OOM"。
        """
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

        # —— 缺页处理：按需换出，直到空闲池够用 ——
        while len(self._free) < n:
            victim = self.steal_for_eviction(now=float(self._clock))
            if victim is None:
                raise OutOfBlocksError(
                    f"请求 {n} 个块，当前仅 {len(self._free)} 空闲，"
                    f"且无可换出块（所有活跃块均被共享或已被换出）"
                )

        now = self._tick()
        out: list[int] = []
        for _ in range(n):
            bid = self._free.pop()
            meta = self._blocks[bid]
            meta.state = BlockState.ACTIVE
            meta.ref_count = 1
            meta.last_access = now
            meta.used_slots = self.block_size   # 默认视为满块，PageTable 可后续修正
            meta.swap_slot = None
            out.append(bid)

        self.num_allocations += 1
        return out

    def free(self, block_ids: list[int]) -> None:
        """释放块（递减引用计数），计数归零时回收到空闲池。"""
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
                self._free.append(bid)

        self.num_frees += 1

    # ---------------------------------------------------------------- COW
    def fork(self, src: int) -> int:
        """共享 src 块（引用计数 +1），返回 src 本身。

        语义: 仅复制"引用"，不复制物理块 —— 这正是 COW 的"共享阶段"。
        真正发生写入时由 cow_split 完成物理分裂。
        """
        self._check_bid(src)
        meta = self._blocks[src]
        if meta.state != BlockState.ACTIVE:
            raise InvalidBlockError(
                f"无法 fork 块 {src}：当前状态 {meta.state.value}"
            )
        meta.ref_count += 1
        meta.last_access = self._tick()
        return src

    def cow_split(self, src: int) -> int:
        """写时复制分裂：src 被共享 (ref_count > 1) 时分配私有副本。

        返回可写入的 block_id：
            - 若 src 独占 (ref_count == 1)  -> 返回 src 本身（零开销）
            - 若 src 共享 (ref_count > 1)    -> 分配新块，返回新 block_id，
                                              原块 ref_count -= 1

        注意: 物理数据拷贝由调用方（PageTable）负责，本方法只管元数据。
        """
        self._check_bid(src)
        meta = self._blocks[src]
        if meta.state != BlockState.ACTIVE:
            raise InvalidBlockError(
                f"无法 cow_split 块 {src}：当前状态 {meta.state.value}"
            )

        if meta.ref_count <= 1:
            meta.last_access = self._tick()
            return src

        (new_bid,) = self.allocate(1)
        new_meta = self._blocks[new_bid]
        new_meta.used_slots = meta.used_slots

        meta.ref_count -= 1
        meta.last_access = self._tick()
        self.num_cow_copies += 1
        return new_bid

    # ---------------------------------------------------------------- 换出
    def steal_for_eviction(self, now: float) -> Optional[int]:
        """LRU 换出：选最久未访问、且 ref_count == 1 的 ACTIVE 块。

        选中后物理块被回收进空闲池（真实系统中数据应拷贝到 CPU 侧），
        返回被换出的 block_id；若无候选则返回 None。

        参数 now: 外部时钟（用于接口对齐与日志，LRU 顺序由内部单调时钟维护）。
        """
        victim: Optional[BlockMeta] = None
        for meta in self._blocks:
            if meta.state != BlockState.ACTIVE:
                continue
            if meta.ref_count != 1:
                # 共享块不能单独换出（其它序列仍在引用，会破坏页表一致性）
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
        self._free.append(victim.block_id)
        self.num_evictions += 1
        return victim.block_id

    # ---------------------------------------------------------------- 度量
    def record_usage(self, block_id: int, used_slots: int) -> None:
        """由 PageTable 上报：某块内实际被 token 占用的槽位数。

        用于内部碎片统计。未调用过的块默认视为满块。
        """
        self._check_bid(block_id)
        if not (0 <= used_slots <= self.block_size):
            raise ValueError(
                f"used_slots={used_slots} 超出 [0, {self.block_size}]"
            )
        meta = self._blocks[block_id]
        if meta.state != BlockState.ACTIVE:
            raise InvalidBlockError(
                f"无法 record_usage 块 {block_id}：状态 {meta.state.value}"
            )
        meta.used_slots = used_slots
        meta.last_access = self._tick()

    def fragmentation_ratio(self) -> float:
        """内部碎片率 ∈ [0, 1]。

        定义为:  1 - (所有 ACTIVE 块内被占用槽位之和) / (ACTIVE 块数 × block_size)
        0 表示零浪费；1 表示全浪费（仅在极端情形下出现）。
        无 ACTIVE 块时返回 0.0。
        """
        total_capacity = 0
        total_used = 0
        for meta in self._blocks:
            if meta.state == BlockState.ACTIVE:
                total_capacity += self.block_size
                total_used += meta.used_slots
        if total_capacity == 0:
            return 0.0
        return 1.0 - total_used / total_capacity

    def utilization(self) -> float:
        """物理块利用率 ∈ [0, 1] = ACTIVE 块数 / 总块数。"""
        return self.num_active / self.num_blocks

    # ---------------------------------------------------------------- 工具
    def snapshot(self) -> dict:
        """返回可比较的完整状态快照（第 3 周差分测试用）。

        注意：必须与 Rust 版返回 **逐字节相同** 的结构（字段顺序、类型）。
        """
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "free": sorted(self._free),
            "blocks": [
                {
                    "id": m.block_id,
                    "ref": m.ref_count,
                    "state": m.state.value,
                    "used": m.used_slots,
                }
                for m in self._blocks
            ],
            "counters": {
                "allocations": self.num_allocations,
                "frees": self.num_frees,
                "evictions": self.num_evictions,
                "cow_copies": self.num_cow_copies,
            },
        }

    def reset(self) -> None:
        """恢复到初始状态（基准测试复用实例时使用）。"""
        for meta in self._blocks:
            meta.ref_count = 0
            meta.state = BlockState.FREE
            meta.last_access = 0
            meta.used_slots = 0
            meta.swap_slot = None
        self._free = list(range(self.num_blocks - 1, -1, -1))
        self._clock = 0
        self._next_swap_slot = 0
        self.num_allocations = 0
        self.num_frees = 0
        self.num_evictions = 0
        self.num_cow_copies = 0

    def ref_count_fast(self, block_id: int) -> int:
        """热路径：读取引用计数，不做越界检查。"""
        return self._blocks[block_id].ref_count

    def record_usage_fast(self, block_id: int, used_slots: int) -> None:
        """热路径：更新块内已用槽位，跳过全部校验。

        调用前提（由调用方保证）：
            - block_id 在 [0, num_blocks) 内
            - 该块当前为 ACTIVE
            - used_slots 在 [0, block_size] 内
        """
        meta = self._blocks[block_id]
        meta.used_slots = used_slots
        self._clock += 1
        meta.last_access = self._clock

    def __repr__(self) -> str:
        return (
            f"BlockAllocator(num_blocks={self.num_blocks}, "
            f"block_size={self.block_size}, "
            f"free={self.num_free}, active={self.num_active}, "
            f"evictions={self.num_evictions})"
        )