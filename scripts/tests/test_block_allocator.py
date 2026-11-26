"""BlockAllocator 单元测试。

覆盖: 初始化 / 分配 / 释放 / 扩页 / fork / COW / LRU 换出 / 碎片统计。
"""
from __future__ import annotations

import pytest

from kachy import (
    BlockAllocator,
    BlockState,
    InvalidBlockError,
    OutOfBlocksError,
)


# ============================================================ 初始化
class TestInit:
    def test_valid(self):
        a = BlockAllocator(4, 16)
        assert a.num_blocks == 4
        assert a.block_size == 16
        assert a.num_free == 4
        assert a.num_active == 0

    @pytest.mark.parametrize("nb,bs", [
        (0, 16), (-1, 16), (4, 0), (4, -1), (0, 0),
    ])
    def test_invalid_args(self, nb, bs):
        with pytest.raises(ValueError):
            BlockAllocator(nb, bs)


# ============================================================ 分配
class TestAllocate:
    def test_basic(self):
        a = BlockAllocator(4, 16)
        ids = a.allocate(2)
        assert ids == [0, 1]              # LIFO 空闲栈，确定性顺序
        assert a.num_free == 2
        for b in ids:
            assert a.block_ref_count(b) == 1

    def test_zero(self):
        a = BlockAllocator(4, 16)
        assert a.allocate(0) == []
        assert a.num_free == 4

    def test_negative(self):
        a = BlockAllocator(4, 16)
        with pytest.raises(ValueError):
            a.allocate(-1)

    def test_non_int(self):
        a = BlockAllocator(4, 16)
        with pytest.raises(TypeError):
            a.allocate(1.5)

    def test_exhaust_then_oom(self):
        a = BlockAllocator(3, 8)
        ids = a.allocate(3)
        assert sorted(ids) == [0, 1, 2]
        assert a.num_free == 0

        for b in ids:
            a.fork(b)

        with pytest.raises(OutOfBlocksError):
            a.allocate(1)
        assert a.num_free == 0
        assert a.num_evictions == 0

    def test_exhaust_then_evict(self):
        """空闲池为 0 但有可换出块时，allocate 应自动换出并成功。"""
        a = BlockAllocator(3, 8)
        b0, b1, b2 = a.allocate(3)
        assert a.num_free == 0

        # 调整访问顺序，让 b0 成为 LRU（最久未访问）
        a.record_usage(b1, 8)   # b1 变新
        a.record_usage(b2, 8)   # b2 变新
        # b0 是最旧的

        (nb,) = a.allocate(1)
        assert nb == b0                  # LRU 换出的正是 b0
        assert a.num_evictions == 1
        assert a.num_free == 0           # 换出后又立刻被分配走

    def test_over_capacity(self):
        a = BlockAllocator(3, 8)
        with pytest.raises(OutOfBlocksError):
            a.allocate(4)


# ============================================================ 释放
class TestFree:
    def test_basic(self):
        a = BlockAllocator(4, 16)
        ids = a.allocate(2)
        a.free(ids)
        assert a.num_free == 4

    def test_partial_free(self):
        a = BlockAllocator(4, 16)
        ids = a.allocate(2)
        a.free([ids[0]])
        assert a.num_free == 3
        assert a.block_ref_count(ids[0]) == 0
        assert a.block_ref_count(ids[1]) == 1

    def test_empty_list_noop(self):
        a = BlockAllocator(4, 16)
        a.free([])
        assert a.num_free == 4

    def test_double_free(self):
        a = BlockAllocator(4, 16)
        ids = a.allocate(2)
        a.free(ids)
        with pytest.raises(InvalidBlockError):
            a.free(ids)

    def test_invalid_block_id(self):
        a = BlockAllocator(4, 16)
        with pytest.raises(InvalidBlockError):
            a.free([99])
        with pytest.raises(InvalidBlockError):
            a.free([-1])

    def test_reuse_after_free(self):
        a = BlockAllocator(2, 16)
        ids = a.allocate(2)
        a.free(ids)
        ids2 = a.allocate(2)
        assert sorted(ids2) == [0, 1]


# ============================================================ fork（引用计数）
class TestFork:
    def test_fork_returns_src(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        assert a.fork(b) == b
        assert a.block_ref_count(b) == 2

    def test_two_refs_need_two_frees(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        a.fork(b)
        a.free([b])
        assert a.num_free == 3          # 仍被一个"序列"引用
        a.free([b])
        assert a.num_free == 4          # 归零，回收

    def test_fork_many(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        for _ in range(5):
            a.fork(b)
        assert a.block_ref_count(b) == 6
        for _ in range(6):
            a.free([b])
        assert a.num_free == 4

    def test_fork_freed_block_raises(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        a.free([b])
        with pytest.raises(InvalidBlockError):
            a.fork(b)


# ============================================================ COW
class TestCOW:
    def test_split_when_shared(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        a.fork(b)                       # ref = 2
        new_b = a.cow_split(b)
        assert new_b != b
        assert a.block_ref_count(b) == 1
        assert a.block_ref_count(new_b) == 1
        assert a.num_cow_copies == 1

    def test_no_split_when_exclusive(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        assert a.cow_split(b) == b
        assert a.num_cow_copies == 0

    def test_split_copies_usage_metadata(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        a.record_usage(b, 5)
        a.fork(b)
        new_b = a.cow_split(b)
        # 新块继承 used_slots（真实实现中还要 memcpy 数据）
        assert a._blocks[new_b].used_slots == 5

    def test_split_when_exhausted_raises(self):
        a = BlockAllocator(1, 16)
        (b,) = a.allocate(1)
        a.fork(b)
        with pytest.raises(OutOfBlocksError):
            a.cow_split(b)

    def test_split_on_free_block_raises(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        a.free([b])
        with pytest.raises(InvalidBlockError):
            a.cow_split(b)


# ============================================================ LRU 换出
class TestEviction:
    def test_lru_picks_oldest(self):
        a = BlockAllocator(3, 8)
        b0, b1, b2 = a.allocate(3)
        # 打访问时间戳：b0 最近、b2 次之、b1 最旧
        a.record_usage(b1, 8)   # tick
        a.record_usage(b2, 8)   # tick
        a.record_usage(b0, 8)   # tick (最新)
        victim = a.steal_for_eviction(now=999.0)
        assert victim == b1

    def test_no_evictable_when_all_shared(self):
        a = BlockAllocator(2, 8)
        b0, b1 = a.allocate(2)
        a.fork(b0)
        a.fork(b1)
        assert a.steal_for_eviction(now=0.0) is None

    def test_eviction_frees_block(self):
        a = BlockAllocator(2, 8)
        a.allocate(2)
        assert a.num_free == 0
        v = a.steal_for_eviction(now=0.0)
        assert v is not None
        assert a.num_free == 1
        assert a.num_evictions == 1

    def test_allocate_triggers_eviction(self):
        a = BlockAllocator(2, 8)
        b0, b1 = a.allocate(2)
        a.record_usage(b0, 8)           # b0 变"新"，b1 成为 LRU
        (nb,) = a.allocate(1)           # 必须换出 b1
        assert nb == b1
        assert a.num_evictions == 1

    def test_eviction_respects_shared_block(self):
        a = BlockAllocator(2, 8)
        b0, b1 = a.allocate(2)
        a.fork(b0)                      # b0 被共享，只能换 b1
        v = a.steal_for_eviction(now=0.0)
        assert v == b1

    def test_eviction_empty_allocator(self):
        a = BlockAllocator(2, 8)
        assert a.steal_for_eviction(now=0.0) is None


# ============================================================ 度量
class TestMetrics:
    def test_utilization_empty(self):
        a = BlockAllocator(4, 16)
        assert a.utilization() == 0.0

    def test_utilization_half(self):
        a = BlockAllocator(4, 16)
        a.allocate(2)
        assert a.utilization() == 0.5

    def test_utilization_full(self):
        a = BlockAllocator(4, 16)
        a.allocate(4)
        assert a.utilization() == 1.0

    def test_fragmentation_default_zero(self):
        # 未调用 record_usage，所有块视为满块 -> 零内部碎片
        a = BlockAllocator(4, 16)
        a.allocate(2)
        assert a.fragmentation_ratio() == 0.0

    def test_fragmentation_partial(self):
        a = BlockAllocator(4, 16)
        b0, b1 = a.allocate(2)
        a.record_usage(b0, 16)          # 满
        a.record_usage(b1, 4)           # 只用了 4/16
        # capacity=32, used=20 -> 12/32 = 0.375
        assert a.fragmentation_ratio() == pytest.approx(0.375)

    def test_fragmentation_empty_allocator(self):
        a = BlockAllocator(4, 16)
        assert a.fragmentation_ratio() == 0.0

    def test_record_usage_invalid(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        with pytest.raises(ValueError):
            a.record_usage(b, 17)
        with pytest.raises(ValueError):
            a.record_usage(b, -1)

    def test_record_usage_on_free_block(self):
        a = BlockAllocator(4, 16)
        (b,) = a.allocate(1)
        a.free([b])
        with pytest.raises(InvalidBlockError):
            a.record_usage(b, 8)


# ============================================================ 快照 / 复位
class TestSnapshotReset:
    def test_snapshot_shape(self):
        a = BlockAllocator(2, 8)
        a.allocate(1)
        snap = a.snapshot()
        assert snap["num_blocks"] == 2
        assert snap["block_size"] == 8
        assert len(snap["blocks"]) == 2
        assert snap["counters"]["allocations"] == 1

    def test_snapshot_deterministic(self):
        a1 = BlockAllocator(4, 8)
        a2 = BlockAllocator(4, 8)
        for a in (a1, a2):
            ids = a.allocate(3)
            a.fork(ids[0])
            a.free(ids[1:])
        assert a1.snapshot() == a2.snapshot()

    def test_reset(self):
        a = BlockAllocator(4, 16)
        a.allocate(3)
        a.reset()
        assert a.num_free == 4
        assert a.num_allocations == 0
        assert a._clock == 0
        assert a.snapshot() == BlockAllocator(4, 16).snapshot()