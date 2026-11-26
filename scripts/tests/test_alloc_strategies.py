"""BuddyAllocator / BitmapAllocator 测试。

覆盖任务一「伙伴系统 / 位图分配器」要求：
    - 连续多块分配（LIFO 池不具备的能力）
    - buddy 分裂 / 合并（coalescing）
    - 非 2 幂池的分解与合并上界
    - 位图 first-fit 与洞复用
    - 外部碎片率度量
    - 引用计数 / COW / LRU 换出等父类机制在子类上仍成立
    - 三策略跑同一负载的功能等价性（不比块 id，比序列状态与计数）
"""
from __future__ import annotations

import random

import pytest

from kachy.alloc_strategies import BitmapAllocator, BuddyAllocator
from kachy.block_allocator import BlockAllocator, InvalidBlockError, OutOfBlocksError
from kachy.page_table import PageTable


class TestBuddy:
    def test_contiguous_allocation(self):
        ba = BuddyAllocator(num_blocks=16, block_size=4)
        ids = ba.allocate(3)
        assert ids == [0, 1, 2]
        assert ba.num_free == 13

    def test_exact_fit_preferred_over_split(self):
        # 12 = 8 + 4：allocate(3) 应取现成 order-2 块（8 处），而非分裂 order-3
        ba = BuddyAllocator(num_blocks=12, block_size=4)
        assert ba.allocate(3) == [8, 9, 10]

    def test_split_and_merge_roundtrip(self):
        ba = BuddyAllocator(num_blocks=16, block_size=4)
        ids = ba.allocate(1)          # 一路分裂到 order 0
        assert ids == [0]
        ba.free(ids)                  # 一路合并回 order 4
        assert ba.num_free == 16
        assert ba.external_fragmentation() == 0.0

    def test_full_pool_roundtrip(self):
        ba = BuddyAllocator(num_blocks=16, block_size=4)
        full = ba.allocate(16)
        assert full == list(range(16))
        assert ba.num_free == 0
        ba.free(full)
        assert ba.num_free == 16

    def test_non_pow2_pool_max_contiguous(self):
        # 12 = 8 + 4，8 与 4 非伙伴不可合并 → 最大连续分配为 8
        ba = BuddyAllocator(num_blocks=12, block_size=4)
        assert ba.allocate(8) == list(range(8))
        ba.free(list(range(8)))
        with pytest.raises(OutOfBlocksError):
            ba.allocate(12)

    def test_external_fragmentation(self):
        ba = BuddyAllocator(num_blocks=8, block_size=4)
        runs = [ba.allocate(2) for _ in range(4)]
        ba.free(runs[0])
        ba.free(runs[2])
        assert ba.num_free == 4
        assert ba.external_fragmentation() == 0.5   # 两个分离的 2 块洞

    def test_buddy_merging_across_orders(self):
        ba = BuddyAllocator(num_blocks=8, block_size=4)
        a = ba.allocate(1)   # [0]
        b = ba.allocate(1)   # [1]
        ba.free(a)
        assert ba.external_fragmentation() > 0   # 0 空闲但伙伴 1 仍占用
        ba.free(b)                                # 伙伴合并链：0+1 → ... → order 3
        assert ba.external_fragmentation() == 0.0
        assert ba.num_free == 8

    def test_validation(self):
        ba = BuddyAllocator(num_blocks=8, block_size=4)
        with pytest.raises(ValueError):
            ba.allocate(-1)
        assert ba.allocate(0) == []
        with pytest.raises(OutOfBlocksError):
            ba.allocate(9)
        with pytest.raises(InvalidBlockError):
            ba.free([0])   # double free（从未分配）

    def test_reset(self):
        ba = BuddyAllocator(num_blocks=8, block_size=4)
        ba.allocate(5)
        ba.reset()
        assert ba.num_free == 8
        assert ba.external_fragmentation() == 0.0
        assert ba.allocate(8) == list(range(8))


class TestBitmap:
    def test_first_fit_reuses_hole(self):
        ma = BitmapAllocator(num_blocks=10, block_size=4)
        a = ma.allocate(4)   # [0..3]
        ma.allocate(4)       # [4..7]
        ma.free(a[1:3])      # 打出 [1,2] 的洞
        assert ma.allocate(2) == [1, 2]

    def test_contiguous_allocation(self):
        ma = BitmapAllocator(num_blocks=8, block_size=4)
        assert ma.allocate(3) == [0, 1, 2]

    def test_full_pool_allocation(self):
        # 与 buddy 不同：位图不要求 2 幂，任意大小池都能整池连续分配
        ma = BitmapAllocator(num_blocks=12, block_size=4)
        assert ma.allocate(12) == list(range(12))

    def test_external_fragmentation(self):
        ma = BitmapAllocator(num_blocks=8, block_size=4)
        runs = [ma.allocate(2) for _ in range(4)]
        ma.free(runs[0])
        ma.free(runs[2])
        assert ma.external_fragmentation() == 0.5

    def test_oom_and_validation(self):
        ma = BitmapAllocator(num_blocks=4, block_size=4)
        ids = ma.allocate(4)
        for bid in ids:
            ma.fork(bid)                # 全部共享 → 不可换出
        with pytest.raises(OutOfBlocksError):
            ma.allocate(1)
        with pytest.raises(ValueError):
            ma.allocate(-1)

    def test_reset(self):
        ma = BitmapAllocator(num_blocks=8, block_size=4)
        ma.allocate(3)
        ma.reset()
        assert ma.num_free == 8
        assert ma.allocate(8) == list(range(8))


class TestInheritedMechanisms:
    """父类的 COW / LRU 换出在两种策略子类上仍成立。"""

    @pytest.mark.parametrize("cls", [BuddyAllocator, BitmapAllocator])
    def test_cow_still_works(self, cls):
        pt = PageTable(cls(num_blocks=8, block_size=2))
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)          # 尾块未满
        f = pt.fork(s)
        pt.append_token(f)              # 共享尾块 → COW 分裂
        assert pt.num_tokens_of(f) == 4
        assert pt.allocator.num_cow_copies == 1

    @pytest.mark.parametrize("cls", [BuddyAllocator, BitmapAllocator])
    def test_lru_eviction_still_works(self, cls):
        pt = PageTable(cls(num_blocks=2, block_size=2))
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)
        s1 = pt.new_sequence()
        pt.append_token(s1)             # 触发换出
        assert pt.allocator.num_evictions == 1


class TestStrategyEquivalence:
    def test_same_workload_equivalent_outcome(self):
        """三策略跑同一确定性负载：序列最终 token 数一致、零数据异常。"""
        def run(alloc):
            pt = PageTable(alloc)
            rng = random.Random(7)
            live: list[int] = []
            for _ in range(500):
                kind = rng.choice(["new", "append", "fork", "free"])
                if not live:
                    kind = "new"
                try:
                    if kind == "new":
                        live.append(pt.new_sequence())
                    elif kind == "append":
                        pt.append_token(rng.choice(live))
                    elif kind == "fork":
                        live.append(pt.fork(rng.choice(live)))
                    else:
                        pt.free(live.pop(rng.randrange(len(live))))
                except OutOfBlocksError:
                    pass
            return sorted(pt.num_tokens_of(s) for s in list(live))

        results = [
            run(cls(num_blocks=512, block_size=4))
            for cls in (BlockAllocator, BuddyAllocator, BitmapAllocator)
        ]
        assert results[0] == results[1] == results[2]
