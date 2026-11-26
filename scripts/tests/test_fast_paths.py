"""热路径 (fast path) 与慢路径 (checked path) 的等价性测试。

原则: 只对合法输入断言等价性——fast 方法的契约就是「信任调用方」。
"""
from __future__ import annotations

import pytest
import gc
import time

from kachy import BlockAllocator, PageTable


class TestFastPathEquivalence:
    def test_ref_count_fast_matches_checked(self):
        a = BlockAllocator(8, 4)
        ids = a.allocate(3)
        a.fork(ids[0])
        for b in ids:
            assert a.ref_count_fast(b) == a.block_ref_count(b)

    def test_record_usage_fast_matches_checked(self):
        a1 = BlockAllocator(8, 4)
        a2 = BlockAllocator(8, 4)
        ids1 = a1.allocate(2)
        ids2 = a2.allocate(2)

        for b, used in zip(ids1, (3, 1)):
            a1.record_usage(b, used)
        for b, used in zip(ids2, (3, 1)):
            a2.record_usage_fast(b, used)

        # 快照必须一致（包括时钟推进后的 LRU 顺序）
        assert a1.snapshot() == a2.snapshot()

    def test_fast_path_lru_ordering(self):
        """fast / checked 两条路径对 LRU 的影响必须一致。"""
        a1 = BlockAllocator(4, 8)
        a2 = BlockAllocator(4, 8)
        ids1 = a1.allocate(3)
        ids2 = a2.allocate(3)

        for b, used in zip(ids1, (8, 4, 2)):
            a1.record_usage(b, used)
        for b, used in zip(ids2, (8, 4, 2)):
            a2.record_usage_fast(b, used)

        v1 = a1.steal_for_eviction(0.0)
        v2 = a2.steal_for_eviction(0.0)
        assert v1 == v2


class TestPageTableRegression:
    """验证优化后的 PageTable 行为与原语义一致。"""

    def test_append_cross_boundary_still_allocates(self):
        pt = PageTable(BlockAllocator(8, 4))
        s = pt.new_sequence()
        for _ in range(5):
            pt.append_token(s)
        assert pt.num_tokens_of(s) == 5
        assert len(pt.blocks_of(s)) == 2

    def test_append_unknown_sequence_raises_correct_type(self):
        from kachy import SequenceNotFoundError
        pt = PageTable(BlockAllocator(8, 4))
        with pytest.raises(SequenceNotFoundError):
            pt.append_token(999)

    def test_append_cow_still_works(self):
        pt = PageTable(BlockAllocator(8, 4))
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)
        s2 = pt.fork(s)
        b_shared = pt.blocks_of(s)[0]
        assert pt.allocator.ref_count_fast(b_shared) == 2

        pt.append_token(s)
        assert pt.blocks_of(s)[0] != b_shared
        assert pt.allocator.ref_count_fast(b_shared) == 1
        assert pt.allocator.num_cow_copies == 1

    def test_fragmentation_via_fast_path(self):
        pt = PageTable(BlockAllocator(10, 4))
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)
        # 3/4 已用 → 碎片 0.25
        assert pt.allocator.fragmentation_ratio() == pytest.approx(0.25)

    def test_fork_empty_sequence(self):
        pt = PageTable(BlockAllocator(4, 4))
        s = pt.new_sequence()
        s2 = pt.fork(s)
        assert pt.blocks_of(s2) == []
        assert pt.num_tokens_of(s2) == 0

    def test_fork_cached_lookup_still_shares(self):
        """fork 缓存了 allocator.fork 查找，验证引用计数仍逐块递增。"""
        pt = PageTable(BlockAllocator(8, 4))
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)
        blocks = pt.blocks_of(s)
        pt.fork(s)
        for b in blocks:
            assert pt.allocator.ref_count_fast(b) == 2

def test_append_token_latency_budget():
    """性能回归哨兵：1000 次 append 的平均延迟必须 < 3μs。

    阈值故意宽松（真实值约 1μs），避免 CI 抖动误报。
    这个测试的目的不是精确测速，而是防止未来某次 commit
    无意中引入数量级退化（比如「不小心把 log 加进热路径」）。
    """
    pt = PageTable(BlockAllocator(num_blocks=1024, block_size=16))
    s = pt.new_sequence()

    gc.collect()
    gc.disable()
    try:
        t0 = time.perf_counter_ns()
        for _ in range(1000):
            pt.append_token(s)
        t1 = time.perf_counter_ns()
    finally:
        gc.enable()

    mean_us = (t1 - t0) / 1000 / 1000
    assert mean_us < 3.0, f"append_token 平均 {mean_us:.2f}μs，超过 3μs 预算"