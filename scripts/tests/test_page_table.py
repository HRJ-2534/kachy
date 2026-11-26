"""PageTable 单元测试。

覆盖: 建序列 / 追加 / 扩页 / 翻译 / fork / COW / free / 碎片 / 快照。
"""
from __future__ import annotations

import pytest

from kachy import (
    BlockAllocator,
    OutOfBlocksError,
    PageTable,
    SequenceNotFoundError,
)

@pytest.fixture
def pt():
    """默认: 10 块 × 4 槽位。"""
    return PageTable(BlockAllocator(num_blocks=10, block_size=4))

# ============================================================ 建序列
class TestNewSequence:
    def test_first_id_zero(self, pt):
        assert pt.new_sequence() == 0

    def test_ids_monotonic(self, pt):
        assert [pt.new_sequence() for _ in range(4)] == [0, 1, 2, 3]

    def test_num_sequences(self, pt):
        pt.new_sequence()
        pt.new_sequence()
        assert pt.num_sequences == 2

    def test_allocator_type_check(self):
        with pytest.raises(TypeError):
            PageTable("not an allocator")  # type: ignore[arg-type]


# ============================================================ 追加 token
class TestAppendToken:
    def test_first_token_allocates_one_block(self, pt):
        s = pt.new_sequence()
        pt.append_token(s)
        assert pt.num_tokens_of(s) == 1
        assert len(pt.blocks_of(s)) == 1

    def test_within_block_no_new_block(self, pt):
        s = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s)
        assert pt.num_tokens_of(s) == 4
        assert len(pt.blocks_of(s)) == 1     # 恰好满，还没跨块

    def test_cross_boundary_allocates_new_block(self, pt):
        s = pt.new_sequence()
        for _ in range(5):
            pt.append_token(s)
        assert pt.num_tokens_of(s) == 5
        assert len(pt.blocks_of(s)) == 2

    def test_unknown_sequence(self, pt):
        with pytest.raises(SequenceNotFoundError):
            pt.append_token(999)

    def test_oom_when_allocator_exhausted(self):
        pt = PageTable(BlockAllocator(num_blocks=1, block_size=4))
        s = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s)

        s2 = pt.fork(s)

        # 第 5 个 token 需要第 2 块，但只有 1 块且被独占，换出无门
        with pytest.raises(OutOfBlocksError):
            pt.append_token(s)
        # 失败后状态保持不变
        assert pt.num_tokens_of(s) == 4
        assert pt.num_tokens_of(s2) == 4
        assert pt.allocator.num_evictions == 0


# ============================================================ 翻译
class TestTranslate:
    def test_within_first_block(self, pt):
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)
        blocks = pt.blocks_of(s)
        assert pt.translate(s, 0) == (blocks[0], 0)
        assert pt.translate(s, 3) == (blocks[0], 3)

    def test_across_blocks(self, pt):
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)
        blocks = pt.blocks_of(s)
        assert pt.translate(s, 4) == (blocks[1], 0)
        assert pt.translate(s, 5) == (blocks[1], 1)

    def test_out_of_range(self, pt):
        s = pt.new_sequence()
        pt.append_token(s)
        with pytest.raises(IndexError):
            pt.translate(s, 1)

    def test_negative_index(self, pt):
        s = pt.new_sequence()
        pt.append_token(s)
        with pytest.raises(IndexError):
            pt.translate(s, -1)

    def test_translate_empty_sequence(self, pt):
        s = pt.new_sequence()
        with pytest.raises(IndexError):
            pt.translate(s, 0)

    def test_translate_unknown_sequence(self, pt):
        with pytest.raises(SequenceNotFoundError):
            pt.translate(42, 0)

    def test_translate_is_read_only(self, pt):
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)
        before = pt.snapshot()
        for i in range(3):
            pt.translate(s, i)
        assert pt.snapshot() == before


# ============================================================ fork
class TestFork:
    def test_fork_returns_new_id(self, pt):
        s = pt.new_sequence()
        s2 = pt.fork(s)
        assert s2 != s
        assert pt.num_sequences == 2

    def test_fork_shares_all_blocks(self, pt):
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)
        blocks = pt.blocks_of(s)
        before = [pt.allocator.block_ref_count(b) for b in blocks]

        s2 = pt.fork(s)
        assert pt.blocks_of(s2) == blocks
        for b, r in zip(blocks, before):
            assert pt.allocator.block_ref_count(b) == r + 1

    def test_fork_preserves_num_tokens(self, pt):
        s = pt.new_sequence()
        for _ in range(5):
            pt.append_token(s)
        s2 = pt.fork(s)
        assert pt.num_tokens_of(s2) == 5

    def test_fork_empty_sequence(self, pt):
        s = pt.new_sequence()
        s2 = pt.fork(s)
        assert pt.num_tokens_of(s2) == 0
        assert pt.blocks_of(s2) == []

    def test_fork_unknown(self, pt):
        with pytest.raises(SequenceNotFoundError):
            pt.fork(999)

    def test_fork_does_not_allocate_new_blocks(self, pt):
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)
        free_before = pt.allocator.num_free
        pt.fork(s)
        assert pt.allocator.num_free == free_before


# ============================================================ COW
class TestCOW:
    def test_write_to_shared_block_triggers_cow(self, pt):
        s = pt.new_sequence()
        for _ in range(3):                # 未满块
            pt.append_token(s)
        s2 = pt.fork(s)
        b_orig = pt.blocks_of(s)[0]
        assert pt.blocks_of(s2)[0] == b_orig
        assert pt.allocator.block_ref_count(b_orig) == 2

        pt.append_token(s)                # 写入共享块 → COW
        b_new = pt.blocks_of(s)[0]
        assert b_new != b_orig
        assert pt.blocks_of(s2)[0] == b_orig
        assert pt.allocator.block_ref_count(b_orig) == 1
        assert pt.allocator.num_cow_copies == 1

    def test_no_cow_when_not_shared(self, pt):
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)
        pt.append_token(s)                # 独占，无 COW
        assert pt.allocator.num_cow_copies == 0

    def test_no_cow_at_block_boundary(self, pt):
        """满块后追加要新分配块，不触发 COW。"""
        s = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s)            # 恰好满
        s2 = pt.fork(s)
        pt.append_token(s)                # 需要新块
        pt.append_token(s2)               # 需要新块
        assert pt.allocator.num_cow_copies == 0

    def test_cow_isolation_of_writes(self, pt):
        """COW 后两个序列的 translate 结果完全独立。"""
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)
        s2 = pt.fork(s)

        b_shared = pt.blocks_of(s)[0]
        assert pt.blocks_of(s2)[0] == b_shared
        assert pt.allocator.block_ref_count(b_shared) == 2

        pt.append_token(s)                # s 分裂出私有块

        b_s = pt.blocks_of(s)[0]
        b_s2 = pt.blocks_of(s2)[0]
        assert b_s != b_shared
        assert b_s2 == b_shared
        assert pt.allocator.block_ref_count(b_shared) == 1
        assert pt.allocator.block_ref_count(b_s) == 1

        # s 与 s2 在逻辑 [0, 3) 上的物理块仍然相同
        for i in range(3):
            assert pt.translate(s, i)[0] == b_s
            assert pt.translate(s2, i)[0] == b_shared

    def test_prefix_shared_before_write(self, pt):
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)
        s2 = pt.fork(s)
        # 尚未写入，两个序列共享全部物理块
        for i in range(3):
            assert pt.translate(s, i) == pt.translate(s2, i)

    def test_multiple_forks(self, pt):
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)
        forks = [pt.fork(s) for _ in range(4)]

        b = pt.blocks_of(s)[0]
        assert pt.allocator.block_ref_count(b) == 5

        # 各写各的：每一路都触发一次 COW
        for f in forks:
            pt.append_token(f)
        assert pt.allocator.num_cow_copies == 4   # s 本身也追加了一次
        assert pt.allocator.block_ref_count(b) == 1

        pt.append_token(s)
        assert pt.allocator.num_cow_copies == 4
        assert pt.blocks_of(s)[0] == b


# ============================================================ free
class TestFree:
    def test_free_returns_all_blocks(self, pt):
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)
        assert pt.allocator.num_free == 8
        pt.free(s)
        assert pt.allocator.num_free == 10
        assert pt.num_sequences == 0

    def test_free_shared_decrements_only(self, pt):
        s = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s)
        s2 = pt.fork(s)
        b = pt.blocks_of(s)[0]
        assert pt.allocator.block_ref_count(b) == 2

        pt.free(s)
        assert pt.allocator.block_ref_count(b) == 1
        assert pt.allocator.num_free == 9     # 未真正回收

    def test_free_after_cow_reclaims_everything(self, pt):
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)
        s2 = pt.fork(s)
        pt.append_token(s)                    # COW

        pt.free(s)
        pt.free(s2)
        assert pt.allocator.num_free == 10    # 全部回收

    def test_free_empty_sequence(self, pt):
        s = pt.new_sequence()
        pt.free(s)                            # 不应该报错
        assert pt.num_sequences == 0

    def test_double_free(self, pt):
        s = pt.new_sequence()
        pt.append_token(s)
        pt.free(s)
        with pytest.raises(SequenceNotFoundError):
            pt.free(s)

    def test_free_unknown(self, pt):
        with pytest.raises(SequenceNotFoundError):
            pt.free(999)


# ============================================================ 碎片 / 利用率
class TestFragmentation:
    def test_fragmentation_after_partial_fill(self, pt):
        s = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s)                # 3/4 已用
        assert pt.allocator.fragmentation_ratio() == pytest.approx(0.25)

    def test_fragmentation_zero_when_full(self, pt):
        s = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s)
        assert pt.allocator.fragmentation_ratio() == pytest.approx(0.0)

    def test_fragmentation_mixed_blocks(self, pt):
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)                # 块0 满, 块1 用 2/4
        # capacity=8, used=6 → 碎片 0.25
        assert pt.allocator.fragmentation_ratio() == pytest.approx(0.25)

    def test_utilization_after_append(self, pt):
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)
        assert pt.allocator.utilization() == pytest.approx(0.2)  # 2/10


# ============================================================ 快照 / 复位
class TestSnapshotReset:
    def test_deterministic(self):
        def run():
            alloc = BlockAllocator(num_blocks=10, block_size=4)
            pt = PageTable(alloc)
            s0 = pt.new_sequence()
            for _ in range(5):
                pt.append_token(s0)
            s1 = pt.fork(s0)
            pt.append_token(s1)
            pt.append_token(s0)
            pt.free(s1)
            return pt.snapshot()

        assert run() == run()

    def test_reset(self, pt):
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)
        pt.reset()
        assert pt.num_sequences == 0
        assert pt.allocator.num_free == 10
        assert pt.allocator.num_allocations == 0

    def test_snapshot_structure(self, pt):
        s = pt.new_sequence()
        pt.append_token(s)
        snap = pt.snapshot()
        assert snap["next_seq_id"] == 1
        assert len(snap["sequences"]) == 1
        assert snap["sequences"][0]["num_tokens"] == 1
        assert "allocator" in snap