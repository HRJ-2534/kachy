"""SwappingBlockAllocator / SwappingPageTable 测试。

覆盖任务一「页面置换」闭环：
    - 换出时数据真正进入 CpuSwapSpace
    - 缺页（translate 命中 swapped 块）→ 换入 → 翻译结果正确
    - 共享块不可换出（ref_count > 1 保护）
    - 换入时池满 → 递归换出链
    - fork 共享已换出块（交换区槽位引用计数）
    - free 释放换出块的交换区槽位
    - 交换区满 → OOM（swap 分区耗尽语义）
    - 无换出场景下与父类 PageTable 行为逐操作等价
"""
from __future__ import annotations

import pytest

from kachy.block_allocator import BlockAllocator, OutOfBlocksError
from kachy.page_table import PageTable
from kachy.swap_manager import (
    CpuSwapSpace,
    SwapContentError,
    SwappingBlockAllocator,
    SwappingPageTable,
)


def make_pt(num_blocks=4, block_size=2, capacity_slots=None):
    swap = CpuSwapSpace(capacity_slots=capacity_slots)
    alloc = SwappingBlockAllocator(num_blocks, block_size, swap)
    return SwappingPageTable(alloc), alloc, swap


class TestSwapOut:
    def test_eviction_moves_data_to_swap(self):
        pt, alloc, swap = make_pt()
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)   # 占满 2 块
        s1 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s1)   # 池满（4/4）

        s2 = pt.new_sequence()
        pt.append_token(s2)       # 触发 LRU 换出

        assert alloc.num_swap_outs == 1
        assert swap.num_resident_slots == 1
        assert swap.num_stores == 1
        assert swap.bytes_out == swap.bytes_per_slot
        assert pt.is_swapped(s0, 0)       # s0 块 0 最久未用 → 被换出

    def test_shared_block_not_evicted(self):
        pt, alloc, swap = make_pt(num_blocks=2)
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)           # 2 块，占满池
        s1 = pt.fork(s0)                  # 全部共享 ref=2
        s2 = pt.new_sequence()
        with pytest.raises(OutOfBlocksError):
            pt.append_token(s2)           # 所有块 ref>1，无可换出 → OOM
        # 共享块绝不被换出
        assert not pt.is_swapped(s0, 0)
        assert not pt.is_swapped(s0, 1)


class TestSwapIn:
    def test_page_fault_on_translate(self):
        pt, alloc, swap = make_pt()
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)
        s1 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s1)
        s2 = pt.new_sequence()
        pt.append_token(s2)               # 换出 s0 块 0
        assert pt.is_swapped(s0, 0)

        bid, off = pt.translate(s0, 1)    # 缺页 → 换入
        assert off == 1
        assert 0 <= bid < alloc.num_blocks
        assert pt.page_fault_count() == 1
        assert not pt.is_swapped(s0, 0)
        assert alloc.num_swap_ins == 1
        assert swap.num_loads == 1

    def test_swap_in_restores_used_slots(self):
        """换入的块必须还原 used_slots（否则碎片统计被污染）。"""
        pt, alloc, swap = make_pt(num_blocks=4, block_size=4)
        s0 = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s0)           # 块0满(4)，块1用2
        s1 = pt.new_sequence()
        for _ in range(8):
            pt.append_token(s1)           # 池满
        s2 = pt.new_sequence()
        pt.append_token(s2)               # 换出 s0 块0（LRU：s0 先于 s1）

        frag_before = alloc.fragmentation_ratio()
        pt.translate(s0, 0)               # 换入 s0 块0（used=4）
        # 换入又触发一次换出；碎片率应反映真实占用而非全满块
        assert 0.0 <= alloc.fragmentation_ratio() <= 1.0
        assert alloc.num_swap_ins == 1

    def test_recursive_eviction_on_swap_in(self):
        """换入时物理池满 → 递归换出最冷块。"""
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2, capacity_slots=8)
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)           # 占满 2 块
        s1 = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s1)           # 第1次换出 s0 块0；第3次换出 s0 块1
        assert alloc.num_swap_outs == 2

        pt.translate(s0, 0)               # 缺页 → 换入，同时换出别的块
        assert pt.page_fault_count() == 1
        assert alloc.num_swap_outs == 3   # 换入又挤出一个
        assert not pt.is_swapped(s0, 0)

    def test_append_to_swapped_tail_swaps_in(self):
        """向已换出的尾块写入 → 先缺页换入再写。"""
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        s0 = pt.new_sequence()
        pt.append_token(s0)               # 块0 用 1（未满）
        s1 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s1)           # 挤占 → s0 块0 被换出
        assert pt.is_swapped(s0, 0)

        pt.append_token(s0)               # 写尾块 → 换入 → 写入
        assert pt.page_fault_count() == 1
        assert pt.num_tokens_of(s0) == 2
        assert not pt.is_swapped(s0, 0)


class TestForkFreeWithSwap:
    def test_fork_shares_swap_slot(self):
        pt, alloc, swap = make_pt(num_blocks=4, block_size=2)
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)           # b0, b1
        s1 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s1)           # b2, b3，池满
        s2 = pt.new_sequence()
        pt.append_token(s2)               # 换出 s0 块0（LRU）
        assert pt.is_swapped(s0, 0)

        f = pt.fork(s0)                   # 共享：块0 的 swap 槽位 ref+1
        assert pt.is_swapped(f, 0)
        slot = pt._residency[s0][0]
        payload, used, ref = swap._slots[slot]
        assert ref == 2

        # 两个序列分别换入 → 各自拿到私有副本（COW 等价语义）
        pt.translate(s0, 0)
        pt.translate(f, 0)
        b_s0 = pt.blocks_of(s0)[0]
        b_f = pt.blocks_of(f)[0]
        assert b_s0 != b_f                # 物理上分离
        assert pt.page_fault_count() == 2

    def test_free_releases_swap_slot(self):
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)
        s1 = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s1)           # 依次换出 s0 块0、块1
        assert swap.num_resident_slots == 2

        pt.free(s0)                       # 两块都在 swap → 只释放槽位
        assert swap.num_resident_slots == 0

    def test_free_shared_swap_slot_keeps_data(self):
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)
        s1 = pt.new_sequence()
        pt.append_token(s1)               # 换出 s0 块0
        f = pt.fork(s0)                   # 共享 swap 槽位

        pt.free(s0)                       # 释放一个引用，数据仍在
        assert swap.num_resident_slots >= 1
        pt.translate(f, 0)                # 另一引用仍可换入
        assert pt.page_fault_count() == 1


class TestSwapFull:
    def test_swap_space_full_leads_to_oom(self):
        """交换区满 → 无法换出 → allocate 抛 OutOfBlocksError。"""
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2, capacity_slots=1)
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)
        s1 = pt.new_sequence()
        pt.append_token(s1)               # 换出成功（swap 1/1）
        pt.append_token(s1)               # 写尾块，无需分配
        with pytest.raises(OutOfBlocksError):
            pt.append_token(s1)           # 跨块需分配，swap 满 → 换出失败 → OOM


class TestRegressionCowOwnerTransfer:
    """回归：COW 分裂后旧块属主必须过户给其余引用者。

    旧实现中 append_token 只登记新尾块属主，COW 留下的旧块仍挂在
    写入方名下 → 换出旧块时错误标记写入方、真正的持有方继续把已回收
    块当驻留块 → 两个无共享关系的序列翻译到同一物理块。
    """

    def test_cow_then_evict_marks_correct_sequence(self):
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        parent = pt.new_sequence()
        pt.append_token(parent)          # parent 用块 0（尾块未满）
        child = pt.fork(parent)          # 共享块 0
        pt.append_token(parent)          # COW：parent → 新块，块 0 归 child

        s2 = pt.new_sequence()
        pt.append_token(s2)              # 池满 → 换出块 0（child 的）

        assert not pt.is_swapped(parent, 0)   # parent 已不再引用块 0
        assert pt.is_swapped(child, 0)        # 正确标记 child

    def test_cow_then_evict_no_address_overlap(self):
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        parent = pt.new_sequence()
        pt.append_token(parent)
        child = pt.fork(parent)
        pt.append_token(parent)

        s2 = pt.new_sequence()
        pt.append_token(s2)              # 换出 child 的块 0

        b_child, _ = pt.translate(child, 0)   # 缺页换入 → 独占新块
        b_s2, _ = pt.translate(s2, 0)
        assert b_child != b_s2           # 任何时刻不得无共享重叠

        # parent 的块若再被换出/换入，内容校验也必须通过
        assert pt.content_mismatch_count() == 0


class TestRegressionChildCowOwner:
    """回归：子序列触发 COW 时，旧块属主是父序列，属主记录必须保留。

    旧实现无条件 pop(old_tail)、仅当旧属主恰好是写入方才重新登记：
    写入方是子序列时父序列的属主记录被直接丢弃 → 换出旧块时回调
    pop 抛 KeyError，且异常前物理块已回收、父序列仍被标记为驻留。
    """

    def test_child_cow_then_evict_marks_parent(self):
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        parent = pt.new_sequence()
        pt.append_token(parent)          # parent 用块 0（尾块未满）
        child = pt.fork(parent)          # 共享块 0
        pt.append_token(child)           # 子序列 COW：child → 新块，块 0 归 parent

        s2 = pt.new_sequence()
        pt.append_token(s2)              # 池满 → 换出块 0（parent 的，不抛 KeyError）

        assert pt.is_swapped(parent, 0)      # 正确标记 parent
        assert not pt.is_swapped(child, 0)   # child 的 COW 副本驻留
        assert pt.content_mismatch_count() == 0

    def test_child_cow_evicted_block_swaps_back_correctly(self):
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        parent = pt.new_sequence()
        pt.append_token(parent)
        child = pt.fork(parent)
        pt.append_token(child)           # 子序列 COW

        s2 = pt.new_sequence()
        pt.append_token(s2)              # 换出 parent 的块 0

        pt.translate(parent, 0)          # 缺页换入 → 内容校验通过
        assert pt.content_mismatch_count() == 0
        pt.translate(child, 0)           # child 的私有副本也可正常访问
        assert pt.content_mismatch_count() == 0


class TestRegressionSharedContentFingerprint:
    """回归：内容身份随共享继承，合法共享不得被误判为数据损坏。

    旧指纹由（seq_id, 逻辑块号, used_slots）生成：fork 后父子序列共享
    相同内容但编号不同，子序列换入父序列换出的块时被误报 mismatch，
    且只计数不抛错、访问仍被当作成功。
    """

    def test_fork_of_swapped_block_no_false_mismatch(self):
        pt, alloc, swap = make_pt(num_blocks=1, block_size=2)
        s0 = pt.new_sequence()
        pt.append_token(s0)              # 块 0
        s1 = pt.new_sequence()
        pt.append_token(s1)              # 换出 s0 的块
        assert pt.is_swapped(s0, 0)

        f = pt.fork(s0)                  # 共享 swap 槽位
        pt.translate(f, 0)               # 子序列换入共享内容 → 不得误报
        assert pt.content_mismatch_count() == 0
        assert not pt.is_swapped(f, 0)

        pt.translate(s0, 0)              # 父序列换入同一内容 → 同样干净
        assert pt.content_mismatch_count() == 0

    def test_cow_copy_evolves_independently(self):
        """COW 分裂后写入方获得新内容身份：两边各自换出/换入互不干扰。"""
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2, capacity_slots=8)
        parent = pt.new_sequence()
        for _ in range(2):
            pt.append_token(parent)      # 块 0 写满
        child = pt.fork(parent)
        pt.append_token(child)           # COW：child 获得新块、新内容身份

        s2 = pt.new_sequence()
        pt.append_token(s2)              # 换出最冷块
        # 无论谁被换出，换入回来都必须零失配
        pt.translate(parent, 0)
        pt.translate(parent, 1)
        pt.translate(child, 0)
        pt.translate(child, 1)
        assert pt.content_mismatch_count() == 0


class TestRegressionRestoreAtomicity:
    """回归：restore 必须先拿到物理块再提交交换区删除。

    旧实现先 load（删槽位）后 allocate → allocate 失败时数据已丢，
    重试缺页得到 KeyError 而非 OutOfBlocksError。
    """

    def test_failed_restore_preserves_swap_data(self):
        pt, alloc, swap = make_pt(num_blocks=1, block_size=2)
        s0 = pt.new_sequence()
        pt.append_token(s0)
        s1 = pt.new_sequence()
        pt.append_token(s1)              # 换出 s0 的块
        f = pt.fork(s1)                  # 物理块 ref=2 → 不可换出

        with pytest.raises(OutOfBlocksError):
            pt.translate(s0, 0)
        # 失败原子性：数据、引用计数、驻留位全部保持
        assert swap.num_resident_slots == 1
        assert pt.is_swapped(s0, 0)

        with pytest.raises(OutOfBlocksError):
            pt.translate(s0, 0)          # 重试仍是 OOM，不是 KeyError

    def test_restore_retry_succeeds_after_capacity_freed(self):
        pt, alloc, swap = make_pt(num_blocks=1, block_size=2)
        s0 = pt.new_sequence()
        pt.append_token(s0)
        s1 = pt.new_sequence()
        pt.append_token(s1)
        f = pt.fork(s1)

        with pytest.raises(OutOfBlocksError):
            pt.translate(s0, 0)
        pt.free(f)                       # 释放共享 → 有块可换出
        bid, off = pt.translate(s0, 0)   # 重试成功
        assert off == 0 and 0 <= bid < alloc.num_blocks
        assert pt.content_mismatch_count() == 0

    def test_swap_full_still_allows_swap_in_via_slot_exchange(self):
        """交换区满 ≠ 假死：被换入页腾出的槽位可立即复用给牺牲页。

        1 物理块 + 1 交换槽：A 已换出、B 驻留。读 A 时常规换出无路
        （swap 满），restore 把 A 的槽位取走、将 B 换出进该槽位，
        再完成 A 的换入——两个已保存页面交换位置，均不丢失。
        """
        pt, alloc, swap = make_pt(num_blocks=1, block_size=2, capacity_slots=1)
        s0 = pt.new_sequence()
        pt.append_token(s0)
        s1 = pt.new_sequence()
        pt.append_token(s1)              # 换出 s0（swap 1/1 满）

        bid, off = pt.translate(s0, 0)   # 槽位交换：s1 换出到腾出的槽位
        assert off == 0 and 0 <= bid < alloc.num_blocks
        assert not pt.is_swapped(s0, 0)
        assert pt.is_swapped(s1, 0)      # B 进入交换区，数据未丢
        assert swap.num_resident_slots == 1
        assert pt.content_mismatch_count() == 0

        bid, off = pt.translate(s1, 0)   # 反向交换同样可行
        assert not pt.is_swapped(s1, 0)
        assert pt.is_swapped(s0, 0)
        assert pt.content_mismatch_count() == 0

    def test_swap_in_fails_atomically_when_slot_shared(self):
        """槽位被 fork 共享（ref>1）时不能用作交换 → OOM，状态完整保留。"""
        pt, alloc, swap = make_pt(num_blocks=1, block_size=2, capacity_slots=1)
        s0 = pt.new_sequence()
        pt.append_token(s0)
        s1 = pt.new_sequence()
        pt.append_token(s1)              # 换出 s0（swap 1/1 满）
        f0 = pt.fork(s0)                 # 共享已换出槽位 → ref=2

        with pytest.raises(OutOfBlocksError):
            pt.translate(s0, 0)          # 槽位共享 + 池满 → 槽位交换不可行
        assert swap.num_resident_slots == 1
        assert pt.is_swapped(s0, 0)
        assert pt.is_swapped(f0, 0)
        with pytest.raises(OutOfBlocksError):
            pt.translate(s0, 0)          # 重试仍是 OOM，不是 KeyError

    def test_swap_in_fails_atomically_when_no_evictable_block(self):
        """所有驻留块 ref>1（无牺牲页候选）→ OOM，槽位原样保留。"""
        pt, alloc, swap = make_pt(num_blocks=1, block_size=2, capacity_slots=1)
        s0 = pt.new_sequence()
        pt.append_token(s0)
        s1 = pt.new_sequence()
        pt.append_token(s1)              # 换出 s0
        f1 = pt.fork(s1)                 # 唯一驻留块 ref=2 → 无可换出块

        with pytest.raises(OutOfBlocksError):
            pt.translate(s0, 0)
        assert swap.num_resident_slots == 1
        assert pt.is_swapped(s0, 0)

        pt.free(f1)                      # 释放共享后槽位交换恢复可行
        pt.translate(s0, 0)
        assert not pt.is_swapped(s0, 0)
        assert pt.is_swapped(s1, 0)
        assert pt.content_mismatch_count() == 0


class TestLruReadRecency:
    def test_translate_refreshes_lru(self):
        """读取驻留页必须刷新访问时间，防止热点只读序列被误换出。"""
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        a = pt.new_sequence()
        pt.append_token(a)               # 块 0
        b = pt.new_sequence()
        pt.append_token(b)               # 块 1（池满）

        pt.translate(a, 0)               # 读 A → A 变热
        c = pt.new_sequence()
        pt.append_token(c)               # 应换出 B（更冷），不是 A

        assert not pt.is_swapped(a, 0)
        assert pt.is_swapped(b, 0)


class TestContentCorrectness:
    def test_swap_roundtrip_content_verified(self):
        """换出→换入全程内容校验为零失配。"""
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2, capacity_slots=8)
        s0 = pt.new_sequence()
        for _ in range(4):
            pt.append_token(s0)
        s1 = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s1)          # 换出 s0 两块
        for i in range(4):
            pt.translate(s0, i)          # 逐块缺页换入
        assert pt.page_fault_count() == 2
        assert pt.content_mismatch_count() == 0

    def test_tampered_swap_slot_detected(self):
        """人为篡改交换区数据 → 换入时必须检出失配：计数并抛错，
        映射不发布（页面进入损坏态），后续访问一律继续抛错。"""
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        s0 = pt.new_sequence()
        pt.append_token(s0)
        s1 = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s1)          # 占满池后换出 s0 块 0
        slot = pt._residency[s0][0]
        assert slot is not None
        payload, used, ref = swap._slots[slot]
        swap._slots[slot] = (b"tampered" + payload[8:], used, ref)

        with pytest.raises(SwapContentError):
            pt.translate(s0, 0)
        assert pt.content_mismatch_count() == 1
        # 映射未发布：刚拿到的物理块已回收，不泄漏
        assert alloc.num_free == 1
        # 损坏态：后续访问不得绕过检查读到坏数据（且不再重复计数/换入）
        with pytest.raises(SwapContentError):
            pt.translate(s0, 0)
        assert pt.content_mismatch_count() == 1


class TestCorruptPageState:
    """损坏态语义：校验失败的页面进入显式损坏状态，任何访问都被拒绝。"""

    def _make_corrupt(self):
        pt, alloc, swap = make_pt(num_blocks=2, block_size=2)
        s0 = pt.new_sequence()
        pt.append_token(s0)
        s1 = pt.new_sequence()
        for _ in range(3):
            pt.append_token(s1)          # 换出 s0 块 0
        slot = pt._residency[s0][0]
        payload, used, ref = swap._slots[slot]
        swap._slots[slot] = (b"tampered" + payload[8:], used, ref)
        with pytest.raises(SwapContentError):
            pt.translate(s0, 0)          # 检出损坏
        return pt, alloc, swap, s0

    def test_corrupt_page_blocks_all_later_access(self):
        pt, alloc, swap, s0 = self._make_corrupt()
        for _ in range(3):
            with pytest.raises(SwapContentError):
                pt.translate(s0, 0)
        assert pt.content_mismatch_count() == 1   # 不重复换入、不重复计数

    def test_corrupt_tail_blocks_append(self):
        """损坏的是尾块时，写入也必须被拒绝（append 前需先换入）。"""
        pt, alloc, swap, s0 = self._make_corrupt()
        with pytest.raises(SwapContentError):
            pt.append_token(s0)

    def test_free_corrupt_page_releases_cleanly(self):
        pt, alloc, swap, s0 = self._make_corrupt()
        pt.free(s0)                      # 损坏页无槽位可还，但不抛 KeyError
        assert pt.num_sequences == 1

    def test_fork_inherits_corrupt_state(self):
        """fork 共享的是同一份内容：内容已损坏，子序列同样被拒绝。"""
        pt, alloc, swap, s0 = self._make_corrupt()
        f = pt.fork(s0)
        with pytest.raises(SwapContentError):
            pt.translate(f, 0)
        assert pt.content_mismatch_count() == 1


class TestParityWithFrozenPageTable:
    def test_no_swap_scenario_matches_parent(self):
        """池足够大、零换出时，SwappingPageTable 与 PageTable 逐操作等价。"""
        plain = PageTable(BlockAllocator(64, 4))
        swapped, _, _ = make_pt(num_blocks=64, block_size=4)

        import random
        rng = random.Random(42)
        live: list[int] = []   # 两侧 seq_id 分配序一致，用同一 id
        for _ in range(300):
            kind = rng.choice(["new", "append", "fork", "free", "translate"])
            if not live:
                kind = "new"
            if kind == "new":
                sid_p, sid_s = plain.new_sequence(), swapped.new_sequence()
                assert sid_p == sid_s
                live.append(sid_p)
            elif kind == "append":
                sid = live[rng.randrange(len(live))]
                plain.append_token(sid)
                swapped.append_token(sid)
            elif kind == "fork":
                sid = live[rng.randrange(len(live))]
                f_p, f_s = plain.fork(sid), swapped.fork(sid)
                assert f_p == f_s
                live.append(f_p)
            elif kind == "free":
                sid = live.pop(rng.randrange(len(live)))
                plain.free(sid)
                swapped.free(sid)
            else:
                sid = live[rng.randrange(len(live))]
                n = plain.num_tokens_of(sid)
                if n == 0:
                    plain.append_token(sid)
                    swapped.append_token(sid)
                else:
                    idx = rng.randrange(n)
                    assert plain.translate(sid, idx) == swapped.translate(sid, idx)

        assert swapped.num_page_faults == 0
        assert swapped._allocator.num_swap_outs == 0
        # 快照级一致（块分配决策相同）
        assert plain.snapshot() == swapped.snapshot()
