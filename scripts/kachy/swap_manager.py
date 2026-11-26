"""KV Cache 分页内存管理 —— 换入/换出数据通路（页面置换闭环）。

本模块补齐冻结层（block_allocator.py / page_table.py）缺失的另一半页面置换：
冻结层的 steal_for_eviction 只把块还回空闲池（"换出"），既无数据搬运、
也无换入；本模块以**子类扩展**形式实现完整闭环，不改动契约 v1.0 的任何文件。

对应 OS 概念:
    - CpuSwapSpace        → 交换区（swap partition，位于 CPU 内存）
    - SwappingBlockAllocator.steal_for_eviction → 页面置换（换出时真正搬运数据）
    - SwappingBlockAllocator.restore            → 换入（从交换区读回）
    - SwappingPageTable.translate 命中 swapped 块 → 缺页中断（page fault）处理
    - SwapSpaceFullError   → swap 分区耗尽（OS 中此时只能 OOM kill）

数据语义说明（与冻结层一致）:
    本系统只管理块号与元数据，不持有真实 KV 张量。交换区中的 payload
    是按「内容身份 + used_slots」生成的可验证指纹——内容身份在块创建
    时分配、随 fork 继承、COW 分裂时写入方获得新身份，与读取者无关；
    换入时重算比对，失配抛 SwapContentError（数据损坏）。

    可选 transactional 模式通过数据准备钩子接入真实存储，保留原有默认路径。
    该模式只支持无限交换区，失败时保留原 slot，允许修复后重试。
"""
from __future__ import annotations

import hashlib
from typing import Callable, Optional

from .block_allocator import BlockAllocator, BlockState, OutOfBlocksError
from .page_table import PageTable, Sequence

__all__ = [
    "CpuSwapSpace",
    "SwapSpaceFullError",
    "SwapContentError",
    "SwappingBlockAllocator",
    "SwappingPageTable",
]


class SwapSpaceFullError(RuntimeError):
    """交换区已满：无法换出，等价于 OS 中 swap 分区耗尽。"""


class SwapContentError(RuntimeError):
    """换入内容校验失败：换回的 payload 与内容身份重算指纹不一致。

    属于数据损坏级别的错误——计数并抛出，访问**不**被当作成功返回；
    涉事页面进入损坏态（`_CORRUPT`），后续任何访问都继续抛错，
    不得绕过检查读到坏数据。
    """


# 驻留位中的损坏态哨兵：内容校验失败的页面。与 None（驻留）和
# int（交换区槽位）并列的第三种状态；free/fork 对它做专门处理。
_CORRUPT: object = object()


class CpuSwapSpace:
    """模拟 CPU 内存交换区。

    参数:
        capacity_slots: 交换区容量（块数）。None 表示不限；
                        有限容量下存满后再换出将抛 SwapSpaceFullError。
        pcie_gbps:      模拟 CPU↔GPU 搬运带宽（GB/s），用于估算 stall 时间。
        bytes_per_slot: 每块模拟字节数（真实系统 ≈ block_size × layers ×
                        hidden × 2(K,V) × 2字节）。

    每个槽位带引用计数：fork 共享一个已换出块时，多个序列引用同一槽位，
    换入/释放时递减，归零才真正删除（与物理块的引用计数语义对齐）。
    """

    def __init__(
        self,
        capacity_slots: Optional[int] = None,
        pcie_gbps: float = 16.0,
        bytes_per_slot: int = 64 * 1024,
    ) -> None:
        if capacity_slots is not None and capacity_slots <= 0:
            raise ValueError(f"capacity_slots 必须为正或 None，当前 {capacity_slots}")
        self.capacity_slots = capacity_slots
        self.pcie_gbps = pcie_gbps
        self.bytes_per_slot = bytes_per_slot

        # slot -> (payload, used_slots, ref_count)
        self._slots: dict[int, tuple[bytes, int, int]] = {}

        self.num_stores: int = 0       # 换出次数
        self.num_loads: int = 0        # 换入次数
        self.bytes_out: int = 0        # GPU→CPU 累计字节
        self.bytes_in: int = 0         # CPU→GPU 累计字节
        self.stall_seconds: float = 0.0  # 模拟搬运总耗时（GPU 等待时间）

    @property
    def num_resident_slots(self) -> int:
        return len(self._slots)

    @property
    def has_room(self) -> bool:
        return self.capacity_slots is None or len(self._slots) < self.capacity_slots

    def slot_ref_count(self, slot: int) -> int:
        """Return a slot's live references, or zero if it no longer exists."""
        entry = self._slots.get(slot)
        return 0 if entry is None else entry[2]

    def _transfer_cost(self) -> float:
        return self.bytes_per_slot / (self.pcie_gbps * 1e9)

    def store(self, slot: int, payload: bytes, used_slots: int) -> None:
        """换出一块：GPU → CPU。"""
        if slot in self._slots:
            raise ValueError(f"swap 槽位 {slot} 已被占用")
        if not self.has_room:
            raise SwapSpaceFullError(
                f"交换区已满（{len(self._slots)}/{self.capacity_slots} 槽）"
            )
        self._slots[slot] = (payload, used_slots, 1)
        self.num_stores += 1
        self.bytes_out += self.bytes_per_slot
        self.stall_seconds += self._transfer_cost()

    def add_ref(self, slot: int) -> None:
        """共享一个已换出槽位（fork 已换出块时调用）。"""
        payload, used, ref = self._slots[slot]
        self._slots[slot] = (payload, used, ref + 1)

    def release(self, slot: int) -> None:
        """释放对槽位的引用（序列 free 且块处于换出态时调用）。"""
        payload, used, ref = self._slots[slot]
        if ref <= 1:
            del self._slots[slot]
        else:
            self._slots[slot] = (payload, used, ref - 1)

    def peek(self, slot: int) -> tuple[bytes, int]:
        """读取槽位内容但**不改变任何状态**（restore 两阶段提交的第一阶段）。"""
        payload, used, _ref = self._slots[slot]
        return payload, used

    def commit_load(self, slot: int) -> None:
        """确认换入：递减引用、归零删除、计流量（restore 的第二阶段）。

        只在物理块确定拿到之后调用；若此前 allocate 失败，槽位原样保留，
        缺页可以安全重试。
        """
        payload, used, ref = self._slots[slot]
        if ref <= 1:
            del self._slots[slot]
        else:
            self._slots[slot] = (payload, used, ref - 1)
        self.num_loads += 1
        self.bytes_in += self.bytes_per_slot
        self.stall_seconds += self._transfer_cost()

    def detach(self, slot: int) -> Optional[tuple[bytes, int]]:
        """取走槽位内容并释放槽位（仅当引用计数为 1），否则返回 None。

        用于 restore 的槽位交换：被换入页即将腾出的槽位可立即交给
        牺牲页复用（OS 中 swap slot 复用的标准做法）。计数语义与
        commit_load 相同（这就是一次换入）。槽位仍被共享时不改变
        任何状态。
        """
        entry = self._slots.get(slot)
        if entry is None or entry[2] != 1:
            return None
        payload, used, _ = entry
        del self._slots[slot]
        self.num_loads += 1
        self.bytes_in += self.bytes_per_slot
        self.stall_seconds += self._transfer_cost()
        return payload, used

    def load(self, slot: int) -> tuple[bytes, int]:
        """换入一块：CPU → GPU。返回 (payload, used_slots) 并释放本引用。

        等价于 peek + commit_load。需要「失败原子性」的调用方应自行
        拆成两个阶段（见 SwappingBlockAllocator.restore）。
        """
        payload, used = self.peek(slot)
        self.commit_load(slot)
        return payload, used

    def reset(self) -> None:
        self._slots.clear()
        self.num_stores = 0
        self.num_loads = 0
        self.bytes_out = 0
        self.bytes_in = 0
        self.stall_seconds = 0.0


class SwappingBlockAllocator(BlockAllocator):
    """带真实换出/换入数据通路的 BlockAllocator（子类扩展，不改契约）。

    与父类的差异:
        - steal_for_eviction 在回收块之前，通过 on_evict 回调把块数据
          真正写入 CpuSwapSpace（父类只记一个占位 swap_slot 序号）；
        - 新增 restore(swap_slot)：分配物理块并从交换区读回数据（换入）；
        - 交换区满时 steal_for_eviction 返回 None → allocate 抛
          OutOfBlocksError，对应 OS 的 "swap 满 → OOM"。
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        swap_space: Optional[CpuSwapSpace] = None,
    ) -> None:
        super().__init__(num_blocks, block_size)
        self.swap_space: CpuSwapSpace = swap_space or CpuSwapSpace()
        # 由 SwappingPageTable 注入：on_evict(block_id, swap_slot) -> None
        self._on_evict: Optional[Callable[[int, int], None]] = None
        self.num_swap_ins: int = 0
        # Opt-in only: run the page-table data preparation before reclamation.
        self.transactional_eviction: bool = False

    @property
    def num_swap_outs(self) -> int:
        return self.num_evictions

    def steal_for_eviction(self, now: float) -> Optional[int]:
        # swap 满 → 无法换出 → 返回 None，让 allocate 走 OOM 分支
        if not self.swap_space.has_room:
            return None
        if self.transactional_eviction:
            victim = self._pick_victim()
            if victim is None:
                return None
            slot = self._next_swap_slot
            if self._on_evict is not None:
                self._on_evict(victim, slot)
            # The callback has prepared data and published residency successfully.
            meta = self._blocks[victim]
            meta.state = BlockState.FREE
            meta.ref_count = 0
            meta.used_slots = 0
            meta.swap_slot = slot
            self._next_swap_slot += 1
            self._free.append(victim)
            self.num_evictions += 1
            return victim
        victim = super().steal_for_eviction(now)
        if victim is None:
            return None
        # 父类已把槽位号写进 victim.swap_slot（allocate 复用该块时会清掉，
        # 此刻读取仍有效）
        slot = self._blocks[victim].swap_slot
        assert slot is not None
        if self._on_evict is not None:
            self._on_evict(victim, slot)
        return victim

    def _pick_victim(self) -> Optional[int]:
        """LRU 牺牲页候选：最久未访问且 ref_count == 1 的 ACTIVE 块。"""
        victim = None
        for meta in self._blocks:
            if meta.state != BlockState.ACTIVE or meta.ref_count != 1:
                continue
            if victim is None or meta.last_access < victim.last_access:
                victim = meta
        return None if victim is None else victim.block_id

    def _evict_into(self, victim: int, slot: int) -> None:
        """把 victim 物理块换出到**指定**槽位（槽位交换专用路径）。"""
        meta = self._blocks[victim]
        meta.state = BlockState.FREE
        meta.ref_count = 0
        meta.used_slots = 0
        meta.swap_slot = slot
        self._free.append(victim)
        self.num_evictions += 1
        if self._on_evict is not None:
            self._on_evict(victim, slot)

    def restore(
        self, swap_slot: int, *,
        prepare: Optional[Callable[[int, bytes, int], None]] = None,
        publish: Optional[Callable[[int], None]] = None,
    ) -> tuple[int, bytes]:
        """换入：分配物理块并从交换区读回数据，返回 (新 block_id, payload)。

        可选 prepare 在临时块上完成数据恢复和校验；失败会回收临时块。
        prepare 成功后调用不执行 I/O 的 publish 提交映射，最后释放 slot 引用。
        该扩展路径仅支持无限容量，不改变无回调时的原有行为。

        两阶段提交 + 槽位交换，保证失败原子性：
            1. peek 读取数据（不改变交换区状态）；
            2. allocate 申请物理块——失败则抛 OutOfBlocksError，交换区
               槽位、引用计数、页表驻留位全部原样保留，缺页可安全重试；
            3. 若失败原因是交换区满（无法换出腾位置），尝试**槽位交换**：
               本槽位即将因换入而释放，把牺牲页直接写入其中后再分配——
               两个已保存的页面可以交换位置，而不是被容量假死；
            4. 成功后才提交释放槽位引用。

        槽位仍被共享（ref>1）或无任何可换出块时，槽位交换不可行，
        按原语义抛 OutOfBlocksError。
        """
        if prepare is not None:
            if self.swap_space.capacity_slots is not None:
                raise NotImplementedError("transactional finite-capacity slot exchange is not implemented")
            payload, used_slots = self.swap_space.peek(swap_slot)
            (bid,) = self.allocate(1)
            try:
                prepare(bid, payload, used_slots)
            except Exception:
                self.free([bid])
                raise
            self.record_usage(bid, used_slots)
            if publish is not None:
                publish(bid)
            self.swap_space.commit_load(swap_slot)
            self.num_swap_ins += 1
            return bid, payload
        payload, used_slots = self.swap_space.peek(swap_slot)
        exchanged = False
        try:
            (bid,) = self.allocate(1)
        except OutOfBlocksError:
            if self.swap_space.has_room:
                raise   # 失败原因是无可换出块，与交换区容量无关
            victim = self._pick_victim()
            if victim is None:
                raise
            detached = self.swap_space.detach(swap_slot)
            if detached is None:
                raise   # 槽位仍被共享，不能用作交换
            self._evict_into(victim, swap_slot)
            (bid,) = self.allocate(1)   # victim 已释放，必然成功
            exchanged = True
        if not exchanged:
            self.swap_space.commit_load(swap_slot)
        # 还原块内使用量（allocate 默认满块，需修正以保证碎片统计准确）
        self.record_usage(bid, used_slots)
        self.num_swap_ins += 1
        return bid, payload

    def touch(self, block_id: int) -> None:
        """刷新块的访问时间（LRU 读热度）。

        父类的时钟只在写路径（allocate/free/fork/cow_split/record_usage）
        推进；换出场景下 translate 命中驻留页也是真实访问，不刷新会让
        热点只读序列被误判为冷块而换出。
        """
        meta = self._blocks[block_id]
        if meta.state == BlockState.ACTIVE:
            meta.last_access = self._tick()

    def commit_cow(self, source: int, destination: int) -> None:
        """Commit a preallocated COW copy only after its data write succeeded."""
        self._check_bid(source)
        self._check_bid(destination)
        src, dst = self._blocks[source], self._blocks[destination]
        if (src.state != BlockState.ACTIVE or dst.state != BlockState.ACTIVE
                or src.ref_count <= 1 or dst.ref_count != 1 or source == destination):
            raise ValueError("COW requires a shared source and a private destination")
        dst.used_slots = src.used_slots
        src.ref_count -= 1
        src.last_access = self._tick()
        self.num_cow_copies += 1

    def reset(self) -> None:
        super().reset()
        self.swap_space.reset()
        self.num_swap_ins = 0


class SwappingPageTable(PageTable):
    """带驻留位与缺页处理的 PageTable（子类扩展，不改契约）。

    为每个序列的每个逻辑块维护驻留状态:
        - None       → 驻留（resident），seq.blocks[idx] 是有效物理块
        - swap_slot  → 已换出（swapped），数据在交换区槽位中

    语义映射:
        translate / append_token 命中 swapped 块 → 缺页中断 → 换入后继续；
        共享块（ref_count > 1）不可换出（继承父类约束，保护页表一致性）；
        fork 一个含 swapped 块的序列 → 共享交换区槽位（槽位引用计数 +1）。
    """

    def __init__(self, allocator: SwappingBlockAllocator, *, transactional: bool = False) -> None:
        if not isinstance(allocator, SwappingBlockAllocator):
            raise TypeError(
                f"allocator 必须是 SwappingBlockAllocator，当前为 "
                f"{type(allocator).__name__}"
            )
        super().__init__(allocator)
        self._allocator: SwappingBlockAllocator = allocator
        allocator._on_evict = self._handle_evict
        self._transactional = transactional
        if transactional:
            allocator.transactional_eviction = True

        # seq_id -> 每个逻辑块的驻留状态（None=驻留，int=swap_slot）
        self._residency: dict[int, list[Optional[int]]] = {}
        # seq_id -> 每个逻辑块的内容身份。内容身份在块创建时分配，
        # fork 继承（共享同一内容）、COW 分裂时写入方获得新身份——
        # 与「谁在读」无关，因此共享块的换出/换入不会被误判为损坏。
        self._content_ids: dict[int, list[int]] = {}
        self._next_content_id: int = 0
        # block_id -> (seq_id, logical_idx)，仅供换出回调反查属主；
        # 共享块（ref>1）不会被换出，因此单一属主足够
        self._owner: dict[int, tuple[int, int]] = {}

        self.num_page_faults: int = 0
        self.num_content_mismatches: int = 0

    def _fresh_content_id(self) -> int:
        cid = self._next_content_id
        self._next_content_id += 1
        return cid

    # ---------------------------------------------------------------- 内容指纹
    @staticmethod
    def _fingerprint(content_id: int, used: int) -> bytes:
        """模拟块内容的可验证指纹。

        由（内容身份, used_slots）生成：内容身份随共享（fork）与复制
        （COW 前的共享阶段）继承，与当前读取者的序列编号无关。
        换出时生成、换入后按页表 bookkeeping 重算比对——正常应永远匹配，
        失配即数据损坏（抛 SwapContentError）。
        """
        return hashlib.sha256(
            f"kv:{content_id}:{used}".encode("ascii")
        ).digest()

    # ---------------------------------------------------------------- 度量
    def page_fault_count(self) -> int:
        return self.num_page_faults

    def content_mismatch_count(self) -> int:
        """换入内容校验失败次数（正常应恒为 0）。"""
        return self.num_content_mismatches

    def swap_traffic_bytes(self) -> tuple[int, int]:
        """(换出字节, 换入字节)。"""
        return self.swap_space.bytes_out, self.swap_space.bytes_in

    def swap_stall_seconds(self) -> float:
        return self.swap_space.stall_seconds

    @property
    def swap_space(self) -> CpuSwapSpace:
        return self._allocator.swap_space

    def is_swapped(self, seq_id: int, logical_block_idx: int) -> bool:
        """查询某逻辑块当前是否处于换出态（测试/可视化用）。"""
        return self._residency[self._get(seq_id).seq_id][logical_block_idx] is not None

    def swap_slot_of(self, seq_id: int, logical_block_idx: int) -> Optional[int]:
        """Return the swap slot, None for resident pages; reject corrupt pages."""
        slot = self._residency[self._get(seq_id).seq_id][logical_block_idx]
        if slot is _CORRUPT:
            raise SwapContentError("page content is corrupt")
        return slot

    # Protected data hooks: implementations must finish fallible work before
    # returning. The default metadata-only path never calls these hooks.
    def _store_data(self, block_id: int, slot: int, used: int) -> None:
        pass

    def _restore_data(self, slot: int, block_id: int, used: int) -> None:
        pass

    def _discard_data(self, slot: int) -> None:
        pass

    # ---------------------------------------------------------------- 换出回调
    def _handle_evict(self, block_id: int, slot: int) -> None:
        """allocator 换出 block_id 前调用：反查属主、搬运数据、置驻留位。"""
        if self._transactional:
            seq_id, idx = self._owner[block_id]
            seq = self._sequences[seq_id]
            used = min(self.block_size, seq.num_tokens - idx * self.block_size)
            payload = self._fingerprint(self._content_ids[seq_id][idx], used)
            self._store_data(block_id, slot, used)
            try:
                self.swap_space.store(slot, payload, used)
            except Exception:
                self._discard_data(slot)
                raise
            del self._owner[block_id]
            self._residency[seq_id][idx] = slot
            return
        seq_id, idx = self._owner.pop(block_id)
        seq = self._sequences[seq_id]
        bs = self._allocator.block_size
        used = min(bs, seq.num_tokens - idx * bs)
        payload = self._fingerprint(self._content_ids[seq_id][idx], used)
        self._allocator.swap_space.store(slot, payload, used)
        self._residency[seq_id][idx] = slot

    # ---------------------------------------------------------------- 换入
    def _swap_in(
        self, seq_id: int, idx: int,
        prepare_write: Optional[Callable[[Optional[int], int, int], None]] = None,
    ) -> None:
        """缺页处理：把序列 seq_id 的第 idx 个逻辑块换入物理显存。

        restore 是失败原子的：若物理块申请失败（OutOfBlocksError），
        交换区数据与本页表的驻留位均不改变，调用方可安全重试；
        交换区满时 restore 会尝试槽位交换（牺牲页写入本槽位）。

        内容校验**先于**映射发布：校验不通过时释放刚拿到的物理块、
        页面置为损坏态并抛 SwapContentError——后续访问一律继续抛错，
        不会读到坏数据。
        """
        slot = self._residency[seq_id][idx]
        assert slot is not None
        if slot is _CORRUPT:
            raise SwapContentError(
                f"seq {seq_id} 逻辑块 {idx} 内容已损坏，访问被拒绝"
            )
        if self._transactional:
            seq = self._sequences[seq_id]
            used = min(self.block_size, seq.num_tokens - idx * self.block_size)

            def prepare(bid: int, payload: bytes, saved_used: int) -> None:
                try:
                    self._restore_data(slot, bid, used)
                    if saved_used != used or payload != self._fingerprint(self._content_ids[seq_id][idx], used):
                        raise SwapContentError(f"seq {seq_id} logical block {idx}: swap content mismatch")
                except SwapContentError:
                    self.num_content_mismatches += 1
                    raise
                if prepare_write is not None:
                    prepare_write(None, bid, used)

            def publish(bid: int) -> None:
                seq.blocks[idx] = bid
                self._residency[seq_id][idx] = None
                self._owner[bid] = (seq_id, idx)

            self._allocator.restore(slot, prepare=prepare, publish=publish)
            self.num_page_faults += 1
            if self.swap_space.slot_ref_count(slot) == 0:
                self._discard_data(slot)
            return
        # restore 内部 allocate 可能触发对其它块的换出（回调会更新映射）
        bid, payload = self._allocator.restore(slot)
        seq = self._sequences[seq_id]
        self.num_page_faults += 1

        # 端到端内容校验：按内容身份重算指纹，与换回的 payload 比对。
        # 校验通过前不发布映射；失配即数据损坏——计数、置损坏态并抛出
        bs = self._allocator.block_size
        used = min(bs, seq.num_tokens - idx * bs)
        if payload != self._fingerprint(self._content_ids[seq_id][idx], used):
            self.num_content_mismatches += 1
            self._allocator.free([bid])     # 不发布映射，物理块回收
            self._residency[seq_id][idx] = _CORRUPT
            raise SwapContentError(
                f"seq {seq_id} 逻辑块 {idx} 换入内容校验失败"
                f"（content_id={self._content_ids[seq_id][idx]}）"
            )

        seq.blocks[idx] = bid
        self._residency[seq_id][idx] = None
        self._owner[bid] = (seq_id, idx)

    # ---------------------------------------------------------------- 契约方法覆写
    def new_sequence(self) -> int:
        sid = super().new_sequence()
        self._residency[sid] = []
        self._content_ids[sid] = []
        return sid

    def append_token(self, seq_id: int) -> None:
        seq = self._get(seq_id)
        slots = self._residency[seq_id]
        bs = self._allocator.block_size
        num = seq.num_tokens

        # 写入已换出的尾块前必须先换入（缺页）
        if num > 0 and num % bs != 0 and slots[-1] is not None:
            self._swap_in(seq_id, len(seq.blocks) - 1)

        old_tail = seq.blocks[-1] if seq.blocks else None
        prev_blocks = len(seq.blocks)
        super().append_token(seq_id)

        if len(seq.blocks) > prev_blocks:
            slots.append(None)          # 扩页：新块驻留，分配新内容身份
            self._content_ids[seq_id].append(self._fresh_content_id())
        elif old_tail is not None and seq.blocks[-1] != old_tail:
            # COW 分裂：旧块归其余共享者。**只有当本序列是登记属主时**
            # 才需要过户；属主是其它序列时记录仍然有效，不得删除——
            # 否则换出旧块时回调找不到属主，物理块被回收而真正的
            # 持有方仍被标记为驻留（回归：子序列触发 COW）。
            owner = self._owner.get(old_tail)
            if owner is not None and owner[0] == seq_id:
                del self._owner[old_tail]
                self._reown(old_tail)
            # COW 副本获得新的内容身份（此后与本序列同步演化）
            self._content_ids[seq_id][-1] = self._fresh_content_id()
        # cow_split 可能替换了尾块；无论哪种情况尾块都驻留
        slots[-1] = None
        self._owner[seq.blocks[-1]] = (seq_id, len(seq.blocks) - 1)

    def append_prepared(
        self, seq_id: int, write: Callable[[Optional[int], int, int], None],
        *, count: int = 1,
    ) -> None:
        """Prepare data via write(source_or_None, destination, offset), then commit.

        The writer must populate count tokens within this page (default one).
        A non-None source means COW: copy its valid prefix before writing.
        Failed allocations may evict unrelated pages, which remain safely swapped.
        Temporary blocks are reclaimed on failure; no token or COW ref is published.
        """
        if not self._transactional:
            raise RuntimeError("append_prepared requires transactional mode")
        seq = self._get(seq_id)
        offset = seq.num_tokens % self.block_size
        if type(count) is not int or not 1 <= count <= self.block_size - offset:
            raise ValueError("count must be positive and fit in the current logical page")
        new_block = offset == 0
        if not new_block and self.is_swapped(seq_id, len(seq.blocks) - 1):
            # Keep the swapped mapping and its references until BOTH restore
            # and append data succeed, so a failed write can be retried intact.
            self._swap_in(seq_id, len(seq.blocks) - 1, prepare_write=write)
            seq.num_tokens += count
            self._allocator.record_usage(seq.blocks[-1], offset + count)
            return
        old_tail = None if new_block else seq.blocks[-1]
        cow = old_tail is not None and self._allocator.block_ref_count(old_tail) > 1
        allocated = new_block or cow
        if allocated:
            (bid,) = self._allocator.allocate(1)
        else:
            bid = old_tail
        try:
            write(old_tail if cow else None, bid, offset)
        except Exception:
            if allocated:
                self._allocator.free([bid])
            raise
        if new_block:
            seq.blocks.append(bid)
            self._residency[seq_id].append(None)
            self._content_ids[seq_id].append(self._fresh_content_id())
        elif cow:
            self._allocator.commit_cow(old_tail, bid)
            seq.blocks[-1] = bid
            owner = self._owner.get(old_tail)
            if owner is not None and owner[0] == seq_id:
                del self._owner[old_tail]
                self._reown(old_tail)
            self._content_ids[seq_id][-1] = self._fresh_content_id()
        seq.num_tokens += count
        self._allocator.record_usage(bid, offset + count)
        self._owner[bid] = (seq_id, len(seq.blocks) - 1)

    def translate(self, seq_id: int, logical_idx: int) -> tuple[int, int]:
        seq = self._get(seq_id)
        if logical_idx < 0 or logical_idx >= seq.num_tokens:
            raise IndexError(
                f"seq {seq_id} 逻辑索引 {logical_idx} 越界"
                f"（num_tokens={seq.num_tokens}）"
            )
        bs = self._allocator.block_size
        idx = logical_idx // bs
        if self._residency[seq_id][idx] is not None:
            self._swap_in(seq_id, idx)   # 缺页 → 换入
        else:
            # 驻留命中也是真实访问：刷新 LRU 时间，防止热点只读序列
            # 被误判为冷块而换出
            self._allocator.touch(seq.blocks[idx])
        return seq.blocks[idx], logical_idx % bs

    def fork(self, src_seq: int) -> int:
        src = self._get(src_seq)
        alloc = self._allocator

        new_id = self._next_seq_id
        self._next_seq_id += 1
        new_blocks = src.blocks.copy() if src.blocks else []
        self._sequences[new_id] = Sequence(
            seq_id=new_id,
            blocks=new_blocks,
            num_tokens=src.num_tokens,
        )

        src_slots = self._residency[src_seq]
        new_slots: list[Optional[int]] = []
        for i, blk in enumerate(new_blocks):
            slot = src_slots[i]
            if slot is None:
                alloc.fork(blk)                 # 驻留块：物理引用计数 +1
                new_slots.append(None)
            elif slot is _CORRUPT:
                new_slots.append(_CORRUPT)      # 共享内容已损坏：子序列同样拒绝访问
            else:
                alloc.swap_space.add_ref(slot)  # 换出块：共享交换区槽位
                new_slots.append(slot)
        self._residency[new_id] = new_slots
        # 内容身份随共享继承：fork 出的序列与父序列内容相同
        self._content_ids[new_id] = self._content_ids[src_seq].copy()
        return new_id

    def free(self, seq_id: int) -> None:
        seq = self._get(seq_id)
        slots = self._residency.pop(seq_id)
        self._content_ids.pop(seq_id)

        resident: list[tuple[int, int]] = []
        for i, blk in enumerate(seq.blocks):
            if slots[i] is None:
                resident.append((i, blk))
            elif slots[i] is _CORRUPT:
                pass   # 损坏页的数据已随校验失败释放，无槽位可还
            else:
                self._allocator.swap_space.release(slots[i])
                if self._transactional and self.swap_space.slot_ref_count(slots[i]) == 0:
                    self._discard_data(slots[i])

        if resident:
            self._allocator.free([blk for _, blk in resident])

        # 清理属主映射；若块因共享仍存活，把属主过户给其它引用者
        for i, blk in resident:
            if self._owner.get(blk) == (seq_id, i):
                del self._owner[blk]
                if self._allocator._blocks[blk].state == BlockState.ACTIVE:
                    self._reown(blk)

        del self._sequences[seq_id]

    def _reown(self, block_id: int) -> None:
        """block_id 的原属主已释放，但块因共享仍存活：过户给任一现存引用者。"""
        for sid, seq in self._sequences.items():
            slots = self._residency.get(sid)
            if slots is None:
                continue   # 该序列正在 free 流程中，驻留表已弹出
            for idx, blk in enumerate(seq.blocks):
                if blk == block_id and slots[idx] is None:
                    self._owner[block_id] = (sid, idx)
                    return

    def reset(self) -> None:
        super().reset()
        self._residency.clear()
        self._content_ids.clear()
        self._next_content_id = 0
        self._owner.clear()
        self.num_page_faults = 0
        self.num_content_mismatches = 0

    def __repr__(self) -> str:
        return (
            f"SwappingPageTable(num_sequences={self.num_sequences}, "
            f"page_faults={self.num_page_faults}, "
            f"swap_slots={self.swap_space.num_resident_slots}, "
            f"allocator={self._allocator!r})"
        )
