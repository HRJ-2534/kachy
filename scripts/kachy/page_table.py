"""KV Cache 分页内存管理 —— 逻辑页表（Python 参考实现）。

对外接口契约（Rust 版必须严格保持一致）:
    PageTable(allocator: BlockAllocator)
    .new_sequence() -> int
    .append_token(seq_id: int) -> None
    .translate(seq_id: int, logical_idx: int) -> tuple[int, int]
    .fork(src_seq: int) -> int
    .free(seq_id: int) -> None

设计原则:
    - PageTable 只做「逻辑 → 物理」的翻译与生命周期调度；
    - 一切物理资源决策（分配/释放/换出）委托给 BlockAllocator；
    - translate() 是纯读操作，不加锁、不修改状态。
"""
from __future__ import annotations

try:
    from warnings import deprecated
except ImportError:  # Python < 3.13：退化为无操作装饰器，语义不变
    def deprecated(reason):
        def deco(fn):
            return fn
        return deco

from dataclasses import dataclass, field

from .block_allocator import BlockAllocator

__all__ = [
    "PageTable",
    "Sequence",
    "SequenceNotFoundError"
]

class SequenceNotFoundError(KeyError):
    """访问的 seq_id 不存在（已释放或从未创建）。"""

@dataclass
class Sequence:
    """一个自回归生成序列的页表项集合。

    字段:
        seq_id:     序列 ID
        blocks:     逻辑块索引 → 物理 block_id（有序）
        num_tokens: 当前已生成的 token 数（= 逻辑地址空间大小）

    不变量:
        len(blocks) == ceil(num_tokens / block_size)
        每个 block_id 在本列表中唯一（COW 分裂后必然不同）
    """

    seq_id: int
    blocks: list[int] = field(default_factory=list)
    num_tokens: int = 0

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

class PageTable:
    """逻辑 token 序列 → 物理 block 的页表管理器。

    使用示例::

        alloc = BlockAllocator(num_blocks=1024, block_size=16)
        pt = PageTable(alloc)

        s0 = pt.new_sequence()
        for _ in range(40):
            pt.append_token(s0)          # 自动扩页（40/16 → 3 块）

        s1 = pt.fork(s0)                 # COW 共享 40 个 token
        pt.append_token(s1)              # 尾块共享 → 触发 COW

        blk, off = pt.translate(s1, 39)  # → (block_id, 15)

        pt.free(s0)
        pt.free(s1)
    """

    def __init__(self, allocator: BlockAllocator) -> None:
        if not isinstance(allocator, BlockAllocator):
            raise TypeError(
                f"allocator 必须是 BlockAllocator，当前为 "
                f"{type(allocator).__name__}"
            )
        self._allocator: BlockAllocator = allocator
        self._sequences: dict[int, Sequence] = {}
        self._next_seq_id: int = 0

    @property
    def allocator(self) -> BlockAllocator:
        return self._allocator

    @property
    def num_sequences(self) -> int:
        return len(self._sequences)

    @property
    def block_size(self) -> int:
        return self._allocator.block_size

    def new_sequence(self) -> int:
        """创建空序列，返回唯一 seq_id（从 0 单调递增）。"""
        sid = self._next_seq_id
        self._next_seq_id += 1
        self._sequences[sid] = Sequence(seq_id=sid)
        return sid

    def append_token(self, seq_id: int) -> None:
        """在序列末尾追加一个 token。（性能优化版）

        优化点:
          1. 缓存 self._allocator 到局部变量（避免属性查找）
          2. 缓存 seq.blocks 到局部变量（避免重复属性查找）
          3. 使用 allocator.ref_count_fast / record_usage_fast 绕开校验
          4. 只在真正需要 COW 时调用 cow_split
        """
        seq = self._get(seq_id)                # 保留 SequenceNotFoundError 语义
        alloc = self._allocator                # 局部缓存
        bs = alloc.block_size
        num = seq.num_tokens
        blocks = seq.blocks                    # 局部缓存

        if num == 0 or num % bs == 0:
            # 缺页：分配新块
            (new_blk,) = alloc.allocate(1)
            blocks.append(new_blk)
            last = new_blk
        else:
            last = blocks[-1]
            # 热路径：直接读 ref_count，绕过 block_ref_count 的边界检查
            if alloc.ref_count_fast(last) > 1:
                last = alloc.cow_split(last)
                blocks[-1] = last

        num += 1
        seq.num_tokens = num
        # 热路径：直接更新分配器元数据
        alloc.record_usage_fast(last, ((num - 1) % bs) + 1)

    @deprecated("旧版append_token，速度慢")
    def append_token_slow(self, seq_id: int) -> None:
        """在序列末尾追加一个 token。

        对应 OS 中的 "写指针前进 + 缺页 + 写保护缺页"：

        1. 若当前是块边界（num_tokens % block_size == 0）→ 缺页，分配新块；
        2. 否则写入尾块 —— 若该块被共享（ref_count > 1）→ COW 分裂；
        3. 递增 num_tokens，并把块内 used_slots 上报给 allocator。

        可能抛出:
            SequenceNotFoundError: seq_id 不存在
            OutOfBlocksError:      分配新块时物理块耗尽且无可换出
        """
        seq = self._get(seq_id)
        bs = self._allocator.block_size
        num = seq.num_tokens

        if num == 0 or num % bs == 0:
            # ---- 缺页：需要新块（首次或跨块边界）----
            (new_blk,) = self._allocator.allocate(1)
            seq.blocks.append(new_blk)
        else:
            # ---- 写入现有尾块：共享则先 COW ----
            last_blk = seq.blocks[-1]
            if self._allocator.block_ref_count(last_blk) > 1:
                new_last = self._allocator.cow_split(last_blk)
                seq.blocks[-1] = new_last

        seq.num_tokens += 1

        # 上报尾块使用量（内部碎片度量依赖它）
        used_in_last = ((seq.num_tokens - 1) % bs) + 1
        self._allocator.record_usage(seq.blocks[-1], used_in_last)

    def translate(self, seq_id: int, logical_idx: int) -> tuple[int, int]:
        """把逻辑 token 索引翻译成 (block_id, offset)。

        纯读操作；越界抛 IndexError。
        """
        seq = self._get(seq_id)
        if logical_idx < 0 or logical_idx >= seq.num_tokens:
            raise IndexError(
                f"seq {seq_id} 逻辑索引 {logical_idx} 越界"
                f"（num_tokens={seq.num_tokens}）"
            )
        bs = self._allocator.block_size
        return seq.blocks[logical_idx // bs], logical_idx % bs

    def fork(self, src_seq: int) -> int:
        """COW 共享前缀：创建新序列，逐块引用计数 +1。（性能优化版）

        优化点:
          1. 不走 new_sequence()，直接构造 Sequence（少一次方法调用）
          2. list.copy() 而非 list()（CPython 内部零拷贝优化）
          3. 缓存 allocator.fork 方法查找
        """
        src = self._get(src_seq)
        new_id = self._next_seq_id
        self._next_seq_id += 1

        # 空序列快路径：不分配新列表
        new_blocks = src.blocks.copy() if src.blocks else []

        self._sequences[new_id] = Sequence(
            seq_id=new_id,
            blocks=new_blocks,
            num_tokens=src.num_tokens,
        )

        fork = self._allocator.fork        # 缓存方法查找
        for blk in new_blocks:
            fork(blk)

        return new_id

    @deprecated("旧版fork，速度慢")
    def fork_slow(self, src_seq: int) -> int:
        """COW 共享前缀：创建新序列，逐块引用计数 +1。

        不复制任何物理数据；真正分裂由 append_token 触发。
        """
        src = self._get(src_seq)
        new_id = self.new_sequence()
        new_seq = self._sequences[new_id]

        # 复制块号列表（浅拷贝：物理块仍是同一批）
        new_seq.blocks = list(src.blocks)
        new_seq.num_tokens = src.num_tokens

        # 每块引用计数 +1
        for blk in new_seq.blocks:
            self._allocator.fork(blk)

        return new_id

    def free(self, seq_id: int) -> None:
        """释放整个序列：逐块递减引用计数，归零的块回到空闲池。"""
        seq = self._get(seq_id)
        if seq.blocks:
            self._allocator.free(seq.blocks)
        del self._sequences[seq_id]

    def _get(self, seq_id: int) -> Sequence:
        try:
            return self._sequences[seq_id]
        except KeyError:
            raise SequenceNotFoundError(f"序列 {seq_id} 不存在") from None

    def num_tokens_of(self, seq_id: int) -> int:
        """查询序列当前 token 数（测试/可视化用）。"""
        return self._get(seq_id).num_tokens

    def blocks_of(self, seq_id: int) -> list[int]:
        """查询序列当前物理块列表（测试/可视化用）。"""
        return list(self._get(seq_id).blocks)

    def snapshot(self) -> dict:
        """可比较的完整状态快照（第 3 周差分测试用）。

        字段顺序、类型必须与 Rust 版严格一致。
        """
        return {
            "next_seq_id": self._next_seq_id,
            "sequences": [
                {
                    "id": sid,
                    "num_tokens": s.num_tokens,
                    "blocks": list(s.blocks),
                }
                for sid, s in sorted(self._sequences.items())
            ],
            "allocator": self._allocator.snapshot(),
        }

    def reset(self) -> None:
        """清空所有序列并复位 allocator（基准测试复用实例时使用）。"""
        self._sequences.clear()
        self._next_seq_id = 0
        self._allocator.reset()

    def __repr__(self) -> str:
        return (
            f"PageTable(num_sequences={self.num_sequences}, "
            f"allocator={self._allocator!r})"
        )