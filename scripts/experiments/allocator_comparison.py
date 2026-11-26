"""分配策略对比 + 单卡并发序列数实验。

文件路径: experiments/allocator_comparison.py
依赖: kachy.alloc_strategies, kachy.swap_manager, experiments.baseline

两部分：
A. 分配策略对比：同一确定性负载（混合单块与多块连续分配）分别驱动
   LIFO 空闲池（冻结层）/ 伙伴系统 / 位图，对比外部碎片率、
   因外部碎片导致的被迫换出次数、分配/释放延迟。

B. 并发序列数：固定物理块数，逐步增加并发序列供给（目标长度呈几何
   分布，多数序列远短于上限），记录三种实现（基线 / 分页 /
   分页+换出）在零 OOM 前提下能同时容纳的最大序列数 —— 对应任务书
   「单卡并发序列数提升」指标。

运行:
    python -m experiments.allocator_comparison
输出:
    experiments/results/allocator_comparison.json
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from kachy import PageTable
from kachy.alloc_strategies import BitmapAllocator, BuddyAllocator
from kachy.block_allocator import OutOfBlocksError
from kachy.swap_manager import (
    CpuSwapSpace,
    SwappingBlockAllocator,
    SwappingPageTable,
)

from experiments.baseline import BaselineKVStore
from experiments.common import OOM_ERROR_TYPES, NoEvictAllocator

__all__ = ["run_strategy_comparison", "run_concurrency", "main"]


# --------------------------------------------------------------------------- #
# A. 分配策略对比
# --------------------------------------------------------------------------- #
def run_strategy_comparison(
    seed: int = 5,
    num_blocks: int = 64,
    block_size: int = 8,
    num_ops: int = 2000,
) -> dict:
    """混合负载：allocate(n) 中 n ∈ {1×60%, 2×20%, 4×15%, 8×5%}，free 随机。"""

    def gen_ops() -> list[tuple]:
        rng = random.Random(seed)
        ops: list[tuple] = []
        live = 0                     # 活跃分配数（只跟踪数量与选择索引）
        sizes = [1] * 12 + [2] * 4 + [4] * 3 + [8] * 1
        for _ in range(num_ops):
            if live == 0 or rng.random() < 0.55:
                ops.append(("alloc", rng.choice(sizes)))
                live += 1
            else:
                ops.append(("free", rng.randrange(live)))
                live -= 1
        return ops

    ops = gen_ops()
    # 全部禁用换出：本实验度量的是空闲空间管理本身；
    # 换出会把活跃分配的块静默回收，污染外部碎片与 OOM 指标。
    class _NoEvictBuddy(BuddyAllocator):
        def steal_for_eviction(self, now: float):
            return None

    class _NoEvictBitmap(BitmapAllocator):
        def steal_for_eviction(self, now: float):
            return None

    strategies = {
        "lifo": lambda: NoEvictAllocator(num_blocks, block_size),
        "buddy": lambda: _NoEvictBuddy(num_blocks, block_size),
        "bitmap": lambda: _NoEvictBitmap(num_blocks, block_size),
    }
    results = {}
    for name, make in strategies.items():
        alloc = make()
        live: list[list[int]] = []
        oom = 0
        alloc_ns = 0
        free_ns = 0
        n_alloc = 0
        n_free = 0
        for op in ops:
            if op[0] == "alloc":
                t0 = time.perf_counter_ns()
                try:
                    ids = alloc.allocate(op[1])
                except OutOfBlocksError:
                    oom += 1
                else:
                    live.append(ids)
                alloc_ns += time.perf_counter_ns() - t0
                n_alloc += 1
            elif live:
                ids = live.pop(op[1] % len(live))
                t0 = time.perf_counter_ns()
                alloc.free(ids)
                free_ns += time.perf_counter_ns() - t0
                n_free += 1
        ext_frag = (
            alloc.external_fragmentation()
            if hasattr(alloc, "external_fragmentation") else None
        )
        results[name] = {
            "oom_total": oom,
            "ext_frag_failures": getattr(alloc, "num_ext_frag_failures", 0),
            "final_external_fragmentation": ext_frag,
            "final_utilization": alloc.utilization(),
            "mean_alloc_us": alloc_ns / max(n_alloc, 1) / 1000,
            "mean_free_us": free_ns / max(n_free, 1) / 1000,
            "live_allocations": len(live),
        }
    return {
        "params": {"seed": seed, "num_blocks": num_blocks,
                   "block_size": block_size, "num_ops": num_ops},
        "strategies": results,
    }


# --------------------------------------------------------------------------- #
# B. 仿真可容纳序列数
# --------------------------------------------------------------------------- #
def _target_lengths(seed: int, n: int, max_seq_len: int) -> list[int]:
    """几何分布的目标长度：多数序列远短于上限（真实负载特征）。"""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        # p=0.25 的几何分布截断到 [1, max_seq_len]
        length = 1
        while length < max_seq_len and rng.random() > 0.25:
            length += 1
        out.append(length)
    return out


def _try_concurrency(store, targets: list[int]) -> bool:
    """创建 len(targets) 个序列、轮转喂 token 直到全部达标，再逐 token
    验证所有历史内容仍可正确访问。

    只捕获真 OOM（容量上限的正常信号）；内容损坏（SwapContentError）
    与任何其它内部异常**不捕获**，直接让实验失败。

    口径说明：这是**仿真可容纳序列数**——验证的是内存管理层的容量与
    映射正确性（含换出/换入后的可访问性与内容校验），不包含真实
    注意力计算。
    """
    sids = []
    try:
        for _ in targets:
            sids.append(store.new_sequence())
        remaining = list(targets)
        while any(r > 0 for r in remaining):
            for i, sid in enumerate(sids):
                if remaining[i] > 0:
                    store.append_token(sid)
                    remaining[i] -= 1
        # 内容可访问性验证：逐 token translate，换出场景会触发缺页换入；
        # 换入时 SwappingPageTable 自动做内容指纹校验，失配即抛
        # SwapContentError（不捕获，实验失败）
        for sid in sids:
            for idx in range(store.num_tokens_of(sid)):
                store.translate(sid, idx)
        return True
    except OOM_ERROR_TYPES:
        return False


def _max_concurrent(make_store, seed: int, max_seq_len: int,
                    hi: int = 512) -> int:
    """二分查找零失败的精确上限（要求容量随 N 单调，对本负载成立）。"""
    def ok(n: int) -> bool:
        return _try_concurrency(
            make_store(), _target_lengths(seed, n, max_seq_len),
        )

    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def run_concurrency(
    seed: int = 17,
    num_blocks: int = 128,
    block_size: int = 8,
    max_seq_len: int = 32,
    swap_capacity_ratio: float = 1.0,
) -> dict:
    impls = {
        "baseline": lambda: BaselineKVStore(num_blocks, block_size, max_seq_len),
        "paginated": lambda: PageTable(NoEvictAllocator(num_blocks, block_size)),
        "paginated_swap": lambda: SwappingPageTable(SwappingBlockAllocator(
            num_blocks, block_size,
            CpuSwapSpace(capacity_slots=int(num_blocks * swap_capacity_ratio)),
        )),
    }

    results = {}
    for name, make in impls.items():
        best = _max_concurrent(make, seed, max_seq_len)
        results[name] = {"max_concurrent_sequences": best}
        print(f"[concurrency] {name:<16} 仿真可容纳序列数 = {best}")

    base = results["baseline"]["max_concurrent_sequences"]
    for name in results:
        results[name]["vs_baseline"] = (
            results[name]["max_concurrent_sequences"] / base if base else None
        )
    return {
        "params": {"seed": seed, "num_blocks": num_blocks,
                   "block_size": block_size, "max_seq_len": max_seq_len,
                   "swap_capacity_ratio": swap_capacity_ratio},
        "impls": results,
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> dict:
    print("[alloc] 分配策略对比（混合单块/多块连续分配）")
    strat = run_strategy_comparison()
    print()
    print("[alloc] 并发序列数实验")
    conc = run_concurrency()

    results = {"strategy_comparison": strat, "concurrency": conc}
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "allocator_comparison.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8",
    )

    print()
    print("=" * 88)
    print(f"{'策略':<10} {'OOM':>6} {'碎片换出':>10} {'外部碎片率':>12} "
          f"{'分配μs':>10} {'释放μs':>10}")
    print("-" * 88)
    for name, s in strat["strategies"].items():
        ef = f"{s['final_external_fragmentation']:.4f}" \
            if s["final_external_fragmentation"] is not None else "n/a"
        print(f"{name:<10} {s['oom_total']:>6d} {s['ext_frag_failures']:>10d} "
              f"{ef:>12} {s['mean_alloc_us']:>10.2f} {s['mean_free_us']:>10.2f}")
    print("-" * 88)
    return results


if __name__ == "__main__":
    main()
