"""碎片率 / 内存占用对比实验。

文件路径: experiments/fragmentation.py
依赖: kv_cache, experiments.baseline

运行:
    python -m experiments.fragmentation
输出:
    experiments/results/fragmentation.json
    控制台摘要表
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from kachy import PageTable, WorkloadGenerator
from kachy.swap_manager import (
    CpuSwapSpace,
    SwappingBlockAllocator,
    SwappingPageTable,
)

from experiments.baseline import BaselineKVStore
from experiments.common import NoEvictAllocator, replay_mapped

__all__ = ["run_config", "main"]


# --------------------------------------------------------------------------- #
# 轨迹点
# --------------------------------------------------------------------------- #
@dataclass
class TracePoint:
    step: int
    kind: str
    allocated_blocks: int
    fragmentation: float
    utilization: float
    oom_total: int       # 真 OOM（创建/写入路径，累计）
    read_oom_total: int  # 缺页换入 OOM（读取路径，累计）
    skipped_total: int   # 失败请求的从属操作（累计，不计入任何一侧）


def _probe_paginated(pt: PageTable) -> dict:
    a = pt.allocator
    return {
        "allocated_blocks": a.num_active,
        "fragmentation": a.fragmentation_ratio(),
        "utilization": a.utilization(),
    }


def _probe_baseline(store: BaselineKVStore) -> dict:
    return {
        "allocated_blocks": store.allocated_blocks(),
        "fragmentation": store.fragmentation_ratio(),
        "utilization": store.utilization(),
    }


def _run_trace(store, ops, probe) -> tuple[list[TracePoint], dict]:
    """公平重放操作剧本并逐步采样指标。

    重放语义见 experiments.common.replay_mapped：稳定请求标识、
    从属操作记 skipped、非 OOM 异常直接抛出（实验失败）。
    """
    trace: list[TracePoint] = []

    def on_step(i, op, counts):
        m = probe(store)
        trace.append(TracePoint(
            step=i, kind=op.kind,
            allocated_blocks=m["allocated_blocks"],
            fragmentation=m["fragmentation"],
            utilization=m["utilization"],
            oom_total=counts["oom"],
            read_oom_total=counts["read_oom"],
            skipped_total=counts["skipped"],
        ))

    counts = replay_mapped(store, ops, on_step)
    return trace, counts


# --------------------------------------------------------------------------- #
# 单配置实验
# --------------------------------------------------------------------------- #
def run_config(
    name: str,
    seed: int,
    num_blocks: int,
    block_size: int,
    max_seq_len: int,
    num_ops: int,
) -> dict:
    """跑一个配置，返回分页 / 基线的 trace 与汇总指标。"""
    # 1) 用第 3 周的生成器生成同一份操作序列
    gen = WorkloadGenerator(
        seed=seed, num_blocks=num_blocks,
        block_size=block_size, max_seq_len=max_seq_len,
    )
    ops = gen.take(num_ops)

    # 2) 分页，无换出（显式禁用冻结层的静默换出：它会把活跃块回收却不
    #    通知页表，若直接用于实验会得到"零 OOM"的假结果）
    pt = PageTable(NoEvictAllocator(num_blocks=num_blocks, block_size=block_size))
    paginated, pag_errs = _run_trace(pt, ops, lambda _s: _probe_paginated(pt))

    # 3) 分页 + LRU 换出/缺页换入（交换区容量 = 物理块数）
    swap_alloc = SwappingBlockAllocator(
        num_blocks, block_size, CpuSwapSpace(capacity_slots=num_blocks),
    )
    pt_swap = SwappingPageTable(swap_alloc)
    swapped, swap_errs = _run_trace(pt_swap, ops, lambda _s: _probe_paginated(pt_swap))

    # 4) 基线
    base = BaselineKVStore(
        num_blocks=num_blocks, block_size=block_size, max_seq_len=max_seq_len,
    )
    baseline, base_errs = _run_trace(base, ops, _probe_baseline)

    return {
        "name": name,
        "params": {
            "seed": seed, "num_blocks": num_blocks,
            "block_size": block_size, "max_seq_len": max_seq_len,
            "num_ops": num_ops,
        },
        "paginated": _summarize(paginated, pag_errs),
        "paginated_swap": _summarize(swapped, swap_errs),
        "baseline": _summarize(baseline, base_errs),
    }


def _summarize(trace: list[TracePoint], counts: dict) -> dict:
    frag = [t.fragmentation for t in trace if t.allocated_blocks > 0]
    used_blocks = [t.allocated_blocks for t in trace]
    oom = counts["oom"]
    return {
        "steps": [t.step for t in trace],
        "allocated_blocks": used_blocks,
        "fragmentation": [t.fragmentation for t in trace],
        "utilization": [t.utilization for t in trace],
        "oom_total": oom,
        "oom_rate": oom / len(trace) if trace else 0.0,
        "read_oom_total": counts["read_oom"],
        "skipped_total": counts["skipped"],
        "peak_blocks": max(used_blocks) if used_blocks else 0,
        "mean_fragmentation": sum(frag) / len(frag) if frag else 0.0,
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
CONFIGS = [
    # name,     seed, num_blocks, block_size, max_seq_len, num_ops
    ("tight",    1,      64,        4,          16,          400),
    ("medium",   42,     128,       8,          32,          600),
    ("loose",    7,      256,       16,         64,          800),
]


def main() -> dict:
    results = {"configs": []}
    for name, seed, nb, bs, msl, nops in CONFIGS:
        print(f"[fragmentation] 运行 {name}: "
              f"blocks={nb} bs={bs} max_len={msl} ops={nops}")
        results["configs"].append(
            run_config(name, seed, nb, bs, msl, nops)
        )

    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "fragmentation.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8",
    )

    _print_table(results)
    return results


def _print_table(results: dict) -> None:
    print()
    print("=" * 108)
    print(f"{'配置':<10} {'实现':<16} {'峰值块':>8} {'平均碎片率':>12} "
          f"{'真OOM':>8} {'真OOM率':>10} {'缺页OOM':>9} {'跳过':>8}")
    print("-" * 108)
    for cfg in results["configs"]:
        for impl in ("paginated", "paginated_swap", "baseline"):
            s = cfg[impl]
            print(
                f"{cfg['name']:<10} {impl:<16} "
                f"{s['peak_blocks']:>8d} "
                f"{s['mean_fragmentation']:>12.4f} "
                f"{s['oom_total']:>8d} "
                f"{s['oom_rate']:>10.4f} "
                f"{s['read_oom_total']:>9d} "
                f"{s['skipped_total']:>8d}"
            )
        # 内存节省比
        pag_peak = cfg["paginated"]["peak_blocks"]
        bas_peak = cfg["baseline"]["peak_blocks"]
        if bas_peak > 0:
            ratio = pag_peak / bas_peak
            print(f"{'':<10} {'[峰值比]':<16} {ratio:>8.3f} "
                  f"(分页 / 基线，越小越省)")
        print("-" * 108)


if __name__ == "__main__":
    main()