"""换出/换入（页面置换闭环）收益与代价实验。

文件路径: experiments/swap_experiment.py
依赖: kachy.swap_manager, experiments.baseline

对比三档实现（同一份确定性操作剧本）：
    - paginated_noswap: 分页 + 无换出（冻结层 BlockAllocator，池满即 OOM）
    - paginated_swap:   分页 + LRU 换出/缺页换入（SwappingPageTable）
    - baseline:         朴素连续分配基线（无分页、无共享、无换出）

负载特征: 显存池刻意调小（制造压力），translate 偏向最近活跃的序列
（局部性）——验证 LRU 换出冷块、缺页换入热块的收益与 stall 代价。

运行:
    python -m experiments.swap_experiment
输出:
    experiments/results/swap.json
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from kachy import Operation, PageTable
from kachy.swap_manager import (
    CpuSwapSpace,
    SwappingBlockAllocator,
    SwappingPageTable,
)

from experiments.baseline import BaselineKVStore
from experiments.common import NoEvictAllocator, replay_mapped

__all__ = ["gen_locality_ops", "run_config", "main"]

# 模拟代价模型：每个 append/translate 操作对应的 GPU 计算时间（秒），
# 用于把 swap 搬运耗时折算成 stall 占比。50μs ≈ 一个 decode step 量级。
ASSUMED_COMPUTE_PER_OP_S = 50e-6


def gen_locality_ops(
    seed: int,
    num_ops: int,
    max_seq_len: int,
    p_new: float = 0.15,
    p_append: float = 0.55,
    p_translate: float = 0.24,
    p_free: float = 0.06,
) -> list[Operation]:
    """生成带局部性的操作剧本（只记意图，三档实现各自重放）。

    translate 以 70% 概率命中最近 3 个活跃序列之一（热），30% 随机（冷）。
    操作中的 seq_id 是**稳定请求标识**：重放由 experiments.common.
    replay_mapped 完成（每实现维护自己的 rid→sid 映射），因此剧本
    在任何实现上失败都不会污染后续操作的语义。
    """
    rng = random.Random(seed)
    ops: list[Operation] = []
    live: list[int] = []
    recent: list[int] = []   # 最近活跃序列（最多 3 个）
    next_id = 0
    tokens: dict[int, int] = {}

    def touch(sid: int) -> None:
        if sid in recent:
            recent.remove(sid)
        recent.append(sid)
        del recent[:-3]

    for _ in range(num_ops):
        if not live:
            ops.append(Operation("new_sequence", ()))
            live.append(next_id)
            tokens[next_id] = 0
            touch(next_id)
            next_id += 1
            continue
        r = rng.random()
        if r < p_new:
            ops.append(Operation("new_sequence", ()))
            live.append(next_id)
            tokens[next_id] = 0
            touch(next_id)
            next_id += 1
        elif r < p_new + p_append:
            sid = rng.choice(live)
            if tokens[sid] >= max_seq_len:
                continue
            tokens[sid] += 1
            touch(sid)
            ops.append(Operation("append_token", (sid,)))
        elif r < p_new + p_append + p_translate:
            pool = recent if (recent and rng.random() < 0.7) else live
            sid = rng.choice(pool)
            if tokens[sid] == 0:
                continue
            touch(sid)
            ops.append(Operation("translate", (sid, rng.randrange(tokens[sid]))))
        else:
            sid = live.pop(rng.randrange(len(live)))
            if sid in recent:
                recent.remove(sid)
            del tokens[sid]
            ops.append(Operation("free", (sid,)))
    return ops


def run_config(
    name: str,
    seed: int,
    num_blocks: int,
    block_size: int,
    max_seq_len: int,
    num_ops: int,
    swap_capacity_ratio: float = 2.0,
) -> dict:
    ops = gen_locality_ops(seed, num_ops, max_seq_len)

    def _run(store) -> dict:
        """稳定请求标识重放；非 OOM 异常会直接让实验失败。"""
        counts = replay_mapped(store, ops)
        return {
            "real_oom": counts["oom"],
            "real_oom_rate": counts["oom"] / len(ops) if ops else 0.0,
            "read_oom": counts["read_oom"],
            "read_oom_rate": counts["read_oom"] / len(ops) if ops else 0.0,
            "skipped": counts["skipped"],
        }

    # 1) 分页，无换出（显式禁用静默换出，池满即 OOM）
    pt_plain = PageTable(NoEvictAllocator(num_blocks, block_size))
    r_noswap = _run(pt_plain)

    # 2) 分页 + 换出/换入（交换区容量 = ratio × 物理块数）
    swap = CpuSwapSpace(capacity_slots=int(num_blocks * swap_capacity_ratio))
    alloc = SwappingBlockAllocator(num_blocks, block_size, swap)
    pt_swap = SwappingPageTable(alloc)
    r_swap = _run(pt_swap)
    stall = pt_swap.swap_stall_seconds()
    total_compute = num_ops * ASSUMED_COMPUTE_PER_OP_S
    r_swap.update({
        "swap_outs": alloc.num_swap_outs,
        "swap_ins": alloc.num_swap_ins,
        "page_faults": pt_swap.page_fault_count(),
        "content_mismatches": pt_swap.content_mismatch_count(),
        "bytes_out": swap.bytes_out,
        "bytes_in": swap.bytes_in,
        "stall_seconds": stall,
        "stall_ratio": stall / (stall + total_compute),
    })

    # 3) 朴素基线
    base = BaselineKVStore(num_blocks, block_size, max_seq_len)
    r_base = _run(base)

    return {
        "name": name,
        "params": {
            "seed": seed, "num_blocks": num_blocks, "block_size": block_size,
            "max_seq_len": max_seq_len, "num_ops": num_ops,
            "swap_capacity_ratio": swap_capacity_ratio,
        },
        "paginated_noswap": r_noswap,
        "paginated_swap": r_swap,
        "baseline": r_base,
    }


CONFIGS = [
    # name,      seed, num_blocks, block_size, max_seq_len, num_ops
    ("tight",      3,      16,        4,          24,          800),
    ("medium",    11,      32,        8,          48,         1500),
]


def main() -> dict:
    results = {"configs": []}
    for name, seed, nb, bs, msl, nops in CONFIGS:
        print(f"[swap] 运行 {name}: blocks={nb} bs={bs} max_len={msl} ops={nops}")
        results["configs"].append(run_config(name, seed, nb, bs, msl, nops))

    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "swap.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    _print_table(results)
    return results


def _print_table(results: dict) -> None:
    print()
    print("=" * 118)
    print(f"{'配置':<10} {'实现':<18} {'真OOM率':>10} {'缺页OOM':>10} {'跳过操作':>10} "
          f"{'换出':>8} {'换入':>8} {'缺页':>8} {'stall占比*':>12}")
    print("-" * 118)
    for cfg in results["configs"]:
        for impl in ("paginated_noswap", "paginated_swap", "baseline"):
            s = cfg[impl]
            print(
                f"{cfg['name']:<10} {impl:<18} {s['real_oom_rate']:>10.4f} "
                f"{s['read_oom']:>10d} "
                f"{s['skipped']:>10d} "
                f"{s.get('swap_outs', 0):>8d} {s.get('swap_ins', 0):>8d} "
                f"{s.get('page_faults', 0):>8d} "
                f"{s.get('stall_ratio', 0.0):>12.4f}"
            )
        print("-" * 118)
    print("* stall 占比为模型估算：带宽 16GB/s × 每操作 50μs 假定计算时间；")
    print("  「缺页OOM」= 读取时缺页换入失败（读取路径的内存耗尽，单独统计）；")
    print("  「跳过操作」= 失败请求的从属操作（含依赖失败 append 的越界读——")
    print("  读取位置保持请求原意，绝不改写；稳定请求标识重放，不构成状态漂移）；")
    print("  非 OOM 异常不会被吞掉，会直接使实验失败。")


if __name__ == "__main__":
    main()
