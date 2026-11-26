"""实验公共组件。

文件路径: experiments/common.py

提供：
    - NoEvictAllocator:   分页但禁用换出（池满即 OOM）的诚实对照组
    - OOM_ERROR_TYPES:    真「内存耗尽」异常类型
    - replay_mapped:      按稳定请求标识公平重放操作剧本
"""
from __future__ import annotations

from typing import Callable, Optional

from kachy.block_allocator import BlockAllocator, OutOfBlocksError
from kachy.swap_manager import SwapSpaceFullError

from experiments.baseline import BaselineOOMError

__all__ = ["NoEvictAllocator", "OOM_ERROR_TYPES", "replay_mapped"]


class NoEvictAllocator(BlockAllocator):
    """分页但禁用换出：池满即 OOM。

    冻结层 BlockAllocator.allocate 内置的静默换出不通知页表（数据丢失
    语义），若直接用于实验会掩盖真实容量差异，故实验中的「分页无换出」
    一律使用本子类。
    """

    def steal_for_eviction(self, now: float):
        return None


# 真「内存耗尽」异常；其它异常一律不捕获（内部 bug 必须让实验失败，
# 而不是被悄悄归类为"漂移"）。
OOM_ERROR_TYPES = (OutOfBlocksError, BaselineOOMError, SwapSpaceFullError)


def replay_mapped(
    store,
    ops,
    on_step: Optional[Callable[[int, object, dict], None]] = None,
) -> dict:
    """按稳定请求标识重放操作剧本，保证各实现处理同一逻辑工作量。

    规则：
        - 剧本中的 seq_id 是**稳定请求标识**（rid）；每个实现维护自己的
          rid → 实际 sid 映射（rid 按 new_sequence / fork 的发放序编号）；
        - 目标请求此前创建/派生失败（rid 无映射）的后续操作记为
          skipped——它们是失败请求的从属操作，不计入任何一侧的收益或错误；
        - translate **保留请求原意**：索引超出该实现中序列的实际长度
          （依赖此前失败的 append）时整操作记 skipped——绝不把读请求改写到
          另一个 token 上再计作成功；
        - translate 缺页换入失败（OutOfBlocksError 等）是读取路径上的
          内存耗尽，单独计入 read_oom，不混入创建/写入路径的 oom；
        - 除上述 OOM_ERROR_TYPES 外**任何异常直接抛出，实验失败**。

    返回 {"oom": int, "read_oom": int, "skipped": int}。
    """
    rid_map: dict[int, Optional[int]] = {}
    next_rid = 0   # 单调递增：free 会移除映射，不能用 len(rid_map) 分配
    counts = {"oom": 0, "read_oom": 0, "skipped": 0}

    for i, op in enumerate(ops):
        kind, args = op.kind, op.args
        if kind == "new_sequence":
            rid = next_rid
            next_rid += 1
            try:
                rid_map[rid] = store.new_sequence()
            except OOM_ERROR_TYPES:
                rid_map[rid] = None
                counts["oom"] += 1
        elif kind == "fork":
            rid = next_rid
            next_rid += 1
            src = rid_map.get(args[0])
            if src is None:
                rid_map[rid] = None
                counts["skipped"] += 1
            else:
                try:
                    rid_map[rid] = store.fork(src)
                except OOM_ERROR_TYPES:
                    rid_map[rid] = None
                    counts["oom"] += 1
        elif kind == "append_token":
            sid = rid_map.get(args[0])
            if sid is None:
                counts["skipped"] += 1
            else:
                try:
                    store.append_token(sid)
                except OOM_ERROR_TYPES:
                    counts["oom"] += 1
        elif kind == "free":
            sid = rid_map.pop(args[0], None)
            if sid is None:
                counts["skipped"] += 1
            else:
                store.free(sid)
        elif kind == "translate":
            sid = rid_map.get(args[0])
            if sid is None:
                counts["skipped"] += 1
            elif args[1] >= store.num_tokens_of(sid):
                counts["skipped"] += 1   # 依赖此前失败的 append，不改写读位置
            else:
                try:
                    store.translate(sid, args[1])
                except OOM_ERROR_TYPES:
                    counts["read_oom"] += 1   # 缺页换入失败：读取路径的 OOM
        else:
            raise ValueError(f"未知操作: {kind!r}")

        if on_step is not None:
            on_step(i, op, counts)

    return counts
