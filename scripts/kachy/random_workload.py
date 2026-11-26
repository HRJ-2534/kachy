from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional
from kachy.page_table import PageTable

__all__ = [
    "Operation",
    "WorkloadGenerator",
    "run_workload",
    "canonical_hash",
    "save_golden",
    "load_golden",
    "GOLDEN_VERSION",
]

GOLDEN_VERSION = 1

@dataclass(frozen=True)
class Operation:
    """一个抽象操作。

    字段:
        kind: "new_sequence" | "append_token" | "fork" | "free" | "translate"
        args: 位置参数元组（类型由 kind 决定）

    设计: 只记录「意图」，不记录「结果」——
          「分配了哪个 block_id」由实现自行决定，正是我们要验证的。
    """
    kind: str
    args: tuple = ()

    def to_dict(self) -> dict:
        return { "kind": self.kind, "args": list(self.args) }

    @classmethod
    def from_dict(cls, d: dict) -> "Operation":
        return cls(kind=d["kind"], args=d["args"])

class WorkloadGenerator:
    """基于固定 seed 的确定性操作序列生成器。

    内部维护「影子状态」（live_seqs / seq_tokens / next_seq_id），
    用来生成有意义的操作（避免持续的无效调用）。

    ⚠️ 影子状态会在 OOM 后与真实执行器漂移 —— 这是设计允许的。
       两个实现看到相同的操作序列，漂移方式也相同，因此差分测试仍成立。

    参数:
        seed:        随机种子（决定一切）
        num_blocks:  目标 allocator 的块数（用于概率调节，不强制）
        block_size:  目标 allocator 的块大小
        max_seq_len: 单序列最大长度上限（防止无界增长）
        p_new/p_append/p_fork/p_free/p_translate:
                     五类操作的采样概率，总和必须为 1.0
    """

    def __init__(
        self,
        seed: int,
        num_blocks: int,
        block_size: int,
        max_seq_len: int = 24,
        p_new: float = 0.15,
        p_append: float = 0.50,
        p_fork: float = 0.10,
        p_free: float = 0.15,
        p_translate: float = 0.10,
    ) -> None:
        total = p_new + p_append + p_fork + p_free + p_translate
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"操作概率之和必须为 1.0，当前为 {total}")

        self.seed = seed
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_seq_len = max_seq_len

        self._rng = random.Random(seed)
        self._p = (p_new, p_append, p_fork, p_free, p_translate)

        # 影子状态
        self._live_seqs: list[int] = []
        self._seq_tokens: dict[int, int] = {}
        self._next_seq_id: int = 0

    def next_operation(self) -> Operation:
        if not self._live_seqs:
            return self._op_new_sequence()

        r = self._rng.random()
        cum = 0.0
        for prob, maker in zip(self._p, (
            self._op_new_sequence,
            self._op_append_token,
            self._op_fork,
            self._op_free,
            self._op_translate,
        )):
            cum += prob
            if r < cum:
                return maker()

        # 浮点误差兜底
        return self._op_translate()

    def take(self, n: int) -> list[Operation]:
        return [self.next_operation() for _ in range(n)]

    def _op_new_sequence(self) -> Operation:
        sid = self._next_seq_id
        self._next_seq_id += 1
        self._live_seqs.append(sid)
        self._seq_tokens[sid] = 0
        return Operation("new_sequence", ())

    def _op_append_token(self) -> Operation:
        sid = self._rng.choice(self._live_seqs)
        if self._seq_tokens[sid] >= self.max_seq_len:
            # 触顶：退化为 translate
            return self._op_translate()
        self._seq_tokens[sid] += 1
        return Operation("append_token", (sid,))

    def _op_fork(self) -> Operation:
        src = self._rng.choice(self._live_seqs)
        new_sid = self._next_seq_id
        self._next_seq_id += 1
        self._live_seqs.append(new_sid)
        self._seq_tokens[new_sid] = self._seq_tokens[src]
        return Operation("fork", (src,))

    def _op_free(self) -> Operation:
        sid = self._rng.choice(self._live_seqs)
        self._live_seqs.remove(sid)
        del self._seq_tokens[sid]
        return Operation("free", (sid,))

    def _op_translate(self) -> Operation:
        sid = self._rng.choice(self._live_seqs)
        n = self._seq_tokens[sid]
        if n == 0:
            return self._op_append_token()
        idx = self._rng.randrange(n)
        return Operation("translate", (sid, idx))

def _dispatch(pt: PageTable, op: Operation) -> Any:
    kind = op.kind
    pt.__getattribute__(kind)(*op.args)

def _to_json(value: Any) -> Any:
    """把返回值编码为 JSON 可序列化、跨语言稳定的形式。"""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        # 后端无浮点返回值，保险起见转字符串
        return repr(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_json(v) for v in value]
    return str(value)

def run_workload(
    pt: PageTable,
    operations: list[Operation],
) -> list[dict]:
    """顺序执行操作，返回每一步的 trace 记录。

    每条记录形如::

        {
            "result": {"kind": "ok"|"error", "value"|"type": ...},
            "hash":   "<snapshot 的 SHA256>",
        }
    """
    trace: list[dict] = []
    for op in operations:
        try:
            value = _dispatch(pt, op)
            result = {"kind": "ok", "value": _to_json(value)}
        except Exception as e:
            result = {"kind": "error", "type": type(e).__name__}

        trace.append({
            "result": result,
            "hash": canonical_hash(pt.snapshot()),
        })
    return trace

def _canonical_json(obj: Any) -> str:
    """稳定的 JSON 序列化：键排序、无空白、ASCII 转义。"""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

def canonical_hash(obj: Any) -> str:
    """对任意嵌套 dict/list 求 SHA256 指纹。

    跨语言约束:
        - JSON 序列化必须 sort_keys=True, separators=(",", ":")
        - 整数不做前导零补全
        - 字符串不做 Unicode 归一化
    Rust 侧使用 serde_json + sha2 完全可以复刻。
    """
    return hashlib.sha256(_canonical_json(obj).encode("ascii")).hexdigest()

def save_golden(
    path: Path,
    params: dict,
    operations: list[Operation],
    trace: list[dict],
) -> None:
    """保存 golden 文件（Rust 侧作为 fixture 消费）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": GOLDEN_VERSION,
        "params": params,
        "operations": [op.to_dict() for op in operations],
        "expected": trace,
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_golden(path: Path) -> dict:
    """加载 golden 文件。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != GOLDEN_VERSION:
        raise ValueError(
            f"Golden 文件版本不匹配: 期望 {GOLDEN_VERSION}，"
            f"实际 {data.get('version')}"
        )
    return data