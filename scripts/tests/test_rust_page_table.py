"""Rust PageTable 与 Python 版的差分测试。

策略:
    - 同一 seed 驱动两边执行相同的操作流
    - 每步之后比较 snapshot()（完整嵌套 dict）
    - 使用第 3 周的 WorkloadGenerator 生成确定性负载

未安装 kachy_rs 时整套自动跳过。
"""
from __future__ import annotations

from pathlib import Path

import pytest

kachy_rs = pytest.importorskip(
    "kachy_rs",
    reason="先运行 `cd kachy_rs && maturin develop --release`",
)

from kachy import (
    BlockAllocator as PyBA,
    PageTable as PyPT,
    SequenceNotFoundError as PySeqErr,
)
from kachy_rs import (
    BlockAllocator as RsBA,
    PageTable as RsPT,
    SequenceNotFoundError as RsSeqErr,
)
from kachy.random_workload import (
    Operation,
    WorkloadGenerator,
    run_workload,
)


# --------------------------------------------------------------------------- //
# 构造一对同起点的 (Python, Rust) PageTable
# --------------------------------------------------------------------------- //
def _pair(nb: int, bs: int):
    return PyPT(PyBA(nb, bs)), RsPT(RsBA(nb, bs))


# --------------------------------------------------------------------------- //
# 静态场景
# --------------------------------------------------------------------------- //
class TestStaticParity:
    def test_empty_snapshot(self):
        p, r = _pair(8, 4)
        assert p.snapshot() == r.snapshot()

    def test_new_sequence(self):
        p, r = _pair(8, 4)
        assert p.new_sequence() == r.new_sequence()
        assert p.new_sequence() == r.new_sequence()
        assert p.snapshot() == r.snapshot()

    def test_append_within_block(self):
        p, r = _pair(8, 4)
        s = p.new_sequence()
        r.new_sequence()
        for _ in range(3):
            p.append_token(s)
            r.append_token(s)
        assert p.snapshot() == r.snapshot()

    def test_append_cross_block(self):
        p, r = _pair(8, 4)
        s = p.new_sequence()
        r.new_sequence()
        for _ in range(6):
            p.append_token(s)
            r.append_token(s)
        assert p.snapshot() == r.snapshot()

    def test_translate(self):
        p, r = _pair(8, 4)
        s = p.new_sequence()
        r.new_sequence()
        for _ in range(6):
            p.append_token(s)
            r.append_token(s)
        for i in range(6):
            assert p.translate(s, i) == r.translate(s, i)

    def test_fork_shared_blocks(self):
        p, r = _pair(8, 4)
        s0 = p.new_sequence()
        r.new_sequence()
        for _ in range(5):
            p.append_token(s0)
            r.append_token(s0)

        s1 = p.fork(s0)
        s1r = r.fork(s0)
        assert s1 == s1r
        assert p.blocks_of(s1) == r.blocks_of(s1r)
        assert p.snapshot() == r.snapshot()

    def test_cow_on_write(self):
        p, r = _pair(8, 4)
        s0 = p.new_sequence()
        r.new_sequence()
        for _ in range(3):
            p.append_token(s0)
            r.append_token(s0)

        p.fork(s0)
        r.fork(s0)
        assert p.snapshot() == r.snapshot()

        p.append_token(s0)
        r.append_token(s0)
        assert p.snapshot() == r.snapshot()
        # COW 计数器必须一致
        assert p.allocator.snapshot()["counters"] == r.allocator.snapshot()["counters"]

    def test_free(self):
        p, r = _pair(8, 4)
        s0 = p.new_sequence()
        r.new_sequence()
        for _ in range(3):
            p.append_token(s0)
            r.append_token(s0)
        p.free(s0)
        r.free(s0)
        assert p.snapshot() == r.snapshot()

    def test_oom_parity(self):
        p, r = _pair(1, 4)
        s = p.new_sequence()
        r.new_sequence()
        for _ in range(4):
            p.append_token(s)
            r.append_token(s)
        p.fork(s)
        r.fork(s)

        with pytest.raises(Exception) as pe:
            p.append_token(s)
        with pytest.raises(Exception) as re:
            r.append_token(s)
        assert type(pe.value).__name__ == type(re.value).__name__

    def test_missing_sequence_parity(self):
        p, r = _pair(8, 4)
        with pytest.raises(PySeqErr) as pe:
            p.free(999)
        with pytest.raises(RsSeqErr) as re:
            r.free(999)
        assert type(pe.value).__name__ == type(re.value).__name__


# --------------------------------------------------------------------------- //
# 随机负载差分（复用第 3 周的 WorkloadGenerator）
# --------------------------------------------------------------------------- //
def _run_trace(pt, ops):
    """用 run_workload 生成 trace —— 复用第 3 周的框架。"""
    return run_workload(pt, ops)


CASES = [
    # name,     seed, nb,  bs,  max_len, n_ops
    ("small",    1,   8,   4,   16,      60),
    ("medium",   42,  30,  4,   24,      200),
    ("large",    7,   64,  8,   48,      400),
    ("tight",    13,  12,  4,   16,      120),
]


class TestRandomDifferential:
    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_step_by_step_snapshot_equal(self, case):
        name, seed, nb, bs, msl, nops = case
        gen = WorkloadGenerator(
            seed=seed, num_blocks=nb, block_size=bs, max_seq_len=msl,
        )
        ops = gen.take(nops)

        pt_py = PyPT(PyBA(nb, bs))
        pt_rs = RsPT(RsBA(nb, bs))

        # 逐步比对（不用 run_workload，因为要直接看 snapshot）
        from experiments.fragmentation import dispatch
        for step, op in enumerate(ops):
            try:
                dispatch(pt_py, op)
                ok_p = True
            except Exception:
                ok_p = False
            try:
                dispatch(pt_rs, op)
                ok_r = True
            except Exception:
                ok_r = False

            assert ok_p == ok_r, (
                f"[{name}] step {step} ({op.kind}{op.args}) "
                f"成功/失败不一致: python={ok_p} rust={ok_r}"
            )
            assert pt_py.snapshot() == pt_rs.snapshot(), (
                f"[{name}] step {step} ({op.kind}{op.args}) 快照不一致"
            )

    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_trace_hash_stream_equal(self, case):
        """用第 3 周的 canonical_hash 做更严格的比对（含返回值）。"""
        name, seed, nb, bs, msl, nops = case
        gen = WorkloadGenerator(
            seed=seed, num_blocks=nb, block_size=bs, max_seq_len=msl,
        )
        ops = gen.take(nops)

        t_py = _run_trace(PyPT(PyBA(nb, bs)), ops)
        t_rs = _run_trace(RsPT(RsBA(nb, bs)), ops)

        assert len(t_py) == len(t_rs)
        for i, (a, b) in enumerate(zip(t_py, t_rs)):
            assert a["hash"] == b["hash"], (
                f"[{name}] step {i} ({ops[i].kind}{ops[i].args}) 哈希不同"
            )
            assert a["result"] == b["result"], (
                f"[{name}] step {i} ({ops[i].kind}{ops[i].args}) 返回值不同"
            )


# --------------------------------------------------------------------------- //
# golden 文件交叉验证
# --------------------------------------------------------------------------- //
GOLDEN_DIR = Path(__file__).parent / "golden"


class TestGoldenCrossCheck:
    """用第 3 周的 golden 文件驱动 Rust 实现 —— 最高强度的跨语言验证。"""

    @pytest.mark.parametrize(
        "name", ["small", "medium", "large", "tight"],
    )
    def test_rust_reproduces_golden(self, name):
        path = GOLDEN_DIR / f"workload_{name}.json"
        if not path.exists():
            pytest.skip(f"golden {path} 不存在，先跑 test_differential")
        import json
        data = json.loads(path.read_text(encoding="utf-8"))
        params = data["params"]
        operations = [Operation.from_dict(o) for o in data["operations"]]
        expected = data["expected"]

        pt = RsPT(RsBA(params["num_blocks"], params["block_size"]))
        trace = run_workload(pt, operations)

        assert len(trace) == len(expected)
        for i, (got, exp) in enumerate(zip(trace, expected)):
            assert got["hash"] == exp["hash"], (
                f"[rust vs golden/{name}] step {i} "
                f"({operations[i].kind}{operations[i].args}) 哈希不同"
            )
            assert got["result"] == exp["result"]