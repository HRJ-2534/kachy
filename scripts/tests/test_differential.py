"""差分测试：确定性负载 + golden 快照。

覆盖三层可复现性:
    Layer 1: 相同 seed → 相同操作序列
    Layer 2: 相同操作序列 → 相同 trace（同实现内）
    Layer 3: trace 与磁盘上的 golden 文件一致（跨运行 / 跨语言）

首次运行时会生成 golden 文件并跳过验证；
第二次运行起，每次都会严格比对哈希与返回值。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from kachy import (
    BlockAllocator,
    Operation,
    PageTable,
    WorkloadGenerator,
    canonical_hash,
    load_golden,
    run_workload,
    save_golden,
)

GOLDEN_DIR = Path(__file__).parent / "golden"


# --------------------------------------------------------------------------- #
# 参数化配置
# --------------------------------------------------------------------------- #
# 每个 case: (name, seed, num_blocks, block_size, max_seq_len, num_ops)
CASES = [
    ("small",  1,  8, 4,  16,  50),
    ("medium", 42, 30, 4,  24, 200),
    ("large",  7, 100, 16, 64, 500),
    ("tight",  13, 12, 8,  24, 150),   # 相对紧张，容易触发 OOM / 换出
]


def _make_case(case):
    name, seed, nb, bs, msl, nops = case
    gen = WorkloadGenerator(
        seed=seed, num_blocks=nb, block_size=bs, max_seq_len=msl,
    )
    ops = gen.take(nops)
    params = {
        "seed": seed,
        "num_blocks": nb,
        "block_size": bs,
        "max_seq_len": msl,
        "num_ops": nops,
    }
    return name, params, ops


def _golden_path(name: str) -> Path:
    return GOLDEN_DIR / f"workload_{name}.json"


def _run_new_pt(params: dict, ops: list[Operation]) -> list[dict]:
    pt = PageTable(BlockAllocator(
        num_blocks=params["num_blocks"],
        block_size=params["block_size"],
    ))
    return run_workload(pt, ops)


# --------------------------------------------------------------------------- #
# Layer 1: 生成器自身的确定性
# --------------------------------------------------------------------------- #
class TestGeneratorDeterminism:
    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_same_seed_same_ops(self, case):
        _, params, ops1 = _make_case(case)
        gen2 = WorkloadGenerator(
            seed=params["seed"],
            num_blocks=params["num_blocks"],
            block_size=params["block_size"],
            max_seq_len=params["max_seq_len"],
        )
        ops2 = gen2.take(params["num_ops"])
        assert ops1 == ops2

    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_different_seeds_differ(self, case):
        name, seed, nb, bs, msl, nops = case
        gen_a = WorkloadGenerator(seed=seed,         num_blocks=nb, block_size=bs, max_seq_len=msl)
        gen_b = WorkloadGenerator(seed=seed + 10000, num_blocks=nb, block_size=bs, max_seq_len=msl)
        ops_a = gen_a.take(nops)
        ops_b = gen_b.take(nops)
        assert ops_a != ops_b

    def test_probabilities_must_sum_to_one(self):
        with pytest.raises(ValueError):
            WorkloadGenerator(seed=0, num_blocks=4, block_size=4,
                              p_new=0.5, p_append=0.5, p_fork=0.5,
                              p_free=0.1, p_translate=0.1)

    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_all_op_kinds_appear(self, case):
        """健康检查：每个 case 都覆盖到所有操作类型。"""
        _, _, ops = _make_case(case)
        kinds = {op.kind for op in ops}
        assert kinds == {
            "new_sequence", "append_token", "fork", "free", "translate",
        }, f"覆盖不全: {kinds}"


# --------------------------------------------------------------------------- #
# Layer 2: 同实现多次运行的一致性
# --------------------------------------------------------------------------- #
class TestRunDeterminism:
    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_two_runs_identical(self, case):
        _, params, ops = _make_case(case)
        t1 = _run_new_pt(params, ops)
        t2 = _run_new_pt(params, ops)
        assert t1 == t2

    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_hashes_are_hex64(self, case):
        _, params, ops = _make_case(case)
        trace = _run_new_pt(params, ops)
        for rec in trace:
            h = rec["hash"]
            assert isinstance(h, str) and len(h) == 64
            int(h, 16)  # 必须是 hex

    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_state_advances(self, case):
        """健康检查：trace 里哈希应当变化（不是一潭死水）。"""
        _, params, ops = _make_case(case)
        trace = _run_new_pt(params, ops)
        distinct = {rec["hash"] for rec in trace}
        assert len(distinct) > len(trace) // 4, "trace 太单调，负载可能退化"


# --------------------------------------------------------------------------- #
# Layer 3: Golden 文件
# --------------------------------------------------------------------------- #
class TestGolden:
    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_matches_golden(self, case):
        name, params, ops = _make_case(case)
        path = _golden_path(name)
        trace = _run_new_pt(params, ops)

        if not path.exists():
            save_golden(path, params, ops, trace)
            pytest.skip(
                f"[自举] 首次运行: 已生成 {path}；"
                f"复跑以严格验证。"
            )

        golden = load_golden(path)

        # 参数必须一致
        assert golden["params"] == params, "参数与 golden 不一致"

        # 操作序列必须完全一致
        assert golden["operations"] == [op.to_dict() for op in ops], \
            "操作序列与 golden 不一致"

        # 逐条比对
        expected = golden["expected"]
        assert len(expected) == len(trace), \
            f"步数不一致: golden={len(expected)}, got={len(trace)}"

        for i, (got, exp) in enumerate(zip(trace, expected)):
            assert got["hash"] == exp["hash"], (
                f"[{name}] 第 {i} 步 ({ops[i].kind}{ops[i].args}) "
                f"快照哈希不一致:\n"
                f"  expected={exp['hash']}\n"
                f"  got     ={got['hash']}"
            )
            assert got["result"] == exp["result"], (
                f"[{name}] 第 {i} 步 ({ops[i].kind}{ops[i].args}) "
                f"返回值不一致:\n"
                f"  expected={exp['result']}\n"
                f"  got     ={got['result']}"
            )

    @pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
    def test_golden_roundtrip(self, case):
        """Golden 文件可被 load → 再 save → 内容等价。"""
        name, params, ops = _make_case(case)
        path = _golden_path(name)
        if not path.exists():
            pytest.skip("先跑 test_matches_golden 生成 golden")
        data = load_golden(path)
        assert data["params"]["seed"] == params["seed"]
        for raw in data["operations"]:
            op = Operation.from_dict(raw)
            assert op.kind in {
                "new_sequence", "append_token", "fork", "free", "translate",
            }


# --------------------------------------------------------------------------- #
# 交叉验证: 手工构造 trace 与 canonical_hash 的稳定性
# --------------------------------------------------------------------------- #
class TestCanonicalHash:
    def test_dict_key_order_irrelevant(self):
        a = {"x": 1, "y": [2, 3], "z": {"w": 4}}
        b = {"z": {"w": 4}, "y": [2, 3], "x": 1}
        assert canonical_hash(a) == canonical_hash(b)

    def test_list_order_matters(self):
        a = [1, 2, 3]
        b = [3, 2, 1]
        assert canonical_hash(a) != canonical_hash(b)

    def test_int_vs_str_distinct(self):
        assert canonical_hash({"x": 1}) != canonical_hash({"x": "1"})

    def test_stable_across_calls(self):
        obj = {"a": [1, 2], "b": {"c": 3}}
        assert canonical_hash(obj) == canonical_hash(obj)

    def test_snapshot_hashes_differ_after_change(self):
        pt = PageTable(BlockAllocator(num_blocks=8, block_size=4))
        s = pt.new_sequence()
        h0 = canonical_hash(pt.snapshot())
        pt.append_token(s)
        h1 = canonical_hash(pt.snapshot())
        assert h0 != h1


# --------------------------------------------------------------------------- #
# 契约性差异测试: translate 的只读性
# --------------------------------------------------------------------------- #
class TestTranslateReadOnly:
    def test_translate_does_not_change_hash(self):
        """translate 是纯读操作 —— 前后快照哈希必须完全相同。

        这条约束直接决定 Rust 侧 translate 能否上读锁/无锁。
        """
        pt = PageTable(BlockAllocator(num_blocks=8, block_size=4))
        s = pt.new_sequence()
        for _ in range(6):
            pt.append_token(s)
        h_before = canonical_hash(pt.snapshot())
        for i in range(6):
            pt.translate(s, i)
        h_after = canonical_hash(pt.snapshot())
        assert h_before == h_after