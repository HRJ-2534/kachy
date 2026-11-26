"""Rust BlockAllocator 与 Python 版的差分测试。

策略:
    - 同参数构造两个 allocator
    - 执行同样的操作序列
    - 每步之后比较 snapshot()（完整 dict）
    - 随机测试用固定种子

未安装 kachy_rs 时整套自动跳过。
"""
from __future__ import annotations

import random

import pytest

_kachy_rs = pytest.importorskip(
    "kachy_rs", reason="未构建 Rust 模块，先运行 `cd kachy_rs && maturin develop --release`",
)

from kachy import (
    BlockAllocator as PyBA,
    InvalidBlockError as PyInvalid,
    OutOfBlocksError as PyOOM,
)
from kachy_rs import (
    BlockAllocator as RsBA,
    InvalidBlockError as RsInvalid,
    OutOfBlocksError as RsOOM,
)


# --------------------------------------------------------------------------- #
# 静态场景
# --------------------------------------------------------------------------- #
class TestSnapshotParity:
    def test_init(self):
        assert PyBA(8, 4).snapshot() == RsBA(8, 4).snapshot()

    def test_invalid_init(self):
        with pytest.raises(ValueError):
            PyBA(0, 4)
        with pytest.raises(ValueError):
            RsBA(0, 4)

    def test_after_allocate(self):
        p, r = PyBA(8, 4), RsBA(8, 4)
        ids_p = p.allocate(3)
        ids_r = r.allocate(3)
        assert ids_p == ids_r, "分配顺序必须一致（栈式 LIFO）"
        assert p.snapshot() == r.snapshot()

    def test_after_free(self):
        p, r = PyBA(8, 4), RsBA(8, 4)
        ids_p = p.allocate(3)
        ids_r = r.allocate(3)
        p.free(ids_p)
        r.free(ids_r)
        assert p.snapshot() == r.snapshot()

    def test_after_fork(self):
        p, r = PyBA(8, 4), RsBA(8, 4)
        (bp,) = p.allocate(1)
        (br,) = r.allocate(1)
        assert p.fork(bp) == r.fork(br)
        assert p.snapshot() == r.snapshot()

    def test_after_cow_split(self):
        p, r = PyBA(8, 4), RsBA(8, 4)
        (bp,) = p.allocate(1)
        (br,) = r.allocate(1)
        p.fork(bp)
        r.fork(br)
        assert p.cow_split(bp) == r.cow_split(br)
        assert p.snapshot() == r.snapshot()

    def test_after_record_usage(self):
        p, r = PyBA(4, 8), RsBA(4, 8)
        (bp,) = p.allocate(1)
        (br,) = r.allocate(1)
        p.record_usage(bp, 3)
        r.record_usage(br, 3)
        assert p.snapshot() == r.snapshot()
        assert p.fragmentation_ratio() == pytest.approx(r.fragmentation_ratio())

    def test_after_eviction(self):
        p, r = PyBA(2, 4), RsBA(2, 4)
        p.allocate(2)
        r.allocate(2)
        assert p.steal_for_eviction(0.0) == r.steal_for_eviction(0.0)
        assert p.snapshot() == r.snapshot()

    def test_num_free_num_active_props(self):
        p, r = PyBA(8, 4), RsBA(8, 4)
        p.allocate(2)
        r.allocate(2)
        assert p.num_free == r.num_free
        assert p.num_active == r.num_active


# --------------------------------------------------------------------------- #
# 异常名一致性
# --------------------------------------------------------------------------- #
class TestExceptionParity:
    def test_oom_name(self):
        p, r = PyBA(1, 4), RsBA(1, 4)
        p.allocate(1)
        r.allocate(1)
        p.fork(0)
        r.fork(0)

        with pytest.raises(PyOOM) as pe:
            p.allocate(1)
        with pytest.raises(RsOOM) as re:
            r.allocate(1)

        assert type(pe.value).__name__ == type(re.value).__name__

    def test_double_free_name(self):
        p, r = PyBA(4, 4), RsBA(4, 4)
        (bp,) = p.allocate(1)
        (br,) = r.allocate(1)
        p.free([bp])
        r.free([br])

        with pytest.raises(PyInvalid) as pe:
            p.free([bp])
        with pytest.raises(RsInvalid) as re:
            r.free([br])

        assert type(pe.value).__name__ == type(re.value).__name__


# --------------------------------------------------------------------------- #
# 随机负载差分（固定种子）
# --------------------------------------------------------------------------- #
def _run_random(impl_cls, seed: int, n_blocks: int, bs: int, n_ops: int) -> list[dict]:
    """执行 n_ops 步随机操作，每步后记录 snapshot。"""
    rng = random.Random(seed)
    alloc = impl_cls(n_blocks, bs)
    live: list[int] = []
    snapshots: list[dict] = [alloc.snapshot()]

    for _ in range(n_ops):
        r = rng.random()
        try:
            if not live or r < 0.40:
                k = rng.randint(1, 3)
                got = alloc.allocate(k)
                if isinstance(got, list):
                    live.extend(got)
            elif r < 0.60:
                b = rng.choice(live)
                alloc.fork(b)
            elif r < 0.75:
                b = rng.choice(live)
                alloc.cow_split(b)
            elif r < 0.90:
                b = rng.choice(live)
                alloc.free([b])
                if b in live:
                    live.remove(b)
            else:
                alloc.steal_for_eviction(0.0)
        except Exception:
            # 两个实现都应该在相同点抛异常，这里静默继续；
            # 若行为不同，snapshot 会在下一步炸出来
            pass

        snapshots.append(alloc.snapshot())

    return snapshots


RANDOM_SEEDS = [1, 7, 42, 123, 2025]


class TestRandomDifferential:
    @pytest.mark.parametrize("seed", RANDOM_SEEDS)
    def test_snapshot_stream_identical(self, seed):
        p_snaps = _run_random(PyBA, seed, n_blocks=16, bs=4, n_ops=200)
        r_snaps = _run_random(RsBA, seed, n_blocks=16, bs=4, n_ops=200)
        assert len(p_snaps) == len(r_snaps)

        for step, (ps, rs) in enumerate(zip(p_snaps, r_snaps)):
            assert ps == rs, (
                f"seed={seed} 第 {step} 步快照不一致:\n"
                f"  python={ps}\n"
                f"  rust  ={rs}"
            )

    @pytest.mark.parametrize("seed", RANDOM_SEEDS)
    def test_different_block_sizes(self, seed):
        """不同 block_size 下行为仍然一致。"""
        for bs in (1, 4, 16):
            p = _run_random(PyBA, seed, n_blocks=16, bs=bs, n_ops=100)
            r = _run_random(RsBA, seed, n_blocks=16, bs=bs, n_ops=100)
            assert p == r, f"seed={seed} bs={bs} 不一致"