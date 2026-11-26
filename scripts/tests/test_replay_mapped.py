"""replay_mapped 公平重放语义测试。

守护三条评测口径（评审驱动）：
    - rid 是稳定请求标识：free 后编号不复用，失败请求的从属操作记 skipped；
    - translate 保留请求原意：越界读记 skipped，绝不改写读位置后计成功；
    - 读取路径的缺页 OOM 单独计 read_oom；非 OOM 内部异常直接抛出。
"""
from __future__ import annotations

import pytest

from kachy import Operation
from kachy.block_allocator import OutOfBlocksError

from experiments.common import replay_mapped


class _StubStore:
    """最小 stub：精确控制创建上限、记录真实发生的读取位置。"""

    def __init__(self, max_creations: int = 1 << 30) -> None:
        self.creations_left = max_creations
        self.tokens: dict[int, int] = {}
        self.next_sid = 0
        self.reads: list[tuple[int, int]] = []
        self.translate_error: Exception | None = None

    def _create(self) -> int:
        if self.creations_left <= 0:
            raise OutOfBlocksError("stub: 容量耗尽")
        self.creations_left -= 1
        sid = self.next_sid
        self.next_sid += 1
        return sid

    def new_sequence(self) -> int:
        sid = self._create()
        self.tokens[sid] = 0
        return sid

    def fork(self, src: int) -> int:
        sid = self._create()
        self.tokens[sid] = self.tokens[src]
        return sid

    def append_token(self, sid: int) -> None:
        self.tokens[sid] += 1

    def free(self, sid: int) -> None:
        del self.tokens[sid]

    def num_tokens_of(self, sid: int) -> int:
        return self.tokens[sid]

    def translate(self, sid: int, idx: int) -> tuple[int, int]:
        if self.translate_error is not None:
            raise self.translate_error
        assert 0 <= idx < self.tokens[sid]
        self.reads.append((sid, idx))
        return (0, idx)


class TestStableRequestIds:
    def test_failed_creation_dependents_are_skipped(self):
        store = _StubStore(max_creations=1)
        ops = [
            Operation("new_sequence", ()),    # rid 0 成功
            Operation("append_token", (0,)),
            Operation("new_sequence", ()),    # rid 1 创建失败（OOM）
            Operation("append_token", (1,)),  # 从属操作 → skipped
            Operation("translate", (1, 0)),   # 从属操作 → skipped
            Operation("fork", (1,)),          # 源请求不存在 → skipped（rid 2 = None）
        ]
        counts = replay_mapped(store, ops)
        assert counts == {"oom": 1, "read_oom": 0, "skipped": 3}

    def test_rid_stable_across_free(self):
        """free 释放映射后，新请求的 rid 不复用旧编号（单调递增）。"""
        store = _StubStore()
        ops = [
            Operation("new_sequence", ()),    # rid 0
            Operation("append_token", (0,)),
            Operation("free", (0,)),
            Operation("new_sequence", ()),    # rid 1（不得复用 0）
            Operation("append_token", (1,)),
            Operation("translate", (1, 0)),   # 必须命中第二个序列
        ]
        counts = replay_mapped(store, ops)
        assert counts == {"oom": 0, "read_oom": 0, "skipped": 0}
        assert store.reads == [(1, 0)]


class TestTranslateKeepsIntent:
    def test_out_of_range_read_is_skipped_not_rewritten(self):
        """读 token 5 但序列只有 1 个 token（依赖失败的 append）：
        整操作记 skipped，不得改读 token 0 再计作成功。"""
        store = _StubStore()
        ops = [
            Operation("new_sequence", ()),
            Operation("append_token", (0,)),
            Operation("translate", (0, 5)),
        ]
        counts = replay_mapped(store, ops)
        assert counts == {"oom": 0, "read_oom": 0, "skipped": 1}
        assert store.reads == []   # translate 根本没有发生

    def test_valid_read_hits_exact_requested_index(self):
        store = _StubStore()
        ops = [
            Operation("new_sequence", ()),
            Operation("append_token", (0,)),
            Operation("append_token", (0,)),
            Operation("append_token", (0,)),
            Operation("translate", (0, 2)),
        ]
        counts = replay_mapped(store, ops)
        assert counts == {"oom": 0, "read_oom": 0, "skipped": 0}
        assert store.reads == [(0, 2)]


class TestReadPathOom:
    def test_translate_oom_counted_separately(self):
        """缺页换入失败 = 读取路径的内存耗尽，计 read_oom，实验不中断。"""
        store = _StubStore()
        store.translate_error = OutOfBlocksError("换入失败")
        ops = [
            Operation("new_sequence", ()),
            Operation("append_token", (0,)),
            Operation("translate", (0, 0)),
            Operation("translate", (0, 0)),   # 可继续重放
        ]
        counts = replay_mapped(store, ops)
        assert counts == {"oom": 0, "read_oom": 2, "skipped": 0}

    def test_internal_error_fails_experiment(self):
        """非 OOM 异常（内部 bug）不得被吞掉：直接抛出，实验失败。"""
        store = _StubStore()
        store.translate_error = KeyError("内部 bug")
        ops = [
            Operation("new_sequence", ()),
            Operation("append_token", (0,)),
            Operation("translate", (0, 0)),
        ]
        with pytest.raises(KeyError):
            replay_mapped(store, ops)
