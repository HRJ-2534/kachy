"""End-to-end checks for the course experiments, including actual model probes."""
from types import SimpleNamespace
import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers')
from experiments.course_benefits import run


def test_real_kv_benefits_and_fixed_budget_failures():
    args = SimpleNamespace(seed=17, device='cpu', model=None, block_size=16,
        prefix=31, suffix=17, requests=3, budget_blocks=8,
        pressure_blocks=4, lengths=[32, 80], trials=1, fragment_max=1024)
    r = run(args)
    assert r['sharing']['shared']['cow_copies'] == 2
    assert r['sharing']['shared']['pool_tensor_bytes'] < r['sharing']['independent']['pool_tensor_bytes']
    assert r['capacity']['shared']['allocated_pool_bytes'] == r['capacity']['independent']['allocated_pool_bytes']
    assert r['capacity']['shared']['accepted_sequences'] > r['capacity']['independent']['accepted_sequences']
    assert r['fragmentation']['kv_exact']
    rows = {(x['length'], x['swap']): x for x in r['pressure']}
    assert rows[32, False]['completed'] == rows[32, True]['completed'] == 1
    assert rows[80, False]['pool_allocation_failures'] == 1
    assert rows[80, True]['completed'] == 1
    assert rows[80, True]['bytes_in'] > 0
    assert rows[80, False]['bytes_in'] == 0
    assert all(x['kv_exact'] and x['greedy_match'] for x in r['correctness'])
