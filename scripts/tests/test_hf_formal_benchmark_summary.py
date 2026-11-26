"""Statistics tests run without PyTorch or a GPU."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'formal', Path(__file__).parents[1] / 'experiments' / 'hf_formal_benchmark.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_oom_is_not_silently_dropped_from_denominator():
    rows = [dict(prompt_tokens=128, mode='native', status='ok', ttft_ms=10),
            dict(prompt_tokens=128, mode='native', status='oom')]
    group = module.summarize(rows)[0]
    assert group['trials'] == 2
    assert group['successes'] == 1
    assert group['oom_fraction'] == .5
    assert group['ttft_ms_median'] == 10


def test_all_oom_has_no_fabricated_latency():
    group = module.summarize([dict(prompt_tokens=512, mode='kachy', status='oom')])[0]
    assert group['ttft_ms_median'] is None
    assert group['oom_fraction'] == 1


def test_groups_do_not_mix_lengths_or_modes():
    rows = [dict(prompt_tokens=n, mode=m, status='ok', ttft_ms=t)
            for n, m, t in [(128, 'native', 1), (128, 'native', 9),
                            (128, 'kachy', 20), (512, 'native', 30)]]
    groups = {(x['prompt_tokens'], x['mode']): x for x in module.summarize(rows)}
    assert len(groups) == 3
    assert groups[128, 'native']['ttft_ms_median'] == 5
