"""Three mechanism-focused experiments using actual model-produced KV tensors.

CPU defaults to a tiny random Qwen2 (offline smoke only). --model selects local
pretrained weights. Fixed KV-pool exhaustion is NOT a CUDA allocation OOM.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import platform

import torch
import transformers
from transformers import AutoModelForCausalLM, DynamicCache, Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kachy import HFKVCacheAdapter, OutOfBlocksError, SwappingBlockAllocator, TorchKVBlockStore, TensorSwappingPageTable
from kachy.hf_cache_adapter import hf_cache_geometry


class NoSwapAllocator(SwappingBlockAllocator):
    """Controlled ablation: identical allocator with eviction disabled."""
    def steal_for_eviction(self, now):
        return None


def legacy(cache):
    return cache.to_legacy_cache() if hasattr(cache, 'to_legacy_cache') else cache


def copy_cache(cache, device):
    return tuple(tuple(t.detach().to(device, copy=True) for t in layer) for layer in legacy(cache))


def make_adapter(config, blocks, size, device, dtype, swap=False):
    layers, heads, dim = hf_cache_geometry(config)
    alloc = (SwappingBlockAllocator if swap else NoSwapAllocator)(blocks, size)
    store = TorchKVBlockStore(blocks, size, layers, heads, dim, dtype=dtype, device=device)
    return HFKVCacheAdapter(TensorSwappingPageTable(alloc, store))


def pool_bytes(adapter):
    s = adapter.tensor_store
    return (s.key_blocks.numel() + s.value_blocks.numel()) * s.key_blocks.element_size()


def assert_cache(actual, expected):
    for a, b in zip(actual, expected):
        for x, y in zip(a, b):
            if not torch.equal(x.cpu(), y.cpu()):
                raise AssertionError('KV contents differ')


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    dtype = torch.float16 if args.device == 'cuda' else torch.float32
    if args.model:
        model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                    torch_dtype=dtype, attn_implementation='sdpa').to(args.device).eval()
    else:
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=32,
            intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=8192,
            attention_dropout=0.)).to(device=args.device, dtype=dtype).eval()
    size = args.block_size
    limit = model.config.max_position_embeddings
    if max(args.lengths + [args.prefix + args.suffix]) + 1 > limit:
        raise ValueError('workload exceeds model context length')
    vocab = model.config.vocab_size
    def ids(length, salt=0):
        return ((torch.arange(length, device=args.device) + salt) % (vocab - 3) + 3)[None]
    def prefill(length, salt=0):
        with torch.inference_mode():
            out = model(ids(length, salt), use_cache=True)
        return copy_cache(out.past_key_values, 'cpu')
    def next_logits(cache):
        with torch.inference_mode():
            out = model(ids(1, 19), past_key_values=DynamicCache.from_legacy_cache(
                copy_cache(cache, args.device)), use_cache=True)
        return out.logits[:, -1].float().cpu()
    checks = []
    def verify(adapter, seq, expected, label):
        sync(args.device)
        before = torch.cuda.memory_allocated() if args.device == 'cuda' else None
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        actual = adapter.export_legacy_cache(seq)
        assert_cache(actual, expected)
        got = next_logits(actual)
        peak = torch.cuda.max_memory_allocated() if args.device == 'cuda' else None
        del actual
        want = next_logits(expected)
        error = (got - want).abs().max().item()
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
        matched = bool(torch.equal(got.argmax(-1), want.argmax(-1)))
        if not matched:
            raise AssertionError('greedy output differs')
        checks.append(dict(label=label, kv_exact=True, max_logit_error=error,
                           greedy_match=matched, export_and_probe_peak_bytes=peak,
                           pre_export_allocated_bytes=before))

    prefix = prefill(args.prefix)
    print('[1/3] Shared prefix + COW: generating model KV and checking branches', flush=True)
    branches = []
    for i in range(args.requests):
        with torch.inference_mode():
            out = model(ids(args.suffix, 31 + i), past_key_values=DynamicCache.from_legacy_cache(
                copy_cache(prefix, args.device)), use_cache=True)
        branches.append(copy_cache(out.past_key_values, 'cpu'))
        del out
    full_pages = math.ceil((args.prefix + args.suffix) / size)
    shared_pages = args.prefix // size + args.requests * math.ceil((args.prefix % size + args.suffix) / size)
    sharing = {}
    for mode in ('independent', 'shared'):
        blocks = args.requests * full_pages if mode == 'independent' else shared_pages
        adapter = make_adapter(model.config, blocks, size, args.device, dtype)
        table = adapter.page_table
        if mode == 'shared':
            parent = table.new_sequence()
            adapter.append_cache(parent, copy_cache(prefix, args.device))
            seqs = [table.fork(parent) for _ in branches]
            table.free(parent)
        else:
            seqs = [table.new_sequence() for _ in branches]
        sync(args.device)
        start = time.perf_counter()
        for i, (seq, cache) in enumerate(zip(seqs, branches)):
            adapter.append_cache(seq, copy_cache(cache, args.device))
            verify(adapter, seq, cache, f'{mode}_{i}')
        # Re-check early siblings AFTER all COW writes, to detect corruption.
        for seq, cache in zip(seqs, branches):
            assert_cache(adapter.export_legacy_cache(seq), cache)
        sync(args.device)
        sharing[mode] = dict(active_blocks=table.allocator.num_active,
            pool_tensor_bytes=pool_bytes(adapter), cow_copies=table.allocator.num_cow_copies,
            validation_wall_ms=(time.perf_counter()-start)*1000)
        del adapter, table
        gc.collect()
    sharing['pool_reduction_fraction'] = 1 - sharing['shared']['pool_tensor_bytes'] / sharing['independent']['pool_tensor_bytes']
    # Capacity test uses IDENTICAL pools, keeps successful sequences alive and
    # attempts actual writes until allocation fails. Parent is included overhead.
    capacities = {}
    for mode in ('independent', 'shared'):
        adapter = make_adapter(model.config, args.budget_blocks, size, args.device, dtype)
        table = adapter.page_table
        parent = None
        if mode == 'shared':
            parent = table.new_sequence()
            adapter.append_cache(parent, copy_cache(prefix, args.device))
        accepted = 0
        while True:
            seq = table.fork(parent) if parent is not None else table.new_sequence()
            try:
                cache = branches[accepted % len(branches)]
                adapter.append_cache(seq, copy_cache(cache, args.device))
                assert_cache(adapter.export_legacy_cache(seq), cache)
                accepted += 1
            except OutOfBlocksError:
                table.free(seq)
                break
        capacities[mode] = dict(accepted_sequences=accepted, allocated_pool_bytes=pool_bytes(adapter),
                               active_blocks=table.allocator.num_active)
        del adapter, table
        gc.collect()
    capacities['ratio'] = capacities['shared']['accepted_sequences'] / max(1, capacities['independent']['accepted_sequences'])

    # Same real model KV, same observed lengths; baseline reserves declared max.
    print('[2/3] Variable lengths: reserved storage versus demand paging', flush=True)
    lengths = [33, 65, 97, 129, 161, 193, 225, 257]
    max_length = 1024
    if args.fragment_max < max(lengths):
        raise ValueError('fragment-max must cover the workload')
    max_length = args.fragment_max
    raw = prefill(max(lengths), 7)
    baseline_blocks = len(lengths) * math.ceil(max_length / size)
    paged_blocks = sum(math.ceil(n / size) for n in lengths)
    # Materialize baseline reservations to establish real backing tensor sizes.
    L, H, D = hf_cache_geometry(model.config)
    baseline_store = TorchKVBlockStore(baseline_blocks, size, L, H, D, dtype=dtype, device=args.device)
    for i, length in enumerate(lengths):
        for start in range(0, length, size):
            end = min(start + size, length)
            k = torch.stack([layer[0][0, :, start:end].to(args.device) for layer in raw])
            v = torch.stack([layer[1][0, :, start:end].to(args.device) for layer in raw])
            baseline_store.write_span(i * math.ceil(max_length / size) + start // size, 0, k, v)
            got_k, got_v = baseline_store.read_prefix(i * math.ceil(max_length / size) + start // size, end-start)
            if not torch.equal(got_k, k) or not torch.equal(got_v, v):
                raise AssertionError('reservation baseline lost KV data')
    baseline_bytes = (baseline_store.key_blocks.numel() + baseline_store.value_blocks.numel()) * baseline_store.key_blocks.element_size()
    del baseline_store
    adapter = make_adapter(model.config, paged_blocks, size, args.device, dtype)
    for length in lengths:
        seq = adapter.page_table.new_sequence()
        cache = tuple(tuple(t[:, :, :length] for t in layer) for layer in raw)
        adapter.append_cache(seq, copy_cache(cache, args.device))
        assert_cache(adapter.export_legacy_cache(seq), cache)
    fragmentation = dict(lengths=lengths, declared_max_length=max_length,
        baseline='per-request maximum-length reservation (not HF DynamicCache)',
        reserved_blocks=baseline_blocks, paged_active_blocks=adapter.page_table.allocator.num_active,
        reserved_pool_bytes=baseline_bytes, paged_pool_bytes=pool_bytes(adapter),
        reserved_fragmentation=1-sum(lengths)/(baseline_blocks*size),
        paged_fragmentation=1-sum(lengths)/(paged_blocks*size),
        reserved_effective_utilization=sum(lengths)/(baseline_blocks*size),
        paged_effective_utilization=sum(lengths)/(paged_blocks*size), kv_exact=True)
    del adapter
    gc.collect()

    pressure = []
    print('[3/3] Fixed KV pool: swap disabled/enabled, restoring and checking model output', flush=True)
    for length in args.lengths:
        expected = prefill(length, 11)
        for swap in (False, True):
            adapter = make_adapter(model.config, args.pressure_blocks, size, args.device, dtype, swap)
            table = adapter.page_table
            completed = failed = 0
            sync(args.device)
            start = time.perf_counter()
            for trial in range(args.trials):
                seq = table.new_sequence()
                try:
                    adapter.append_cache(seq, copy_cache(expected, args.device))
                    verify(adapter, seq, expected, f'pressure_{length}_{swap}_{trial}')
                    completed += 1
                except OutOfBlocksError:
                    failed += 1
                finally:
                    table.free(seq)
            sync(args.device)
            pressure.append(dict(length=length, swap=swap, trials=args.trials,
                completed=completed, pool_allocation_failures=failed,
                pool_failure_fraction=failed/args.trials,
                wall_ms=(time.perf_counter()-start)*1000,
                pool_tensor_bytes=pool_bytes(adapter), swap_outs=table.allocator.num_swap_outs,
                swap_ins=table.allocator.num_swap_ins, bytes_out=adapter.tensor_store.bytes_out,
                bytes_in=adapter.tensor_store.bytes_in))
            del adapter, table
            gc.collect()
    return dict(model_config=model.config.to_dict(), dtype=str(dtype), sharing=sharing, capacity=capacities, fragmentation=fragmentation,
                pressure=pressure, correctness=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', help='local pretrained HF model path; otherwise random tiny Qwen2')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--prefix', type=int, default=255)
    p.add_argument('--suffix', type=int, default=17)
    p.add_argument('--requests', type=int, default=8)
    p.add_argument('--block-size', type=int, default=16)
    p.add_argument('--budget-blocks', type=int, default=64)
    p.add_argument('--pressure-blocks', type=int, default=32)
    p.add_argument('--lengths', type=int, nargs='+', default=[256, 512, 768, 1024])
    p.add_argument('--fragment-max', type=int, default=1024)
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    for name in ('prefix', 'suffix', 'requests', 'block_size', 'budget_blocks', 'pressure_blocks', 'trials'):
        if getattr(args, name) < 1:
            p.error(f'{name} must be positive')
    if any(n < 1 for n in args.lengths):
        p.error('lengths must be positive')
    if args.budget_blocks <= math.ceil(args.prefix / args.block_size):
        p.error('budget must hold the shared prefix and at least one extra page')
    if args.budget_blocks < math.ceil((args.prefix + args.suffix) / args.block_size):
        p.error('capacity budget must hold at least one independent sequence')
    if args.output.exists():
        p.error('output already exists; choose a new path')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; no CPU fallback')
    print('Running model KV sharing, fragmentation and pressure experiments...', flush=True)
    report = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        environment=dict(torch=torch.__version__, transformers=transformers.__version__,
            python=platform.python_version(), cuda=torch.version.cuda, device=args.device,
            gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None),
        model_source='local pretrained weights' if args.model else 'random tiny Qwen2; offline smoke only',
        scope='KV management benefits; not native HF throughput, service concurrency or CUDA OOM',
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        working_tree=subprocess.check_output(['git', 'diff', '--stat'], text=True),
        accounting='Pool tensor bytes only; model, source KV, reconstructed cache and attention workspace are excluded. Probe CUDA peaks are reported separately; not a whole-process memory cap.')
    report.update(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('sharing', 'capacity', 'fragmentation', 'pressure')}, indent=2), flush=True)
    print(f'Results: {args.output}', flush=True)


if __name__ == '__main__':
    main()
