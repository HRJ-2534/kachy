"""Isolated HF-native vs Kachy reconstruction benchmark, not paged attention.

Run on the GPU host with a local model directory. Every measured request has
its own process; weights are loaded once, then an identical warmup request is
discarded before resetting peak counters. Model loading is not timed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row['prompt_tokens'], row['mode'])
        groups.setdefault(key, []).append(row)
    result = []
    for (length, mode), group in groups.items():
        ok = [r for r in group if r['status'] == 'ok']
        entry = dict(prompt_tokens=length, mode=mode, trials=len(group),
                     successes=len(ok), oom_trials=sum(r['status'] == 'oom' for r in group))
        for key in ('ttft_ms', 'decode_tokens_per_s', 'total_tokens_per_s',
                    'peak_allocated_mib', 'peak_reserved_mib', 'swap_outs', 'swap_ins'):
            values = [r[key] for r in ok if r.get(key) is not None]
            entry[key + '_median'] = statistics.median(values) if values else None
        entry['oom_fraction'] = entry['oom_trials'] / len(group)
        result.append(entry)
    return result


def worker(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kachy import HFKVCacheAdapter

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    # Fixed, exact-length synthetic text-derived token input; no benchmark dataset claim.
    unit = tokenizer.encode('Explain how operating systems manage memory. ', add_special_tokens=False)
    if not unit:
        raise ValueError('Tokenizer produced empty input')
    ids = (unit * ((args.length + len(unit) - 1) // len(unit)))[:args.length]
    input_ids = torch.tensor([ids], device='cuda')
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=dtype,
        attn_implementation=args.attention,
    ).to('cuda').eval()
    limit = getattr(model.config, 'max_position_embeddings', None)
    if limit is not None and args.length + args.new_tokens > limit:
        raise ValueError(f'request exceeds model context limit {limit}')
    meta = dict(gpu=torch.cuda.get_device_name(0),
                gpu_total_mib=torch.cuda.get_device_properties(0).total_memory / 2**20,
                torch=torch.__version__, transformers=transformers.__version__,
                cuda=torch.version.cuda, python=platform.python_version(),
                input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                model_config=model.config.to_dict())

    def request():
        torch.cuda.synchronize()
        start = time.perf_counter()
        adapter = None
        if args.mode == 'kachy':
            # Include pool allocation in per-request TTFT and memory peaks.
            adapter = HFKVCacheAdapter.for_model_config(
                model.config, num_blocks=args.num_blocks, block_size=args.block_size,
                device='cuda', dtype=dtype)
            seq = adapter.page_table.new_sequence()
        with torch.inference_mode():
            output = model(input_ids, use_cache=True)
            cache = output.past_key_values
            if adapter:
                adapter.append_cache(seq, cache)
            token = output.logits[:, -1].argmax(-1, keepdim=True)
            generated = [token.item()]
            if adapter:
                dynamic = hasattr(cache, 'to_legacy_cache')
                del cache
            del output
            torch.cuda.synchronize()
            first = time.perf_counter()
            for _ in range(args.new_tokens - 1):
                if adapter:
                    cache = (adapter.export_dynamic_cache(seq) if dynamic
                             else adapter.export_legacy_cache(seq))
                output = model(token, past_key_values=cache, use_cache=True)
                cache = output.past_key_values
                if adapter:
                    adapter.append_cache(seq, cache)
                token = output.logits[:, -1].argmax(-1, keepdim=True)
                generated.append(token.item())
                if adapter:
                    del cache
                del output
        torch.cuda.synchronize()
        end = time.perf_counter()
        result = dict(status='ok', generated_token_ids=generated,
                      ttft_ms=(first-start)*1000, total_ms=(end-start)*1000,
                      decode_tokens_per_s=((args.new_tokens-1)/(end-first)
                                           if args.new_tokens > 1 else None),
                      total_tokens_per_s=args.new_tokens/(end-start),
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      swap_outs=0, swap_ins=0, bytes_out=0, bytes_in=0)
        if adapter:
            a = adapter.page_table.allocator
            result.update(swap_outs=a.num_swap_outs, swap_ins=a.num_swap_ins,
                          bytes_out=adapter.tensor_store.bytes_out,
                          bytes_in=adapter.tensor_store.bytes_in)
        return result

    phase = 'warmup'
    try:
        request()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()/2**20
        torch.cuda.reset_peak_memory_stats()
        phase = 'measurement'
        result = request()
        result['pre_request_allocated_mib'] = base
        result['peak_increment_mib'] = result['peak_allocated_mib'] - base
    except torch.cuda.OutOfMemoryError as exc:
        result = dict(status='oom', phase=phase, error=str(exc))
    result.update(meta)
    Path(args.worker_output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, help='local model directory')
    p.add_argument('--lengths', nargs='+', type=positive, default=[128, 512, 1024])
    p.add_argument('--new-tokens', type=positive, default=32)
    p.add_argument('--repeats', type=positive, default=3)
    p.add_argument('--block-size', type=positive, default=16)
    p.add_argument('--num-blocks', type=positive, default=128)
    p.add_argument('--dtype', choices=['float16', 'bfloat16', 'float32'], default='float16')
    p.add_argument('--attention', choices=['eager', 'sdpa'], default='sdpa')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--output', type=Path, default=Path('artifacts/formal_hf'))
    p.add_argument('--mode', choices=['native', 'kachy'], help=argparse.SUPPRESS)
    p.add_argument('--length', type=positive, help=argparse.SUPPRESS)
    p.add_argument('--worker-output', help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker_output:
        worker(args)
        return
    if not Path(args.model).is_dir():
        p.error('--model must be an existing local directory')
    # Never overwrite previous runs or accept stale worker output.
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True)
    config = vars(args).copy()
    config['output'] = str(args.output)
    report = dict(config=config, code_commit=git.stdout.strip(),
                  working_tree_status=dirty.stdout, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='single-request native HF versus contiguous-cache reconstruction; not PagedAttention',
                  input='repeated text-derived tokens; exact configured length; fixed number of greedy steps, EOS not stopping',
                  rows=rows, comparisons=[])

    def save():
        report['summary'] = summarize(rows)
        dest = args.output/'report.json'
        temp = dest.with_suffix('.tmp')
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(dest)

    for length in args.lengths:
        for repeat in range(args.repeats):
            pair = {}
            # Alternate order to limit systematic order bias.
            for mode in (['native', 'kachy'] if repeat % 2 == 0 else ['kachy', 'native']):
                stem = f'L{length}_r{repeat}_{mode}'
                target = (args.output/(stem+'.json')).resolve()
                command = [sys.executable, str(Path(__file__).resolve()), '--model', args.model,
                           '--length', str(length), '--mode', mode, '--worker-output', str(target),
                           '--new-tokens', str(args.new_tokens), '--num-blocks', str(args.num_blocks),
                           '--block-size', str(args.block_size), '--dtype', args.dtype,
                           '--attention', args.attention, '--seed', str(args.seed)]
                print(f'Running {stem}', flush=True)
                with (args.output/(stem+'.log')).open('w', encoding='utf-8') as log:
                    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if completed.returncode != 0 or not target.exists():
                    save()
                    raise RuntimeError(f'{stem}: execution error, see log; not classified as OOM')
                row = json.loads(target.read_text(encoding='utf-8'))
                row.update(prompt_tokens=length, mode=mode, repeat=repeat)
                rows.append(row)
                pair[mode] = row
                save()
                print(f'  {row["status"]}', flush=True)
            if all(r['status'] == 'ok' for r in pair.values()):
                same = pair['native']['generated_token_ids'] == pair['kachy']['generated_token_ids']
                assert pair['native']['input_sha256'] == pair['kachy']['input_sha256']
                report['comparisons'].append(dict(prompt_tokens=length, repeat=repeat, tokens_match=same))
                save()
                if not same:
                    raise RuntimeError('Greedy outputs differ: inspect correctness before interpreting performance')
    print(f'Completed. Results: {args.output / "report.json"}')


if __name__ == '__main__':
    main()
