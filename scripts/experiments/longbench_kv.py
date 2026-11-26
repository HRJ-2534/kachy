"""Real LongBench Qasper text -> native/model KV -> paged multi-step decode.

This is a controlled cache-management experiment, not the LongBench QA score.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import time
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
if __package__:
    from .course_benefits import make_adapter, copy_cache, assert_cache, pool_bytes, sync, OutOfBlocksError
else:
    from course_benefits import make_adapter, copy_cache, assert_cache, pool_bytes, sync, OutOfBlocksError


def prompt_tokens(tokenizer, row, limit):
    """Keep the complete question; truncate only document, head+tail equally."""
    prefix = tokenizer.encode('Read the article and answer the question.\nArticle:\n', add_special_tokens=False)
    context = tokenizer.encode(row['context'], add_special_tokens=False)
    suffix = tokenizer.encode('\nQuestion: ' + row['input'] + '\nAnswer:', add_special_tokens=False)
    budget = limit - len(prefix) - len(suffix)
    if budget < 1:
        raise ValueError('token cap cannot retain the complete question')
    if len(context) <= budget:
        keep = context
    elif budget == 1:
        keep = context[:1]
    else:
        keep = context[:(budget+1)//2] + context[-(budget//2):]
    ids = prefix + keep + suffix
    return ids, dict(original_tokens=len(prefix)+len(context)+len(suffix),
        used_tokens=len(ids), context_tokens_kept=len(keep), truncated=len(keep)<len(context),
        input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())


def run(args):
    if args.output.exists():
        raise ValueError('output already exists')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    dtype = torch.float16 if args.device == 'cuda' else torch.float32
    torch.manual_seed(2026)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
        torch_dtype=dtype, attn_implementation='sdpa').to(args.device).eval()
    if max(args.input_limits)+args.new_tokens > model.config.max_position_embeddings:
        raise ValueError('requested length exceeds model context limit')
    raw = args.data.read_bytes()
    records = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if len(records) < args.samples:
        raise ValueError('not enough dataset records')
    report = dict(dataset='LongBench v1 / Qasper, first records in official order',
        data_sha256=hashlib.sha256(raw).hexdigest(), model=args.model,
        config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        environment=dict(torch=torch.__version__, transformers=transformers.__version__,
            device=args.device, gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='controlled truncated real-text KV budget test; fixed greedy steps ignoring EOS; not official LongBench scores or CUDA OOM', rows=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for index,row in enumerate(records[:args.samples]):
        for limit in args.input_limits:
            ids, meta = prompt_tokens(tokenizer,row,limit)
            prompt = torch.tensor([ids],device=args.device)
            with torch.inference_mode():
                out = model(prompt,use_cache=True)
                initial = copy_cache(out.past_key_values,'cpu')
                first = out.logits[:,-1].argmax(-1,keepdim=True)
                native_tokens = [first.item()]
                expected_logits = []
                cache = out.past_key_values
                token = first
                del out
                for _ in range(args.new_tokens-1):
                    out=model(token,past_key_values=cache,use_cache=True)
                    cache=out.past_key_values
                    expected_logits.append(out.logits[:,-1].float().cpu())
                    token=out.logits[:,-1].argmax(-1,keepdim=True)
                    native_tokens.append(token.item())
                    del out
                del cache
            for swap in (False,True):
                adapter=make_adapter(model.config,args.pool_blocks,args.block_size,args.device,dtype,swap)
                seq=adapter.page_table.new_sequence()
                entry=dict(sample_index=index,sample_id=row['_id'],limit=limit,swap=swap,**meta,
                    native_tokens=native_tokens,native_text=tokenizer.decode(native_tokens),
                    pool_tensor_bytes=pool_bytes(adapter), max_logit_error=0.)
                sync(args.device)
                start=time.perf_counter()
                try:
                    adapter.append_cache(seq,copy_cache(initial,args.device))
                    assert_cache(adapter.export_legacy_cache(seq),initial)
                    generated=[first.item()]
                    token=first
                    with torch.inference_mode():
                        for step in range(args.new_tokens-1):
                            cache=adapter.export_dynamic_cache(seq)
                            out=model(token,past_key_values=cache,use_cache=True)
                            actual=out.logits[:,-1].float().cpu()
                            want=expected_logits[step]
                            entry['max_logit_error']=max(entry['max_logit_error'],(actual-want).abs().max().item())
                            torch.testing.assert_close(actual,want,atol=1e-3,rtol=1e-3)
                            adapter.append_cache(seq,out.past_key_values)
                            token=out.logits[:,-1].argmax(-1,keepdim=True)
                            generated.append(token.item())
                            del cache,out
                    if generated != native_tokens:
                        raise AssertionError('generated tokens differ from native HF')
                    entry.update(status='ok',tokens_match=True,generated_tokens=generated,
                        final_tokens=adapter.page_table.num_tokens_of(seq))
                except OutOfBlocksError:
                    entry.update(status='kv_pool_exhausted',tokens_match=None)
                    cache = out = None
                sync(args.device)
                entry.update(wall_ms=(time.perf_counter()-start)*1000,
                    swap_outs=adapter.page_table.allocator.num_swap_outs,
                    swap_ins=adapter.page_table.allocator.num_swap_ins,
                    bytes_out=adapter.tensor_store.bytes_out,bytes_in=adapter.tensor_store.bytes_in)
                report['rows'].append(entry)
                print(f"sample={index} cap={limit} swap={swap}: {entry['status']}",flush=True)
                del adapter
                gc.collect()
            args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    report['summary']={}
    for swap in (False,True):
        group=[r for r in report['rows'] if r['swap']==swap]
        failures=sum(r['status']=='kv_pool_exhausted' for r in group)
        report['summary']['swap' if swap else 'no_swap']=dict(trials=len(group),
            failures=failures,failure_fraction=failures/len(group),
            completed=sum(r['status']=='ok' for r in group))
    report['complete']=True
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report['summary'],indent=2))
    print(f'Results: {args.output}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--data',type=Path,default=Path('data/longbench/qasper_first8.jsonl'))
    p.add_argument('--samples',type=int,default=8)
    p.add_argument('--input-limits',type=int,nargs='+',default=[512,1024,2048])
    p.add_argument('--new-tokens',type=int,default=8)
    p.add_argument('--pool-blocks',type=int,default=80)
    p.add_argument('--block-size',type=int,default=16)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if min([a.samples,a.new_tokens,a.pool_blocks,a.block_size]+a.input_limits)<1:
        p.error('numeric parameters must be positive')
    run(a)
