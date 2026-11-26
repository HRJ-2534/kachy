"""Keep cohorts alive and round-robin decode with independent/shared/swapped KV.

Measures completed live sequences under one KV budget, not batched throughput.
All successful KV stays allocated until the cohort finishes. Failures are kept
in the denominator. Native references are prepared outside the measurement.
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
    from .course_benefits import make_adapter, copy_cache, pool_bytes, sync, OutOfBlocksError
else:
    from course_benefits import make_adapter, copy_cache, pool_bytes, sync, OutOfBlocksError


def build_references(model, tokenizer, context, prefix_length, count, steps, device):
    prefix_ids = tokenizer.encode('Article:\n'+context, add_special_tokens=False)[:prefix_length]
    if len(prefix_ids) != prefix_length:
        raise ValueError('article too short for requested prefix')
    questions = ['Summarize the main contribution.', 'Describe the proposed method.',
        'What problem does the article address?', 'What evidence supports the conclusions?',
        'Explain the limitations.', 'Describe the experimental setup.',
        'What is the main finding?', 'Explain the motivation.']
    references=[]
    with torch.inference_mode():
        out=model(torch.tensor([prefix_ids],device=device),use_cache=True)
        prefix=copy_cache(out.past_key_values,'cpu')
        del out
        for i in range(count):
            # Explicit controlled same-document questions, not original Qasper QA.
            suffix='\nQuestion: '+questions[i % len(questions)]+f' Response {i+1}: '
            tail=tokenizer.encode(suffix,add_special_tokens=False)
            if len(prefix_ids)+len(tail)+steps>model.config.max_position_embeddings:
                raise ValueError('request exceeds model context limit')
            out=model(torch.tensor([tail],device=device),past_key_values=DynamicCache.from_legacy_cache(
                copy_cache(prefix,device)),use_cache=True)
            cache=out.past_key_values
            initial=copy_cache(cache,'cpu')
            token=out.logits[:,-1].argmax(-1,keepdim=True)
            tokens=[token.item()]
            logits=[]
            del out
            for _ in range(steps-1):
                out=model(token,past_key_values=cache,use_cache=True)
                cache=out.past_key_values
                logits.append(out.logits[:,-1].float().cpu())
                token=out.logits[:,-1].argmax(-1,keepdim=True)
                tokens.append(token.item())
                del out
            del cache
            references.append(dict(initial=initial,tokens=tokens,logits=logits,
                prompt_length=len(prefix_ids)+len(tail),question=suffix,
                input_sha256=hashlib.sha256(json.dumps(prefix_ids+tail).encode()).hexdigest()))
    return prefix,references


def cohort(model, config, prefix, refs, *, blocks, block_size, device, dtype, mode, steps):
    adapter=make_adapter(config,blocks,block_size,device,dtype,swap=mode=='shared_swap')
    table=adapter.page_table
    records=[dict(request=i,status='pending',tokens=[],max_logit_error=0.,
        prompt_tokens=ref['prompt_length'],input_sha256=ref['input_sha256']) for i,ref in enumerate(refs)]
    live={}
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start=time.perf_counter()
    parent=None
    if mode!='independent':
        parent=table.new_sequence()
        adapter.append_cache(parent,copy_cache(prefix,device))
    # Fork all children first; release the unused parent, counting COW faithfully.
    seqs=[table.fork(parent) if parent is not None else table.new_sequence() for _ in refs]
    if parent is not None:
        table.free(parent)
    for i,(seq,ref) in enumerate(zip(seqs,refs)):
        try:
            adapter.append_cache(seq,copy_cache(ref['initial'],device))
            live[i]=seq
            records[i].update(status='running',tokens=[ref['tokens'][0]])
        except OutOfBlocksError:
            records[i]['status']='admission_pool_exhausted'
            table.free(seq)
    live_per_round=[len(live)]
    trace=[]
    with torch.inference_mode():
        for step in range(steps-1):
            for i in list(live):
                seq=live[i]
                cache=out=None
                try:
                    cache=adapter.export_dynamic_cache(seq)
                    token=torch.tensor([[records[i]['tokens'][-1]]],device=device)
                    out=model(token,past_key_values=cache,use_cache=True)
                    got=out.logits[:,-1].float().cpu()
                    want=refs[i]['logits'][step]
                    error=(got-want).abs().max().item()
                    records[i]['max_logit_error']=max(records[i]['max_logit_error'],error)
                    torch.testing.assert_close(got,want,atol=1e-3,rtol=1e-3)
                    next_token=out.logits[:,-1].argmax(-1).item()
                    if next_token!=refs[i]['tokens'][step+1]:
                        raise AssertionError(f'request {i}, step {step}: generated token differs')
                    adapter.append_cache(seq,out.past_key_values)
                    records[i]['tokens'].append(next_token)
                    trace.append(dict(round=step+1,request=i,generated=len(records[i]['tokens'])))
                except OutOfBlocksError:
                    records[i]['status']='decode_pool_exhausted'
                    table.free(seq)
                    del live[i]
                finally:
                    del cache,out
            live_per_round.append(len(live))
    for i,seq in live.items():
        assert records[i]['tokens']==refs[i]['tokens']
        records[i].update(status='ok',tokens_match=True,final_cache_tokens=table.num_tokens_of(seq))
    sync(device)
    result=dict(mode=mode,requested=len(refs),completed=len(live),
        all_completed=len(live)==len(refs),live_per_round=live_per_round,
        pool_tensor_bytes=pool_bytes(adapter),active_blocks=table.allocator.num_active,
        cow_copies=table.allocator.num_cow_copies,swap_outs=table.allocator.num_swap_outs,
        swap_ins=table.allocator.num_swap_ins,bytes_out=adapter.tensor_store.bytes_out,
        bytes_in=adapter.tensor_store.bytes_in,validation_wall_ms=(time.perf_counter()-start)*1000,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
        records=records,schedule_trace=trace)
    # Deliberately free completed requests only after every round has finished.
    for seq in live.values():
        table.free(seq)
    return result


def run(args):
    if args.output.exists():
        raise ValueError('output already exists')
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.manual_seed(2026)
    dtype=torch.float16 if args.device=='cuda' else torch.float32
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
        torch_dtype=dtype,attn_implementation='sdpa').to(args.device).eval()
    data=args.data.read_bytes()
    row=json.loads(data.decode().splitlines()[0])
    prefix,refs=build_references(model,tokenizer,row['context'],args.prefix,
        max(args.counts),args.new_tokens,args.device)
    report=dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        environment=dict(torch=torch.__version__,transformers=transformers.__version__,device=args.device,
            gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None),
        sample_id=row['_id'],data_sha256=hashlib.sha256(data).hexdigest(),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        workload='same real Qasper article prefix with constructed questions; fixed greedy steps ignoring EOS',
        scope='round-robin live sequences, not batched parallel throughput; fixed KV budget, not whole-device OOM',
        references=[{k:v for k,v in ref.items() if k not in ('initial','logits')} for ref in refs],rows=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for count in args.counts:
        for mode in ('independent','shared','shared_swap'):
            result=cohort(model,model.config,prefix,refs[:count],blocks=args.pool_blocks,
                block_size=args.block_size,device=args.device,dtype=dtype,mode=mode,steps=args.new_tokens)
            report['rows'].append(result)
            print(f"{mode}: {result['completed']}/{count} sequences completed {args.new_tokens} tokens",flush=True)
            args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
            gc.collect()
    report['complete']=True
    report['max_all_completed_in_tested_counts']={mode:max(
        [r['requested'] for r in report['rows'] if r['mode']==mode and r['all_completed']],default=0)
        for mode in ('independent','shared','shared_swap')}
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report['max_all_completed_in_tested_counts']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--data',type=Path,default=Path('data/longbench/qasper_first8.jsonl'))
    p.add_argument('--counts',type=int,nargs='+',default=[1,4,8,16,24])
    p.add_argument('--prefix',type=int,default=255)
    p.add_argument('--new-tokens',type=int,default=16)
    p.add_argument('--pool-blocks',type=int,default=64)
    p.add_argument('--block-size',type=int,default=16)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if min(a.counts+[a.prefix,a.new_tokens,a.pool_blocks,a.block_size])<1 or a.new_tokens<2:
        p.error('positive parameters and at least two generated tokens required')
    if a.prefix>=a.pool_blocks*a.block_size:
        p.error('pool must exceed shared prefix')
    run(a)
