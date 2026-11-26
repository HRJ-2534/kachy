"""Correctness A/B: native HF cache versus Kachy import/export reconstruction.

The default mode creates a tiny random GPT-2 model locally and never downloads
anything. Pass ``--model-id`` on Colab/AutoDL to exercise a public decoder-only
model. This is a correctness experiment, not a PagedAttention benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kachy import HFKVCacheAdapter


def positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if args.dtype == "auto":
        dtype = torch.float16 if device.type == "cuda" else torch.float32
    else:
        dtype = getattr(torch, args.dtype)
    if args.model_id:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype).to(device).eval()
        input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
        model_name = args.model_id
    else:
        torch.manual_seed(args.seed)
        config = GPT2Config(
            vocab_size=97,
            n_positions=max(64, args.new_tokens + 32),
            n_embd=32,
            n_layer=2,
            n_head=4,
            use_cache=True,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
        model = GPT2LMHeadModel(config).to(device=device, dtype=dtype).eval()
        input_ids = torch.tensor([[1, 7, 11, 5]], device=device)
        tokenizer = None
        model_name = "random-tiny-gpt2"
    return model, tokenizer, input_ids, model_name


def run(args) -> dict:
    model, tokenizer, input_ids, model_name = load_model(args)
    parameter = next(model.parameters())
    adapter = HFKVCacheAdapter.for_model_config(
        model.config,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        dtype=parameter.dtype,
        device=parameter.device,
    )
    seq = adapter.page_table.new_sequence()
    with torch.inference_mode():
        baseline = model(input_ids, use_cache=True)
        paged = model(input_ids, use_cache=True)
    adapter.append_cache(seq, paged.past_key_values)
    max_logit_error = float((paged.logits - baseline.logits).abs().max().item())
    baseline_cache = baseline.past_key_values
    cache_template = paged.past_key_values
    baseline_token = baseline.logits[:, -1].argmax(dim=-1, keepdim=True)
    paged_token = paged.logits[:, -1].argmax(dim=-1, keepdim=True)
    baseline_tokens = [baseline_token.item()]
    paged_tokens = [paged_token.item()]

    for _ in range(args.new_tokens - 1):
        with torch.inference_mode():
            baseline = model(baseline_token, past_key_values=baseline_cache, use_cache=True)
            paged = model(
                paged_token,
                past_key_values=adapter.export_cache_like(seq, cache_template),
                use_cache=True,
            )
        max_logit_error = max(
            max_logit_error,
            float((paged.logits - baseline.logits).abs().max().item()),
        )
        adapter.append_cache(seq, paged.past_key_values)
        baseline_cache = baseline.past_key_values
        cache_template = paged.past_key_values
        baseline_token = baseline.logits[:, -1].argmax(dim=-1, keepdim=True)
        paged_token = paged.logits[:, -1].argmax(dim=-1, keepdim=True)
        baseline_tokens.append(baseline_token.item())
        paged_tokens.append(paged_token.item())

    tokens_match = baseline_tokens == paged_tokens
    tolerance = 1e-5 if parameter.dtype in (torch.float16, torch.bfloat16) else 1e-6
    logits_match = max_logit_error <= tolerance
    result = {
        "model": model_name,
        "device": str(parameter.device),
        "dtype": str(parameter.dtype),
        "prompt_tokens": input_ids.shape[1],
        "new_tokens": args.new_tokens,
        "block_size": args.block_size,
        "blocks_used": len(adapter.page_table.blocks_of(seq)),
        "max_logit_error": max_logit_error,
        "logits_tolerance": tolerance,
        "logits_match": logits_match,
        "greedy_tokens_match": tokens_match,
        "baseline_token_ids": baseline_tokens,
        "kachy_token_ids": paged_tokens,
        "decoded": tokenizer.decode(paged_tokens) if tokenizer is not None else None,
        "note": "contiguous cache reconstruction correctness test; not a PagedAttention benchmark",
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=None, help="Optional public decoder-only HF model")
    parser.add_argument("--prompt", default="Paged KV caches are")
    parser.add_argument("--new-tokens", type=positive, default=8)
    parser.add_argument("--num-blocks", type=positive, default=128)
    parser.add_argument("--block-size", type=positive, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--json-output", type=Path, default=None)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0 if result["logits_match"] and result["greedy_tokens_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
