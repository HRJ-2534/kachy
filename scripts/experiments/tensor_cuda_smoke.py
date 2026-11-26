"""Model-free CUDA K/V data-path smoke test; not a model throughput benchmark.

From the repository root:
    python scripts/experiments/tensor_cuda_smoke.py --dtype float16
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

# Allow the exact script invocation above without an editable package install.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kachy import TorchKVBlockStore


def positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float16")
    parser.add_argument("--block-size", type=positive, default=8)
    parser.add_argument("--layers", type=positive, default=2)
    parser.add_argument("--heads", type=positive, default=2)
    parser.add_argument("--head-dim", type=positive, default=16)
    parser.add_argument("--used-slots", type=positive, default=None)
    parser.add_argument("--warmup", type=positive, default=2)
    parser.add_argument("--iterations", type=positive, default=5)
    args = parser.parse_args()
    used = args.used_slots if args.used_slots is not None else max(1, args.block_size - 1)
    if used > args.block_size:
        parser.error("--used-slots must be <= --block-size")
    if not torch.cuda.is_available():
        print(f"CUDA is not available (PyTorch {torch.__version__}); smoke test skipped.")
        return 0

    store = TorchKVBlockStore(
        2, args.block_size, args.layers, args.heads, args.head_dim,
        dtype=getattr(torch, args.dtype), device="cuda",
    )
    shape = (args.layers, args.heads, args.head_dim)
    # All values are exactly representable in all tested dtypes.
    key = (torch.arange(args.layers * args.heads * args.head_dim, device=store.device) % 16).reshape(shape).to(store.dtype)
    value = key + 32

    def prepare() -> bytes:
        for offset in range(used):
            store.write_token(0, offset, key, value)
        # Exercise the same valid-prefix copy used by real COW.
        store.copy_block(0, 1, used)
        expected = store.block_checksum(0, used)
        if store.block_checksum(1, used) != expected:
            raise RuntimeError("COW copy content mismatch")
        return expected

    def timed(action) -> float:
        torch.cuda.synchronize(store.device)
        start = time.perf_counter()
        action()
        torch.cuda.synchronize(store.device)
        return (time.perf_counter() - start) * 1000

    def verify(expected: bytes) -> None:
        if store.block_checksum(0, used) != expected:
            raise RuntimeError("roundtrip content mismatch")
        if store.key_blocks[:, 0, :, used:].count_nonzero() or store.value_blocks[:, 0, :, used:].count_nonzero():
            raise RuntimeError("restored invalid tail is not zero")

    # Initialize CUDA, allocators and kernels before collecting measurements.
    for _ in range(args.warmup):
        expected = prepare()
        store.swap_out(0, 0, used)
        store.clear_block(0)
        store.swap_in(0, 0)
        verify(expected)
        store.free_swap_slot(0)
    store.reset()

    out_ms, in_ms, checked_out_ms, checked_in_ms = [], [], [], []
    for _ in range(args.iterations):
        expected = prepare()
        out_ms.append(timed(lambda: store.swap_out(0, 0, used)))
        info = store.swap_slot_info(0)
        if not info["key_pinned"] or not info["value_pinned"]:
            raise RuntimeError("CUDA swap storage is not pinned")
        store.clear_block(0)
        in_ms.append(timed(lambda: store.swap_in(0, 0)))
        verify(expected)
        store.free_swap_slot(0)

        def checked_out() -> None:
            if store.block_checksum(0, used) != expected:
                raise RuntimeError("source content mismatch")
            store.swap_out(0, 0, used)

        checked_out_ms.append(timed(checked_out))
        store.clear_block(0)

        def checked_in() -> None:
            store.swap_in(0, 0)
            verify(expected)

        checked_in_ms.append(timed(checked_in))
        store.free_swap_slot(0)

    average = lambda samples: sum(samples) / len(samples)
    print("CUDA K/V data-path smoke test (not a model throughput benchmark)")
    print(f"GPU: {torch.cuda.get_device_name(store.device)}")
    print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
    print(f"dtype: {store.dtype}; block layout [L,B,H,T,D]: {tuple(store.key_blocks.shape)}")
    print(f"used_slots: {used}; iterations: {args.iterations}; warmup: {args.warmup}")
    print(f"Actual prefix bytes per direction per transfer: {info['nbytes']}")
    print(f"Measured bytes_out={store.bytes_out}, bytes_in={store.bytes_in}; "
          f"swap_outs={store.num_swap_outs}, swap_ins={store.num_swap_ins}")
    print(f"Swap-only backend mean (allocation/staging/commit included, no checksum): "
          f"out={average(out_ms):.3f} ms, in={average(in_ms):.3f} ms")
    print(f"Including checksum/verification mean: out={average(checked_out_ms):.3f} ms, "
          f"in={average(checked_in_ms):.3f} ms, roundtrip={average(checked_out_ms) + average(checked_in_ms):.3f} ms")
    print("Roundtrip consistency: PASS; COW prefix: PASS; pinned CPU slots: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
