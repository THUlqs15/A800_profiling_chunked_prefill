#!/usr/bin/env python3
"""
Dedicated Prefill-Only Profiling Script for vLLM (Chunked Prefill).

Collects pure-prefill batch samples to supplement the main profiling data.
Sends requests one-at-a-time (single) or in batches (batched) with max_tokens=1
and waits for full completion, ensuring no decode requests mix into prefill steps.

Usage:
    conda activate myvllm
    VLLM_PROFILING=1 python prefill_profiling_script.py \
        --model-path /home/ubuntu/lqs/LLM_model \
        --output /home/ubuntu/lqs/A800_profiling/prefill_profiling_data.jsonl
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time

_cwd = os.getcwd()
if _cwd in sys.path:
    sys.path.remove(_cwd)
_parent = os.path.dirname(os.path.abspath(__file__))
if _parent in sys.path:
    sys.path.remove(_parent)

import numpy as np


def parse_supported_clocks():
    result = subprocess.run(
        ["nvidia-smi", "-q", "-d", "SUPPORTED_CLOCKS"],
        capture_output=True, text=True, timeout=10)
    lines = result.stdout.split("\n")
    mem_clock = None
    graphics_clocks = []
    for line in lines:
        line = line.strip()
        if line.startswith("Memory") and "MHz" in line:
            mem_clock = int(line.split(":")[1].strip().replace(" MHz", ""))
        if line.startswith("Graphics") and "MHz" in line:
            freq = int(line.split(":")[1].strip().replace(" MHz", ""))
            graphics_clocks.append(freq)
    return mem_clock, sorted(set(graphics_clocks))


def lock_clocks(mem_freq, gpu_freq):
    subprocess.run(
        ["sudo", "nvidia-smi", f"--lock-memory-clocks={mem_freq},{mem_freq}"],
        capture_output=True, text=True, timeout=10)
    subprocess.run(
        ["sudo", "nvidia-smi", f"--lock-gpu-clocks={gpu_freq},{gpu_freq}"],
        capture_output=True, text=True, timeout=10)


def reset_clocks():
    subprocess.run(["sudo", "nvidia-smi", "--reset-gpu-clocks"],
                   capture_output=True, text=True, timeout=10)
    subprocess.run(["sudo", "nvidia-smi", "--reset-memory-clocks"],
                   capture_output=True, text=True, timeout=10)


def verify_clocks(expected_gpu_freq, expected_mem_freq):
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.gr,clocks.mem",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5)
    parts = result.stdout.strip().split(", ")
    return int(parts[0]), int(parts[1])


def gen_prompt(length, vocab_size=50000):
    return [random.randint(100, vocab_size - 1) for _ in range(length)]


def run_prefill_profiling_at_frequency(engine, gpu_freq):
    """Collect pure-prefill samples at a fixed GPU frequency.

    Two phases:
      1. Single-request prefill: each l_q × 8 reps
      2. Batched prefill: batch_size × prompt_len × 6 reps
    All requests use max_tokens=1; engine is drained between groups.
    """
    from vllm import SamplingParams

    prefill_lengths_short = [128, 256, 512, 1024, 2048]
    prefill_lengths_long = [3072, 4096, 6144, 7168]
    prefill_lengths_all = prefill_lengths_short + prefill_lengths_long

    req_counter = 0
    total_batches = 0

    def make_id(prefix):
        nonlocal req_counter
        req_counter += 1
        return f"{prefix}_{gpu_freq}_{req_counter}"

    # Warmup
    for _ in range(3):
        ids = gen_prompt(64)
        engine.add_request(
            prompt={"prompt_token_ids": ids},
            params=SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True),
            request_id=make_id("w"))
    while engine.has_unfinished_requests():
        engine.step()

    # --- Phase 1: Single-request prefill ---
    for prompt_len in prefill_lengths_all:
        for _ in range(8):
            ids = gen_prompt(prompt_len)
            engine.add_request(
                prompt={"prompt_token_ids": ids},
                params=SamplingParams(max_tokens=1, temperature=0.0,
                                      ignore_eos=True),
                request_id=make_id("sp"))
            while engine.has_unfinished_requests():
                engine.step()
            total_batches += 1

    # --- Phase 2: Batched prefill ---
    for batch_size in [1, 2, 3, 4, 5, 6]:
        for prompt_len in prefill_lengths_short:
            for _ in range(6):
                for _ in range(batch_size):
                    ids = gen_prompt(prompt_len)
                    engine.add_request(
                        prompt={"prompt_token_ids": ids},
                        params=SamplingParams(max_tokens=1, temperature=0.0,
                                              ignore_eos=True),
                        request_id=make_id("bp"))
                while engine.has_unfinished_requests():
                    engine.step()
                total_batches += 1

    return total_batches


def main():
    parser = argparse.ArgumentParser(
        description="Dedicated prefill-only profiling for chunked-prefill vLLM")
    parser.add_argument("--model-path", type=str,
                        default="/home/ubuntu/lqs/LLM_model")
    parser.add_argument("--output", type=str,
                        default="/home/ubuntu/lqs/A800_profiling/prefill_profiling_data.jsonl")
    parser.add_argument("--min-freq", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--append", action="store_true",
                        help="Append to existing output file instead of overwriting")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.environ["VLLM_PROFILING"] = "1"
    os.environ["VLLM_PROFILING_OUTPUT"] = args.output

    if not args.append and os.path.exists(args.output):
        os.remove(args.output)

    mem_freq, graphics_clocks = parse_supported_clocks()
    max_graphics = max(graphics_clocks)
    cutoff = int(max_graphics * 0.95)
    profiling_freqs = sorted(
        [f for f in graphics_clocks if f >= args.min_freq and f <= cutoff])

    print(f"Prefill-Only Profiling")
    print(f"  Memory clock (fixed): {mem_freq} MHz")
    print(f"  Graphics clock range: {min(graphics_clocks)}-{max_graphics} MHz")
    print(f"  Profiling range: {min(profiling_freqs)}-{max(profiling_freqs)} MHz")
    print(f"  Number of frequency points: {len(profiling_freqs)}")
    print(f"  Chunk size: {args.chunk_size}")
    print(f"  Single-request: 9 l_q values × 8 reps = 72 per freq")
    print(f"  Batched: 6 batch_sizes × 5 l_q values × 6 reps = 180 per freq")
    print(f"  Append mode: {args.append}")
    print()

    from vllm import LLM, SamplingParams

    try:
        print("Initializing vLLM engine (chunked prefill enabled)...")
        llm = LLM(
            model=args.model_path,
            enforce_eager=True,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=8192,
            max_num_seqs=64,
            max_num_batched_tokens=args.chunk_size,
            seed=args.seed,
        )
        engine = llm.llm_engine
        print("Engine initialized.\n")

        gpu_result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5)
        print(f"GPU: {gpu_result.stdout.strip()}")
        print(f"Chunked prefill: enabled (chunk_size={args.chunk_size})\n")

        total_start = time.time()
        for idx, gpu_freq in enumerate(profiling_freqs):
            print(f"[{idx + 1}/{len(profiling_freqs)}] {gpu_freq} MHz ...",
                  end=" ", flush=True)

            lock_clocks(mem_freq, gpu_freq)
            time.sleep(0.5)

            actual_gpu, actual_mem = verify_clocks(gpu_freq, mem_freq)
            if abs(actual_gpu - gpu_freq) > 50:
                print(f"SKIP (actual={actual_gpu}MHz)")
                reset_clocks()
                continue

            try:
                freq_start = time.time()
                n_batches = run_prefill_profiling_at_frequency(engine, gpu_freq)
                freq_time = time.time() - freq_start
                with open(args.output) as f:
                    n_records = sum(1 for _ in f)
                print(f"done ({freq_time:.0f}s, {n_batches} groups, "
                      f"total records: {n_records})")
            except Exception as e:
                print(f"ERROR: {e}")
                import traceback
                traceback.print_exc()

            reset_clocks()
            time.sleep(0.3)

        total_time = time.time() - total_start
        print(f"\nPrefill profiling complete in {total_time / 60:.1f} min.")
        print(f"Data: {args.output}")
        with open(args.output) as f:
            n = sum(1 for _ in f)
        print(f"Total records: {n}")

    finally:
        reset_clocks()
        print("GPU clocks reset.")


if __name__ == "__main__":
    main()
