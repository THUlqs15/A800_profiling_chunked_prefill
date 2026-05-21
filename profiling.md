# Batch Latency Profiling -- Reproducible Workflow (Chunked Prefill)

## Prerequisites

- **vLLM**: v0.19.0+precompiled, editable install from source (commit 2a69949b)
- **Model path**: parameterized via `--model-path` (default: `/home/ubuntu/lqs/LLM_model`)
- **Conda environment**: `myvllm`
- **Python packages**: numpy, scipy, scikit-learn (install via `pip install scipy scikit-learn` in the conda env)
- **GPU permissions**: `sudo` access required for `nvidia-smi --lock-gpu-clocks` / `--lock-memory-clocks`
- **No other GPU workloads** should be running during profiling
- **Chunked prefill**: This workflow runs with `enable_chunked_prefill=True` and `max_num_batched_tokens=2048` (the typical chunk size). Long prompts are split into chunks across steps, creating prefill batches with `l_kv > 0` which enables fitting the `b_p * l_q * l_kv` cross-term.

## Step 1: Instrument vLLM

Two files are added/modified in the vLLM source tree. The instrumentation is controlled by the `VLLM_PROFILING=1` environment variable -- when unset or `0`, there is zero overhead.

### File 1: `vllm/profiling_logger.py` (new file)

This module provides the profiling API. It writes JSONL records to the file specified by `VLLM_PROFILING_OUTPUT`.

```python
# SPDX-License-Identifier: Apache-2.0
"""
Batch profiling logger for latency model fitting.
Activated by setting VLLM_PROFILING=1 environment variable.
Logs per-batch timing, GPU frequency, and per-request metadata to JSONL.
"""

import json
import os
import subprocess
import threading
import time

_PROFILING_ENABLED = os.environ.get("VLLM_PROFILING", "0") == "1"
_PROFILING_OUTPUT = os.environ.get("VLLM_PROFILING_OUTPUT",
                                   "profiling_data.jsonl")
_lock = threading.Lock()
_batch_counter = 0
_file_handle = None


def is_profiling_enabled() -> bool:
    return _PROFILING_ENABLED


def _get_file():
    global _file_handle
    if _file_handle is None:
        _file_handle = open(_PROFILING_OUTPUT, "a")
    return _file_handle


def get_gpu_graphics_freq_mhz() -> int:
    """Read current GPU graphics clock frequency in MHz via nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.gr",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2)
        return int(result.stdout.strip().split("\n")[0])
    except Exception:
        return -1


def get_gpu_memory_freq_mhz() -> int:
    """Read current GPU memory clock frequency in MHz via nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.mem",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2)
        return int(result.stdout.strip().split("\n")[0])
    except Exception:
        return -1


def log_batch(wall_time_ms: float, gpu_freq_mhz: int,
              mem_freq_mhz: int, requests: list):
    """Log one batch execution record to the profiling JSONL file."""
    global _batch_counter
    with _lock:
        record = {
            "batch_id": _batch_counter,
            "gpu_freq_mhz": gpu_freq_mhz,
            "mem_freq_mhz": mem_freq_mhz,
            "wall_time_ms": wall_time_ms,
            "num_requests": len(requests),
            "requests": requests,
            "timestamp": time.time(),
        }
        f = _get_file()
        f.write(json.dumps(record) + "\n")
        f.flush()
        _batch_counter += 1


def close():
    global _file_handle
    if _file_handle is not None:
        _file_handle.close()
        _file_handle = None
```

### File 2: `vllm/v1/worker/gpu_model_runner.py` (modified)

Two changes to the `execute_model()` method of the outer `GPUModelRunner` class:

**Import** (add at top of file, after existing imports):

```python
from vllm.profiling_logger import is_profiling_enabled, log_batch, get_gpu_graphics_freq_mhz, get_gpu_memory_freq_mhz
```

**Before the forward pass** (insert before `# Run the model.` comment, around line 4012):

```python
        # --- Profiling: extract batch metadata before forward pass ---
        _profiling_active = is_profiling_enabled()
        if _profiling_active:
            _prof_requests = []
            for _pi in range(num_reqs):
                _l_q = int(num_scheduled_tokens_np[_pi])
                _req_idx = self.input_batch.req_id_to_index.get(
                    req_ids[_pi], _pi)
                _l_kv = int(
                    self.input_batch.num_computed_tokens_cpu[_req_idx])
                _prompt_len = int(
                    self.input_batch.num_prompt_tokens[_req_idx])
                _is_prefill = _l_kv < _prompt_len
                _prof_requests.append({
                    "type": "prefill" if _is_prefill else "decode",
                    "l_q": _l_q,
                    "l_kv": _l_kv,
                })
            _gpu_freq = get_gpu_graphics_freq_mhz()
            _mem_freq = get_gpu_memory_freq_mhz()
            torch.cuda.synchronize()
            _prof_start = time.perf_counter()
```

**After the forward pass** (insert after `model_output = self._model_forward(...)` block closes):

```python
        # --- Profiling: record timing after forward pass ---
        if _profiling_active:
            torch.cuda.synchronize()
            _prof_end = time.perf_counter()
            _wall_time_ms = (_prof_end - _prof_start) * 1000.0
            log_batch(_wall_time_ms, _gpu_freq, _mem_freq, _prof_requests)
```

**Important**: The correct file is `vllm/v1/worker/gpu_model_runner.py` (outer GPUModelRunner), NOT `vllm/v1/worker/gpu/model_runner.py` (inner GPUModelRunner). In vLLM v1 architecture, the outer class owns the forward pass that the EngineCore subprocess actually calls.

## Step 2: Run Profiling

```bash
conda activate myvllm
VLLM_PROFILING=1 python profiling_script.py \
    --model-path /home/ubuntu/lqs/LLM_model \
    --output /home/ubuntu/lqs/A800_profiling/profiling_data.jsonl \
    --min-freq 500 \
    --time-per-freq 120 \
    --chunk-size 2048 \
    --seed 42
```

This sweeps all supported GPU graphics clocks from `--min-freq` up to 95% of the maximum, spending `--time-per-freq` seconds at each frequency for Phase A-D, plus a structure-driven Phase E. Memory clock is fixed at the highest supported value. Chunked prefill is enabled with `max_num_batched_tokens=2048`. Output is a JSONL file with one record per batch.

- Expected runtime: ~8 hours for 56 frequency points on A800-SXM4-80GB (~8-10 min per frequency)
- Expected output: ~348,000 batch records in `profiling_data.jsonl`

### Profiling Phases (per frequency)

The script runs 5 phases at each GPU frequency:

| Phase | Time alloc | Batch type | Description |
|-------|-----------|------------|-------------|
| A | 10% | Prefill | Pure prefill, single request, varied l_q (128-7168 tokens, multi-chunk) |
| B | 8% | Prefill | Batched prefill, varied batch sizes |
| C | 14% | Decode | Pure decode, varied batch sizes and l_kv |
| D | 30% | Mixed + Decode | Mixed batch via continuous injection (two sub-phases with varying decode pool sizes) |
| E | structure-driven | Mixed + Decode | Dedicated mixed profiling with systematic parameter coverage |

**Phase E** is the key addition for mixed-batch accuracy. It maintains a persistent decode request pool and systematically injects prefill requests with controlled parameters:

- `num_decode` ∈ {2, 4, 8, 16, 24, 32, 48}
- Decode l_kv range (3 configs): short (l_kv ≈ 42-100), medium (l_kv ≈ 178-300), long (l_kv ≈ 428-600)
- Prefill `l_q` ∈ {128, 256, 512, 1024, 2048, 4096}
- 2 reps per combination

This produces ~435 mixed batches per frequency (24,345 total across 56 frequencies), ensuring sufficient coverage for accurate model fitting.

## Step 2.5: Supplementary Prefill-Only Profiling

The main profiling (Step 2) produces relatively few pure-prefill batches because chunked prefill turns most long-prompt prefill steps into mixed batches. This dedicated pass collects sufficient pure-prefill samples to improve prefill MAPE.

```bash
conda activate myvllm
VLLM_PROFILING=1 python prefill_profiling_script.py \
    --model-path /home/ubuntu/lqs/LLM_model \
    --output /home/ubuntu/lqs/A800_profiling/prefill_profiling_data.jsonl \
    --chunk-size 2048 \
    --seed 42
```

This runs two phases per frequency:
1. **Single-request prefill**: each l_q in [128, 256, 512, 1024, 2048, 3072, 4096, 6144, 7168] × 8 reps. Long prompts (>2048) are chunked, generating multiple pure-prefill batch records per request.
2. **Batched prefill**: batch sizes [1, 2, 3, 4, 5, 6] × prompt lengths [128, 256, 512, 1024, 2048] × 6 reps.

All requests use `max_tokens=1` and the engine is drained between groups, guaranteeing pure-prefill batches.

- Expected runtime: ~2-3 hours for 56 frequency points
- Expected output: ~30,000+ pure-prefill batch records in `prefill_profiling_data.jsonl` (~549 per frequency)

## Step 3: Fit Model

```bash
conda activate myvllm
pip install scipy scikit-learn  # if not already installed
python fitting_script.py \
    --input /home/ubuntu/lqs/A800_profiling/profiling_data.jsonl \
           /home/ubuntu/lqs/A800_profiling/prefill_profiling_data.jsonl \
    --output-dir /home/ubuntu/lqs/A800_profiling
```

The `--input` flag accepts multiple JSONL files which are merged before fitting. This reads the profiling data, balances the dataset (subsamples decode-only batches to avoid overwhelming prefill/mixed), and fits the **9-parameter Route B+** batch latency model:

```
T_pd(f, B) = (1/f)       * [ w_pf  * I{has_prefill}
                             + a_p * sum(l_q^2)
                             + b_p * sum(l_q * l_kv)
                             + c_p * sum(l_q) ]
           + (1/f^alpha) * [ w_dec * I{has_decode}
                             + a_d * sum(l_kv_decode)
                             + b_d * num_decode ]
           + t_c
```

`w_pf` and `w_dec` are *per-batch amortized overheads* (weight loading / kernel launch cost that is paid once per batch, not once per request). With chunked prefill enabled, `b_p` captures the cross-attention cost of a prefill chunk attending to tokens from previous chunks already in the KV cache (`l_kv > 0`).

Fit uses scipy L-BFGS-B with MAPE loss, non-negative parameter constraints, `alpha in [0.01, 1.0]`, and multi-start initialization over `alpha0 in {0.3, 0.5, 0.7, 0.9, 0.99}` x `w_pf0 in {5000, 10000, 15000}` x `w_dec0 in {5000, 10000, 15000}` x `b_p0 in {0.0, 0.05}` (90 starts total); the best is selected by training-set MAPE.

Saves `fitted_params.json` with all parameters and metrics (train/test + per-type on the full dataset).

## Full Scripts

### profiling_script.py

See `profiling_script.py` in this repository.

Key design choices:
- **Chunked prefill enabled**: `enable_chunked_prefill=True` with `max_num_batched_tokens=2048`. Long prompts (>2048 tokens) are split across steps; subsequent chunks have `l_kv > 0`, making the `b_p` cross-term identifiable.
- **5 profiling phases** per frequency: (A) pure prefill single request 10%, (B) batched prefill 8%, (C) decode-only 14%, (D) mixed via continuous injection 30%, (E) dedicated mixed profiling (structure-driven)
- **Phase E dedicated mixed profiling**: Systematic variation of (num_decode, decode l_kv range, prefill l_q) with persistent decode pools. 7 × 3 × 6 × 2 = 252 injection events per frequency, producing ~435 mixed batches per frequency.
- **Long prompts for chunking**: prefill lengths include 3072, 4096, 6144, 7168 (multi-chunk) plus 128-2048 (single chunk). Max prompt capped at 7168 to leave room for output tokens within `max_model_len=8192`
- **Long decode sequences**: max_tokens up to 1000 with `ignore_eos=True` to accumulate large l_kv values
- **sys.path fix**: removes CWD from Python path to avoid namespace conflict with editable vllm install
- **Clock verification**: reads back actual GPU frequency after locking, skips if >50 MHz deviation

### prefill_profiling_script.py

See `prefill_profiling_script.py` in this repository.

Key design choices:
- **Pure-prefill only**: All requests use `max_tokens=1` and engine is drained between groups
- **Single-request phase**: 9 prompt lengths × 8 reps, covering single-chunk and multi-chunk scenarios
- **Batched-prefill phase**: 6 batch sizes × 5 prompt lengths × 6 reps

### fitting_script.py

See `fitting_script.py` in this repository.

Key design choices:
- **Route B+ (9-parameter) model**: per-batch prefill overhead `w_pf`, per-batch decode overhead `w_dec`, per-request prefill terms (`a_p`, `b_p`, `c_p`), per-request decode terms (`a_d`, `b_d`), frequency exponent `alpha`, residual constant `t_c`.
- **Data balancing**: decode-only batches capped at 5x (prefill + mixed) to prevent imbalance.
- **Multi-start L-BFGS-B with MAPE loss**: 90 starts over a grid of `alpha0` x `w_pf0` x `w_dec0` x `b_p0`; MAPE (not MSE) chosen so that large-wall-time prefill batches don't dominate the objective. The `b_p0` grid includes 0 and 0.05 since chunked prefill makes this term identifiable.
- **Non-negative bounds on all 9 parameters**; `alpha` bounded to `[0.01, 1.0]` (0 < alpha <= 1 is the physically meaningful range for memory-bandwidth-bound decode on a GPU with a fixed memory clock).
- **Outlier removal**: 0.5%-99.5% percentile filtering.
- **Evaluation on the full 379K dataset** (348K main + 31K supplementary prefill) is reported alongside the balanced-subsample train/test metrics, broken out by batch type (prefill / mixed / decode) with Spearman rank correlation to verify scheduler-ordering quality, not just point accuracy.

## Key Files

| File | Description |
|------|-------------|
| `profiling_script.py` | Main profiling script (Phase A-E) |
| `prefill_profiling_script.py` | Supplementary prefill-only profiling |
| `fitting_script.py` | 9-param Route B+ model fitting |
| `profiling_data.jsonl` | Main profiling data (output of profiling_script.py) |
| `prefill_profiling_data.jsonl` | Supplementary prefill data (output of prefill_profiling_script.py) |
| `fitted_params.json` | Fitted parameters and evaluation metrics |
| `result.md` | Detailed results and model documentation |

## Quick Start

```bash
conda activate myvllm

# Step 1: Apply vLLM instrumentation (see Step 1 above for file contents)
# Create vllm/profiling_logger.py and patch vllm/v1/worker/gpu_model_runner.py

# Step 2: Run profiling with chunked prefill (~8 hours for 56 frequency points)
VLLM_PROFILING=1 python profiling_script.py \
    --model-path /path/to/model \
    --output profiling_data.jsonl \
    --min-freq 500 \
    --time-per-freq 120 \
    --chunk-size 2048

# Step 2.5: Supplementary prefill-only profiling (~2-3 hours)
VLLM_PROFILING=1 python prefill_profiling_script.py \
    --model-path /path/to/model \
    --output prefill_profiling_data.jsonl \
    --chunk-size 2048

# Step 3: Fit model with merged data
pip install scipy scikit-learn  # if not already installed
python fitting_script.py \
    --input profiling_data.jsonl prefill_profiling_data.jsonl \
    --output-dir .

# Results are saved to fitted_params.json
```

## Notes

- The profiling instrumentation is toggled by `VLLM_PROFILING=1` env var. When unset, no overhead is added.
- Memory clock locking (`--lock-memory-clocks`) is not supported on A800-SXM4-80GB but only one memory clock (1593 MHz) is available, so it remains constant.
- The `sys.path` fix in `profiling_script.py` is needed because running from the same directory as the vllm source creates a namespace package conflict with the editable install.
- GPU frequencies below 500 MHz are skipped to avoid extremely slow execution with large models.
- The fitting script uses scipy L-BFGS-B (MAPE loss) with 90 multi-start initializations over `(alpha0, w_pf0, w_dec0, b_p0)`; the run selects the starting point that yields the lowest training MAPE.
- The `b_p` parameter (prefill cross-term `l_q * l_kv`) is now identifiable because chunked prefill creates prefill steps with `l_kv > 0`. In non-chunked profiling, `b_p` would always be 0 since `l_kv = 0` for all prefill requests.
