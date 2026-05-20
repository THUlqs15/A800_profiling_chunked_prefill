# Batch Latency Model -- Extended Results (Route B++ , 11-parameter, Chunked Prefill with Interaction Terms)

## Model

- **LLM**: Qwen3-14B (Qwen3ForCausalLM), 40 layers, hidden_size 5120, bfloat16
- **GPU**: NVIDIA A800-SXM4-80GB
- **Driver**: 550.144.03
- **vLLM**: v0.19.0+precompiled (commit 2a69949b), editable install
- **Attention backend**: FlashAttention v2
- **Engine config**: enforce_eager=True, **enable_chunked_prefill=True**, enable_prefix_caching=False, max_model_len=8192, max_num_seqs=64, **max_num_batched_tokens=2048**

## Motivation

The 9-parameter Route B+ model achieves strong overall accuracy (MAPE 5.47%) but shows a significant gap on **mixed-type batches** (MAPE 10.37%, MAE 21.56 ms), compared to prefill-only (2.34%) and decode-only (6.11%). The root cause is the additive assumption: prefill and decode costs are summed independently, ignoring resource competition (SM contention, L2 cache eviction, memory bandwidth sharing) that occurs when both workload types execute in the same batch.

Route B++ extends the model with two **prefill-decode interaction terms** to capture this resource competition.

## Model Form

```
T_pd(f, B) = (1/f)       * [ w_pf  * I{has_prefill}
                             + a_p * sum(l_q^2)
                             + b_p * sum(l_q * l_kv)
                             + c_p * sum(l_q)
                             + d_1 * num_decode * sum(l_q) ]       <-- NEW
           + (1/f^alpha) * [ w_dec * I{has_decode}
                             + a_d * sum(l_kv_decode)
                             + b_d * num_decode
                             + d_2 * sum(l_kv_decode) * I{has_prefill} ]  <-- NEW
           + t_c
```

where `I{has_prefill} = 1` if the batch contains at least one prefill request (else 0), and similarly for `I{has_decode}`.

### New Interaction Terms

| Term | Scaling | Physical Meaning |
|------|---------|-----------------|
| `d_1 * num_decode * sum(l_q)` | `1/f` (compute-bound) | When decode requests share the batch, prefill compute slows down due to SM / bandwidth competition. The cost is proportional to both the number of decode requests and the total prefill token count. |
| `d_2 * sum(l_kv_decode) * I{has_prefill}` | `1/f^alpha` (memory-bound) | When prefill is present, decode KV-cache reads become slower due to L2 cache eviction and memory bandwidth competition. The cost scales with the total decode KV-cache size. |

These terms are **zero for pure-type batches**: `d_1` requires both `num_decode > 0` and `sum(l_q) > 0` (i.e., mixed batch); `d_2` requires both `sum(l_kv_decode) > 0` and `has_prefill = 1` (i.e., mixed batch). Therefore, the interaction terms only affect mixed-batch predictions and leave pure prefill / pure decode accuracy unchanged.

## Fitted Parameters (Real Data, 123,801 batches)

| Parameter | 9-param (B+) | 11-param (B++) | Description |
|-----------|-------------|---------------|-------------|
| a_p  | 2.7794e-04 | 0.0000e+00 | Prefill: quadratic term for l_q^2 |
| b_p  | 6.4131e-03 | 5.7978e-03 | Prefill: cross-term for l_q * l_kv |
| c_p  | 1.4379e+02 | 1.4563e+02 | Prefill: linear term for l_q |
| w_pf | 9.9999e+03 | 5.0012e+03 | Prefill: per-batch amortized overhead |
| w_dec| 1.5000e+04 | 1.5000e+04 | Decode: per-batch amortized overhead |
| a_d  | 1.3013e-01 | 1.4358e-01 | Decode: per-request linear term for l_kv |
| b_d  | 1.3791e+02 | 1.5154e+02 | Decode: per-request constant term |
| alpha| 9.8073e-01 | 1.0000e+00 | Decode: frequency scaling exponent |
| t_c  | 5.6531e+00 | 8.2605e+00 | Batch-level residual constant overhead (ms) |
| **d_1** | -- | **0.0000e+00** | **Interaction: prefill slowdown from decode contention** |
| **d_2** | -- | **2.5444e-01** | **Interaction: decode slowdown from prefill presence** |

### Observations on Fitted Parameters

- **d_1 = 0**: The prefill-slowdown-from-decode term was driven to zero by the optimizer. On real data, SM contention from decode requests does not measurably slow down prefill compute.
- **d_2 = 0.254**: The decode-slowdown-from-prefill term is large and significant. When prefill is present in a mixed batch, each unit of decode KV-cache length costs an additional 0.254 / f^alpha microseconds — decode KV-cache reads become substantially slower due to L2 cache eviction and memory bandwidth competition from prefill.
- **alpha = 1.0**: Hit the upper bound, meaning decode cost scales as pure 1/f (identical to compute-bound scaling) in the 11-param model.
- **a_p = 0**: The quadratic prefill term (l_q^2) was absorbed by other terms.
- **w_pf halved**: Prefill per-batch overhead dropped from ~10,000 to ~5,001, with the slack redistributed to the interaction term d_2 and the constant t_c.

## Real Data Results (123,801 batches)

### Per-Type Comparison

| Batch Type | Count | 9-param MAPE | 11-param MAPE | Delta | Improved? |
|------------|-------|-------------|--------------|-------|-----------|
| Prefill-only | 30,943 | 2.34% | 2.49% | +0.16% | ~same |
| **Mixed**    | **8,822** | **10.37%** | **2.40%** | **-7.96%** | **YES** |
| Decode-only  | 84,036 | 6.11% | 6.04% | -0.07% | ~same |
| **All**      | **123,801** | **5.47%** | **4.89%** | **-0.58%** | **YES** |

### Detailed Metrics

| Metric | 9-param (B+) | 11-param (B++) |
|--------|-------------|---------------|
| Overall MAPE | 5.47% | 4.89% |
| Overall MAE | 3.92 ms | 2.90 ms |
| Overall RMSE | 7.61 ms | 4.65 ms |
| Overall R² | 0.9968 | 0.9988 |
| Train MAPE | 5.49% | 4.92% |
| Test MAPE | 5.47% | 4.92% |

### Per-Type Detailed Metrics

| Metric | Prefill (B+) | Prefill (B++) | Mixed (B+) | Mixed (B++) | Decode (B+) | Decode (B++) |
|--------|-------------|--------------|-----------|------------|------------|-------------|
| MAPE | 2.34% | 2.49% | 10.37% | 2.40% | 6.11% | 6.04% |
| MAE (ms) | 3.19 | 3.56 | 21.56 | 5.54 | 2.34 | 2.38 |
| RMSE (ms) | 4.33 | 4.93 | 25.22 | 9.89 | 3.43 | 3.55 |
| R² | 0.9992 | 0.9990 | 0.9768 | 0.9964 | 0.9434 | 0.9391 |
| Spearman ρ | 0.9996 | 0.9993 | 0.9934 | 0.9977 | 0.9719 | 0.9723 |

## Comparison: Route B+ (9-param) vs Route B++ (11-param)

| | Route B+ (9-param) | Route B++ (11-param) | Notes |
|---|---|---|---|
| Parameters | 9 | 11 | +1 effective (d_1 = 0) |
| Mixed MAPE | 10.37% | **2.40%** | **-7.96 pp**, primary target achieved |
| Prefill MAPE | 2.34% | 2.49% | +0.16 pp, negligible |
| Decode MAPE | 6.11% | 6.04% | -0.07 pp, ~same |
| Overall MAPE | 5.47% | **4.89%** | -0.58 pp |
| Overall RMSE | 7.61 ms | **4.65 ms** | -39% error reduction |
| Overfitting risk | Low | Low | Train/test MAPE nearly identical (4.92% vs 4.92%) |

## Fitting Approach

- **Optimizer**: scipy L-BFGS-B with MAPE loss
- **Constraints**: all 11 parameters non-negative; `alpha` in [0.01, 1.0]
- **Multi-start grid**: `alpha0 in {0.3, 0.5, 0.7, 0.9, 0.99}` x `w_pf0 in {5000, 10000, 15000}` x `w_dec0 in {5000, 10000, 15000}` x `b_p0 in {0.0, 0.05}` x `d_1_0 in {0.0, 0.01}` x `d_2_0 in {0.0, 0.01}` = **360 starts** total
- **Data balancing**: same as Route B+ (decode-only capped at 5x prefill+mixed)
- **Outlier removal**: 0.5%-99.5% percentile filtering

## Data Summary

Same profiling data as Route B+:

- **Total batches profiled**: 123,801 (93,071 main + 30,730 supplementary prefill)
- **Pure prefill batches**: 30,943
- **Pure decode batches**: 84,036
- **Mixed batches**: 8,822
- **Prefill l_q range**: [1, 2048] (capped by chunk size)
- **Decode l_kv range**: [32, 7966]
- **Batch size range**: [1, 64]
- **GPU graphics frequency range**: 510 - 1410 MHz (61 unique observed values)
- **Fixed memory clock**: 1593 MHz

## Usage

To predict batch execution time at GPU graphics clock `f` (MHz):

```
T_pd(f, B) = (1/f) * ( w_pf  * has_prefill
                       + a_p * sum(l_q^2)
                       + b_p * sum(l_q*l_kv)
                       + c_p * sum(l_q)
                       + d_1 * num_decode * sum(l_q) )
           + (1/f^alpha) * ( w_dec * has_decode
                              + a_d * sum(l_kv_decode)
                              + b_d * num_decode
                              + d_2 * sum(l_kv_decode) * has_prefill )
           + t_c
```

With fitted numeric values (real data, 123,801 batches):

```
T_pd(f, B) = (1/f) * ( 5001   * has_prefill
                       + 5.798e-03  * sum(l_q*l_kv)
                       + 145.63     * sum(l_q) )
           + (1/f^1.0) * ( 15000  * has_decode
                            + 0.1436 * sum(l_kv_decode)
                            + 151.54 * num_decode
                            + 0.2544 * sum(l_kv_decode) * has_prefill )
           + 8.26
```

Note: `a_p = 0` and `d_1 = 0` (driven to zero by optimizer), so those terms are omitted. `alpha = 1.0`, so the decode scaling simplifies to `1/f`.

Where:
- `f` is in MHz.
- `has_prefill = 1` if the batch contains at least one prefill request, else 0.
- `has_decode  = 1` if the batch contains at least one decode request, else 0.
- `sum(l_q^2)`, `sum(l_q*l_kv)`, `sum(l_q)` are sums over the batch's prefill requests.
- `sum(l_kv_decode)` is the sum of `l_kv` over the batch's decode requests.
- `num_decode` is the number of decode requests in the batch.
- Result `T_pd` is in milliseconds.

## How to Reproduce

### Prerequisites

- **Profiling data**: `profiling_data.jsonl` (93K batches from main profiling) and `prefill_profiling_data.jsonl` (30K batches from supplementary prefill-only profiling). These are generated by Step 2 and Step 2.5 in `profiling.md` -- no changes to the profiling procedure are needed.
- **Conda environment**: `myvllm`
- **Python packages**: numpy, scipy, scikit-learn

### Step 1: Install dependencies

```bash
conda activate myvllm
pip install scipy scikit-learn  # if not already installed
```

### Step 2: Run the fitting (compares 9-param vs 11-param side by side)

```bash
cd /home/ubuntu/lqs/A800_profiling
python fitting_script_interaction.py \
    --input profiling_data.jsonl prefill_profiling_data.jsonl \
    --output-dir .
```

This will:
1. Load and merge both JSONL data files (123,801 batches total)
2. Fit the original 9-parameter Route B+ model (90 multi-start L-BFGS-B runs)
3. Fit the extended 11-parameter Route B++ model (360 multi-start L-BFGS-B runs)
4. Print a per-type comparison table (prefill / mixed / decode / all) showing MAPE delta
5. Save results to `fitted_params_interaction.json`

Expected runtime: ~10-30 minutes (360 optimizer starts on 123K records).

### Output

- **Terminal**: side-by-side comparison table of 9-param vs 11-param per-type MAPE
- **`fitted_params_interaction.json`**: full fitted parameters and per-type metrics for both models

### Key files

| File | Description |
|------|-------------|
| `fitting_script_interaction.py` | Fitting script with interaction terms (new, does not modify original) |
| `fitting_script.py` | Original 9-param fitting script (unchanged) |
| `profiling_data.jsonl` | Main profiling data (unchanged, from `profiling_script.py`) |
| `prefill_profiling_data.jsonl` | Supplementary prefill data (unchanged, from `prefill_profiling_script.py`) |
| `fitted_params_interaction.json` | Output: fitted parameters and comparison metrics |
