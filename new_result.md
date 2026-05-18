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

## Fitted Parameters

**Pending: run on real data.** The parameters below are from synthetic validation (5,000 batches with 3% Gaussian noise). Real-data values will differ.

### Synthetic Validation Results

| Parameter | 9-param (B+) | 11-param (B++) | True Value | Description |
|-----------|-------------|---------------|------------|-------------|
| a_p  | 2.0233e-03 | 3.8215e-04 | 2.78e-04 | Prefill: quadratic term for l_q^2 |
| b_p  | 7.7022e-03 | 6.5366e-03 | 6.41e-03 | Prefill: cross-term for l_q * l_kv |
| c_p  | 1.4054e+02 | 1.4317e+02 | 143.8    | Prefill: linear term for l_q |
| w_pf | 1.0000e+04 | 1.0000e+04 | 10000    | Prefill: per-batch amortized overhead |
| w_dec| 1.5000e+04 | 1.5001e+04 | 15000    | Decode: per-batch amortized overhead |
| a_d  | 1.5734e-01 | 1.5250e-01 | 0.130    | Decode: per-request linear term for l_kv |
| b_d  | 5.0013e+01 | 6.0362e+01 | 137.9    | Decode: per-request constant term |
| alpha| 9.8356e-01 | 9.8233e-01 | 0.981    | Decode: frequency scaling exponent |
| t_c  | 6.0942e+00 | 5.9327e+00 | 5.65     | Batch-level residual constant overhead (ms) |
| **d_1** | -- | **6.2699e-02** | **0.08** | **Interaction: prefill slowdown from decode contention** |
| **d_2** | -- | **2.2189e-02** | **0.015** | **Interaction: decode slowdown from prefill presence** |

### Synthetic Validation Metrics

#### Per-Type Comparison (5,000 synthetic batches)

| Batch Type | Count | 9-param MAPE | 11-param MAPE | Delta | Improved? |
|------------|-------|-------------|--------------|-------|-----------|
| Prefill-only | 1,250 | 2.49% | 2.44% | -0.05% | ~same |
| **Mixed**    | **1,000** | **2.79%** | **2.47%** | **-0.32%** | **YES** |
| Decode-only  | 2,750 | 2.50% | 2.48% | -0.02% | ~same |
| **All**      | **5,000** | **2.56%** | **2.47%** | **-0.09%** | ~same |

The synthetic validation confirms:
1. The 11-param model **recovers the interaction terms** (d_1=0.063 vs true 0.08; d_2=0.022 vs true 0.015)
2. Mixed-batch MAPE improves while pure-type accuracy is preserved
3. The improvement is modest on synthetic data (3% noise floor) -- the real data has much higher mixed MAPE (10.37%), so the potential improvement is larger

## Real Data Results

**To be filled after running on real profiling data:**

```bash
cd /home/ubuntu/lqs/A800_profiling
python fitting_script_interaction.py \
    --input profiling_data.jsonl prefill_profiling_data.jsonl \
    --output-dir .
```

Results will be saved to `fitted_params_interaction.json`.

### Expected Per-Type Comparison (real data, 123,801 batches)

| Batch Type | Count | 9-param MAPE | 11-param MAPE | Delta |
|------------|-------|-------------|--------------|-------|
| Prefill-only | 30,943 | 2.34% | TBD | TBD |
| Mixed        | 8,822 | 10.37% | TBD | TBD |
| Decode-only  | 84,036 | 6.11% | TBD | TBD |
| All          | 123,801 | 5.47% | TBD | TBD |

## Comparison: Route B+ (9-param) vs Route B++ (11-param)

| | Route B+ (9-param) | Route B++ (11-param) | Notes |
|---|---|---|---|
| Parameters | 9 | 11 | +2 interaction terms |
| Mixed MAPE | 10.37% | TBD | Target for improvement |
| Prefill MAPE | 2.34% | ~same expected | Interaction terms are zero for pure prefill |
| Decode MAPE | 6.11% | ~same expected | Interaction terms are zero for pure decode |
| Overfitting risk | Low | Low | Only 2 extra DOF on 8,822 mixed samples |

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

With fitted numeric values (pending real-data fit, synthetic values shown):

```
T_pd(f, B) = (1/f) * ( 10000  * has_prefill
                       + 3.821e-04  * sum(l_q^2)
                       + 6.537e-03  * sum(l_q*l_kv)
                       + 143.17     * sum(l_q)
                       + 6.270e-02  * num_decode * sum(l_q) )
           + (1/f^0.9823) * ( 15000  * has_decode
                               + 0.1525 * sum(l_kv_decode)
                               + 60.36  * num_decode
                               + 2.219e-02 * sum(l_kv_decode) * has_prefill )
           + 5.93
```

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

### Step 3 (optional): Synthetic validation

To verify the code works without real data:

```bash
python fitting_script_interaction.py --synthetic
```

This generates 5,000 synthetic batches with known interaction effects (d_1=0.08, d_2=0.015), fits both models, and checks that the 11-param model recovers the interaction terms and improves mixed MAPE.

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
