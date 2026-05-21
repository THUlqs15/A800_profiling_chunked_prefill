# Batch Latency Model -- Fitted Results (Route B+, 9-parameter, Chunked Prefill)

## Model

- **LLM**: Qwen3-14B (Qwen3ForCausalLM), 40 layers, hidden_size 5120, bfloat16
- **GPU**: NVIDIA A800-SXM4-80GB
- **Driver**: 550.144.03
- **vLLM**: v0.19.0+precompiled (commit 2a69949b), editable install
- **Attention backend**: FlashAttention v2
- **Engine config**: enforce_eager=True, **enable_chunked_prefill=True**, enable_prefix_caching=False, max_model_len=8192, max_num_seqs=64, **max_num_batched_tokens=2048**

## Model Form

The batch-execution-time model ("Route B+") decomposes the formerly-lumped constant overhead into (i) a prefill-side amortized term, (ii) a decode-side amortized term, and (iii) a small residual system overhead. With chunked prefill enabled, long prompts are split into chunks of `max_num_batched_tokens` (2048 tokens); subsequent chunks have `l_kv > 0` (previous chunks already in KV cache), making the cross-term `b_p * sum(l_q * l_kv)` identifiable.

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

where `I{has_prefill} = 1` if the batch contains at least one prefill request (else 0), and similarly for `I{has_decode}`.

## Fitted Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| a_p  | 0.0000e+00 | Prefill: quadratic term for l_q^2 (driven to zero; absorbed by cross-term and linear term) |
| b_p  | 6.0000e-03 | Prefill: cross-term for l_q * l_kv (cross-attention cost of chunk attending to prior KV cache) |
| c_p  | 1.4555e+02 | Prefill: linear term for l_q (per-token prefill compute) |
| w_pf | 5.0002e+03 | Prefill: per-batch amortized overhead (weight load / launch) |
| w_dec| 1.5000e+04 | Decode:  per-batch amortized overhead (weight load / launch) |
| a_d  | 1.6748e-01 | Decode: per-request linear term for l_kv (attention read) |
| b_d  | 1.0264e+02 | Decode: per-request constant term |
| alpha| 9.8808e-01 | Decode: frequency scaling exponent (0 < alpha <= 1) |
| t_c  | 6.5821e+00 | Batch-level residual constant overhead (ms) |

**Note on `a_p`**: Driven to zero by the optimizer. With chunked prefill capping `l_q` at 2048, the quadratic term `l_q^2` has limited dynamic range. The model assigns all prefill compute cost to the cross-term `b_p * l_q * l_kv` and the linear term `c_p * l_q`.

**Note on `b_p`**: Non-zero (6.00e-03) thanks to chunked prefill. With `enable_chunked_prefill=True` and `max_num_batched_tokens=2048`, long prompts are split across steps. The second and subsequent chunks have `l_kv > 0` (tokens from prior chunks already in KV cache), providing the variation needed to identify this cross-term.

**Note on `w_pf`**: Fitted to ~5,000. The enriched dataset (with dedicated mixed profiling phase) provides better separation between the per-batch overhead and per-request compute terms.

**Note on `w_dec`**: Remains at ~15,000, consistent with the cost of traversing 40 transformer layers once (weight-read-bound) at a reference frequency of 1 GHz: ~15 ms.

**Note on `alpha`**: The fitted value is 0.988, close to 1.0. Decode scales nearly as `1/f`, confirming that decode is strongly memory-bandwidth-bound at the A800's fixed 1593 MHz HBM clock.

**Note on `b_d`**: 102.6 in this dataset, reflecting the per-request constant overhead when the scheduler handles chunked prefill batching logic.

## GPU Frequency Information

- **GPU model**: NVIDIA A800-SXM4-80GB
- **Memory clock (fixed)**: 1593 MHz (only supported value; memory clock locking not supported on this GPU)
- **Graphics clock range profiled**: 510 - 1335 MHz (up to 94.7% of max 1410 MHz)
- **Number of distinct graphics frequencies**: 56
- **Graphics clock frequencies profiled (MHz)**: 510, 525, 540, 555, 570, 585, 600, 615, 630, 645, 660, 675, 690, 705, 720, 735, 750, 765, 780, 795, 810, 825, 840, 855, 870, 885, 900, 915, 930, 945, 960, 975, 990, 1005, 1020, 1035, 1050, 1065, 1080, 1095, 1110, 1125, 1140, 1155, 1170, 1185, 1200, 1215, 1230, 1245, 1260, 1275, 1290, 1305, 1320, 1335
- **Fitted alpha value**: 0.988 (interpretation: decode latency scales as 1/f^0.988, essentially 1/f)

## Evaluation Metrics

### Overall (balanced subsample for fitting, 80/20 split)

| Metric | Train | Test |
|--------|-------|------|
| MAPE   | 4.57% | 4.58% |
| MAE    | 2.00 ms | 2.01 ms |
| RMSE   | 3.53 ms | 3.54 ms |
| R^2    | 0.9984 | 0.9984 |

### Per-Type Metrics (evaluated on full 379K dataset)

| Batch Type | Count | MAPE | MAE | RMSE | R² | Median wall_time | Spearman ρ |
|------------|-------|------|-----|------|----|------------------|------------|
| Prefill-only | 36,685 | 3.41% | 3.93 ms | 5.34 ms | 0.9988 | 233.3 ms | 0.9992 |
| Mixed        | 24,345 | 4.05% | 6.66 ms | 9.92 ms | 0.9961 | 147.6 ms | 0.9984 |
| Decode-only  | 318,252 | 4.73% | 1.41 ms | 2.09 ms | 0.9251 | 27.1 ms | 0.9543 |
| **All**      | **379,282** | **4.56%** | **1.99 ms** | **3.57 ms** | **0.9985** | **29.0 ms** | **0.9697** |

**Fitting approach**: Non-linear optimization (scipy L-BFGS-B) with MAPE loss and non-negative parameter constraints. Multi-start grid over `alpha0 in {0.3, 0.5, 0.7, 0.9, 0.99}` x `w_pf0 in {5000, 10000, 15000}` x `w_dec0 in {5000, 10000, 15000}` x `b_p0 in {0.0, 0.05}` (90 starts total), selecting the best by training-set MAPE. `alpha` is constrained to `[0.01, 1.0]`; all other parameters are constrained to be non-negative.

## Data Summary

- **Total batches profiled**: 379,282 (348,504 from main profiling + 30,778 from supplementary prefill-only profiling)
- **Balanced training set**: 354,798 (after outlier removal + decode subsampling at 5x)
- **Train set size**: 283,838
- **Test set size**: 70,960
- **GPU graphics frequency range**: 510 - 1335 MHz (56 frequency points)
- **Fixed memory clock**: 1593 MHz
- **Pure prefill batches**: 36,685 (5,907 from main + 30,778 from supplementary)
- **Pure decode batches**: 318,252
- **Mixed batches**: 24,345
- **Prefill l_q range**: [1, 2048] (capped by chunk size)
- **Decode l_kv range**: [32, 7566]
- **Batch size range**: [1, 64]

### Data Collection Details

The main profiling script (`profiling_script.py`) runs 5 phases per GPU frequency:
- **Phase A** (10%): Pure prefill, single request, varied l_q
- **Phase B** (8%): Batched prefill, varied batch sizes
- **Phase C** (14%): Pure decode, varied batch sizes and l_kv
- **Phase D** (30%): Mixed batch via continuous injection (natural proportions)
- **Phase E** (dedicated): Systematic mixed-batch profiling — maintains a persistent decode pool and injects prefill requests with controlled parameters: `num_decode ∈ {2,4,8,16,24,32,48}`, decode l_kv range (3 configs), prefill `l_q ∈ {128,256,512,1024,2048,4096}`, 2 reps each

Phase E is structure-driven (not time-limited) and produces ~435 mixed batches per frequency, ensuring sufficient mixed-batch coverage for accurate model fitting.

The supplementary prefill profiling (`prefill_profiling_script.py`) collects pure-prefill batches at varied prompt lengths and batch sizes.

## Usage

To predict batch execution time at GPU graphics clock `f` (MHz):

```
T_pd(f, B) = (1/f) * ( w_pf  * has_prefill
                       + a_p * sum(l_q^2)
                       + b_p * sum(l_q*l_kv)
                       + c_p * sum(l_q) )
           + (1/f^alpha) * ( w_dec * has_decode
                              + a_d * sum(l_kv_decode)
                              + b_d * num_decode )
           + t_c
```

With fitted numeric values (since `a_p = 0`, the quadratic term is omitted):

```
T_pd(f, B) = (1/f) * ( 5000   * has_prefill
                       + 6.000e-03  * sum(l_q*l_kv)
                       + 145.55     * sum(l_q) )
           + (1/f^0.9881) * ( 15000  * has_decode
                               + 0.1675 * sum(l_kv_decode)
                               + 102.64 * num_decode )
           + 6.58
```

Where:
- `f` is in MHz.
- `has_prefill = 1` if the batch contains at least one prefill request, else 0.
- `has_decode  = 1` if the batch contains at least one decode request, else 0.
- `sum(l_q^2)`, `sum(l_q*l_kv)`, `sum(l_q)` are sums over the batch's prefill requests.
- `sum(l_kv_decode)` is the sum of `l_kv` over the batch's decode requests.
- `num_decode` is the number of decode requests in the batch.
- Result `T_pd` is in milliseconds.
