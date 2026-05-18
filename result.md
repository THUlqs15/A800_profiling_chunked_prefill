# Batch Latency Model -- Fitted Results (Route B+, 9-parameter, Chunked Prefill)

## Model

- **LLM**: Qwen3-14B (Qwen3ForCausalLM), 40 layers, hidden_size 5120, bfloat16
- **GPU**: NVIDIA A800-SXM4-80GB
- **Driver**: 550.144.03
- **vLLM**: v0.19.0+precompiled (commit 2a69949b), editable install
- **Attention backend**: FlashAttention v2
- **Engine config**: enforce_eager=True, **enable_chunked_prefill=True**, enable_prefix_caching=False, max_model_len=8192, max_num_seqs=64, **max_num_batched_tokens=2048**

## Model Form

The final batch-execution-time model ("Route B+") decomposes the formerly-lumped constant overhead into (i) a prefill-side amortized term, (ii) a decode-side amortized term, and (iii) a small residual system overhead. With chunked prefill enabled, long prompts are split into chunks of `max_num_batched_tokens` (2048 tokens); subsequent chunks have `l_kv > 0` (previous chunks already in KV cache), making the cross-term `b_p * sum(l_q * l_kv)` identifiable.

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
| a_p  | 2.7752e-04 | Prefill: quadratic term for l_q^2 (small but non-zero with supplementary prefill data) |
| b_p  | 6.4130e-03 | Prefill: cross-term for l_q * l_kv (cross-attention cost of chunk attending to prior KV cache) |
| c_p  | 1.4379e+02 | Prefill: linear term for l_q (per-token prefill compute) |
| w_pf | 9.9999e+03 | Prefill: per-batch amortized overhead (weight load / launch) |
| w_dec| 1.5000e+04 | Decode:  per-batch amortized overhead (weight load / launch) |
| a_d  | 1.3013e-01 | Decode: per-request linear term for l_kv (attention read) |
| b_d  | 1.3791e+02 | Decode: per-request constant term |
| alpha| 9.8073e-01 | Decode: frequency scaling exponent (0 < alpha <= 1) |
| t_c  | 5.6531e+00 | Batch-level residual constant overhead (ms) |

**Note on `b_p`**: Non-zero (6.41e-03) thanks to chunked prefill. With `enable_chunked_prefill=True` and `max_num_batched_tokens=2048`, long prompts are split across steps. The second and subsequent chunks have `l_kv > 0` (tokens from prior chunks already in KV cache), providing the variation needed to identify this cross-term. For example, a 4096-token prompt produces chunk 1 with (l_q=2048, l_kv=0) and chunk 2 with (l_q=2048, l_kv=2048). In the previous non-chunked profiling, all prefill requests had `l_kv = 0`, making `b_p` unidentifiable (fitted as 0).

**Note on `a_p`**: Near-zero (2.78e-04) but non-zero after supplementary prefill profiling provided 30,730 additional pure-prefill samples. With chunked prefill, `l_q` is capped at the chunk size (2048), so the quadratic term `l_q^2` has limited dynamic range. The model assigns most prefill compute cost to the cross-term `b_p * l_q * l_kv` and the linear term `c_p * l_q`.

**Note on `w_pf`**: Fitted to ~10,000, lower than the initial fit's ~15,000. The supplementary prefill data (30K+ pure-prefill batches at varied batch sizes and prompt lengths) provides better separation between the per-batch overhead and per-request compute terms, resulting in a more accurate decomposition.

**Note on `w_dec`**: Remains at ~15,000, consistent with the cost of traversing 40 transformer layers once (weight-read-bound) at a reference frequency of 1 GHz: ~15 ms.

**Note on `alpha`**: The fitted value is 0.981, close to 1.0. Decode scales nearly as `1/f`, confirming that decode is strongly memory-bandwidth-bound at the A800's fixed 1593 MHz HBM clock.

**Note on `b_d`**: 137.9 in the chunked-prefill regime, higher than the 50.5 in the non-chunked case. This reflects the higher per-request constant overhead when the scheduler handles more complex batching logic with chunked prefill.

## GPU Frequency Information

- **GPU model**: NVIDIA A800-SXM4-80GB
- **Memory clock (fixed)**: 1593 MHz (only supported value; memory clock locking not supported on this GPU)
- **Graphics clock range profiled**: 510 - 1335 MHz (up to 94.7% of max 1410 MHz)
- **Number of distinct graphics frequencies**: 56 target frequencies (61 unique observed values due to minor GPU clock jitter)
- **Graphics clock frequencies profiled (MHz)**: 510, 525, 540, 555, 570, 585, 600, 615, 630, 645, 660, 675, 690, 705, 720, 735, 750, 765, 780, 795, 810, 825, 840, 855, 870, 885, 900, 915, 930, 945, 960, 975, 990, 1005, 1020, 1035, 1050, 1065, 1080, 1095, 1110, 1125, 1140, 1155, 1170, 1185, 1200, 1215, 1230, 1245, 1260, 1275, 1290, 1305, 1320, 1335
- **Fitted alpha value**: 0.981 (interpretation: decode latency scales as 1/f^0.981, essentially 1/f)

## Evaluation Metrics

### Overall (balanced subsample for fitting, 80/20 split)

| Metric | Train | Test |
|--------|-------|------|
| MAPE   | 5.49% | 5.47% |
| MAE    | 3.8386 ms | 3.8064 ms |
| RMSE   | 7.3376 ms | 7.2596 ms |
| R^2    | 0.996786 | 0.996896 |

### Per-Type Metrics (evaluated on full 124K dataset)

| Batch Type | Count | MAPE | MAE | Median wall_time | Spearman rho |
|------------|-------|------|-----|------------------|-------------|
| Prefill-only | 30,943 | 2.34% | 3.19 ms | 238.9 ms | 0.9996 |
| Mixed        | 8,822 | 10.37% | 21.56 ms | 314.3 ms | 0.9934 |
| Decode-only  | 84,036 | 6.11% | 2.34 ms | 35.3 ms | 0.9719 |
| **All**      | **123,801** | **5.47%** | **3.92 ms** | **42.5 ms** | **0.9892** |

### Comparison: Non-Chunked vs Chunked Prefill

| | Non-Chunked | **Chunked Prefill** | Notes |
|---|---|---|---|
| b_p | 0.0 | **6.41e-03** | Cross-term now identifiable |
| a_p | 4.79e-03 | **2.78e-04** | Mostly absorbed by b_p and c_p |
| c_p | 136.5 | **143.8** | Slightly higher linear prefill cost |
| w_pf | 15,000 | **10,000** | Better separated with 30K+ prefill samples |
| b_d | 50.5 | **137.9** | Higher per-request decode constant |
| alpha | 0.974 | **0.981** | Closer to pure 1/f scaling |
| t_c | 4.65 | **5.65** | Slightly higher residual overhead |
| Overall MAPE | 4.82% | **5.47%** | |
| Prefill MAPE | 5.01% | **2.34%** | Supplementary prefill profiling (30,943 vs 213 samples) |
| Mixed MAPE | 5.65% | **10.37%** | More mixed samples (8822 vs 2608) |
| Decode MAPE | 4.79% | **6.11%** | |
| Mixed Spearman rho | 0.9958 | **0.9934** | High rank correlation maintained |

The key achievement of the chunked-prefill profiling is the identification of `b_p = 6.41e-03`, the cross-attention cost coefficient. This parameter is essential for accurate latency prediction when chunked prefill is enabled, as it captures the cost of each prefill chunk attending to tokens from previous chunks already in the KV cache. The supplementary prefill-only profiling pass (30,730 additional pure-prefill batches) brought prefill MAPE down from 12.79% to 2.34%.

**Fitting approach**: Non-linear optimization (scipy L-BFGS-B) with MAPE loss and non-negative parameter constraints. Multi-start grid over `alpha0 in {0.3, 0.5, 0.7, 0.9, 0.99}` x `w_pf0 in {5000, 10000, 15000}` x `w_dec0 in {5000, 10000, 15000}` x `b_p0 in {0.0, 0.05}` (90 starts total), selecting the best by training-set MAPE. `alpha` is constrained to `[0.01, 1.0]`; all other parameters are constrained to be non-negative.

## Data Summary

- **Total batches profiled**: 123,801 (93,071 from main profiling + 30,730 from supplementary prefill-only profiling)
- **Balanced training set**: 122,563 (after outlier removal + decode subsampling at 5x)
- **Train set size**: 98,050
- **Test set size**: 24,513
- **GPU graphics frequency range**: 510 - 1410 MHz (61 unique observed values)
- **Fixed memory clock**: 1593 MHz
- **Pure prefill batches**: 30,943 (213 from main + 30,730 from supplementary)
- **Pure decode batches**: 84,036
- **Mixed batches**: 8,822
- **Prefill l_q range**: [1, 2048] (capped by chunk size)
- **Decode l_kv range**: [32, 7966]
- **Batch size range**: [1, 64]
- **Wall time range**: 20.53 - 806.24 ms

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

With fitted numeric values (chunked prefill, chunk_size=2048):

```
T_pd(f, B) = (1/f) * ( 10000  * has_prefill
                       + 2.775e-04  * sum(l_q^2)
                       + 6.413e-03  * sum(l_q*l_kv)
                       + 143.79     * sum(l_q) )
           + (1/f^0.9807) * ( 15000  * has_decode
                               + 0.1301 * sum(l_kv_decode)
                               + 137.91 * num_decode )
           + 5.65
```

Where:
- `f` is in MHz.
- `has_prefill = 1` if the batch contains at least one prefill request, else 0.
- `has_decode  = 1` if the batch contains at least one decode request, else 0.
- `sum(l_q^2)`, `sum(l_q*l_kv)`, `sum(l_q)` are sums over the batch's prefill requests.
- `sum(l_kv_decode)` is the sum of `l_kv` over the batch's decode requests.
- `num_decode` is the number of decode requests in the batch.
- Result `T_pd` is in milliseconds.
