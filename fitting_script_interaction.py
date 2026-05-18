#!/usr/bin/env python3
"""
Fitting script with prefill-decode interaction terms (11-parameter model).

Extends the Route B+ 9-parameter model with two interaction terms to capture
resource competition between prefill and decode in mixed batches:

  T_pd(f, B) = (1/f) * [w_pf * I{has_prefill}
                        + a_p * sum(l_q^2)
                        + b_p * sum(l_q * l_kv)
                        + c_p * sum(l_q)
                        + d_1 * num_decode * sum_lq]
             + (1/f^alpha) * [w_dec * I{has_decode}
                              + a_d * sum(l_kv_decode)
                              + b_d * num_decode
                              + d_2 * sum_lkv_decode * I{has_prefill}]
             + t_c

d_1: prefill compute slows down proportionally to the number of decode requests
     sharing the batch (SM / bandwidth competition).
d_2: decode KV-cache reads become slower when prefill is present in the batch
     (cache eviction / bandwidth competition).

Usage:
    # On real data:
    python fitting_script_interaction.py \
        --input profiling_data.jsonl prefill_profiling_data.jsonl \
        --output-dir .

    # Synthetic validation (no data files needed):
    python fitting_script_interaction.py --synthetic
"""

import argparse
import json
import os

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------- Data loading & feature extraction ----------

def load_profiling_data(filepath):
    records = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def compute_features(records):
    n = len(records)
    f = np.zeros(n)
    sum_lq_sq = np.zeros(n)
    sum_lq_lkv = np.zeros(n)
    sum_lq = np.zeros(n)
    sum_lkv_decode = np.zeros(n)
    num_decode = np.zeros(n)
    has_prefill = np.zeros(n)
    has_decode = np.zeros(n)
    y = np.zeros(n)
    btype = []

    for i, rec in enumerate(records):
        f[i] = rec["gpu_freq_mhz"]
        y[i] = rec["wall_time_ms"]
        types = set()
        for req in rec["requests"]:
            l_q = req["l_q"]
            l_kv = req["l_kv"]
            types.add(req["type"])
            if req["type"] == "prefill":
                sum_lq_sq[i] += l_q ** 2
                sum_lq_lkv[i] += l_q * l_kv
                sum_lq[i] += l_q
            else:
                sum_lkv_decode[i] += l_kv
                num_decode[i] += 1
        has_prefill[i] = 1.0 if "prefill" in types else 0.0
        has_decode[i] = 1.0 if "decode" in types else 0.0
        if types == {"prefill"}:
            btype.append("prefill")
        elif types == {"decode"}:
            btype.append("decode")
        else:
            btype.append("mixed")

    num_decode_x_sum_lq = num_decode * sum_lq
    sum_lkv_decode_x_has_prefill = sum_lkv_decode * has_prefill

    features = {
        "f": f,
        "sum_lq_sq": sum_lq_sq,
        "sum_lq_lkv": sum_lq_lkv,
        "sum_lq": sum_lq,
        "sum_lkv_decode": sum_lkv_decode,
        "num_decode": num_decode,
        "has_prefill": has_prefill,
        "has_decode": has_decode,
        "num_decode_x_sum_lq": num_decode_x_sum_lq,
        "sum_lkv_decode_x_has_prefill": sum_lkv_decode_x_has_prefill,
    }
    return features, y, np.array(btype)


# ---------- Original 9-param model ----------

def predict_9param(params, features):
    a_p, b_p, c_p, w_pf, w_dec, a_d, b_d, alpha, t_c = params
    f = features["f"]
    alpha_c = np.clip(alpha, 0.01, 1.0)
    f_alpha = np.power(f, alpha_c)
    prefill_term = (w_pf * features["has_prefill"]
                    + a_p * features["sum_lq_sq"]
                    + b_p * features["sum_lq_lkv"]
                    + c_p * features["sum_lq"])
    decode_term = (w_dec * features["has_decode"]
                   + a_d * features["sum_lkv_decode"]
                   + b_d * features["num_decode"])
    return prefill_term / f + decode_term / f_alpha + t_c


def fit_9param(features, y):
    def loss(p):
        y_pred = predict_9param(p, features)
        mask = y > 0
        return np.mean(np.abs((y[mask] - y_pred[mask]) / y[mask]))

    bounds = [
        (0.0, None), (0.0, None), (0.0, None),
        (0.0, None), (0.0, None),
        (0.0, None), (0.0, None),
        (0.01, 1.0), (0.0, None),
    ]
    best, best_loss = None, float("inf")
    for a0 in (0.3, 0.5, 0.7, 0.9, 0.99):
        for wpf0 in (5000.0, 10000.0, 15000.0):
            for wdec0 in (5000.0, 10000.0, 15000.0):
                for bp0 in (0.0, 0.05):
                    x0 = [0.002, bp0, 140.0, wpf0, wdec0, 0.05, 50.0, a0, 5.0]
                    res = minimize(loss, x0, method="L-BFGS-B",
                                   bounds=bounds,
                                   options={"maxiter": 15000, "ftol": 1e-12})
                    if res.fun < best_loss:
                        best_loss, best = res.fun, res.x
    return best


# ---------- Extended 11-param model ----------

def predict_11param(params, features):
    a_p, b_p, c_p, w_pf, w_dec, a_d, b_d, alpha, t_c, d_1, d_2 = params
    f = features["f"]
    alpha_c = np.clip(alpha, 0.01, 1.0)
    f_alpha = np.power(f, alpha_c)
    prefill_term = (w_pf * features["has_prefill"]
                    + a_p * features["sum_lq_sq"]
                    + b_p * features["sum_lq_lkv"]
                    + c_p * features["sum_lq"]
                    + d_1 * features["num_decode_x_sum_lq"])
    decode_term = (w_dec * features["has_decode"]
                   + a_d * features["sum_lkv_decode"]
                   + b_d * features["num_decode"]
                   + d_2 * features["sum_lkv_decode_x_has_prefill"])
    return prefill_term / f + decode_term / f_alpha + t_c


def fit_11param(features, y):
    def loss(p):
        y_pred = predict_11param(p, features)
        mask = y > 0
        return np.mean(np.abs((y[mask] - y_pred[mask]) / y[mask]))

    bounds = [
        (0.0, None), (0.0, None), (0.0, None),  # a_p, b_p, c_p
        (0.0, None), (0.0, None),                # w_pf, w_dec
        (0.0, None), (0.0, None),                # a_d, b_d
        (0.01, 1.0), (0.0, None),                # alpha, t_c
        (0.0, None), (0.0, None),                # d_1, d_2
    ]
    best, best_loss = None, float("inf")
    for a0 in (0.3, 0.5, 0.7, 0.9, 0.99):
        for wpf0 in (5000.0, 10000.0, 15000.0):
            for wdec0 in (5000.0, 10000.0, 15000.0):
                for bp0 in (0.0, 0.05):
                    for d10 in (0.0, 0.01):
                        for d20 in (0.0, 0.01):
                            x0 = [0.002, bp0, 140.0, wpf0, wdec0,
                                  0.05, 50.0, a0, 5.0, d10, d20]
                            res = minimize(loss, x0, method="L-BFGS-B",
                                           bounds=bounds,
                                           options={"maxiter": 15000,
                                                    "ftol": 1e-12})
                            if res.fun < best_loss:
                                best_loss, best = res.fun, res.x
    return best


# ---------- Evaluation ----------

def compute_mape(y_true, y_pred):
    mask = y_true > 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate(predict_fn, params, features, y, label=""):
    y_pred = predict_fn(params, features)
    mape = compute_mape(y, y_pred)
    mae = float(mean_absolute_error(y, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
    r2 = float(r2_score(y, y_pred))
    if label:
        print(f"  {label}: MAPE={mape:.2f}%  MAE={mae:.4f}ms  RMSE={rmse:.4f}ms  R2={r2:.6f}")
    return {"mape": mape, "mae": mae, "rmse": rmse, "r2": r2}


def evaluate_per_type(predict_fn, params, features, y, btype, label=""):
    y_pred = predict_fn(params, features)
    results = {}
    for bt in ("prefill", "mixed", "decode", "ALL"):
        mask = np.ones(len(y), dtype=bool) if bt == "ALL" else (btype == bt)
        if mask.sum() == 0:
            continue
        yt, yp = y[mask], y_pred[mask]
        mape = compute_mape(yt, yp)
        mae = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        r2 = float(r2_score(yt, yp)) if mask.sum() > 1 else 0.0
        med = float(np.median(yt))
        rho = float(spearmanr(yt, yp)[0]) if mask.sum() > 2 else 0.0
        results[bt] = {
            "count": int(mask.sum()), "mape": mape, "mae": mae,
            "rmse": rmse, "r2": r2, "median_wt": med, "spearman_rho": rho,
        }
    if label:
        print(f"\n  {label}:")
        for bt in ("prefill", "mixed", "decode", "ALL"):
            if bt in results:
                r = results[bt]
                print(f"    {bt:8s} n={r['count']:6d}  MAPE={r['mape']:6.2f}%  "
                      f"MAE={r['mae']:7.3f}ms  median_wt={r['median_wt']:7.1f}ms  "
                      f"rho={r['spearman_rho']:.4f}")
    return results


# ---------- Synthetic data generation ----------

def generate_synthetic_data(n_total=5000, seed=42):
    rng = np.random.RandomState(seed)

    TRUE_PARAMS_9 = {
        "a_p": 2.78e-04, "b_p": 6.41e-03, "c_p": 143.8,
        "w_pf": 10000.0, "w_dec": 15000.0,
        "a_d": 0.130, "b_d": 137.9, "alpha": 0.981, "t_c": 5.65,
    }
    TRUE_D1 = 0.08
    TRUE_D2 = 0.015

    records = []
    freqs = np.arange(510, 1340, 15)
    n_prefill = int(n_total * 0.25)
    n_decode = int(n_total * 0.55)
    n_mixed = n_total - n_prefill - n_decode

    for batch_type, count in [("prefill", n_prefill),
                               ("decode", n_decode),
                               ("mixed", n_mixed)]:
        for _ in range(count):
            f = rng.choice(freqs)
            requests = []
            if batch_type == "prefill":
                n_pf = rng.randint(1, 7)
                for __ in range(n_pf):
                    l_q = rng.choice([128, 256, 512, 1024, 2048])
                    l_kv = rng.choice([0, 0, 0, 512, 1024, 2048]) if l_q <= 2048 else 0
                    requests.append({"type": "prefill", "l_q": l_q, "l_kv": l_kv})
            elif batch_type == "decode":
                n_dc = rng.randint(1, 50)
                for __ in range(n_dc):
                    l_kv = rng.randint(32, 7000)
                    requests.append({"type": "decode", "l_q": 1, "l_kv": l_kv})
            else:
                n_pf = rng.randint(1, 4)
                n_dc = rng.randint(1, 40)
                for __ in range(n_pf):
                    l_q = rng.choice([128, 256, 512, 1024, 2048])
                    l_kv = rng.choice([0, 512, 1024, 2048, 4096])
                    requests.append({"type": "prefill", "l_q": l_q, "l_kv": l_kv})
                for __ in range(n_dc):
                    l_kv = rng.randint(32, 7000)
                    requests.append({"type": "decode", "l_q": 1, "l_kv": l_kv})

            p = TRUE_PARAMS_9
            alpha_c = p["alpha"]
            sum_lq = sum(r["l_q"] for r in requests if r["type"] == "prefill")
            sum_lq_sq = sum(r["l_q"] ** 2 for r in requests if r["type"] == "prefill")
            sum_lq_lkv = sum(r["l_q"] * r["l_kv"] for r in requests if r["type"] == "prefill")
            sum_lkv_dec = sum(r["l_kv"] for r in requests if r["type"] == "decode")
            n_dec = sum(1 for r in requests if r["type"] == "decode")
            hp = 1.0 if any(r["type"] == "prefill" for r in requests) else 0.0
            hd = 1.0 if any(r["type"] == "decode" for r in requests) else 0.0

            prefill_term = (p["w_pf"] * hp + p["a_p"] * sum_lq_sq
                            + p["b_p"] * sum_lq_lkv + p["c_p"] * sum_lq
                            + TRUE_D1 * n_dec * sum_lq)
            decode_term = (p["w_dec"] * hd + p["a_d"] * sum_lkv_dec
                           + p["b_d"] * n_dec
                           + TRUE_D2 * sum_lkv_dec * hp)
            wall_time = prefill_term / f + decode_term / (f ** alpha_c) + p["t_c"]
            noise = rng.normal(0, wall_time * 0.03)
            wall_time = max(wall_time + noise, 1.0)

            records.append({
                "gpu_freq_mhz": int(f),
                "wall_time_ms": wall_time,
                "num_requests": len(requests),
                "requests": requests,
            })

    rng.shuffle(records)
    return records, TRUE_D1, TRUE_D2


# ---------- Main ----------

def run_on_data(records, output_dir, seed=42):
    np.random.seed(seed)

    records = [r for r in records
               if r["num_requests"] > 0 and r.get("gpu_freq_mhz", 0) > 0]
    print(f"After basic filter: {len(records)} records")

    features_all, y_all, btype_all = compute_features(records)
    n_prefill = int((btype_all == "prefill").sum())
    n_decode = int((btype_all == "decode").sum())
    n_mixed = int((btype_all == "mixed").sum())
    print(f"  Prefill: {n_prefill}  Decode: {n_decode}  Mixed: {n_mixed}")

    # Outlier removal
    p99, p01 = np.percentile(y_all, 99.5), np.percentile(y_all, 0.5)
    keep = (y_all <= p99) & (y_all >= p01)

    # Balance
    rng = np.random.RandomState(seed)
    idx_p = np.where(keep & (btype_all == "prefill"))[0]
    idx_d = np.where(keep & (btype_all == "decode"))[0]
    idx_m = np.where(keep & (btype_all == "mixed"))[0]
    max_decode = 5 * (len(idx_p) + len(idx_m))
    if len(idx_d) > max_decode:
        idx_d = rng.choice(idx_d, size=max_decode, replace=False)
        print(f"  Balanced: subsampled decode-only to {len(idx_d)}")
    balanced_idx = np.concatenate([idx_p, idx_d, idx_m])
    rng.shuffle(balanced_idx)

    split = int(0.8 * len(balanced_idx))
    train_idx = balanced_idx[:split]
    test_idx = balanced_idx[split:]
    print(f"  Train: {len(train_idx)}  Test: {len(test_idx)}")

    features_train = {k: v[train_idx] for k, v in features_all.items()}
    features_test = {k: v[test_idx] for k, v in features_all.items()}
    y_train, y_test = y_all[train_idx], y_all[test_idx]

    # ===== Fit 9-param model =====
    print("\n" + "=" * 70)
    print("Fitting 9-parameter model (original Route B+)")
    print("=" * 70)
    p9 = fit_9param(features_train, y_train)
    p9_names = ["a_p", "b_p", "c_p", "w_pf", "w_dec", "a_d", "b_d", "alpha", "t_c"]
    print("\n  Fitted parameters:")
    for name, val in zip(p9_names, p9):
        print(f"    {name:6s} = {val:.6e}")
    evaluate(predict_9param, p9, features_train, y_train, "Train")
    evaluate(predict_9param, p9, features_test, y_test, "Test")
    res_9 = evaluate_per_type(predict_9param, p9, features_all, y_all,
                              btype_all, "Per-type (full dataset)")

    # ===== Fit 11-param model =====
    print("\n" + "=" * 70)
    print("Fitting 11-parameter model (with interaction terms)")
    print("=" * 70)
    p11 = fit_11param(features_train, y_train)
    p11_names = ["a_p", "b_p", "c_p", "w_pf", "w_dec", "a_d", "b_d",
                 "alpha", "t_c", "d_1", "d_2"]
    print("\n  Fitted parameters:")
    for name, val in zip(p11_names, p11):
        print(f"    {name:6s} = {val:.6e}")
    evaluate(predict_11param, p11, features_train, y_train, "Train")
    evaluate(predict_11param, p11, features_test, y_test, "Test")
    res_11 = evaluate_per_type(predict_11param, p11, features_all, y_all,
                               btype_all, "Per-type (full dataset)")

    # ===== Comparison =====
    print("\n" + "=" * 70)
    print("COMPARISON: 9-param vs 11-param")
    print("=" * 70)
    print(f"\n  {'Type':8s} {'9p MAPE':>10s} {'11p MAPE':>10s} {'Delta':>10s} {'Improved?':>10s}")
    print(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for bt in ("prefill", "mixed", "decode", "ALL"):
        if bt in res_9 and bt in res_11:
            m9 = res_9[bt]["mape"]
            m11 = res_11[bt]["mape"]
            delta = m11 - m9
            improved = "YES" if delta < -0.1 else ("~same" if abs(delta) < 0.1 else "no")
            print(f"  {bt:8s} {m9:9.2f}% {m11:9.2f}% {delta:+9.2f}% {improved:>10s}")

    print(f"\n  Interaction term values:")
    print(f"    d_1 (num_decode * sum_lq)                = {p11[9]:.6e}")
    print(f"    d_2 (sum_lkv_decode * has_prefill)       = {p11[10]:.6e}")

    # Save results
    if output_dir:
        params_9 = dict(zip(p9_names, [float(v) for v in p9]))
        params_11 = dict(zip(p11_names, [float(v) for v in p11]))
        output = {
            "model_9param": {
                "params": params_9,
                "per_type": {k: {kk: vv for kk, vv in v.items()}
                             for k, v in res_9.items()},
            },
            "model_11param": {
                "model_form": (
                    "T_pd(f, B) = (1/f)*(w_pf*I{has_prefill} + a_p*sum(l_q^2) "
                    "+ b_p*sum(l_q*l_kv) + c_p*sum(l_q) "
                    "+ d_1*num_decode*sum_lq) + "
                    "(1/f^alpha)*(w_dec*I{has_decode} + a_d*sum(l_kv_decode) "
                    "+ b_d*num_decode + d_2*sum_lkv_decode*I{has_prefill}) + t_c"
                ),
                "params": params_11,
                "per_type": {k: {kk: vv for kk, vv in v.items()}
                             for k, v in res_11.items()},
            },
            "comparison": {
                bt: {
                    "mape_9p": res_9[bt]["mape"],
                    "mape_11p": res_11[bt]["mape"],
                    "delta": res_11[bt]["mape"] - res_9[bt]["mape"],
                }
                for bt in ("prefill", "mixed", "decode", "ALL")
                if bt in res_9 and bt in res_11
            },
        }
        out_path = os.path.join(output_dir, "fitted_params_interaction.json")
        with open(out_path, "w") as fp:
            json.dump(output, fp, indent=2)
        print(f"\n  Results saved to {out_path}")

    return res_9, res_11


def main():
    parser = argparse.ArgumentParser(
        description="Fit 11-param model with prefill-decode interaction terms")
    parser.add_argument("--input", type=str, nargs="+", default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic", action="store_true",
                        help="Run on synthetic data to validate code")
    args = parser.parse_args()

    if args.synthetic:
        print("=" * 70)
        print("SYNTHETIC DATA VALIDATION")
        print("=" * 70)
        records, true_d1, true_d2 = generate_synthetic_data(n_total=5000,
                                                             seed=args.seed)
        print(f"Generated {len(records)} synthetic batches")
        print(f"True interaction params: d_1={true_d1}, d_2={true_d2}")
        res_9, res_11 = run_on_data(records, args.output_dir, args.seed)

        print("\n" + "=" * 70)
        print("SYNTHETIC VALIDATION SUMMARY")
        print("=" * 70)
        if "mixed" in res_9 and "mixed" in res_11:
            m9 = res_9["mixed"]["mape"]
            m11 = res_11["mixed"]["mape"]
            print(f"  Mixed MAPE: 9-param={m9:.2f}% -> 11-param={m11:.2f}%")
            if m11 < m9 - 0.5:
                print("  PASS: interaction terms significantly reduced mixed MAPE")
            else:
                print("  NOTE: small or no improvement (may need tuning)")
        # d_1 and d_2 values are printed in the comparison output above
        return

    if args.input is None:
        parser.error("--input is required when not using --synthetic")

    records = []
    for input_file in args.input:
        print(f"Loading {input_file}...")
        file_records = load_profiling_data(input_file)
        print(f"  Loaded {len(file_records)} records")
        records.extend(file_records)
    print(f"Total: {len(records)} records")

    run_on_data(records, args.output_dir or ".", args.seed)


if __name__ == "__main__":
    main()
