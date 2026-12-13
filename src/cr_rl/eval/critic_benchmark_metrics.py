"""Unbiased, Unclipped Critic & Counterfactual-Q Evaluation Metrics with Bootstrap 95% CIs.

Strictly follows the 6-point experimental evaluation protocol:
  1. Never clamps `true_err` to 0 when computing denoised `EV*`.
  2. Never computes denoised `EV*` on training sets (only on independent Val/Test sets where
     `V_phi(s)` is statistically independent of the MC sampling noise `G_bar_K - V^pi(s)`).
  3. Reports Raw EV, unclipped EV*, MSE, RMSE, MAE, Calibration Slope, Bias, Pearson r, Spearman rho.
  4. Computes bootstrap 95% confidence intervals by resampling independent root states / matches.
  5. Evaluates Counterfactual Q ranking accuracy, Top-1 action regret, and Advantage Pearson/Spearman/MAE
     against policy-weighted ground truth `A_GT(s,a) = Q_GT(s,a) - sum_b pi(b|s) Q_GT(s,b)`.
"""
from __future__ import annotations

from typing import Any
import numpy as np


def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_a = arr[order]
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    vx = float(np.var(x))
    vy = float(np.var(y))
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    return float(np.mean((x - np.mean(x)) * (y - np.mean(y))) / np.sqrt(vx * vy))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return _pearson(_rankdata_avg(x), _rankdata_avg(y))


def _core_value_stats(
    yp: np.ndarray,
    yt: np.ndarray,
    within_var: np.ndarray | None,
    k_ro: int,
    *,
    is_independent_eval: bool,
) -> dict[str, float]:
    var_t = float(np.var(yt))
    var_p = float(np.var(yp))
    mse = float(np.mean(np.square(yt - yp)))
    mae = float(np.mean(np.abs(yp - yt)))
    err_var = float(np.var(yt - yp))
    ev_raw = float(1.0 - err_var / var_t) if var_t > 1e-12 else float("nan")
    cov = float(np.mean((yt - np.mean(yt)) * (yp - np.mean(yp))))
    slope = float(cov / var_p) if var_p > 1e-12 else 0.0
    bias = float(np.mean(yp - yt))
    r = _pearson(yp, yt)
    rho = _spearman(yp, yt)

    # STRICT RULE: Only compute denoised EV* on independent Val/Test sets, and NEVER clamp true_err to 0!
    if is_independent_eval and within_var is not None and k_ro > 1:
        rem_noise = float(np.mean(within_var)) / float(k_ro)
        denom = var_t - rem_noise
        ev_star = float(1.0 - (err_var - rem_noise) / denom) if denom > 1e-6 else float("nan")
    else:
        ev_star = float("nan")

    return {
        "ev_raw": ev_raw,
        "ev_star": ev_star,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": mae,
        "slope": slope,
        "bias": bias,
        "pearson_r": r,
        "spearman_rho": rho,
    }


def eval_value_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    within_var: np.ndarray | None = None,
    *,
    k_ro: int = 32,
    is_independent_eval: bool = True,
    n_boot: int = 1000,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Compute unclipped value metrics + bootstrap 95% CIs by resampling independent root states."""
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    wv = np.asarray(within_var, dtype=np.float64) if within_var is not None else None
    n = len(yt)
    if n < 4:
        return {"n": int(n)}

    point = _core_value_stats(yp, yt, wv, k_ro, is_independent_eval=is_independent_eval)
    out: dict[str, Any] = {"n": int(n)}
    for k, v in point.items():
        out[k] = round(v, 5) if np.isfinite(v) else None

    if n_boot > 0 and n >= 8:
        rng = np.random.default_rng(seed)
        boot_keys = ("ev_raw", "ev_star", "pearson_r", "spearman_rho", "mae", "slope")
        boot_vals = {k: [] for k in boot_keys}
        idx_mat = rng.integers(0, n, size=(n_boot, n))
        for b in range(n_boot):
            bi = idx_mat[b]
            st = _core_value_stats(
                yp[bi], yt[bi], (wv[bi] if wv is not None else None), k_ro, is_independent_eval=is_independent_eval
            )
            for k in boot_keys:
                if np.isfinite(st[k]):
                    boot_vals[k].append(st[k])
        ci95 = {}
        for k in boot_keys:
            if len(boot_vals[k]) >= 20:
                lo, hi = np.percentile(boot_vals[k], [2.5, 97.5])
                ci95[k] = [round(float(lo), 4), round(float(hi), 4)]
        out["ci95"] = ci95
    return out


def eval_mc_split_full(
    y_pred: np.ndarray,
    items: list[dict[str, Any]],
    *,
    k_ro: int = 32,
    is_independent_eval: bool = True,
    n_boot: int = 1000,
) -> dict[str, Any]:
    yt = np.asarray([it["v_mc"] for it in items], dtype=np.float64)
    wv = np.asarray([it["within_var"] for it in items], dtype=np.float64)
    ph = np.asarray([it["phase"] for it in items], dtype=np.int32)
    cl = np.asarray([it["is_clash"] for it in items], dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.float64)
    return {
        "overall": eval_value_metrics(yp, yt, wv, k_ro=k_ro, is_independent_eval=is_independent_eval, n_boot=n_boot),
        "early": eval_value_metrics(yp[ph == 0], yt[ph == 0], wv[ph == 0], k_ro=k_ro, is_independent_eval=is_independent_eval, n_boot=n_boot // 2),
        "mid": eval_value_metrics(yp[ph == 1], yt[ph == 1], wv[ph == 1], k_ro=k_ro, is_independent_eval=is_independent_eval, n_boot=n_boot // 2),
        "late": eval_value_metrics(yp[ph == 2], yt[ph == 2], wv[ph == 2], k_ro=k_ro, is_independent_eval=is_independent_eval, n_boot=n_boot // 2),
        "active_clash": eval_value_metrics(yp[cl == 1], yt[cl == 1], wv[cl == 1], k_ro=k_ro, is_independent_eval=is_independent_eval, n_boot=n_boot // 2),
        "calm_nonclash": eval_value_metrics(yp[cl == 0], yt[cl == 0], wv[cl == 0], k_ro=k_ro, is_independent_eval=is_independent_eval, n_boot=n_boot // 2),
    }


def _cfq_stats_on_indices(
    q_hat_list: list[np.ndarray],
    adv_hat_list: list[np.ndarray],
    records: list[dict[str, Any]],
    indices: np.ndarray,
    gap_threshold: float,
) -> dict[str, float]:
    pair_ok_all = 0
    pair_tot_all = 0
    pair_ok_gap = 0
    pair_tot_gap = 0
    regrets = []
    adv_p_all = []
    adv_t_all = []

    for idx in indices:
        rec = records[int(idx)]
        qg = np.asarray(rec["q_gt"], dtype=np.float64)
        ag = np.asarray(rec["adv_gt"], dtype=np.float64)
        qh = np.asarray(q_hat_list[int(idx)], dtype=np.float64)
        ah = np.asarray(adv_hat_list[int(idx)], dtype=np.float64)
        n_a = len(qg)
        if n_a < 2:
            continue
        best_pred = int(np.argmax(qh))
        regrets.append(float(np.max(qg) - qg[best_pred]))
        adv_p_all.append(ah)
        adv_t_all.append(ag)
        for i in range(n_a):
            for j in range(i + 1, n_a):
                dg = qg[i] - qg[j]
                dh = qh[i] - qh[j]
                if abs(dg) < 1e-6:
                    continue
                ok = int((dg > 0.0 and dh > 0.0) or (dg < 0.0 and dh < 0.0))
                pair_tot_all += 1
                pair_ok_all += ok
                if abs(dg) >= gap_threshold:
                    pair_tot_gap += 1
                    pair_ok_gap += ok

    ap = np.concatenate(adv_p_all) if adv_p_all else np.zeros(0)
    at = np.concatenate(adv_t_all) if adv_t_all else np.zeros(0)
    return {
        "pairwise_acc_all": float(pair_ok_all / max(1, pair_tot_all)),
        "pairwise_acc_gap08": float(pair_ok_gap / max(1, pair_tot_gap)),
        "top1_regret": float(np.mean(regrets)) if regrets else float("nan"),
        "adv_pearson_r": _pearson(ap, at),
        "adv_spearman_rho": _spearman(ap, at),
        "adv_mae": float(np.mean(np.abs(ap - at))) if len(ap) else float("nan"),
        "adv_rmse": float(np.sqrt(np.mean(np.square(ap - at)))) if len(ap) else float("nan"),
        "n_pairs_gap08": int(pair_tot_gap),
    }


def eval_cfq_metrics(
    q_hat_list: list[np.ndarray],
    adv_hat_list: list[np.ndarray],
    records: list[dict[str, Any]],
    *,
    gap_threshold: float = 0.08,
    n_boot: int = 1000,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Evaluate Counterfactual Q ordering, Top-1 regret, and Advantage accuracy with state-level bootstrap 95% CIs."""
    n = len(records)
    all_idx = np.arange(n)
    point = _cfq_stats_on_indices(q_hat_list, adv_hat_list, records, all_idx, gap_threshold)
    out: dict[str, Any] = {"n_states": int(n)}
    for k, v in point.items():
        out[k] = round(v, 5) if isinstance(v, float) and np.isfinite(v) else v

    if n_boot > 0 and n >= 8:
        rng = np.random.default_rng(seed)
        boot_keys = ("pairwise_acc_all", "pairwise_acc_gap08", "top1_regret", "adv_pearson_r", "adv_spearman_rho", "adv_mae")
        boot_vals = {k: [] for k in boot_keys}
        idx_mat = rng.integers(0, n, size=(n_boot, n))
        for b in range(n_boot):
            st = _cfq_stats_on_indices(q_hat_list, adv_hat_list, records, idx_mat[b], gap_threshold)
            for k in boot_keys:
                if np.isfinite(st[k]):
                    boot_vals[k].append(st[k])
        ci95 = {}
        for k in boot_keys:
            if len(boot_vals[k]) >= 20:
                lo, hi = np.percentile(boot_vals[k], [2.5, 97.5])
                ci95[k] = [round(float(lo), 4), round(float(hi), 4)]
        out["ci95"] = ci95
    return out
