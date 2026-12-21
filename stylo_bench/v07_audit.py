"""v0.7.0 post-run statistical audit & web/index.html injector.

Computes calibration, paired bootstrap CIs, McNemar exact tests, exposure-asymmetry
diagnostics, and exact changepoint posteriors across CPU and GPU paradigms using
existing stylo-bench primitives.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .extreme import pelt_1d, permutation_changepoint_test
from .pan_frontier import bayesian_changepoint_posterior


def binary_metrics(y_true: Sequence[int], scores: Sequence[float], probs: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, Brier, ECE, and threshold sensitivity for a binary predictor."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    n = len(y)

    # ROC-AUC via Mann-Whitney rank statistic (tie-safe, zero sklearn needed)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) > 0 and len(neg) > 0:
        u = float(stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic)
        roc_auc = u / float(len(pos) * len(neg))
    else:
        roc_auc = 0.0

    # Average precision (PR-AUC)
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, n + 1)
    ap = float(np.sum(prec[y_sorted == 1]) / max(1, int(np.sum(y == 1))))

    # Default accuracy at natural boundary (0.5 for probabilities, 0.0 for signed scores)
    p = np.asarray(probs, dtype=float) if probs is not None else None
    if p is not None:
        pred_nat = (p >= 0.5).astype(int)
        brier = float(np.mean((p - y) ** 2))
        ece = _compute_ece(y, p, n_bins=10)
    else:
        pred_nat = (s > 0.0).astype(int)
        # Sigmoid calibration reference omitted; caller supplies probs when available
        brier = None
        ece = None

    acc_nat = float(np.mean(pred_nat == y))

    # Balanced midpoint threshold sensitivity (midpoint of class medians)
    mid_thr = 0.5 * (float(np.median(pos)) + float(np.median(neg))) if (len(pos) > 0 and len(neg) > 0) else 0.0
    acc_mid = float(np.mean((s > mid_thr).astype(int) == y))

    # Best empirical threshold accuracy (upper bound diagnostic only)
    cands = np.unique(s)
    if p is not None:
        cands = np.unique(np.concatenate([cands, [0.5]]))
    best_acc = max(float(np.mean((s > t).astype(int) == y)) for t in cands)

    return {
        "n": n,
        "accuracy_natural": round(acc_nat, 4),
        "correct_natural": int(np.sum(pred_nat == y)),
        "accuracy_balanced_midpoint": round(acc_mid, 4),
        "balanced_midpoint_threshold": round(mid_thr, 4),
        "accuracy_best_threshold": round(best_acc, 4),
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(ap, 5),
        "brier": round(brier, 5) if brier is not None else None,
        "ece_10bin": round(ece, 5) if ece is not None else None,
    }


def _compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def mcnemar_exact(y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided McNemar test on paired binary predictions."""
    y = np.asarray(y_true, dtype=int)
    a = (np.asarray(pred_a, dtype=int) == y)
    b = (np.asarray(pred_b, dtype=int) == y)
    b_only = int(np.sum((~a) & b))
    a_only = int(np.sum(a & (~b)))
    n_disc = a_only + b_only
    if n_disc == 0:
        pval = 1.0
    else:
        pval = float(stats.binomtest(a_only, n_disc, 0.5).pvalue)
    return {
        "a_correct_b_wrong": a_only,
        "a_wrong_b_correct": b_only,
        "discordant": n_disc,
        "exact_p_value": round(pval, 5),
    }


def paired_bootstrap_ci(
    y_true: Sequence[int],
    score_a: Sequence[float],
    score_b: Sequence[float],
    *,
    thr_a: float = 0.0,
    thr_b: float = 0.0,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired chapter-level bootstrap 95% CI for accuracy(A) - accuracy(B) and AUC(A) - AUC(B)."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(score_a, dtype=float)
    sb = np.asarray(score_b, dtype=float)
    ca = ((sa > thr_a).astype(int) == y).astype(float)
    cb = ((sb > thr_b).astype(int) == y).astype(float)
    rng = np.random.default_rng(seed)
    n = len(y)

    acc_diffs = np.empty(n_boot, dtype=float)
    auc_diffs = np.empty(n_boot, dtype=float)
    valid_auc = 0
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        acc_diffs[i] = float(np.mean(ca[idx] - cb[idx]))
        yi = y[idx]
        if np.any(yi == 1) and np.any(yi == 0):
            pa = sa[idx][yi == 1]
            na = sa[idx][yi == 0]
            pb = sb[idx][yi == 1]
            nb = sb[idx][yi == 0]
            ua = float(stats.mannwhitneyu(pa, na).statistic) / float(len(pa) * len(na))
            ub = float(stats.mannwhitneyu(pb, nb).statistic) / float(len(pb) * len(nb))
            auc_diffs[valid_auc] = ua - ub
            valid_auc += 1

    auc_arr = auc_diffs[:valid_auc]
    return {
        "acc_diff_mean": round(float(np.mean(ca - cb)), 4),
        "acc_diff_ci95": [round(float(np.quantile(acc_diffs, 0.025)), 4), round(float(np.quantile(acc_diffs, 0.975)), 4)],
        "auc_diff_ci95": [round(float(np.quantile(auc_arr, 0.025)), 4), round(float(np.quantile(auc_arr, 0.975)), 4)] if valid_auc else None,
        "n_boot": n_boot,
    }


def changepoint_audit(series: Sequence[float], label: str) -> Dict[str, Any]:
    """Run PELT, permutation test, and exact Normal-Inverse-Gamma Bayesian posterior on a 1D curve."""
    arr = np.asarray(series, dtype=float)
    perm = permutation_changepoint_test(arr, n_perm=1000, seed=42)
    pelt = pelt_1d(arr, min_size=8)
    bayes = bayesian_changepoint_posterior(arr, label=label)
    return {
        "label": label,
        "primary_breakpoint": int(perm["breakpoint"]),
        "permutation_p_value": round(float(perm["p_value"]), 5),
        "pelt_breakpoints": [int(x) for x in pelt],
        "bayesian_map_breakpoint": int(bayes["map_breakpoint"]),
        "bayesian_p_ch80": round(float(bayes["p_ch80"]), 5),
        "bayesian_log10_bf10": round(float(bayes["log10_bayes_factor"]), 2),
    }


def exposure_asymmetry_stats(qlora_summary: Dict[str, Any], split: int = 80) -> Dict[str, Any]:
    """Quantify Pre-80 vs Post-80 ΔNLL margin asymmetry."""
    d = np.asarray(qlora_summary.get("delta_nll_120", []), dtype=float)
    if len(d) != 120:
        return {}
    p1 = d[:split]
    p2 = d[split:]
    ratio = abs(float(np.mean(p1))) / max(1e-9, abs(float(np.mean(p2))))
    return {
        "pre80_mean": round(float(np.mean(p1)), 4),
        "pre80_median": round(float(np.median(p1)), 4),
        "pre80_std": round(float(np.std(p1)), 4),
        "post80_mean": round(float(np.mean(p2)), 4),
        "post80_median": round(float(np.median(p2)), 4),
        "post80_std": round(float(np.std(p2)), 4),
        "abs_mean_margin_ratio_pre_over_post": round(ratio, 2),
    }


def build_full_audit(bm: Dict[str, Any]) -> Dict[str, Any]:
    """Build cross-paradigm statistical audit from merged benchmark_results.json."""
    hlm = bm["hongloumeng"]
    v7 = hlm.get("v07_gpu_neural")
    if not v7:
        raise ValueError("hongloumeng.v07_gpu_neural missing; merge GPU results first")

    y = [0] * 80 + [1] * 40
    ch_rows = hlm["chapters"]
    fw_scores = [float(r["fw_cosine_affinity"]) for r in ch_rows]
    ncd_scores = [float(s) for s in hlm["v04_extreme"]["ncd_compression"]["scores"]]
    svm_probs = [float(p) for p in hlm["v05_frontier"]["char_ngram_svm"]["hlm_oof_probs"]]

    best_layer = v7["best_probe_layer"]
    raw_best = next(r for r in v7["layer_sweep"] if r["layer"] == best_layer)
    msk_best = next((r for r in v7.get("masked_layer_sweep", []) if r["layer"] == best_layer), None)
    ql_raw = v7.get("qlora_nll_curve") or {}
    ql_msk = v7.get("masked_person_nll_curve") or {}

    models: Dict[str, Dict[str, Any]] = {
        "cpu_fw92": binary_metrics(y, fw_scores),
        "cpu_lzma_ncd": binary_metrics(y, ncd_scores),
        "cpu_char_svm": binary_metrics(y, svm_probs, probs=svm_probs),
        f"gpu_probe_L{best_layer}_raw": binary_metrics(y, raw_best["oof_probs"], probs=raw_best["oof_probs"]),
    }
    if msk_best:
        models[f"gpu_probe_L{best_layer}_masked"] = binary_metrics(y, msk_best["oof_probs"], probs=msk_best["oof_probs"])
    if ql_raw.get("delta_nll_120"):
        models["gpu_qlora_raw"] = binary_metrics(y, ql_raw["delta_nll_120"])
    if ql_msk.get("delta_nll_120"):
        models["gpu_qlora_masked"] = binary_metrics(y, ql_msk["delta_nll_120"])

    # Paired comparisons vs CPU char 1-5g linear SVM (strongest CPU baseline)
    svm_pred = [1 if p >= 0.5 else 0 for p in svm_probs]
    raw_p_pred = [1 if p >= 0.5 else 0 for p in raw_best["oof_probs"]]
    comparisons: Dict[str, Any] = {
        f"gpu_probe_L{best_layer}_raw_vs_cpu_svm": {
            "mcnemar": mcnemar_exact(y, raw_p_pred, svm_pred),
            "bootstrap": paired_bootstrap_ci(y, raw_best["oof_probs"], svm_probs, thr_a=0.5, thr_b=0.5),
        }
    }
    if msk_best:
        msk_p_pred = [1 if p >= 0.5 else 0 for p in msk_best["oof_probs"]]
        comparisons[f"gpu_probe_L{best_layer}_masked_vs_cpu_svm"] = {
            "mcnemar": mcnemar_exact(y, msk_p_pred, svm_pred),
            "bootstrap": paired_bootstrap_ci(y, msk_best["oof_probs"], svm_probs, thr_a=0.5, thr_b=0.5),
        }
    if ql_raw.get("delta_nll_120"):
        qr_pred = [1 if d > 0.0 else 0 for d in ql_raw["delta_nll_120"]]
        comparisons["gpu_qlora_raw_vs_cpu_svm"] = {
            "mcnemar": mcnemar_exact(y, qr_pred, svm_pred),
            "bootstrap": paired_bootstrap_ci(y, ql_raw["delta_nll_120"], svm_probs, thr_a=0.0, thr_b=0.5),
        }
    if ql_msk.get("delta_nll_120"):
        qm_pred = [1 if d > 0.0 else 0 for d in ql_msk["delta_nll_120"]]
        comparisons["gpu_qlora_masked_vs_cpu_svm"] = {
            "mcnemar": mcnemar_exact(y, qm_pred, svm_pred),
            "bootstrap": paired_bootstrap_ci(y, ql_msk["delta_nll_120"], svm_probs, thr_a=0.0, thr_b=0.5),
        }

    # Changepoint validation across neural & CPU curves
    changepoints: Dict[str, Any] = {
        "cpu_fw92": changepoint_audit(fw_scores, "92维虚词"),
        "cpu_lzma_ncd": changepoint_audit(ncd_scores, "LZMA NCD"),
        f"gpu_probe_L{best_layer}_raw": changepoint_audit(raw_best["oof_probs"], f"Qwen2.5-7B L{best_layer} 原始"),
    }
    if msk_best:
        changepoints[f"gpu_probe_L{best_layer}_masked"] = changepoint_audit(msk_best["oof_probs"], f"Qwen2.5-7B L{best_layer} <PERSON>遮盖")
    if ql_raw.get("delta_nll_120"):
        changepoints["gpu_qlora_raw"] = changepoint_audit(ql_raw["delta_nll_120"], "QLoRA ΔNLL 原始")
    if ql_msk.get("delta_nll_120"):
        changepoints["gpu_qlora_masked"] = changepoint_audit(ql_msk["delta_nll_120"], "QLoRA ΔNLL <PERSON>遮盖")

    asymmetry = {}
    if ql_raw.get("delta_nll_120"):
        asymmetry["raw"] = exposure_asymmetry_stats(ql_raw)
    if ql_msk.get("delta_nll_120"):
        asymmetry["masked"] = exposure_asymmetry_stats(ql_msk)

    nll_base_confound = {}
    deep = v7.get("deep_audit") or {}
    base_120 = (deep.get("base_model_nll") or {}).get("nll_base_120")
    if base_120 and len(base_120) == 120 and ql_raw.get("delta_nll_120"):
        b_arr = np.asarray(base_120, dtype=float)
        d_arr = np.asarray(ql_raw["delta_nll_120"], dtype=float)
        slope, intercept = np.polyfit(b_arr, d_arr, 1)
        resid = d_arr - (slope * b_arr + intercept)
        u_res = float(stats.mannwhitneyu(resid[80:], resid[:80]).statistic) / float(80 * 40)
        pre_arr = np.asarray(ql_raw.get("nll_pre80_120", []), dtype=float)
        post_arr = np.asarray(ql_raw.get("nll_post80_120", []), dtype=float)
        gains = {}
        if len(pre_arr) == 120 and len(post_arr) == 120:
            gains = {
                "pre80_chapters_gain_pre": round(float(np.mean(b_arr[:80] - pre_arr[:80])), 4),
                "pre80_chapters_gain_post": round(float(np.mean(b_arr[:80] - post_arr[:80])), 4),
                "post80_chapters_gain_pre": round(float(np.mean(b_arr[80:] - pre_arr[80:])), 4),
                "post80_chapters_gain_post": round(float(np.mean(b_arr[80:] - post_arr[80:])), 4),
            }
        nll_base_confound = {
            "nll_base_changepoint": changepoint_audit(b_arr, "底座零样本 NLL_base"),
            "corr_all_pearson": round(float(stats.pearsonr(b_arr, d_arr).statistic), 4),
            "corr_all_spearman": round(float(stats.spearmanr(b_arr, d_arr).statistic), 4),
            "corr_pre80_pearson": round(float(stats.pearsonr(b_arr[:80], d_arr[:80]).statistic), 4),
            "corr_post80_pearson": round(float(stats.pearsonr(b_arr[80:], d_arr[80:]).statistic), 4),
            "ols_slope": round(float(slope), 4),
            "ols_intercept": round(float(intercept), 4),
            "residual_roc_auc": round(u_res, 5),
            "residual_changepoint": changepoint_audit(resid, "剔除 NLL_base 线性趋势后的 ΔNLL 残差"),
            "residual_key_chapters": {
                "ch64": round(float(resid[63]), 4),
                "ch67": round(float(resid[66]), 4),
                "ch80": round(float(resid[79]), 4),
                "ch81": round(float(resid[80]), 4),
            },
            "adaptation_gain_over_base": gains,
        }

    cross_family = {}
    llama = v7.get("cross_family_llama31") or {}
    if llama.get("qlora_nll_curve", {}).get("delta_nll_120"):
        l_raw = np.asarray(llama["qlora_nll_curve"]["delta_nll_120"], dtype=float)
        l_msk = np.asarray(llama["masked_person_nll_curve"]["delta_nll_120"], dtype=float)
        l_base = np.asarray(llama["base_model_nll"]["nll_base_120"], dtype=float)
        l_l4 = next(r for r in llama["layer_sweep"] if r["layer"] == 4)
        l_l4_m = next(r for r in llama["masked_layer_sweep"] if r["layer"] == 4)
        l_p1_mu = float(np.mean(l_raw[:80]))
        l_p1_sd = float(np.std(l_raw[:80])) or 1e-9
        c67_raw = (llama.get("ch67_liezang_vs_chengyi_nll") or {}).get("raw") or {}
        c67_z = {
            k: round((float(v["delta_nll"]) - l_p1_mu) / l_p1_sd, 2)
            for k, v in c67_raw.items()
        }
        q_raw = np.asarray(ql_raw["delta_nll_120"], dtype=float)
        q_msk = np.asarray(ql_msk["delta_nll_120"], dtype=float)
        cross_family = {
            "model": llama["model"],
            "models": {
                "llama_probe_L4_raw": binary_metrics(y, l_l4["oof_probs"], probs=l_l4["oof_probs"]),
                "llama_probe_L4_masked": binary_metrics(y, l_l4_m["oof_probs"], probs=l_l4_m["oof_probs"]),
                "llama_qlora_raw": binary_metrics(y, l_raw),
                "llama_qlora_masked": binary_metrics(y, l_msk),
            },
            "changepoints": {
                "llama_nll_base": changepoint_audit(l_base, "Llama NLL_base"),
                "llama_probe_L4_raw": changepoint_audit(l_l4["oof_probs"], "Llama L4 raw"),
                "llama_qlora_raw": changepoint_audit(l_raw, "Llama QLoRA raw"),
                "llama_qlora_masked": changepoint_audit(l_msk, "Llama QLoRA masked"),
            },
            "nll_base_corr_with_dnll": round(float(stats.pearsonr(l_base, l_raw).statistic), 4),
            "asymmetry_raw": exposure_asymmetry_stats(llama["qlora_nll_curve"]),
            "asymmetry_masked": exposure_asymmetry_stats(llama["masked_person_nll_curve"]),
            "ch67_z_relative_to_pre80": c67_z,
            "agreement_with_qwen": {
                "raw_pearson": round(float(stats.pearsonr(q_raw, l_raw).statistic), 4),
                "raw_spearman": round(float(stats.spearmanr(q_raw, l_raw).statistic), 4),
                "masked_pearson": round(float(stats.pearsonr(q_msk, l_msk).statistic), 4),
                "masked_spearman": round(float(stats.spearmanr(q_msk, l_msk).statistic), 4),
            },
            "mcnemar_llama_qlora_raw_vs_cpu_svm": mcnemar_exact(y, [1 if x > 0 else 0 for x in l_raw], svm_pred),
        }

    return {
        "models": models,
        "paired_comparisons": comparisons,
        "changepoints": changepoints,
        "qlora_exposure_asymmetry": asymmetry,
        "nll_base_confound": nll_base_confound,
        "cross_family_llama31": cross_family,
    }


def inject_v07_into_web_html(html_path: Path, v07_payload: Dict[str, Any]) -> None:
    """Safely inject window.V07_GPU_DATA into web/index.html and wire initV07Gpu to read it."""
    html = html_path.read_text(encoding="utf-8")
    payload_json = json.dumps(v07_payload, ensure_ascii=False).replace("</", "<\\/")
    marker_start = "// ===== v0.7.0 GPU Neural Forensics Panel ====="
    if marker_start not in html:
        raise ValueError("v0.7.0 panel marker not found in web/index.html")

    # Replace any existing V07_DATA constant line right after marker, or insert fresh.
    pat = re.compile(
        re.escape(marker_start) + r"\s*(?:const V07_DATA = .*?;\s*)?\(function initV07Gpu\(\) \{",
        flags=re.S,
    )
    replacement = (
        f"{marker_start}\n"
        f"const V07_DATA = {payload_json};\n"
        f"(function initV07Gpu() {{"
    )
    new_html, n_sub = pat.subn(replacement, html, count=1)
    if n_sub != 1:
        raise RuntimeError(f"Expected 1 marker substitution, got {n_sub}")

    new_html = new_html.replace(
        'const v7 = (typeof HLM !== "undefined" && HLM && HLM.v07_gpu_neural) ? HLM.v07_gpu_neural : null;',
        'const v7 = (typeof V07_DATA !== "undefined" && V07_DATA) ? V07_DATA : ((typeof HLM !== "undefined" && HLM && HLM.v07_gpu_neural) ? HLM.v07_gpu_neural : null);',
    )
    html_path.write_text(new_html, encoding="utf-8")
