"""v0.5.0 Frontier Modules for stylo-bench (CPU Algorithmic Ceiling).

1. PAN-Style Open-Set Authorship Verification (ROC-AUC, c@1, Platt-calibrated Brier Score,
   plus out-of-distribution calibrated Same-Author probability for Part 1 vs Part 2 pairs).
2. Exact Bayesian Change-Point Posterior Distribution (Normal-Inverse-Gamma marginal likelihood
   yielding P(tau = t | data) for every chapter + log10 Bayes Factor vs stationary H0).
3. High-Dimensional Subword Character 1-5 gram TF-IDF + L2-Regularized Linear SVM
   (exact analytical L-BFGS-B squared-hinge SVM + Platt probability calibration) on both
   Dream of the Red Chamber (120 ch) and The Federalist Papers (12 disputed essays).
4. Compact Client-Side Forensic Model Export (212 features x 4 classic Chinese author centroids)
   enabling zero-latency browser-side live attribution on any user-pasted text.
"""

from __future__ import annotations

import lzma
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from .advanced import _chunk_control_novel
from .corpora import Document
from .delta import cosine_delta, zscore_matrix
from .features import extract_zh_char_ngrams, extract_zh_function_words


# =====================================================================
# 1. Exact Bayesian Change-Point Posterior (Normal-Inverse-Gamma)
# =====================================================================
def _nig_log_marginal(y: np.ndarray, mu0: float = 0.0, kappa0: float = 0.01, alpha0: float = 1.0, beta0: float = 0.5) -> float:
    """Exact closed-form log marginal likelihood for 1D Gaussian with Normal-Inverse-Gamma prior."""
    n = len(y)
    if n == 0:
        return 0.0
    ybar = float(np.mean(y))
    ss = float(np.sum((y - ybar) ** 2))
    kappa_n = kappa0 + n
    alpha_n = alpha0 + 0.5 * n
    beta_n = beta0 + 0.5 * ss + (kappa0 * n * (ybar - mu0) ** 2) / (2.0 * kappa_n)
    return (
        gammaln(alpha_n)
        - gammaln(alpha0)
        + alpha0 * math.log(beta0)
        - alpha_n * math.log(max(beta_n, 1e-15))
        + 0.5 * math.log(kappa0 / kappa_n)
        - 0.5 * n * math.log(2.0 * math.pi)
    )


def bayesian_changepoint_posterior(series: Sequence[float], label: str, min_seg: int = 8) -> Dict:
    """Compute exact posterior P(tau = t | y) for t = 1..N-1 and log10 Bayes Factor vs H0 (no change)."""
    y = np.asarray(series, dtype=float)
    # Standardize series to unit scale so NIG hyperparameters are scale-invariant
    sd = float(np.std(y)) or 1.0
    ys = (y - float(np.mean(y))) / sd
    n = len(ys)

    log_h0 = _nig_log_marginal(ys)
    cand_t = list(range(min_seg, n - min_seg + 1))
    log_liks = np.array([_nig_log_marginal(ys[:t]) + _nig_log_marginal(ys[t:]) for t in cand_t], dtype=float)

    # Log-sum-exp over uniform prior on candidate split points
    max_ll = float(np.max(log_liks))
    log_h1 = max_ll + math.log(float(np.mean(np.exp(log_liks - max_ll))))
    log10_bf = (log_h1 - log_h0) / math.log(10.0)

    post_cand = np.exp(log_liks - (max_ll + math.log(float(np.sum(np.exp(log_liks - max_ll))))))
    full_post = np.zeros(n, dtype=float)
    for t, p in zip(cand_t, post_cand):
        full_post[t - 1] = float(p)  # index t-1 corresponds to breakpoint after chapter t

    map_idx = int(np.argmax(full_post))
    map_ch = map_idx + 1
    top5_idx = np.argsort(-full_post)[:5]
    top5 = [{"chapter": int(i + 1), "posterior": round(float(full_post[i]), 6)} for i in top5_idx]

    return {
        "label": label,
        "map_breakpoint": map_ch,
        "map_posterior": round(float(full_post[map_idx]), 6),
        "p_ch80": round(float(full_post[79]), 6),
        "p_ch67": round(float(full_post[66]), 6),
        "log10_bayes_factor": round(float(log10_bf), 2),
        "top5_posteriors": top5,
        "posterior_curve": [round(float(x), 6) for x in full_post],
    }


# =====================================================================
# 2. High-Dimensional Char 1-5 gram TF-IDF + L2 Linear SVM (L-BFGS-B)
# =====================================================================
def _build_char_tfidf(texts: Sequence[str], n_range: Tuple[int, int] = (1, 5), max_features: int = 3000, zh: bool = True) -> Tuple[np.ndarray, List[str]]:
    clean = []
    for t in texts:
        if zh:
            clean.append("".join(re.findall(r"[\u4e00-\u9fff]", t)))
        else:
            clean.append(re.sub(r"\s+", " ", t.lower()).strip())

    df = Counter()
    doc_cnts: List[Counter] = []
    for s in clean:
        c = Counter()
        L = len(s)
        for n in range(n_range[0], n_range[1] + 1):
            for i in range(max(0, L - n + 1)):
                c[s[i : i + n]] += 1
        doc_cnts.append(c)
        for g in c.keys():
            df[g] += 1

    n_docs = len(texts)
    min_df = max(2, int(0.05 * n_docs))
    max_df = int(0.98 * n_docs)
    # Keep top features by total corpus frequency within document-frequency bounds
    tot_freq = Counter()
    for c in doc_cnts:
        for g, v in c.items():
            if min_df <= df[g] <= max_df:
                tot_freq[g] += v
    vocab = [g for g, _ in tot_freq.most_common(max_features)]
    v_idx = {g: j for j, g in enumerate(vocab)}

    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[g])) + 1.0 for g in vocab], dtype=float)
    X = np.zeros((n_docs, len(vocab)), dtype=float)
    for i, c in enumerate(doc_cnts):
        for g, v in c.items():
            j = v_idx.get(g)
            if j is not None:
                X[i, j] = (1.0 + math.log(v)) * idf[j]
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    X /= norms
    return X, vocab


def _fit_linear_svm(X: np.ndarray, y: np.ndarray, C: float = 2.0) -> Tuple[np.ndarray, float]:
    """Exact L2-regularized squared-hinge Linear SVM via L-BFGS-B with analytical gradient.
    y in {-1, +1}. Balanced class weights to prevent 80:40 or 51:14 imbalance bias.
    """
    n, d = X.shape
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == -1))
    sample_w = np.where(y == 1, n / (2.0 * max(1.0, n_pos)), n / (2.0 * max(1.0, n_neg)))

    def obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        margins = y * (X @ w + b)
        viol = np.maximum(0.0, 1.0 - margins)
        loss = 0.5 * float(np.dot(w, w)) + C * float(np.sum(sample_w * viol * viol))
        coeff = -2.0 * C * sample_w * viol * y
        grad_w = w + X.T @ coeff
        grad_b = float(np.sum(coeff))
        grad = np.empty_like(params)
        grad[:d] = grad_w
        grad[d] = grad_b
        return loss, grad

    res = minimize(obj_and_grad, np.zeros(d + 1, dtype=float), jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return res.x[:d], float(res.x[d])


def _fit_platt_1d(scores: np.ndarray, y01: np.ndarray) -> Tuple[float, float]:
    """Fit 1D logistic calibration P(y=1|s) = sigmoid(a*s + b) with tiny L2 regularization."""
    def obj(ab: np.ndarray) -> Tuple[float, np.ndarray]:
        a, b = ab[0], ab[1]
        z = np.clip(a * scores + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.sum(y01 * np.log(p + 1e-12) + (1.0 - y01) * np.log(1.0 - p + 1e-12))) + 1e-3 * (a * a + b * b)
        diff = p - y01
        ga = float(np.dot(diff, scores)) + 2e-3 * a
        gb = float(np.sum(diff)) + 2e-3 * b
        return loss, np.array([ga, gb], dtype=float)

    res = minimize(obj, np.array([1.0, 0.0]), jac=True, method="BFGS")
    return float(res.x[0]), float(res.x[1])


def char_ngram_svm_benchmark(hlm_docs: Sequence[Document], fed_docs: Sequence[Document]) -> Dict:
    """High-dimensional Character 1-5 gram TF-IDF + L2 Linear SVM on HLM (120 ch) & Federalist (12 disputed)."""
    # --- A. Dream of the Red Chamber (120 chapters, 10-fold stratified CV) ---
    X_hlm, vocab_hlm = _build_char_tfidf([d.text for d in hlm_docs], n_range=(1, 5), max_features=3000, zh=True)
    y_hlm = np.array([-1 if i < 80 else 1 for i in range(len(hlm_docs))], dtype=float)

    # Stratified 10-fold CV (interleaved modulo 10 within each class => deterministic & leak-free)
    oof_scores = np.zeros(len(hlm_docs), dtype=float)
    for fold in range(10):
        val_mask = np.array([(i % 10) == fold for i in range(len(hlm_docs))])
        tr_mask = ~val_mask
        w, b = _fit_linear_svm(X_hlm[tr_mask], y_hlm[tr_mask], C=2.0)
        oof_scores[val_mask] = X_hlm[val_mask] @ w + b

    acc_hlm = float(np.mean((oof_scores >= 0) == (y_hlm == 1)))
    a_p, b_p = _fit_platt_1d(oof_scores, (y_hlm == 1).astype(float))
    oof_probs = 1.0 / (1.0 + np.exp(-np.clip(a_p * oof_scores + b_p, -30.0, 30.0)))

    # Fit full model purely for inspecting top positive/negative n-gram weights
    w_full, _ = _fit_linear_svm(X_hlm, y_hlm, C=2.0)
    top_pos_idx = np.argsort(-w_full)[:10]
    top_neg_idx = np.argsort(w_full)[:10]

    # --- B. Federalist Papers (Character 1-5 gram TF-IDF + L2 Linear SVM) ---
    hm_docs = [d for d in fed_docs if d.author in ("Hamilton", "Madison")]
    disp_docs = [d for d in fed_docs if d.author == "Disputed"]
    all_fed = hm_docs + disp_docs
    X_fed, _ = _build_char_tfidf([d.text for d in all_fed], n_range=(1, 5), max_features=3000, zh=False)
    n_hm = len(hm_docs)
    X_hm, X_disp = X_fed[:n_hm], X_fed[n_hm:]
    y_hm = np.array([-1 if d.author == "Hamilton" else 1 for d in hm_docs], dtype=float)

    # 10-fold CV on H/M
    oof_hm = np.zeros(n_hm, dtype=float)
    for fold in range(10):
        val_m = np.array([(i % 10) == fold for i in range(n_hm)])
        w_f, b_f = _fit_linear_svm(X_hm[~val_m], y_hm[~val_m], C=2.0)
        oof_hm[val_m] = X_hm[val_m] @ w_f + b_f
    hm_cv_acc = float(np.mean((oof_hm >= 0) == (y_hm == 1)))

    # Predict 12 disputed essays
    w_fed, b_fed = _fit_linear_svm(X_hm, y_hm, C=2.0)
    disp_scores = X_disp @ w_fed + b_fed
    disp_madison = int(np.sum(disp_scores >= 0))

    return {
        "feature_space": "字符 1–5 gram 子词 TF-IDF（Top-3000）+ L2 线性 SVM",
        "hlm_10fold_cv_accuracy": round(acc_hlm, 4),
        "hlm_10fold_correct_count": int(np.sum((oof_scores >= 0) == (y_hlm == 1))),
        "hlm_ch64_prob_p2": round(float(oof_probs[63]), 4),
        "hlm_ch67_prob_p2": round(float(oof_probs[66]), 4),
        "hlm_ch80_prob_p2": round(float(oof_probs[79]), 4),
        "hlm_ch81_prob_p2": round(float(oof_probs[80]), 4),
        "hlm_oof_probs": [round(float(p), 4) for p in oof_probs],
        "hlm_oof_margins": [round(float(s), 4) for s in oof_scores],
        "hlm_top_post80_ngrams": [{"ngram": vocab_hlm[i], "weight": round(float(w_full[i]), 3)} for i in top_pos_idx],
        "hlm_top_pre80_ngrams": [{"ngram": vocab_hlm[i], "weight": round(float(w_full[i]), 3)} for i in top_neg_idx],
        "federalist_hm_10fold_acc": round(hm_cv_acc, 4),
        "federalist_disputed_madison_count": disp_madison,
        "federalist_disputed_total": len(disp_docs),
    }


# =====================================================================
# 3. PAN-Style Open-Set Authorship Verification (ROC-AUC, c@1, Brier)
# =====================================================================
def _roc_auc_and_curve(y01: np.ndarray, scores: np.ndarray) -> Tuple[float, List[Dict]]:
    order = np.argsort(-scores)
    y_s = y01[order]
    n_pos = float(np.sum(y01 == 1))
    n_neg = float(np.sum(y01 == 0))
    tp = 0.0
    fp = 0.0
    tprs = [0.0]
    fprs = [0.0]
    for yi in y_s:
        if yi == 1:
            tp += 1.0
        else:
            fp += 1.0
        tprs.append(tp / max(1.0, n_pos))
        fprs.append(fp / max(1.0, n_neg))
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auc = float(_trapz(tprs, fprs))
    # Sample ~21 evenly spaced points for lightweight plotting
    idxs = np.linspace(0, len(tprs) - 1, 21).astype(int)
    curve = [{"fpr": round(float(fprs[i]), 4), "tpr": round(float(tprs[i]), 4)} for i in idxs]
    return auc, curve


def _c_at_1(y01: np.ndarray, probs: np.ndarray, margin: float = 0.03) -> float:
    """PAN official c@1 metric (Peñas & Rodrigo 2011) with non-answer band [0.5-margin, 0.5+margin]."""
    n = len(y01)
    unanswered = np.abs(probs - 0.5) < margin
    n_u = int(np.sum(unanswered))
    answered = ~unanswered
    preds = (probs[answered] >= 0.5).astype(int)
    n_c = int(np.sum(preds == y01[answered]))
    return (n_c + n_u * (n_c / n)) / n


def open_set_verification_benchmark(
    hlm_docs: Sequence[Document],
    rulin_path: Path,
    shuihu_path: Path,
    seed: int = 42,
) -> Dict:
    """PAN-style Open-Set Authorship Verification (Same-Author vs Different-Author pairs)."""
    rng = np.random.default_rng(seed)

    # Clean non-controversial pools for ground-truth calibration
    p1_texts = [hlm_docs[i].text for i in range(80) if i not in (63, 66)]  # skip Ch. 64 & 67
    p2_texts = [hlm_docs[i].text for i in range(80, 120)]
    rulin_texts = _chunk_control_novel(rulin_path, chunk_chars=5500, max_chunks=35)
    shuihu_texts = _chunk_control_novel(shuihu_path, chunk_chars=5500, max_chunks=35)

    pools = {
        "前80回": p1_texts,
        "后40回": p2_texts,
        "儒林外史": rulin_texts,
        "水浒传": shuihu_texts,
    }
    all_texts = []
    pool_slices: Dict[str, List[int]] = {}
    for name, lst in pools.items():
        start = len(all_texts)
        all_texts.extend(lst)
        pool_slices[name] = list(range(start, len(all_texts)))

    # Shared feature space: 92-FW + Top-300 Char Bigrams + Char 1-5 gram TF-IDF
    X_fw, _ = extract_zh_function_words(all_texts)
    X_bg, _ = extract_zh_char_ngrams(all_texts, n=2, top_k=300)
    Z_comb = np.hstack([zscore_matrix(X_fw)[0], zscore_matrix(X_bg)[0]])
    norms = np.linalg.norm(Z_comb, axis=1, keepdims=True) + 1e-12
    U_comb = Z_comb / norms  # cosine similarity = dot product

    # Sample 300 balanced ground-truth pairs (150 Same-Author, 150 unambiguously Different-Author across distinct novels)
    # Note: (前80回, 后40回) is HELD OUT completely from ground-truth calibration!
    same_pairs: List[Tuple[int, int]] = []
    for name in ["前80回", "后40回", "儒林外史", "水浒传"]:
        idxs = pool_slices[name]
        k_need = 45 if name == "前80回" else 35
        for _ in range(k_need):
            a, b = rng.choice(idxs, size=2, replace=False)
            same_pairs.append((int(a), int(b)))

    diff_combos = [
        ("前80回", "儒林外史"),
        ("前80回", "水浒传"),
        ("后40回", "儒林外史"),
        ("后40回", "水浒传"),
        ("儒林外史", "水浒传"),
    ]
    diff_pairs: List[Tuple[int, int]] = []
    for pa, pb in diff_combos:
        for _ in range(30):
            a = int(rng.choice(pool_slices[pa]))
            b = int(rng.choice(pool_slices[pb]))
            diff_pairs.append((a, b))

    pairs = same_pairs + diff_pairs
    y01 = np.array([1] * len(same_pairs) + [0] * len(diff_pairs), dtype=float)
    cos_sims = np.array([float(np.dot(U_comb[a], U_comb[b])) for a, b in pairs], dtype=float)

    # Out-of-fold 5-fold Platt calibration for honest Brier Score & c@1
    oof_probs = np.zeros(len(pairs), dtype=float)
    perm = rng.permutation(len(pairs))
    for fold in range(5):
        val_idx = perm[fold::5]
        tr_idx = np.setdiff1d(perm, val_idx)
        a_c, b_c = _fit_platt_1d(cos_sims[tr_idx], y01[tr_idx])
        oof_probs[val_idx] = 1.0 / (1.0 + np.exp(-np.clip(a_c * cos_sims[val_idx] + b_c, -30.0, 30.0)))

    auc, roc_curve = _roc_auc_and_curve(y01, cos_sims)
    c1 = _c_at_1(y01, oof_probs, margin=0.03)
    brier = float(np.mean((oof_probs - y01) ** 2))
    acc_05 = float(np.mean((oof_probs >= 0.5) == (y01 == 1)))

    # Fit calibrator on all 300 ground-truth pairs and evaluate HELD-OUT (前80回, 后40回) pairs!
    a_all, b_all = _fit_platt_1d(cos_sims, y01)
    cal = lambda s: 1.0 / (1.0 + np.exp(-np.clip(a_all * s + b_all, -30.0, 30.0)))

    p1_p2_sims = np.array([
        float(np.dot(U_comb[int(rng.choice(pool_slices["前80回"]))], U_comb[int(rng.choice(pool_slices["后40回"]))]))
        for _ in range(200)
    ])
    p1_p2_probs = cal(p1_p2_sims)
    p1_same_probs = cal(cos_sims[:45])
    p2_same_probs = cal(cos_sims[45:80])
    cross_book_probs = cal(cos_sims[len(same_pairs):])

    return {
        "n_pairs": len(pairs),
        "n_same": len(same_pairs),
        "n_diff": len(diff_pairs),
        "roc_auc": round(auc, 4),
        "c_at_1": round(c1, 4),
        "brier_score": round(brier, 4),
        "accuracy": round(acc_05, 4),
        "roc_curve": roc_curve,
        "heldout_p1_vs_p2_verdict": {
            "mean_same_author_prob_p1_internal": round(float(np.mean(p1_same_probs)), 4),
            "mean_same_author_prob_p2_internal": round(float(np.mean(p2_same_probs)), 4),
            "mean_same_author_prob_p1_vs_p2": round(float(np.mean(p1_p2_probs)), 4),
            "mean_same_author_prob_cross_novel": round(float(np.mean(cross_book_probs)), 4),
            "p1_vs_p2_classified_different_pct": round(float(np.mean(p1_p2_probs < 0.5)), 4),
        },
    }


# =====================================================================
# 4. Compact Client-Side Live Forensic Sandbox Model (Browser JS Engine)
# =====================================================================
def build_client_live_forensic_model(
    hlm_docs: Sequence[Document],
    rulin_path: Path,
    shuihu_path: Path,
) -> Dict:
    """Export lightweight 4-author centroid model (92 FW + Top-120 Bigrams = 212 dims) for live browser attribution."""
    p1_texts = [hlm_docs[i].text for i in range(80) if i not in (63, 66)]
    p2_texts = [hlm_docs[i].text for i in range(80, 120)]
    rulin_texts = _chunk_control_novel(rulin_path, chunk_chars=5500, max_chunks=30)
    shuihu_texts = _chunk_control_novel(shuihu_path, chunk_chars=5500, max_chunks=30)

    groups = [
        ("红楼梦·前80回（曹雪芹）", p1_texts),
        ("红楼梦·后40回（续书）", p2_texts),
        ("儒林外史（吴敬梓）", rulin_texts),
        ("水浒传（施耐庵）", shuihu_texts),
    ]
    all_texts = []
    slices = []
    for name, lst in groups:
        s = len(all_texts)
        all_texts.extend(lst)
        slices.append((name, s, len(all_texts)))

    X_fw, fw_names = extract_zh_function_words(all_texts)
    X_bg, bg_names = extract_zh_char_ngrams(all_texts, n=2, top_k=120)
    X_all = np.hstack([X_fw, X_bg])
    feat_names = list(fw_names) + list(bg_names)

    # Balanced mean across 4 authors so no author dominates the reference origin
    grp_means = [X_all[s:e].mean(axis=0) for _, s, e in slices]
    mu = np.mean(grp_means, axis=0)
    sd = X_all.std(axis=0) + 1e-8
    Z = (X_all - mu) / sd

    centroids = {}
    for name, s, e in slices:
        c = Z[s:e].mean(axis=0)
        centroids[name] = [round(float(v), 4) for v in c]

    # Provide 3 authentic short presets (~350 CJK chars each) for one-click live testing
    def _clip_sample(txt: str) -> str:
        s = re.sub(r"\s+", "", txt)
        return s[200:580] if len(s) > 600 else s[:380]

    presets = [
        {"label": "样本A：红楼第27回（黛玉葬花）", "text": _clip_sample(hlm_docs[26].text)},
        {"label": "样本B：红楼第97回（林黛玉焚稿）", "text": _clip_sample(hlm_docs[96].text)},
        {"label": "样本C：儒林外史（范进/科举白话）", "text": _clip_sample(rulin_texts[2])},
    ]

    return {
        "feature_count": len(feat_names),
        "fw_count": len(fw_names),
        "features": feat_names,
        "mean": [round(float(v), 6) for v in mu],
        "std": [round(float(v), 6) for v in sd],
        "centroids": centroids,
        "presets": presets,
    }
