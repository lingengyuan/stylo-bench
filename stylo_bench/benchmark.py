"""End-to-end forensic benchmark runner for stylo-bench v0.2.0.

Adds deep forensic analyses beyond v0.1:
  - Cross-Edition Robustness Control: PG#24264 (Zhiyan/Cheng hybrid) vs.
    independent Simplified 120-chapter edition (`hlm_simplified.txt`)
  - Multi-Scale Sliding-Window Invariance (w = 4, 6, 8, 12)
  - 2D PCA Stylistic Landscape coordinates (both Red Chamber 120 chapters &
    Federalist 85 essays) with explained variance ratios
  - Feature-Dimension Sensitivity Sweep on Federalist (MFW N = 30..500)
    reproducing Evert et al. (2017) Cosine vs Classic vs Quadratic Delta stability
  - Per-chapter top-16 function-word profile matrix enabling live browser-side
    Chapter-vs-Chapter forensic comparison
  - Native CJK publication-grade matplotlib figures (Noto Sans CJK SC)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from .zhiyan_forensics import run_zhiyan_vs_chengyi_forensics
from .pan_frontier import (
    bayesian_changepoint_posterior,
    build_client_live_forensic_model,
    char_ngram_svm_benchmark,
    open_set_verification_benchmark,
)
from .extreme import (
    adversarial_stress_test,
    bootstrap_consensus_network,
    dialogue_vs_narration_control,
    henry_viii_coauthorship_benchmark,
    ncd_compression_forensics,
)
from .advanced import (
    analyze_prose_vs_verse,
    character_lm_entropy_curve,
    external_controls_and_impostors,
    rolling_stylometry_scan,
    three_edition_control,
)
from .anomaly import compute_chapter_forensics
from .changepoint import (
    binary_segmentation_topk,
    cusum_pc1,
    optimal_partitioning_pelt,
    permutation_significance_test,
    single_breakpoint_scan,
    sliding_window_divergence,
)
from .corpora import (
    PG_FEDERALIST_URL,
    PG_HONGLOUMENG_URL,
    SIMP_HONGLOUMENG_URL,
    download_file,
    load_federalist,
    load_hongloumeng,
    load_hongloumeng_chengyi,
    load_hongloumeng_simplified,
)
from .delta import (
    fit_author_centroids,
    leave_one_out_cv,
    pairwise_delta_matrix,
    predict_delta,
    zscore_matrix,
)
from .features import (
    EN_MW_TOP12,
    extract_en_char_ngrams,
    extract_en_function_words,
    extract_en_mfw,
    extract_rhythm_features,
    extract_zh_char_ngrams,
    extract_zh_function_words,
    tokenize_en,
    tokenize_zh_chars,
)


def _compute_pca_2d(Z: np.ndarray, l2_norm: bool = True) -> Tuple[np.ndarray, List[float]]:
    """Return 2D PCA coordinates (N x 2) and [var_ratio_pc1, var_ratio_pc2]."""
    Y = Z.copy()
    if l2_norm:
        norms = np.linalg.norm(Y, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        Y = Y / norms
    Yc = Y - np.mean(Y, axis=0)
    u, s, vt = np.linalg.svd(Yc, full_matrices=False)
    coords = Yc @ vt[:2].T
    var = (s ** 2) / max(np.sum(s ** 2), 1e-12)
    return coords, [round(float(var[0]), 4), round(float(var[1]), 4)]


def run_federalist_benchmark(raw_path: Path) -> Dict[str, Any]:
    docs = load_federalist(raw_path)
    texts = [d.text for d in docs]

    views = {
        "莫斯特勒-华莱士 70 虚词": extract_en_function_words(texts)[0],
        "高频词 MFW-200（20%剔除）": extract_en_mfw(texts, top_n=200, culling=20.0)[0],
        "字符 3-gram（Top 300）": extract_en_char_ngrams(texts, n=3, top_k=300)[0],
        "句长与标点节奏（10维）": extract_rhythm_features(texts, lang="en")[0],
    }

    hm_idx = [i for i, d in enumerate(docs) if d.split == "undisputed" and d.author in ("Hamilton", "Madison")]
    all3_idx = [i for i, d in enumerate(docs) if d.split == "undisputed"]
    disp_idx = [i for i, d in enumerate(docs) if d.split == "disputed"]
    joint_idx = [i for i, d in enumerate(docs) if d.split == "joint"]

    hm_labels = [docs[i].author for i in hm_idx]
    all3_labels = [docs[i].author for i in all3_idx]

    ablation_rows: List[Dict[str, Any]] = []
    best_per_essay = None
    pca_coords_fed = None
    pca_var_fed = None

    for view_name, X in views.items():
        for metric in ("cosine", "burrows", "quadratic"):
            loo_hm, _ = leave_one_out_cv(X[hm_idx], hm_labels, metric=metric)
            loo_3, _ = leave_one_out_cv(X[all3_idx], all3_labels, metric=metric)

            Z_hm, mu, sd = zscore_matrix(X[hm_idx])
            centroids_hm = fit_author_centroids(Z_hm, hm_labels)

            Z_disp, _, _ = zscore_matrix(X[disp_idx], ref_mean=mu, ref_std=sd)
            disp_preds, _ = predict_delta(Z_disp, centroids_hm, metric=metric)
            disp_correct = sum(1 for p in disp_preds if p == "Madison")

            Z_joint, _, _ = zscore_matrix(X[joint_idx], ref_mean=mu, ref_std=sd)
            joint_preds, _ = predict_delta(Z_joint, centroids_hm, metric=metric)

            ablation_rows.append({
                "feature_set": view_name,
                "metric": metric,
                "loo_hm_acc": round(loo_hm, 4),
                "loo_3author_acc": round(loo_3, 4),
                "disputed_correct": disp_correct,
                "disputed_total": len(disp_idx),
                "disputed_acc": round(disp_correct / len(disp_idx), 4),
                "disputed_misclassified": [
                    docs[disp_idx[k]].doc_id for k, p in enumerate(disp_preds) if p != "Madison"
                ],
                "joint_preds": {
                    str(docs[joint_idx[k]].doc_id): joint_preds[k] for k in range(len(joint_idx))
                },
            })

            if view_name == "高频词 MFW-200（20%剔除）" and metric == "cosine":
                Z_all, _, _ = zscore_matrix(X, ref_mean=mu, ref_std=sd)
                all_preds, all_dists = predict_delta(Z_all, centroids_hm, metric="cosine")
                pca_coords_fed, pca_var_fed = _compute_pca_2d(Z_all, l2_norm=True)
                X_mw12, mw12_vocab = extract_en_function_words(texts, vocab=EN_MW_TOP12)
                best_per_essay = []
                for i, d in enumerate(docs):
                    dh = all_dists[i]["Hamilton"]
                    dm = all_dists[i]["Madison"]
                    best_per_essay.append({
                        "essay_no": d.doc_id,
                        "title": d.title,
                        "split": d.split,
                        "ground_truth": d.author,
                        "consensus": d.consensus,
                        "word_count": len(tokenize_en(d.text)),
                        "dist_hamilton": round(dh, 4),
                        "dist_madison": round(dm, 4),
                        "madison_margin": round(dh - dm, 4),
                        "predicted_hm": all_preds[i],
                        "pc1": round(float(pca_coords_fed[i, 0]), 4),
                        "pc2": round(float(pca_coords_fed[i, 1]), 4),
                        "upon_per_1k": round(float(X_mw12[i, mw12_vocab.index("upon")] * 1000), 2),
                        "whilst_per_1k": round(float(X_mw12[i, mw12_vocab.index("whilst")] * 1000), 2),
                        "while_per_1k": round(float(X_mw12[i, mw12_vocab.index("while")] * 1000), 2),
                    })

    # Feature-dimension sensitivity sweep (MFW = 30, 50, 75, 100, 150, 200, 300, 500)
    mfw_sweep = []
    for n_mfw in (30, 50, 75, 100, 150, 200, 300, 500):
        X_mfw, _ = extract_en_mfw(texts, top_n=n_mfw, culling=10.0)
        Z_hm, mu, sd = zscore_matrix(X_mfw[hm_idx])
        Z_disp, _, _ = zscore_matrix(X_mfw[disp_idx], ref_mean=mu, ref_std=sd)
        centroids_hm = fit_author_centroids(Z_hm, hm_labels)
        row = {"n_mfw": n_mfw}
        for metric in ("cosine", "burrows", "quadratic"):
            preds, _ = predict_delta(Z_disp, centroids_hm, metric=metric)
            row[f"{metric}_disp_acc"] = round(sum(1 for p in preds if p == "Madison") / len(disp_idx), 4)
        mfw_sweep.append(row)

    X_mw12, mw12_vocab = extract_en_function_words(texts, vocab=EN_MW_TOP12)
    h_only = [i for i, d in enumerate(docs) if d.split == "undisputed" and d.author == "Hamilton"]
    m_only = [i for i, d in enumerate(docs) if d.split == "undisputed" and d.author == "Madison"]
    marker_rates = [
        {
            "word": w,
            "hamilton_per_1k": round(float(np.mean(X_mw12[h_only, j]) * 1000), 3),
            "madison_per_1k": round(float(np.mean(X_mw12[m_only, j]) * 1000), 3),
            "disputed_per_1k": round(float(np.mean(X_mw12[disp_idx, j]) * 1000), 3),
        }
        for j, w in enumerate(mw12_vocab)
    ]

    return {
        "corpus": "《联邦党人文集》（古腾堡公版 #1404）",
        "n_essays": len(docs),
        "splits": {
            "Hamilton": len(h_only),
            "Madison": len(m_only),
            "Jay": sum(1 for d in docs if d.author == "Jay"),
            "Joint": len(joint_idx),
            "Disputed": len(disp_idx),
        },
        "pca_explained_variance": pca_var_fed,
        "ablation": ablation_rows,
        "mfw_sensitivity_sweep": mfw_sweep,
        "marker_rates": marker_rates,
        "essays": best_per_essay,
    }


def _top_separating_markers(
    X: np.ndarray, vocab: List[str], split: int = 80, top_k: int = 20
) -> List[Dict[str, Any]]:
    X1, X2 = X[:split], X[split:]
    rows = []
    for j, name in enumerate(vocab):
        m1, m2 = float(np.mean(X1[:, j])), float(np.mean(X2[:, j]))
        s1, s2 = float(np.std(X1[:, j], ddof=1)), float(np.std(X2[:, j], ddof=1))
        pooled = np.sqrt(((len(X1) - 1) * s1**2 + (len(X2) - 1) * s2**2) / (len(X1) + len(X2) - 2))
        if pooled < 1e-12:
            continue
        cohen_d = (m2 - m1) / pooled
        _, p_val = stats.ttest_ind(X2[:, j], X1[:, j], equal_var=False)
        rows.append({
            "feature": name,
            "part1_per_1k": round(m1 * 1000, 3),
            "part2_per_1k": round(m2 * 1000, 3),
            "cohen_d": round(float(cohen_d), 3),
            "p_value": float(p_val),
            "direction": "后40回显著偏高" if cohen_d > 0 else "前80回显著偏高",
        })
    rows.sort(key=lambda r: abs(r["cohen_d"]), reverse=True)
    return rows[:top_k]


def run_hongloumeng_benchmark(
    pg_path: Path, simp_path: Path | None = None
) -> Dict[str, Any]:
    simp_docs = load_hongloumeng_simplified(simp_path) if (simp_path and simp_path.exists()) else None
    clean_titles = {d.doc_id: d.title for d in simp_docs} if simp_docs else None

    docs = load_hongloumeng(pg_path, normalize_script=True, clean_titles=clean_titles)
    texts = [d.text for d in docs]
    char_counts = [len(tokenize_zh_chars(t, mask_proper_nouns=False)) for t in texts]

    # 1. Multi-view feature extraction
    X_fw, fw_vocab = extract_zh_function_words(texts, mask_proper_nouns=True)
    X_bg, _ = extract_zh_char_ngrams(texts, n=2, top_k=300, culling=30.0, mask_proper_nouns=True)
    X_rhy, rhy_vocab = extract_rhythm_features(texts, lang="zh")

    Z_fw, _, _ = zscore_matrix(X_fw)
    Z_bg, _, _ = zscore_matrix(X_bg)
    Z_rhy, _, _ = zscore_matrix(X_rhy)

    def _block_norm(Z: np.ndarray) -> np.ndarray:
        return Z / max(np.sqrt(Z.shape[1]), 1.0)

    Z_comb = np.hstack([_block_norm(Z_fw) * 1.2, _block_norm(Z_bg) * 1.0, _block_norm(Z_rhy) * 0.6])

    # 2. Change-Point Detection across views
    view_map = {
        "92维虚词指纹（去人名）": Z_fw,
        "高频双字组合（Top-300）": Z_bg,
        "句长与标点节奏（10维）": Z_rhy,
        "多视图融合模型": Z_comb,
    }
    cpd_summary: Dict[str, Any] = {}
    for vname, Zv in view_map.items():
        perm = permutation_significance_test(Zv, n_perm=1000, min_size=10, seed=42)
        pelt_bkps = optimal_partitioning_pelt(Zv, min_size=8)
        binseg = binary_segmentation_topk(Zv, k=3, min_size=8)
        sw_b, sw_s = sliding_window_divergence(Zv, window=8, metric="cosine")
        sw_peak_idx = int(np.argmax(sw_s))
        cpd_summary[vname] = {
            "primary_breakpoint": perm["observed_breakpoint"],
            "variance_gain": round(perm["observed_gain"], 4),
            "permutation_p_value": round(perm["p_value"], 5),
            "null_99pct_gain": round(perm["null_99pct_gain"], 4),
            "pelt_breakpoints": pelt_bkps,
            "binseg_top3": [
                {"chapter_after": x["chapter_after"], "variance_gain": round(x["variance_gain"], 4)}
                for x in binseg
            ],
            "sliding_window_w8_peak": int(sw_b[sw_peak_idx]),
            "sliding_window_w8_peak_score": round(float(sw_s[sw_peak_idx]), 4),
        }

    # 3. Multi-scale sliding window curves (w = 4, 6, 8, 12)
    multiscale_sw = {}
    for w in (4, 6, 8, 12):
        wb, ws = sliding_window_divergence(Z_fw, window=w, metric="cosine")
        multiscale_sw[str(w)] = {
            "boundaries": [int(x) for x in wb],
            "scores": [round(float(x), 4) for x in ws],
            "peak_chapter": int(wb[int(np.argmax(ws))]),
            "peak_score": round(float(np.max(ws)), 4),
        }

    sw_b8, sw_fw_cos = sliding_window_divergence(Z_fw, window=8, metric="cosine")
    _, sw_fw_bur = sliding_window_divergence(Z_fw, window=8, metric="burrows")
    _, sw_comb_cos = sliding_window_divergence(Z_comb, window=8, metric="cosine")
    _, _, scan_ts, scan_gains = single_breakpoint_scan(Z_fw, min_size=10)
    pc1_fw, cusum_fw = cusum_pc1(Z_fw)
    pca_coords_hlm, pca_var_hlm = _compute_pca_2d(Z_fw, l2_norm=True)
    # Orient PC1 so Part 2 is positive
    if np.mean(pca_coords_hlm[80:, 0]) < np.mean(pca_coords_hlm[:80, 0]):
        pca_coords_hlm[:, 0] = -pca_coords_hlm[:, 0]

    # 4. Leak-free Chapter Forensics
    forensics_fw_cos = compute_chapter_forensics(Z_fw, split_chapter=80, metric="cosine")
    forensics_fw_bur = compute_chapter_forensics(Z_fw, split_chapter=80, metric="burrows")
    forensics_comb_cos = compute_chapter_forensics(Z_comb, split_chapter=80, metric="cosine")

    labels_p12 = ["前80回" if i < 80 else "后40回" for i in range(120)]
    loo_fw_cos, _ = leave_one_out_cv(X_fw, labels_p12, metric="cosine")
    loo_fw_bur, _ = leave_one_out_cv(X_fw, labels_p12, metric="burrows")
    loo_bg_cos, _ = leave_one_out_cv(X_bg, labels_p12, metric="cosine")

    # 5. Cross-Edition Robustness Check (Independent Simplified 120-chapter edition)
    cross_edition: Dict[str, Any] = {"available": False}
    simp_aff_list: List[float] | None = None
    if simp_docs is not None:
        simp_texts = [d.text for d in simp_docs]
        X_fw_s, _ = extract_zh_function_words(simp_texts, mask_proper_nouns=True)
        Z_fw_s, _, _ = zscore_matrix(X_fw_s)
        f_simp = compute_chapter_forensics(Z_fw_s, split_chapter=80, metric="cosine")
        perm_s = permutation_significance_test(Z_fw_s, n_perm=1000, min_size=10, seed=42)
        pelt_s = optimal_partitioning_pelt(Z_fw_s, min_size=8)
        simp_aff_list = [r["affinity_score"] for r in f_simp]
        pg_aff_list = [r["affinity_score"] for r in forensics_fw_cos]
        corr_r, corr_p = stats.pearsonr(pg_aff_list, simp_aff_list)
        cross_edition = {
            "available": True,
            "edition_name": "简体中文 120 回通行本（独立对照底本）",
            "primary_breakpoint": perm_s["observed_breakpoint"],
            "permutation_p_value": round(perm_s["p_value"], 5),
            "pelt_breakpoints": pelt_s,
            "pearson_r_vs_pg24264": round(float(corr_r), 4),
            "pearson_p_value": float(corr_p),
            "ch64_pg_aff": forensics_fw_cos[63]["affinity_score"],
            "ch64_simp_aff": f_simp[63]["affinity_score"],
            "ch64_simp_z": f_simp[63]["post80_lean_z"],
            "ch67_pg_aff": forensics_fw_cos[66]["affinity_score"],
            "ch67_simp_aff": f_simp[66]["affinity_score"],
            "ch67_simp_z": f_simp[66]["post80_lean_z"],
            "ch80_simp_aff": f_simp[79]["affinity_score"],
            "ch81_simp_aff": f_simp[80]["affinity_score"],
        }

    # 6. Internal breaks
    p1_perm = permutation_significance_test(Z_fw[:80], n_perm=1000, min_size=10, seed=42)
    p2_perm = permutation_significance_test(Z_fw[80:], n_perm=1000, min_size=6, seed=42)
    p2_perm["observed_breakpoint_chapter"] = 80 + p2_perm["observed_breakpoint"]

    # 7. Top markers & rhythm summary
    top_markers = _top_separating_markers(X_fw, fw_vocab, split=80, top_k=20)
    rhythm_summary = []
    for j, name in enumerate(rhy_vocab):
        m1, m2 = float(np.mean(X_rhy[:80, j])), float(np.mean(X_rhy[80:, j]))
        _, p_val = stats.ttest_ind(X_rhy[80:, j], X_rhy[:80, j], equal_var=False)
        rhythm_summary.append({
            "metric": name,
            "part1_mean": round(m1, 3),
            "part2_mean": round(m2, 3),
            "pct_change": round(((m2 - m1) / max(abs(m1), 1e-9)) * 100, 1),
            "p_value": float(p_val),
        })

    # Compact per-chapter top-12 marker profile for live browser-side chapter-vs-chapter diff
    diff_marker_names = [m["feature"] for m in top_markers[:12]]
    diff_marker_idxs = [fw_vocab.index(w) for w in diff_marker_names]

    xiao_dao_idx = fw_vocab.index("笑道")
    bian_idx = fw_vocab.index("便")
    jiu_idx = fw_vocab.index("就")
    chapters_data = []
    for i, d in enumerate(docs):
        pred_zh = "后40回风格" if forensics_fw_cos[i]["affinity_score"] > 0 else "前80回风格"
        chapters_data.append({
            "chapter": d.doc_id,
            "title": d.title,
            "block": "前80回" if d.doc_id <= 80 else "后40回",
            "char_count": char_counts[i],
            "fw_cosine_affinity": forensics_fw_cos[i]["affinity_score"],
            "fw_burrows_affinity": forensics_fw_bur[i]["affinity_score"],
            "comb_cosine_affinity": forensics_comb_cos[i]["affinity_score"],
            "simp_cosine_affinity": simp_aff_list[i] if simp_aff_list else None,
            "fw_dist_part1": forensics_fw_cos[i]["dist_part1"],
            "fw_dist_part2": forensics_fw_cos[i]["dist_part2"],
            "post80_lean_z": forensics_fw_cos[i]["post80_lean_z"],
            "block_dist_z": forensics_fw_cos[i]["block_dist_z"],
            "predicted_block": pred_zh,
            "pc1": round(float(pca_coords_hlm[i, 0]), 4),
            "pc2": round(float(pca_coords_hlm[i, 1]), 4),
            "cusum_fw": round(float(cusum_fw[i]), 4),
            "sent_len_mean": round(float(X_rhy[i, 0]), 2),
            "sent_len_cv": round(float(X_rhy[i, 2]), 3),
            "excl_per_1k": round(float(X_rhy[i, 7]), 2),
            "xiaodao_per_1k": round(float(X_fw[i, xiao_dao_idx] * 1000), 3),
            "bian_per_1k": round(float(X_fw[i, bian_idx] * 1000), 3),
            "jiu_per_1k": round(float(X_fw[i, jiu_idx] * 1000), 3),
            "top12_rates": [round(float(X_fw[i, idx] * 1000), 3) for idx in diff_marker_idxs],
            "top12_z": [round(float(Z_fw[i, idx]), 3) for idx in diff_marker_idxs],
        })

    part1_anomalies = sorted(chapters_data[:80], key=lambda c: c["fw_cosine_affinity"], reverse=True)[:10]
    part2_transitional = sorted(chapters_data[80:], key=lambda c: c["fw_cosine_affinity"])[:10]

    D_fw = pairwise_delta_matrix(Z_fw, metric="cosine")
    block12 = np.zeros((12, 12), dtype=float)
    for bi in range(12):
        for bj in range(12):
            block12[bi, bj] = round(float(np.mean(D_fw[bi * 10:(bi + 1) * 10, bj * 10:(bj + 1) * 10])), 4)

    return {
        "corpus": "《红楼梦》（古腾堡公版 #24264 + 简体通行本双底本）",
        "n_chapters": len(docs),
        "total_chars": int(sum(char_counts)),
        "pca_explained_variance": pca_var_hlm,
        "diff_marker_names": diff_marker_names,
        "loo_cv_part1_vs_part2": {
            "fw_cosine": round(loo_fw_cos, 4),
            "fw_burrows": round(loo_fw_bur, 4),
            "bigrams_cosine": round(loo_bg_cos, 4),
        },
        "changepoint_summary": cpd_summary,
        "multiscale_sliding_window": multiscale_sw,
        "cross_edition_control": cross_edition,
        "internal_breaks": {
            "within_ch1_80": p1_perm,
            "within_ch81_120": p2_perm,
        },
        "sliding_window_curve": {
            "window": 8,
            "boundaries": [int(x) for x in sw_b8],
            "fw_cosine": [round(float(x), 4) for x in sw_fw_cos],
            "fw_burrows": [round(float(x), 4) for x in sw_fw_bur],
            "comb_cosine": [round(float(x), 4) for x in sw_comb_cos],
        },
        "single_split_scan": {
            "boundaries": [int(x) for x in scan_ts],
            "variance_gains": [round(float(x), 4) for x in scan_gains],
        },
        "top_separating_markers": top_markers,
        "rhythm_summary": rhythm_summary,
        "part1_top_anomalies": part1_anomalies,
        "part2_most_transitional": part2_transitional,
        "block12_cosine_heatmap": block12.tolist(),
        "chapters": chapters_data,
    }


def _setup_cjk_matplotlib() -> None:
    from matplotlib import font_manager
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    if Path(font_path).exists():
        font_manager.fontManager.addfont(font_path)
        prop = font_manager.FontProperties(fname=font_path)
        plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_hlm_forensic_figure(hlm: Dict[str, Any], out_png: Path) -> None:
    """Publication-grade 3-panel Chinese Stylistic Mutation Curve."""
    _setup_cjk_matplotlib()
    chapters = [c["chapter"] for c in hlm["chapters"]]
    aff = [c["fw_cosine_affinity"] for c in hlm["chapters"]]
    comb_aff = [c["comb_cosine_affinity"] for c in hlm["chapters"]]
    sw_b = hlm["sliding_window_curve"]["boundaries"]
    sw_s = hlm["sliding_window_curve"]["fw_cosine"]
    cusum = [c["cusum_fw"] for c in hlm["chapters"]]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True, dpi=180)
    fig.patch.set_facecolor("#0b1120")
    for ax in axes:
        ax.set_facecolor("#131c31")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(color="#334155", alpha=0.32, linestyle="--", linewidth=0.6)

    ax0 = axes[0]
    colors = ["#38bdf8" if v <= 0 else "#f43f5e" for v in aff]
    ax0.bar(chapters, aff, color=colors, alpha=0.84, width=0.82, label="92维虚词 Cosine Delta 亲和度")
    ax0.plot(chapters, comb_aff, color="#facc15", linewidth=1.6, alpha=0.92, label="多视图融合模型亲和度")
    ax0.axhline(0, color="#94a3b8", linewidth=1.0)
    ax0.axvline(80.5, color="#fb7185", linewidth=1.8, linestyle="--", label="第80/81回分界线")
    for anom in hlm["part1_top_anomalies"][:3]:
        ch_n, val = anom["chapter"], anom["fw_cosine_affinity"]
        ax0.annotate(
            f"第{ch_n}回",
            xy=(ch_n, val),
            xytext=(ch_n - 5, val + 0.12),
            color="#fde047",
            fontsize=9,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#fde047", lw=0.9),
        )
    ax0.set_ylabel("文体亲和度\n(<0 前80回 | >0 后40回)", color="#e2e8f0", fontsize=9.5)
    ax0.set_title("《红楼梦》全 120 回文体演变与突变点解剖曲线（stylo-bench）", color="#f8fafc", fontsize=13.5, fontweight="bold", pad=12)
    ax0.legend(loc="upper left", facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.8)

    ax1 = axes[1]
    ax1.plot(sw_b, sw_s, color="#34d399", linewidth=2.2, label="滑动窗口散度（窗口=8回，Cosine Delta）")
    ax1.fill_between(sw_b, sw_s, color="#34d399", alpha=0.15)
    peak_i = int(np.argmax(sw_s))
    ax1.scatter([sw_b[peak_i]], [sw_s[peak_i]], color="#f43f5e", s=70, zorder=5,
                label=f"全局峰值断点：第{sw_b[peak_i]}回后（{sw_s[peak_i]:.3f}）")
    ax1.axvline(80.5, color="#fb7185", linewidth=1.5, linestyle="--")
    ax1.set_ylabel("相邻窗口距离\n(Cosine Delta)", color="#e2e8f0", fontsize=9.5)
    ax1.legend(loc="upper left", facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.8)

    ax2 = axes[2]
    ax2.plot(chapters, cusum, color="#a78bfa", linewidth=2.2, label="第一主成分累积和（PC1 CUSUM）")
    min_i = int(np.argmin(cusum))
    ax2.scatter([chapters[min_i]], [cusum[min_i]], color="#facc15", s=70, zorder=5,
                label=f"CUSUM 拐点：第{chapters[min_i]}回")
    ax2.axvline(80.5, color="#fb7185", linewidth=1.5, linestyle="--")
    ax2.set_ylabel("PC1 累积和", color="#e2e8f0", fontsize=9.5)
    ax2.set_xlabel("回目编号（第 1 回 — 第 120 回）", color="#e2e8f0", fontsize=10.5)
    ax2.legend(loc="lower left", facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_pca_landscape(hlm: Dict[str, Any], fed: Dict[str, Any], out_png: Path) -> None:
    """Side-by-side 2D PCA Stylistic Landscape for Red Chamber & Federalist Papers."""
    _setup_cjk_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#0b1120")
    for ax in (ax1, ax2):
        ax.set_facecolor("#131c31")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(color="#334155", alpha=0.3, linestyle="--", linewidth=0.6)

    # Left: Red Chamber 120 chapters
    p1 = [c for c in hlm["chapters"] if c["chapter"] <= 80 and c["chapter"] != 67]
    p2 = [c for c in hlm["chapters"] if c["chapter"] > 80]
    c67 = hlm["chapters"][66]
    c64 = hlm["chapters"][63]
    ax1.scatter([c["pc1"] for c in p1], [c["pc2"] for c in p1], c="#38bdf8", alpha=0.78, s=36, label="前80回（曹雪芹）")
    ax1.scatter([c["pc1"] for c in p2], [c["pc2"] for c in p2], c="#f43f5e", alpha=0.82, s=38, label="后40回（续作）")
    ax1.scatter([c67["pc1"]], [c67["pc2"]], c="#facc15", edgecolors="#0b1120", s=120, zorder=6, label="第67回（异常离群）")
    ax1.scatter([c64["pc1"]], [c64["pc2"]], c="#34d399", edgecolors="#0b1120", s=95, marker="D", zorder=6, label="第64回（庚辰缺回·正常）")
    ax1.annotate("第67回", (c67["pc1"], c67["pc2"]), xytext=(8, 6), textcoords="offset points", color="#fde047", fontsize=9.5, fontweight="bold")
    ax1.annotate("第64回", (c64["pc1"], c64["pc2"]), xytext=(8, -10), textcoords="offset points", color="#6ee7b7", fontsize=9, fontweight="bold")
    ax1.set_title("《红楼梦》120回二维文体星图（PCA）", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel(f"第一主成分 PC1 ({hlm['pca_explained_variance'][0]*100:.1f}%)", color="#cbd5e1")
    ax1.set_ylabel(f"第二主成分 PC2 ({hlm['pca_explained_variance'][1]*100:.1f}%)", color="#cbd5e1")
    ax1.legend(loc="best", facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    # Right: Federalist 85 essays
    groups = [
        ("汉密尔顿 (51)", [e for e in fed["essays"] if e["ground_truth"] == "Hamilton"], "#fb923c", "o", 34),
        ("麦迪逊 (14)", [e for e in fed["essays"] if e["ground_truth"] == "Madison"], "#38bdf8", "o", 42),
        ("杰伊 (5)", [e for e in fed["essays"] if e["ground_truth"] == "Jay"], "#a78bfa", "^", 46),
        ("12篇争议论文", [e for e in fed["essays"] if e["split"] == "disputed"], "#34d399", "*", 110),
        ("合著 18-20", [e for e in fed["essays"] if e["split"] == "joint"], "#facc15", "D", 60),
    ]
    for label, subset, color, marker, size in groups:
        ax2.scatter([e["pc1"] for e in subset], [e["pc2"] for e in subset], c=color, marker=marker, s=size, alpha=0.88, label=label)
    ax2.set_title("《联邦党人文集》85篇二维文体星图（PCA）", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel(f"第一主成分 PC1 ({fed['pca_explained_variance'][0]*100:.1f}%)", color="#cbd5e1")
    ax2.set_ylabel(f"第二主成分 PC2 ({fed['pca_explained_variance'][1]*100:.1f}%)", color="#cbd5e1")
    ax2.legend(loc="best", facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_all(repo_root: Path, fetch: bool = False) -> Dict[str, Any]:
    raw_dir = repo_root / "data" / "raw"
    fed_path = raw_dir / "pg1404_federalist.txt"
    hlm_pg_path = raw_dir / "pg24264_hongloumeng.txt"
    hlm_simp_path = raw_dir / "hlm_simplified.txt"

    if fetch or not fed_path.exists():
        download_file(PG_FEDERALIST_URL, fed_path)
    if fetch or not hlm_pg_path.exists():
        download_file(PG_HONGLOUMENG_URL, hlm_pg_path)
    if fetch and not hlm_simp_path.exists():
        try:
            download_file(SIMP_HONGLOUMENG_URL, hlm_simp_path)
        except Exception:
            pass

    fed_res = run_federalist_benchmark(fed_path)
    hlm_res = run_hongloumeng_benchmark(hlm_pg_path, hlm_simp_path if hlm_simp_path.exists() else None)

    # v0.3.0 Five Advanced Forensic Modules
    simp_docs = load_hongloumeng_simplified(hlm_simp_path) if hlm_simp_path.exists() else None
    clean_titles = {d.doc_id: d.title for d in simp_docs} if simp_docs else None
    pg_docs = load_hongloumeng(hlm_pg_path, normalize_script=True, clean_titles=clean_titles)
    chengyi_path = raw_dir / "hlm_edition3.txt"
    chengyi_docs = load_hongloumeng_chengyi(chengyi_path, clean_titles=clean_titles) if chengyi_path.exists() else None

    prose_verse = analyze_prose_vs_verse(pg_docs)
    rolling = rolling_stylometry_scan(pg_docs, window_chars=2000, step_chars=500)
    lm_entropy = character_lm_entropy_curve(pg_docs)

    rulin_path = raw_dir / "controls" / "pg24032_rulin.txt"
    shuihu_path = raw_dir / "controls" / "pg23863_shuihu.txt"
    ext_controls = (
        external_controls_and_impostors(pg_docs, rulin_path, shuihu_path, n_bootstrap=200)
        if (rulin_path.exists() and shuihu_path.exists())
        else {"available": False}
    )

    editions_map = {"古腾堡#24264（脂程拼接）": pg_docs}
    if simp_docs is not None:
        editions_map["简体通行本（庚辰+程本）"] = simp_docs
    if chengyi_docs is not None:
        editions_map["纯程乙本（1792全书统一刊印）"] = chengyi_docs
    tri_edition = three_edition_control(editions_map)

    hlm_res["v03_advanced"] = {
        "prose_vs_verse": prose_verse,
        "rolling_stylometry": rolling,
        "lm_entropy": lm_entropy,
        "external_controls": ext_controls,
        "three_edition_control": tri_edition,
    }

    # v0.4.0 Extreme Forensic Modules
    dn_ctrl = dialogue_vs_narration_control(simp_docs if simp_docs is not None else pg_docs)
    adv_stress = adversarial_stress_test(pg_docs)
    ncd_res = ncd_compression_forensics(pg_docs, rulin_path, shuihu_path)
    bcn_res = bootstrap_consensus_network(pg_docs, n_boot=100, seed=42)
    h8_path = raw_dir / "controls" / "pg1541_henry_viii.txt"
    h8_res = henry_viii_coauthorship_benchmark(h8_path) if h8_path.exists() else {}

    hlm_res["v04_extreme"] = {
        "dialogue_vs_narration": dn_ctrl,
        "adversarial_stress": adv_stress,
        "ncd_compression": ncd_res,
        "bootstrap_consensus_network": bcn_res,
    }

    # v0.5.0 CPU-Ceiling Frontier Modules
    fw_curve = [row["fw_cosine_affinity"] for row in hlm_res["chapters"]]
    bayes_fw = bayesian_changepoint_posterior(fw_curve, "92维虚词文体曲线")
    bayes_ncd = bayesian_changepoint_posterior(ncd_res["scores"], "LZMA 压缩距离曲线")
    svm_res = char_ngram_svm_benchmark(pg_docs, load_federalist(raw_dir / "pg1404_federalist.txt"))
    pan_res = open_set_verification_benchmark(pg_docs, rulin_path, shuihu_path, seed=42)
    client_model = build_client_live_forensic_model(pg_docs, rulin_path, shuihu_path)

    hlm_res["v05_frontier"] = {
        "bayesian_cpd": {"fw92": bayes_fw, "lzma_ncd": bayes_ncd},
        "char_ngram_svm": svm_res,
        "pan_open_set": pan_res,
        "client_live_model": client_model,
    }

    # v0.6.0 Zhiyan Wikisource 80-Chapter Cleaning & Editing-vs-Authorship Forensics
    zy_raw = raw_dir / "zhiyan_wikisource_80_raw.json"
    zy_clean = raw_dir / "zhiyan_wikisource_80_clean.json"
    zy_res = (
        run_zhiyan_vs_chengyi_forensics(zy_raw, zy_clean, chengyi_docs)
        if (zy_raw.exists() and chengyi_docs is not None)
        else {}
    )
    hlm_res["v06_zhiyan"] = zy_res

    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    out = {
        "benchmark": "stylo-bench",
        "version": "0.6.0",
        "henry_viii": h8_res,
        "federalist": fed_res,
        "hongloumeng": hlm_res,
    }

    # v0.7.0 Re-attach cached Colab GPU neural results & recompute statistical/confound audit
    v07_gpu_path = results_dir / "v07_gpu_results.json"
    if v07_gpu_path.exists():
        from .v07_audit import build_full_audit

        v7 = json.loads(v07_gpu_path.read_text(encoding="utf-8"))
        deep_path = results_dir / "v07_deep_audit.json"
        if deep_path.exists():
            v7["deep_audit"] = json.loads(deep_path.read_text(encoding="utf-8"))
        llama_path = results_dir / "v07_llama_results.json"
        if llama_path.exists():
            v7["cross_family_llama31"] = json.loads(llama_path.read_text(encoding="utf-8"))
        hlm_res["v07_gpu_neural"] = v7
        cross = v7.get("cross_lingual") or {}
        if cross.get("federalist"):
            fed_res["gpu_neural"] = cross["federalist"]
        if cross.get("henry_viii"):
            h8_res["gpu_neural"] = cross["henry_viii"]
        v7["statistical_audit"] = build_full_audit(out)
        if v7.get("layer_sweep") and v7.get("qlora_nll_curve"):
            out["version"] = "0.7.0"

    (results_dir / "benchmark_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_hlm_forensic_figure(hlm_res, results_dir / "hlm_stylistic_curve.png")
    plot_pca_landscape(hlm_res, fed_res, results_dir / "pca_stylistic_map.png")
    return out
