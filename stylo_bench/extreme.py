"""v0.4.0 Extreme Forensic Modules for stylo-bench.

Implements five push-to-the-limit computational stylometry modules:
1. Narrator vs. Dialogue Disentanglement (旁白与人物对话剥离对照)
2. Adversarial Feature Knock-out & Length-Decay Stress Test (特征敲除消融与短文本崩溃压测)
3. Information-Theoretic Normalized Compression Distance (NCD / LZMA 归一化压缩距离)
4. Unsupervised Bootstrap Consensus Network (自助法无监督共识亲缘网络, Eder 2013/2017)
5. English Intra-Text Co-Authorship Benchmark: Shakespeare & Fletcher's *Henry VIII* (1613)
"""

from __future__ import annotations

import dataclasses
import lzma
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .advanced import _chunk_control_novel
from .changepoint import optimal_partitioning_pelt, permutation_significance_test
from .corpora import Document
from .delta import cosine_delta as cosine_distance, zscore_matrix
from .features import (
    extract_zh_char_ngrams,
    extract_zh_function_words,
    tokenize_en as tokenize_english,
)


def extract_chinese_function_words(docs):
    return extract_zh_function_words([d.text for d in docs])


def extract_chinese_char_ngrams(docs, n=2, top_k=300):
    return extract_zh_char_ngrams([d.text for d in docs], n=n, top_k=top_k)


def permutation_changepoint_test(diffs, n_perm=1000, seed=42):
    res = permutation_significance_test(diffs[:, None], n_perm=n_perm, min_size=10, seed=seed, l2_normalize=False)
    return {"breakpoint": int(res["observed_breakpoint"]), "p_value": float(res["p_value"])}


def pelt_1d(diffs, penalty=None, min_size=8):
    res = optimal_partitioning_pelt(diffs[:, None], penalty=penalty, min_size=min_size, l2_normalize=False)
    return res


def _zscore_1d(vals: np.ndarray) -> np.ndarray:
    s = float(np.std(vals))
    if s < 1e-12:
        return np.zeros_like(vals)
    return (vals - float(np.mean(vals))) / s


def _loo_diff_curve_from_matrix(X: np.ndarray, split_idx: int = 80) -> Tuple[np.ndarray, float]:
    """Leave-one-out Cosine Delta difference curve: d(c, Part1) - d(c, Part2).
    Positive => closer to Part 2; Negative => closer to Part 1.
    """
    Z = zscore_matrix(X)[0]
    n = Z.shape[0]
    diffs = np.zeros(n, dtype=float)
    correct = 0
    for i in range(n):
        p1_idx = [j for j in range(split_idx) if j != i]
        p2_idx = [j for j in range(split_idx, n) if j != i]
        c1 = Z[p1_idx].mean(axis=0)
        c2 = Z[p2_idx].mean(axis=0)
        d1 = cosine_distance(Z[i], c1)
        d2 = cosine_distance(Z[i], c2)
        diffs[i] = d1 - d2
        pred = 0 if d1 < d2 else 1
        true_lbl = 0 if i < split_idx else 1
        if pred == true_lbl:
            correct += 1
    return diffs, correct / n


# =====================================================================
# 1. Narrator vs. Dialogue Disentanglement (旁白 vs 对话剥离)
# =====================================================================
_QUOTE_RE = re.compile(r"“([^“”]+)”")


def split_dialogue_narration(text: str) -> Tuple[str, str]:
    dialogues = _QUOTE_RE.findall(text)
    dialogue_txt = "".join(dialogues)
    narration_txt = _QUOTE_RE.sub(" ", text)
    return narration_txt, dialogue_txt


def dialogue_vs_narration_control(simp_docs: Sequence[Document]) -> Dict:
    """Run independent 92-FW Cosine Delta + CPD on Pure Narration vs Pure Dialogue."""
    narr_docs: List[Document] = []
    dial_docs: List[Document] = []
    dial_ratios: List[float] = []

    for d in simp_docs:
        narr, dial = split_dialogue_narration(d.text)
        narr_len = len(re.findall(r"[\u4e00-\u9fff]", narr))
        dial_len = len(re.findall(r"[\u4e00-\u9fff]", dial))
        tot = max(1, narr_len + dial_len)
        dial_ratios.append(round(dial_len / tot, 4))
        narr_docs.append(dataclasses.replace(d, text=narr))
        dial_docs.append(dataclasses.replace(d, text=dial))

    X_full = extract_chinese_function_words(simp_docs)[0]
    X_narr = extract_chinese_function_words(narr_docs)[0]
    X_dial = extract_chinese_function_words(dial_docs)[0]

    def _analyze_layer(X: np.ndarray, label: str) -> Dict:
        diffs, loo_acc = _loo_diff_curve_from_matrix(X, 80)
        p1_mean = float(np.mean(diffs[:80]))
        p1_std = float(np.std(diffs[:80])) or 1e-9
        z_vs_p1 = (diffs - p1_mean) / p1_std
        cpd = permutation_changepoint_test(diffs, n_perm=1000, seed=42)
        pelt = pelt_1d(diffs, penalty=None, min_size=8)
        return {
            "label": label,
            "loo_accuracy": round(loo_acc, 4),
            "primary_breakpoint": int(cpd["breakpoint"]),
            "p_value": round(float(cpd["p_value"]), 4),
            "pelt_breakpoints": [int(x) for x in pelt],
            "ch64_score": round(float(diffs[63]), 4),
            "ch67_score": round(float(diffs[66]), 4),
            "ch67_z": round(float(z_vs_p1[66]), 2),
            "ch80_score": round(float(diffs[79]), 4),
            "ch81_score": round(float(diffs[80]), 4),
            "jump_80_81_z": round(float(z_vs_p1[80] - z_vs_p1[79]), 2),
            "scores": [round(float(x), 4) for x in diffs],
        }

    full_res = _analyze_layer(X_full, "简体全文（旁白+对话）")
    narr_res = _analyze_layer(X_narr, "纯叙述旁白（剔除全部人物台词）")
    dial_res = _analyze_layer(X_dial, "纯人物对话（仅保留引号内台词）")

    r_narr_full = float(np.corrcoef(full_res["scores"], narr_res["scores"])[0, 1])
    r_dial_full = float(np.corrcoef(full_res["scores"], dial_res["scores"])[0, 1])
    r_narr_dial = float(np.corrcoef(narr_res["scores"], dial_res["scores"])[0, 1])

    return {
        "dialogue_ratio_part1_mean": round(float(np.mean(dial_ratios[:80])), 4),
        "dialogue_ratio_part2_mean": round(float(np.mean(dial_ratios[80:])), 4),
        "dialogue_ratios": dial_ratios,
        "correlations": {
            "narration_vs_full": round(r_narr_full, 4),
            "dialogue_vs_full": round(r_dial_full, 4),
            "narration_vs_dialogue": round(r_narr_dial, 4),
        },
        "layers": {
            "full": full_res,
            "narration_only": narr_res,
            "dialogue_only": dial_res,
        },
    }


# =====================================================================
# 2. Adversarial Feature Knock-out & Length-Decay Stress Test
# =====================================================================
def _trigram_lm_loo_acc_and_cpd(texts: Sequence[str], split_idx: int = 80) -> Dict:
    """Fast interpolated character trigram LM LOO classification."""
    cjk_texts = ["".join(re.findall(r"[\u4e00-\u9fff]", t)) for t in texts]
    uni_list, bi_list, tri_list = [], [], []
    for t in cjk_texts:
        uni_list.append(Counter(t))
        bi_list.append(Counter(t[i : i + 2] for i in range(max(0, len(t) - 1))))
        tri_list.append(Counter(t[i : i + 3] for i in range(max(0, len(t) - 2))))

    def _sum_counters(idxs: Sequence[int], lst: Sequence[Counter]) -> Counter:
        c = Counter()
        for i in idxs:
            c.update(lst[i])
        return c

    p1_uni = _sum_counters(range(split_idx), uni_list)
    p1_bi = _sum_counters(range(split_idx), bi_list)
    p1_tri = _sum_counters(range(split_idx), tri_list)
    p2_uni = _sum_counters(range(split_idx, len(texts)), uni_list)
    p2_bi = _sum_counters(range(split_idx, len(texts)), bi_list)
    p2_tri = _sum_counters(range(split_idx, len(texts)), tri_list)

    vocab_size = max(1, len(set(p1_uni.keys()) | set(p2_uni.keys())))
    p1_tot = sum(p1_uni.values())
    p2_tot = sum(p2_uni.values())

    def _ce(idx: int, u_pool: Counter, b_pool: Counter, t_pool: Counter, pool_tot: int, exclude_self: bool) -> float:
        t = cjk_texts[idx]
        if len(t) < 4:
            return 10.0
        su, sb, st = uni_list[idx], bi_list[idx], tri_list[idx]
        tot = max(1, pool_tot - (sum(su.values()) if exclude_self else 0))
        ll = 0.0
        n_pos = len(t) - 2
        for j in range(2, len(t)):
            c1, c2, c3 = t[j - 2], t[j - 1], t[j]
            bg = c1 + c2
            tg = bg + c3
            c_u = u_pool[c3] - (su[c3] if exclude_self else 0)
            c_b = b_pool[c2 + c3] - (sb[c2 + c3] if exclude_self else 0)
            c_b_ctx = u_pool[c2] - (su[c2] if exclude_self else 0)
            c_t = t_pool[tg] - (st[tg] if exclude_self else 0)
            c_t_ctx = b_pool[bg] - (sb[bg] if exclude_self else 0)

            p1 = (max(0, c_u) + 0.5) / (tot + 0.5 * vocab_size)
            p2 = (max(0, c_b) + 0.1) / (max(0, c_b_ctx) + 0.1 * vocab_size) if c_b_ctx > 0 else p1
            p3 = (max(0, c_t) + 0.05) / (max(0, c_t_ctx) + 0.05 * vocab_size) if c_t_ctx > 0 else p2
            p = 0.55 * p3 + 0.30 * p2 + 0.15 * p1
            ll -= math.log2(max(p, 1e-12))
        return ll / n_pos

    llrs = np.zeros(len(texts), dtype=float)
    correct = 0
    for i in range(len(texts)):
        ce1 = _ce(i, p1_uni, p1_bi, p1_tri, p1_tot, exclude_self=(i < split_idx))
        ce2 = _ce(i, p2_uni, p2_bi, p2_tri, p2_tot, exclude_self=(i >= split_idx))
        # ce1 - ce2 > 0 => lower cross-entropy under Part 2 => Part 2
        llrs[i] = ce1 - ce2
        pred = 0 if ce1 < ce2 else 1
        if pred == (0 if i < split_idx else 1):
            correct += 1
    cpd = permutation_changepoint_test(llrs, n_perm=300, seed=42)
    return {
        "loo_accuracy": round(correct / len(texts), 4),
        "primary_breakpoint": int(cpd["breakpoint"]),
    }


def adversarial_stress_test(pg_docs: Sequence[Document]) -> Dict:
    """Run (A) Top-K Feature Knock-out Ablation and (B) Short-Text Length-Decay Curve."""
    X_fw, fw_names = extract_chinese_function_words(pg_docs)
    # Rank function words by |Cohen's d| between Part 1 and Part 2
    p1 = X_fw[:80]
    p2 = X_fw[80:]
    m1, m2 = p1.mean(axis=0), p2.mean(axis=0)
    s1, s2 = p1.std(axis=0, ddof=1), p2.std(axis=0, ddof=1)
    pooled = np.sqrt(((79 * s1**2) + (39 * s2**2)) / 118.0) + 1e-12
    cohens_d = (m2 - m1) / pooled
    order = np.argsort(-np.abs(cohens_d))
    ranked_words = [
        {"word": fw_names[idx], "cohens_d": round(float(cohens_d[idx]), 3)}
        for idx in order
    ]

    knockout_steps = []
    for k in [0, 5, 10, 20, 30, 50, 65]:
        keep = order[k:]
        X_sub = X_fw[:, keep]
        diffs, loo_acc = _loo_diff_curve_from_matrix(X_sub, 80)
        p1_m, p1_s = float(np.mean(diffs[:80])), float(np.std(diffs[:80])) or 1e-9
        z_p1 = (diffs - p1_m) / p1_s
        cpd = permutation_changepoint_test(diffs, n_perm=500, seed=42)
        pelt = pelt_1d(diffs, penalty=None, min_size=8)
        knockout_steps.append({
            "dropped_k": k,
            "remaining_features": int(len(keep)),
            "dropped_top_preview": [fw_names[idx] for idx in order[: min(k, 8)]],
            "loo_accuracy": round(loo_acc, 4),
            "primary_breakpoint": int(cpd["breakpoint"]),
            "p_value": round(float(cpd["p_value"]), 4),
            "pelt_breakpoints": [int(x) for x in pelt],
            "jump_80_81_z": round(float(z_p1[80] - z_p1[79]), 2),
            "ch67_z": round(float(z_p1[66]), 2),
        })

    # Length-decay stress test: center-sliced text of L CJK characters
    length_steps = []
    cjk_full = ["".join(re.findall(r"[\u4e00-\u9fff]", d.text)) for d in pg_docs]
    for L in [250, 500, 1000, 2000, 3500, 5000]:
        sub_docs: List[Document] = []
        sub_texts: List[str] = []
        for d, cjk in zip(pg_docs, cjk_full):
            if len(cjk) <= L:
                s = cjk
            else:
                start = (len(cjk) - L) // 2
                s = cjk[start : start + L]
            sub_texts.append(s)
            sub_docs.append(dataclasses.replace(d, text=s))

        X_fw_l, _ = extract_chinese_function_words(sub_docs)
        diffs_fw, acc_fw = _loo_diff_curve_from_matrix(X_fw_l, 80)
        bp_fw = int(permutation_changepoint_test(diffs_fw, n_perm=300, seed=42)["breakpoint"])

        X_bg_l, _ = extract_chinese_char_ngrams(sub_docs, n=2, top_k=300)
        diffs_bg, acc_bg = _loo_diff_curve_from_matrix(X_bg_l, 80)
        bp_bg = int(permutation_changepoint_test(diffs_bg, n_perm=300, seed=42)["breakpoint"])

        lm_l = _trigram_lm_loo_acc_and_cpd(sub_texts, 80)

        length_steps.append({
            "char_length": L,
            "fw92_loo_acc": round(acc_fw, 4),
            "fw92_breakpoint": bp_fw,
            "bigram300_loo_acc": round(acc_bg, 4),
            "bigram300_breakpoint": bp_bg,
            "trigram_lm_loo_acc": lm_l["loo_accuracy"],
            "trigram_lm_breakpoint": lm_l["primary_breakpoint"],
        })

    return {
        "ranked_discriminators_top20": ranked_words[:20],
        "feature_knockout": knockout_steps,
        "length_decay": length_steps,
    }


# =====================================================================
# 3. Information-Theoretic Normalized Compression Distance (NCD / LZMA)
# =====================================================================
def _lzma_len(b: bytes) -> int:
    return len(lzma.compress(b, preset=3))


def _ncd_lzma(a: bytes, b: bytes, ca: int | None = None, cb: int | None = None) -> float:
    if ca is None:
        ca = _lzma_len(a)
    if cb is None:
        cb = _lzma_len(b)
    cab = _lzma_len(a + b)
    return (cab - min(ca, cb)) / max(ca, cb)


def ncd_compression_forensics(
    pg_docs: Sequence[Document],
    rulin_path: Path,
    shuihu_path: Path,
) -> Dict:
    """Zero-feature-engineering LZMA Normalized Compression Distance (NCD) across all 120 chapters.

    To guarantee equal reference dictionary size (~60 KB UTF-8) and zero leakage:
    - Reference P1 uses 10 evenly spaced Part-1 chapters (excluding the target chapter if present,
      swapping in an adjacent Part-1 chapter so length stays balanced).
    - Reference P2 uses 10 evenly spaced Part-2 chapters (same LOO swap).
    """
    cjk_bytes = [
        "".join(re.findall(r"[\u4e00-\u9fff]", d.text)).encode("utf-8")
        for d in pg_docs
    ]
    c_indiv = [_lzma_len(b) for b in cjk_bytes]

    # Pick 8 representative chapters from Part 1 (skipping Ch. 64/67) and 8 from Part 2,
    # truncated to 3,600 bytes (~1,200 CJK chars) each => ~28.8 KB balanced reference blocks
    p1_pool = [4, 14, 24, 34, 44, 54, 69, 75]
    p2_pool = [84, 89, 94, 99, 104, 109, 114, 118]
    p1_backup = 29
    p2_backup = 92

    def _build_ref(pool: List[int], backup: int, exclude_idx: int) -> bytes:
        chosen = [backup if idx == exclude_idx else idx for idx in pool]
        return b"".join(cjk_bytes[idx][:3600] for idx in chosen)

    base_p1 = _build_ref(p1_pool, p1_backup, -1)
    base_p2 = _build_ref(p2_pool, p2_backup, -1)
    c_base_p1 = _lzma_len(base_p1)
    c_base_p2 = _lzma_len(base_p2)

    diffs = np.zeros(len(pg_docs), dtype=float)
    ncd_p1_arr = np.zeros(len(pg_docs), dtype=float)
    ncd_p2_arr = np.zeros(len(pg_docs), dtype=float)
    correct = 0

    for i in range(len(pg_docs)):
        if i in p1_pool:
            ref1 = _build_ref(p1_pool, p1_backup, i)
            c1 = _lzma_len(ref1)
        else:
            ref1, c1 = base_p1, c_base_p1

        if i in p2_pool:
            ref2 = _build_ref(p2_pool, p2_backup, i)
            c2 = _lzma_len(ref2)
        else:
            ref2, c2 = base_p2, c_base_p2

        d1 = _ncd_lzma(cjk_bytes[i], ref1, ca=c_indiv[i], cb=c1)
        d2 = _ncd_lzma(cjk_bytes[i], ref2, ca=c_indiv[i], cb=c2)
        ncd_p1_arr[i] = d1
        ncd_p2_arr[i] = d2
        diffs[i] = d1 - d2
        pred = 0 if d1 < d2 else 1
        if pred == (0 if i < 80 else 1):
            correct += 1

    p1_m, p1_s = float(np.mean(diffs[:80])), float(np.std(diffs[:80])) or 1e-9
    z_p1 = (diffs - p1_m) / p1_s
    cpd = permutation_changepoint_test(diffs, n_perm=1000, seed=42)
    pelt = pelt_1d(diffs, penalty=None, min_size=8)

    # Cross-book LZMA NCD yardstick (using equal 9,000-byte chunks)
    def _sample_bytes(docs: Sequence[Document], idxs: Sequence[int]) -> List[bytes]:
        out = []
        for idx in idxs:
            if idx < len(docs):
                b = "".join(re.findall(r"[\u4e00-\u9fff]", docs[idx].text)).encode("utf-8")[:9000]
                if len(b) >= 4500:
                    out.append(b)
        return out

    s_p1 = _sample_bytes(pg_docs, [5, 18, 32, 48, 62, 74])
    s_p2 = _sample_bytes(pg_docs, [82, 90, 98, 106, 112, 118])
    rulin_chunks = _chunk_control_novel(rulin_path, chunk_chars=6000, max_chunks=20)
    shuihu_chunks = _chunk_control_novel(shuihu_path, chunk_chars=6000, max_chunks=20)
    s_rl = ["".join(re.findall(r"[\u4e00-\u9fff]", t)).encode("utf-8")[:9000] for t in rulin_chunks[:6]]
    s_sh = ["".join(re.findall(r"[\u4e00-\u9fff]", t)).encode("utf-8")[:9000] for t in shuihu_chunks[:6]]

    def _mean_pair_ncd(a_list: List[bytes], b_list: List[bytes], same: bool = False) -> float:
        vals = []
        ca = [_lzma_len(x) for x in a_list]
        cb = ca if same else [_lzma_len(x) for x in b_list]
        for i, xa in enumerate(a_list):
            j_start = i + 1 if same else 0
            for j in range(j_start, len(b_list)):
                vals.append(_ncd_lzma(xa, b_list[j], ca=ca[i], cb=cb[j]))
        return round(float(np.mean(vals)), 4) if vals else 0.0

    yardstick = [
        {"pair": "前80回 内部", "ncd": _mean_pair_ncd(s_p1, s_p1, same=True)},
        {"pair": "后40回 内部", "ncd": _mean_pair_ncd(s_p2, s_p2, same=True)},
        {"pair": "前80回 ↔ 后40回", "ncd": _mean_pair_ncd(s_p1, s_p2, same=False)},
        {"pair": "前80回 ↔ 儒林外史", "ncd": _mean_pair_ncd(s_p1, s_rl, same=False)},
        {"pair": "后40回 ↔ 儒林外史", "ncd": _mean_pair_ncd(s_p2, s_rl, same=False)},
        {"pair": "前80回 ↔ 水浒传", "ncd": _mean_pair_ncd(s_p1, s_sh, same=False)},
    ]

    return {
        "compressor": "LZMA (preset=3, 零分词零词表)",
        "loo_accuracy": round(correct / len(pg_docs), 4),
        "primary_breakpoint": int(cpd["breakpoint"]),
        "p_value": round(float(cpd["p_value"]), 4),
        "pelt_breakpoints": [int(x) for x in pelt],
        "ch64_score": round(float(diffs[63]), 5),
        "ch67_score": round(float(diffs[66]), 5),
        "ch67_z": round(float(z_p1[66]), 2),
        "ch80_score": round(float(diffs[79]), 5),
        "ch81_score": round(float(diffs[80]), 5),
        "jump_80_81_z": round(float(z_p1[80] - z_p1[79]), 2),
        "scores": [round(float(x), 5) for x in diffs],
        "yardstick": yardstick,
    }


# =====================================================================
# 4. Unsupervised Bootstrap Consensus Network (Eder 2013/2017)
# =====================================================================
def _adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    n = len(labels_true)
    # 2x2 contingency table
    t00 = int(np.sum((labels_true == 0) & (labels_pred == 0)))
    t01 = int(np.sum((labels_true == 0) & (labels_pred == 1)))
    t10 = int(np.sum((labels_true == 1) & (labels_pred == 0)))
    t11 = int(np.sum((labels_true == 1) & (labels_pred == 1)))
    comb2 = lambda x: x * (x - 1) / 2.0
    sum_comb = comb2(t00) + comb2(t01) + comb2(t10) + comb2(t11)
    a0, a1 = t00 + t01, t10 + t11
    b0, b1 = t00 + t10, t01 + t11
    sum_a = comb2(a0) + comb2(a1)
    sum_b = comb2(b0) + comb2(b1)
    total = comb2(n)
    expected = (sum_a * sum_b) / total if total > 0 else 0.0
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    return float((sum_comb - expected) / denom) if abs(denom) > 1e-12 else 0.0


def bootstrap_consensus_network(pg_docs: Sequence[Document], n_boot: int = 100, seed: int = 42) -> Dict:
    """Fully unsupervised Bootstrap Consensus Network (120 chapters, zero labels)."""
    X_fw, _ = extract_chinese_function_words(pg_docs)
    X_bg, _ = extract_chinese_char_ngrams(pg_docs, n=2, top_k=300)
    Z_all = np.hstack([zscore_matrix(X_fw)[0], zscore_matrix(X_bg)[0]])
    n, d = Z_all.shape
    rng = np.random.default_rng(seed)

    W = np.zeros((n, n), dtype=float)
    half_d = d // 2
    weights = [3.0, 2.0, 1.0]

    for _ in range(n_boot):
        cols = rng.choice(d, size=half_d, replace=False)
        Sub = Z_all[:, cols]
        norms = np.linalg.norm(Sub, axis=1, keepdims=True) + 1e-12
        U = Sub / norms
        sim = U @ U.T
        np.fill_diagonal(sim, -2.0)
        # Top-3 nearest neighbors per chapter
        top3 = np.argpartition(-sim, 3, axis=1)[:, :3]
        for i in range(n):
            nbrs = top3[i]
            nbrs = nbrs[np.argsort(-sim[i, nbrs])]
            for rank, j in enumerate(nbrs):
                W[i, j] += weights[rank]
                W[j, i] += weights[rank]

    # Normalize edge strength to [0, 1] relative to max possible mutual weight (6 * n_boot)
    W_norm = W / (6.0 * n_boot)

    # Spectral bisection via normalized Laplacian L_sym = I - D^-1/2 W D^-1/2
    deg = W_norm.sum(axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    L_sym = np.eye(n) - (inv_sqrt_d[:, None] * W_norm * inv_sqrt_d[None, :])
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    # 2nd and 3rd eigenvectors for 2D spectral layout & Fiedler bisection
    fiedler = eigvecs[:, 1]
    eig3 = eigvecs[:, 2]

    # Orient Fiedler so Part 1 mean is negative and Part 2 mean is positive (purely for sign consistency)
    if float(np.mean(fiedler[:80])) > float(np.mean(fiedler[80:])):
        fiedler = -fiedler

    pred = (fiedler >= 0).astype(int)
    true = np.array([0 if i < 80 else 1 for i in range(n)], dtype=int)
    agreement = float(np.mean(pred == true))
    ari = _adjusted_rand_index(true, pred)

    # Cross-boundary edge rate vs within-part edge rate
    p1_edges = float(W_norm[:80, :80].sum()) / 2.0
    p2_edges = float(W_norm[80:, 80:].sum()) / 2.0
    cross_edges = float(W_norm[:80, 80:].sum())
    total_w = p1_edges + p2_edges + cross_edges + 1e-12
    cross_ratio = cross_edges / total_w

    # Identify chapters in Part 1 clustered into Part 2 (and vice versa)
    p1_in_p2 = [int(i + 1) for i in range(80) if pred[i] == 1]
    p2_in_p1 = [int(i + 1) for i in range(80, n) if pred[i] == 0]

    # Extract top edges for visualization (keep top 2 strongest consensus neighbors per node, deduplicated)
    edge_dict: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        nbrs = np.argsort(-W_norm[i])[:2]
        for j in nbrs:
            w_ij = float(W_norm[i, j])
            if w_ij >= 0.08:
                u, v = (min(i, int(j)), max(i, int(j)))
                edge_dict[(u, v)] = max(edge_dict.get((u, v), 0.0), w_ij)

    # Normalize 2D coordinates to [-1, 1]
    x_coord = fiedler / (np.max(np.abs(fiedler)) + 1e-12)
    y_coord = eig3 / (np.max(np.abs(eig3)) + 1e-12)

    nodes = []
    for i in range(n):
        # Compute how much of node i's consensus weight connects to Part 2
        w_to_p2 = float(W_norm[i, 80:].sum())
        w_tot = float(W_norm[i].sum()) + 1e-12
        nodes.append({
            "chapter": i + 1,
            "part": 1 if i < 80 else 2,
            "cluster": int(pred[i]) + 1,
            "x": round(float(x_coord[i]), 4),
            "y": round(float(y_coord[i]), 4),
            "p2_affinity": round(w_to_p2 / w_tot, 3),
        })

    edges = [
        {"source": u + 1, "target": v + 1, "weight": round(w, 3)}
        for (u, v), w in sorted(edge_dict.items(), key=lambda kv: -kv[1])[:220]
    ]

    return {
        "n_bootstrap": n_boot,
        "feature_dim": d,
        "unsupervised_agreement": round(agreement, 4),
        "adjusted_rand_index": round(ari, 4),
        "cross_boundary_weight_ratio": round(cross_ratio, 4),
        "part1_clustered_as_part2": p1_in_p2,
        "part2_clustered_as_part1": p2_in_p1,
        "ch64_p2_affinity": nodes[63]["p2_affinity"],
        "ch67_p2_affinity": nodes[66]["p2_affinity"],
        "ch80_p2_affinity": nodes[79]["p2_affinity"],
        "ch81_p2_affinity": nodes[80]["p2_affinity"],
        "nodes": nodes,
        "edges": edges,
    }


# =====================================================================
# 5. English Intra-Text Co-Authorship Benchmark: *Henry VIII* (1613)
# =====================================================================
_HENRY_VIII_GROUND_TRUTH = {
    "I.i": "Shakespeare",
    "I.ii": "Shakespeare",
    "I.iii": "Fletcher",
    "I.iv": "Fletcher",
    "II.i": "Fletcher",
    "II.ii": "Fletcher",
    "II.iii": "Shakespeare",
    "II.iv": "Shakespeare",
    "III.i": "Fletcher",
    "III.ii-a": "Shakespeare",
    "III.ii-b": "Fletcher",
    "IV.i": "Fletcher",
    "IV.ii": "Fletcher",
    "V.i": "Shakespeare",
    "V.ii": "Fletcher",
    "V.iii": "Fletcher",
    "V.iv": "Fletcher",
}

_ROMAN_LOWER = {"I": "i", "II": "ii", "III": "iii", "IV": "iv", "V": "v"}


def _clean_play_lines(lines: Sequence[str]) -> str:
    cleaned = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        # Remove bracketed stage directions
        s = re.sub(r"\[_.*?_\]", " ", s)
        s = re.sub(r"\[.*?\]", " ", s)
        # Skip pure uppercase speaker headers like "KING HENRY." or "CARDINAL WOLSEY."
        if re.match(r"^[A-Z][A-Z\s\.\-\']{1,30}\.$", s):
            continue
        cleaned.append(s)
    return "\n".join(cleaned)


def parse_henry_viii_scenes(raw_path: Path) -> List[Dict]:
    lines = raw_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    # Find body start (second occurrence of "ACT I" after TOC)
    act_starts = [i for i, ln in enumerate(lines) if ln.strip() == "ACT I"]
    start_idx = act_starts[1] if len(act_starts) > 1 else act_starts[0]
    ep_idx = next((i for i in range(start_idx, len(lines)) if lines[i].strip().startswith("EPILOGUE")), len(lines))

    body = lines[start_idx:ep_idx]
    cur_act = "I"
    raw_scenes: List[Tuple[str, List[str]]] = []
    cur_label = None
    cur_buf: List[str] = []

    for ln in body:
        s = ln.strip()
        m_act = re.match(r"^ACT\s+([IVX]+)\b", s)
        if m_act:
            cur_act = m_act.group(1)
            continue
        m_sc = re.match(r"^SCENE\s+([IVX]+)\.", s)
        if m_sc:
            if cur_label is not None:
                raw_scenes.append((cur_label, cur_buf))
            sc_rom = _ROMAN_LOWER.get(m_sc.group(1), m_sc.group(1).lower())
            cur_label = f"{cur_act}.{sc_rom}"
            cur_buf = []
            continue
        if cur_label is not None:
            cur_buf.append(ln)
    if cur_label is not None:
        raw_scenes.append((cur_label, cur_buf))

    segments: List[Dict] = []
    for label, buf in raw_scenes:
        if label == "III.ii":
            # Split at famous Spedding/Plechac handover line: Exit King, frowning upon the Cardinal
            split_pos = next(
                (i for i, l in enumerate(buf) if "Exit King, frowning upon the Cardinal" in l),
                len(buf) // 2,
            )
            for sub_lbl, sub_buf in [("III.ii-a", buf[: split_pos + 1]), ("III.ii-b", buf[split_pos + 1 :])]:
                txt = _clean_play_lines(sub_buf)
                toks = tokenize_english(txt)
                segments.append({
                    "scene": sub_lbl,
                    "author": _HENRY_VIII_GROUND_TRUTH[sub_lbl],
                    "word_count": len(toks),
                    "text": txt,
                    "tokens": toks,
                })
        elif label in _HENRY_VIII_GROUND_TRUTH:
            txt = _clean_play_lines(buf)
            toks = tokenize_english(txt)
            segments.append({
                "scene": label,
                "author": _HENRY_VIII_GROUND_TRUTH[label],
                "word_count": len(toks),
                "text": txt,
                "tokens": toks,
            })
    return segments


def henry_viii_coauthorship_benchmark(raw_path: Path) -> Dict:
    """Validate stylo-bench on Shakespeare & Fletcher's *Henry VIII* (1613)."""
    segments = parse_henry_viii_scenes(raw_path)
    n = len(segments)
    all_toks = Counter()
    for seg in segments:
        all_toks.update(seg["tokens"])

    # MFW-150 Cosine Delta (excluding character proper names by using lowercase & frequency across >= 5 scenes)
    doc_freq = Counter()
    for seg in segments:
        for w in set(seg["tokens"]):
            doc_freq[w] += 1
    vocab = [w for w, _ in all_toks.most_common(400) if doc_freq[w] >= 5][:150]

    X = np.zeros((n, len(vocab)), dtype=float)
    for i, seg in enumerate(segments):
        c = Counter(seg["tokens"])
        tot = max(1, len(seg["tokens"]))
        for j, w in enumerate(vocab):
            X[i, j] = c[w] / tot

    # Strictly inside-fold balanced z-scoring (midpoint of training class means) to eliminate 6:11 class-imbalance drift
    cos_scores = []
    cos_correct = 0
    for i in range(n):
        s_idx = [j for j in range(n) if j != i and segments[j]["author"] == "Shakespeare"]
        f_idx = [j for j in range(n) if j != i and segments[j]["author"] == "Fletcher"]
        mu_bal = 0.5 * (X[s_idx].mean(axis=0) + X[f_idx].mean(axis=0))
        tr_idx = s_idx + f_idx
        sd_tr = X[tr_idx].std(axis=0) + 1e-12
        Z_fold = (X - mu_bal) / sd_tr
        cs = Z_fold[s_idx].mean(axis=0)
        cf = Z_fold[f_idx].mean(axis=0)
        ds = cosine_distance(Z_fold[i], cs)
        df = cosine_distance(Z_fold[i], cf)
        diff = ds - df  # >0 => Fletcher, <0 => Shakespeare
        pred = "Fletcher" if diff > 0 else "Shakespeare"
        if pred == segments[i]["author"]:
            cos_correct += 1
        cos_scores.append((round(float(diff), 4), pred))

    # Signature Fletcher vs Shakespeare lexical markers (ye, 'em, has/hath, does/doth)
    # Compute LZMA NCD LOO-CV across all 17 segments
    seg_bytes = [seg["text"].encode("utf-8") for seg in segments]
    seg_clen = [_lzma_len(b) for b in seg_bytes]
    ncd_correct = 0
    ncd_scores = []
    for i in range(n):
        s_ref = b"\n".join(seg_bytes[j] for j in range(n) if j != i and segments[j]["author"] == "Shakespeare")[:18000]
        f_ref = b"\n".join(seg_bytes[j] for j in range(n) if j != i and segments[j]["author"] == "Fletcher")[:18000]
        ds = _ncd_lzma(seg_bytes[i], s_ref, ca=seg_clen[i])
        df = _ncd_lzma(seg_bytes[i], f_ref, ca=seg_clen[i])
        diff = ds - df
        pred = "Fletcher" if diff > 0 else "Shakespeare"
        if pred == segments[i]["author"]:
            ncd_correct += 1
        ncd_scores.append((round(float(diff), 4), pred))

    # Fletcher signature marker: ye / (ye + you) ratio per scene
    scene_rows = []
    for i, seg in enumerate(segments):
        c = Counter(seg["tokens"])
        ye_n = c["ye"]
        you_n = c["you"]
        ye_ratio = ye_n / max(1, ye_n + you_n)
        scene_rows.append({
            "scene": seg["scene"],
            "ground_truth": "莎士比亚" if seg["author"] == "Shakespeare" else "弗莱彻",
            "ground_truth_en": seg["author"],
            "word_count": seg["word_count"],
            "cosine_delta_score": cos_scores[i][0],
            "cosine_pred": "莎士比亚" if cos_scores[i][1] == "Shakespeare" else "弗莱彻",
            "cosine_correct": cos_scores[i][1] == seg["author"],
            "ncd_score": ncd_scores[i][0],
            "ncd_correct": ncd_scores[i][1] == seg["author"],
            "ye_ratio": round(ye_ratio, 3),
            "ye_count": ye_n,
        })

    # Rolling stylometry across the entire play (800-word window, 250-word step)
    flat_words: List[str] = []
    word_scene: List[str] = []
    word_author: List[str] = []
    for seg in segments:
        for w in seg["tokens"]:
            flat_words.append(w)
            word_scene.append(seg["scene"])
            word_author.append(seg["author"])

    s_all = [j for j in range(n) if segments[j]["author"] == "Shakespeare"]
    f_all = [j for j in range(n) if segments[j]["author"] == "Fletcher"]
    mu_v = 0.5 * (X[s_all].mean(axis=0) + X[f_all].mean(axis=0))
    sd_v = X.std(axis=0) + 1e-12
    Z_bal = (X - mu_v) / sd_v
    s_cent = Z_bal[s_all].mean(axis=0)
    f_cent = Z_bal[f_all].mean(axis=0)

    rolling_pts = []
    win, step = 800, 250
    for start in range(0, max(1, len(flat_words) - win + 1), step):
        chunk = flat_words[start : start + win]
        mid = start + win // 2
        c = Counter(chunk)
        vec = np.array([c[w] / win for w in vocab], dtype=float)
        zv = (vec - mu_v) / sd_v
        diff = cosine_distance(zv, s_cent) - cosine_distance(zv, f_cent)
        rolling_pts.append({
            "word_pos": mid,
            "scene": word_scene[mid],
            "ground_truth": "莎士比亚" if word_author[mid] == "Shakespeare" else "弗莱彻",
            "score": round(float(diff), 4),
        })

    return {
        "work": "《亨利八世》（King Henry VIII, 1613，莎士比亚 × 约翰·弗莱彻）",
        "source_url": "https://www.gutenberg.org/cache/epub/1541/pg1541.txt",
        "total_segments": n,
        "shakespeare_segments": sum(1 for s in segments if s["author"] == "Shakespeare"),
        "fletcher_segments": sum(1 for s in segments if s["author"] == "Fletcher"),
        "cosine_mfw150_loo_accuracy": round(cos_correct / n, 4),
        "cosine_mfw150_correct_count": cos_correct,
        "lzma_ncd_loo_accuracy": round(ncd_correct / n, 4),
        "lzma_ncd_correct_count": ncd_correct,
        "act3_scene2_handover": {
            "III.ii-a_score": next(r["cosine_delta_score"] for r in scene_rows if r["scene"] == "III.ii-a"),
            "III.ii-b_score": next(r["cosine_delta_score"] for r in scene_rows if r["scene"] == "III.ii-b"),
            "III.ii-a_correct": next(r["cosine_correct"] for r in scene_rows if r["scene"] == "III.ii-a"),
            "III.ii-b_correct": next(r["cosine_correct"] for r in scene_rows if r["scene"] == "III.ii-b"),
        },
        "scenes": scene_rows,
        "rolling_windows": rolling_pts,
    }
