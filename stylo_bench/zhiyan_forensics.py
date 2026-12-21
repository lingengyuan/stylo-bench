"""v0.6.0 Zhiyan Manuscript (Wikisource 80 Chapters) Cleaning & Editing-vs-Authorship Forensics.

Separates pure 80-chapter Zhiyan main text from structured Zhiyan commentary ({{~|...}} / {{~~|...}}),
normalizes Traditional -> Simplified via zhconv for zero-encoding-bias alignment with Pure Cheng-Yi (1792),
and runs:
1. Cheng-Gao Editing Distance vs. Post-80 Authorship Cliff on the exact same Cosine Delta yardstick.
2. Top-8 Function-Word Editing Drift vs. Authorship Shift decomposition.
3. Chapter 67 Dual-Manuscript Showdown: Liezang (列藏本) vs. Cheng-Gao (程高本).
4. 80-Chapter Zhiyan Commentary Density Curve & Manuscript Gap Analysis.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import zhconv

from .corpora import Document
from .delta import cosine_delta, zscore_matrix
from .features import extract_zh_char_ngrams, extract_zh_function_words


def _clean_wikitext_segment(wt: str) -> Tuple[str, str, int]:
    """Strip templates, refs, and extract all {{~|...}} / {{~~|...}} Zhiyan commentary blocks."""
    s = re.sub(r"\{\{header\b.*?\n\}\}", "", wt, flags=re.S)
    s = re.sub(r"\{\{Footer\b.*?\}\}", "", s, flags=re.S)
    s = re.sub(r"\{\{未校訂\b.*?\}\}", "", s, flags=re.S)
    # Strip trailing ==注释== / ==註釋== section if present
    s = re.split(r"\n==+\s*(?:注释|註釋|参考文献)\s*==+", s, maxsplit=1)[0]

    comments: List[str] = []

    def _grab_tilde(m: re.Match) -> str:
        comments.append(m.group(1).strip())
        return ""

    s = re.sub(r"\{\{~+\|(.*?)\}\}", _grab_tilde, s, flags=re.S)
    s = re.sub(r"<ref\b[^>]*>.*?</ref>", "", s, flags=re.S)
    s = re.sub(r"<ref\b[^/]*/\s*>", "", s)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"\[\[(?:Category|分類|分类):[^\]]+\]\]", "", s)
    s = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("'''", "").replace("''", "")

    def _grab_br(m: re.Match) -> str:
        comments.append(m.group(0).strip())
        return ""

    s = re.sub(r"【[^】]{1,500}】", _grab_br, s)
    s = re.sub(r"[ \t\u3000]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()

    main_simp = zhconv.convert(s, "zh-cn")
    comm_simp = zhconv.convert("\n".join(comments), "zh-cn")
    return main_simp, comm_simp, len(comments)


def parse_zhiyan_wikisource_80(raw_json_path: Path, clean_out_path: Path | None = None) -> Tuple[List[Dict], str]:
    """Parse all 80 chapters from raw Wikisource JSON; also return Ch.67 Cheng-Gao appendix text."""
    raw = json.loads(raw_json_path.read_text(encoding="utf-8"))
    cleaned: List[Dict] = []
    ch67_chenggao_text = ""

    for item in raw:
        ch = int(item["chapter"])
        wt = item["wikitext"]
        if ch == 67 and "==列藏本==" in wt and "==程高本==" in wt:
            parts = wt.split("==程高本==", 1)
            liezang_wt = parts[0].split("==列藏本==", 1)[1]
            chenggao_wt = parts[1]
            m_txt, c_txt, n_c = _clean_wikitext_segment(liezang_wt)
            ch67_chenggao_text, _, _ = _clean_wikitext_segment(chenggao_wt)
        else:
            m_txt, c_txt, n_c = _clean_wikitext_segment(wt)

        m_cjk = len(re.findall(r"[\u4e00-\u9fff]", m_txt))
        c_cjk = len(re.findall(r"[\u4e00-\u9fff]", c_txt))
        cleaned.append({
            "chapter": ch,
            "main_chars": m_cjk,
            "comment_blocks": n_c,
            "comment_chars": c_cjk,
            "comment_density": round(c_cjk / max(1, m_cjk), 4),
            "main_text": m_txt,
            "comment_text": c_txt,
        })

    if clean_out_path is not None:
        clean_out_path.write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")
    return cleaned, ch67_chenggao_text


def run_zhiyan_vs_chengyi_forensics(
    raw_json_path: Path,
    clean_out_path: Path,
    chengyi_docs: Sequence[Document],
) -> Dict:
    """Compare Pure Zhiyan 80ch vs Pure Cheng-Yi 120ch (1792) to disentangle Editing vs Authorship."""
    cleaned, ch67_cg_txt = parse_zhiyan_wikisource_80(raw_json_path, clean_out_path)
    zy_texts = [c["main_text"] for c in cleaned]  # 80 chapters (Ch.67 = Liezang)
    cy_p1_texts = [chengyi_docs[i].text for i in range(80)]
    cy_p2_texts = [chengyi_docs[i].text for i in range(80, 120)]

    # Build joint 92-FW + Top-300 Bigram space across [Zhiyan 1-80 (80), ChengYi 1-80 (80), ChengYi 81-120 (40), Ch67-CG (1)]
    all_texts = zy_texts + cy_p1_texts + cy_p2_texts + [ch67_cg_txt if ch67_cg_txt else cy_p1_texts[66]]
    X_fw, fw_names = extract_zh_function_words(all_texts)
    X_bg, _ = extract_zh_char_ngrams(all_texts, n=2, top_k=300)

    Z_fw = zscore_matrix(X_fw)[0]
    Z_comb = np.hstack([Z_fw, zscore_matrix(X_bg)[0]])

    # Slice indices:
    # 0..79   : Zhiyan 1-80
    # 80..159 : Cheng-Yi 1-80
    # 160..199: Cheng-Yi 81-120
    # 200     : Ch.67 Cheng-Gao (Wikisource appendix)

    # 1. Per-chapter Cheng-Gao Editing Distance: d(Zhiyan ch k, Cheng-Yi ch k)
    edit_dists = []
    for k in range(80):
        d_edit = float(cosine_delta(Z_comb[k], Z_comb[80 + k]))
        edit_dists.append(round(d_edit, 4))

    # Yardstick comparison on the EXACT same Z_comb space:
    rng = np.random.default_rng(42)
    def _mean_dist(idx_a: Sequence[int], idx_b: Sequence[int], same: bool = False) -> float:
        vals = []
        for i in idx_a:
            for j in idx_b:
                if same and j <= i:
                    continue
                vals.append(cosine_delta(Z_comb[i], Z_comb[j]))
        return round(float(np.mean(vals)), 4)

    # Subsample 25 chapters from each pool for fast exact mean yardstick
    s_zy = list(range(0, 80, 3))
    s_cy1 = [80 + i for i in range(0, 80, 3)]
    s_cy2 = [160 + i for i in range(0, 40, 2)]

    d_edit_mean = round(float(np.mean(edit_dists)), 4)
    d_edit_median = round(float(np.median(edit_dists)), 4)
    d_zy_internal = _mean_dist(s_zy, s_zy, same=True)
    d_cy1_internal = _mean_dist(s_cy1, s_cy1, same=True)
    d_cy2_internal = _mean_dist(s_cy2, s_cy2, same=True)
    d_zy_vs_cy2 = _mean_dist(s_zy, s_cy2, same=False)
    d_cy1_vs_cy2 = _mean_dist(s_cy1, s_cy2, same=False)

    # Top-6 most heavily edited chapters between Zhiyan and Cheng-Yi
    top_edited_idx = np.argsort(-np.array(edit_dists))[:6]
    top_edited = [
        {"chapter": int(i + 1), "edit_cosine_delta": edit_dists[i], "zhiyan_chars": cleaned[i]["main_chars"]}
        for i in top_edited_idx
    ]

    # 2. Function-word Editing Drift vs Authorship Shift decomposition (per 1,000 chars)
    fw_idx = {w: j for j, w in enumerate(fw_names)}
    watch_words = ["笑道", "方", "得", "么", "已经", "怎么", "咧", "皆"]
    drift_rows = []
    for w in watch_words:
        if w not in fw_idx:
            continue
        j = fw_idx[w]
        r_zy = float(np.mean(X_fw[:80, j])) * 1000.0
        r_cy1 = float(np.mean(X_fw[80:160, j])) * 1000.0
        r_cy2 = float(np.mean(X_fw[160:200, j])) * 1000.0
        edit_shift = r_cy1 - r_zy
        auth_shift = r_cy2 - r_cy1
        tot_shift = r_cy2 - r_zy
        edit_share = abs(edit_shift) / max(1e-6, abs(edit_shift) + abs(auth_shift))
        drift_rows.append({
            "word": w,
            "zhiyan_p1_per_1k": round(r_zy, 3),
            "chengyi_p1_per_1k": round(r_cy1, 3),
            "chengyi_p2_per_1k": round(r_cy2, 3),
            "edit_shift": round(edit_shift, 3),
            "authorship_shift": round(auth_shift, 3),
            "edit_share_pct": round(edit_share * 100.0, 1),
        })

    # 3. Chapter 67 Dual-Manuscript Showdown: Liezang Ch.67 vs Cheng-Gao Ch.67 (92-FW Cosine Delta)
    # Reference centroids: Zhiyan Part 1 (excluding Ch.64 & 67) vs Cheng-Yi Part 2
    ref_p1_idx = [i for i in range(80) if i not in (63, 66)]
    ref_p2_idx = list(range(160, 200))
    c_p1 = Z_fw[ref_p1_idx].mean(axis=0)
    c_p2 = Z_fw[ref_p2_idx].mean(axis=0)

    zy_p1_scores = np.array([cosine_delta(Z_fw[i], c_p1) - cosine_delta(Z_fw[i], c_p2) for i in ref_p1_idx])
    p1_mu, p1_sd = float(np.mean(zy_p1_scores)), float(np.std(zy_p1_scores)) or 1e-9

    def _score_doc(idx: int) -> Tuple[float, float]:
        sc = float(cosine_delta(Z_fw[idx], c_p1) - cosine_delta(Z_fw[idx], c_p2))
        z = (sc - p1_mu) / p1_sd
        return round(sc, 4), round(z, 2)

    ch67_liezang_sc, ch67_liezang_z = _score_doc(66)
    ch67_chengyi_sc, ch67_chengyi_z = _score_doc(80 + 66)
    ch67_wikicg_sc, ch67_wikicg_z = _score_doc(200)
    ch64_zhiyan_sc, ch64_zhiyan_z = _score_doc(63)
    ch80_zhiyan_sc, ch80_zhiyan_z = _score_doc(79)
    ch81_chengyi_sc, ch81_chengyi_z = _score_doc(160)

    # 4. Commentary density stats across Ch. 1-80
    tot_main = sum(c["main_chars"] for c in cleaned)
    tot_blocks = sum(c["comment_blocks"] for c in cleaned)
    tot_comm_chars = sum(c["comment_chars"] for c in cleaned)
    zero_comment_chs = [c["chapter"] for c in cleaned if c["comment_blocks"] == 0]
    top_comm_chs = sorted(cleaned, key=lambda c: -c["comment_density"])[:5]

    return {
        "source": "中文维基文库《脂砚斋重评石头记》（全80回结构化清洗）",
        "source_url": "https://zh.wikisource.org/wiki/%E8%84%82%E7%A1%AF%E9%BD%8B%E9%87%8D%E8%A9%95%E7%9F%B3%E9%A0%AD%E8%A8%98",
        "total_main_chars": tot_main,
        "total_comment_blocks": tot_blocks,
        "total_comment_chars": tot_comm_chars,
        "zero_comment_chapters": zero_comment_chs,
        "top_comment_density_chapters": [
            {"chapter": c["chapter"], "blocks": c["comment_blocks"], "density": c["comment_density"]}
            for c in top_comm_chs
        ],
        "editing_vs_authorship_yardstick": {
            "same_chapter_zhiyan_vs_chengyi_mean": d_edit_mean,
            "same_chapter_zhiyan_vs_chengyi_median": d_edit_median,
            "zhiyan_p1_internal": d_zy_internal,
            "chengyi_p1_internal": d_cy1_internal,
            "chengyi_p2_internal": d_cy2_internal,
            "zhiyan_p1_vs_chengyi_p2": d_zy_vs_cy2,
            "chengyi_p1_vs_chengyi_p2": d_cy1_vs_cy2,
            "edit_to_authorship_ratio": round(d_edit_mean / max(1e-6, d_cy1_vs_cy2), 3),
        },
        "top_edited_chapters": top_edited,
        "per_chapter_edit_deltas": edit_dists,
        "comment_densities_80": [c["comment_density"] for c in cleaned],
        "comment_blocks_80": [c["comment_blocks"] for c in cleaned],
        "function_word_drift": drift_rows,
        "ch67_dual_manuscript_showdown": {
            "ch67_liezang_score": ch67_liezang_sc,
            "ch67_liezang_z": ch67_liezang_z,
            "ch67_chengyi_score": ch67_chengyi_sc,
            "ch67_chengyi_z": ch67_chengyi_z,
            "ch67_wiki_chenggao_score": ch67_wikicg_sc,
            "ch67_wiki_chenggao_z": ch67_wikicg_z,
            "ch64_zhiyan_score": ch64_zhiyan_sc,
            "ch64_zhiyan_z": ch64_zhiyan_z,
            "ch80_zhiyan_score": ch80_zhiyan_sc,
            "ch80_zhiyan_z": ch80_zhiyan_z,
            "ch81_chengyi_score": ch81_chengyi_sc,
            "ch81_chengyi_z": ch81_chengyi_z,
        },
    }
