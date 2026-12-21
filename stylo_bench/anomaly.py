"""Forensic chapter anomaly detection and author-axis scoring for Dream of the Red Chamber.

Measures each chapter's affinity to the Part 1 (Ch. 1–80) vs. Part 2 (Ch. 81–120)
stylistic prototypes using leak-free leave-one-out centroids, and identifies
statistically anomalous chapters inside Ch. 1–80 (such as Ch. 64, 67, 78) and
transitional chapters inside Ch. 81–120.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .delta import delta_distance


def compute_chapter_forensics(
    Z: np.ndarray,
    split_chapter: int = 80,
    metric: str = "cosine",
) -> List[Dict[str, float]]:
    """Compute leak-free Part-1 vs Part-2 Delta affinity for every chapter 1..N.

    For each chapter `i`:
      - `dist_part1`: Delta distance to mean of Ch. 1..80 (excluding `i` if i <= 80)
      - `dist_part2`: Delta distance to mean of Ch. 81..120 (excluding `i` if i > 80)
      - `affinity_score`: `dist_part1 - dist_part2`
          (< 0 means closer to Ch. 1–80 / Cao Xueqin;
           > 0 means closer to Ch. 81–120 / Post-80 continuation)
      - `within_block_z`: standardized distance from its own block centroid
    """
    n = Z.shape[0]
    p1_idx = np.arange(0, split_chapter)
    p2_idx = np.arange(split_chapter, n)

    records: List[Dict[str, float]] = []
    own_dists_p1 = []
    own_dists_p2 = []

    for i in range(n):
        c1_indices = p1_idx[p1_idx != i]
        c2_indices = p2_idx[p2_idx != i]
        c1 = np.mean(Z[c1_indices], axis=0)
        c2 = np.mean(Z[c2_indices], axis=0)
        d1 = delta_distance(Z[i], c1, metric=metric)
        d2 = delta_distance(Z[i], c2, metric=metric)
        affinity = d1 - d2  # positive = Post-80 lean, negative = Cao lean
        rec = {
            "chapter": i + 1,
            "dist_part1": round(d1, 5),
            "dist_part2": round(d2, 5),
            "affinity_score": round(affinity, 5),
            "predicted_block": "Post-80" if affinity > 0 else "Ch.1-80",
        }
        records.append(rec)
        if i < split_chapter:
            own_dists_p1.append(d1)
        else:
            own_dists_p2.append(d2)

    # Standardize within-block distance and affinity z-score inside Ch. 1-80
    p1_aff = np.array([r["affinity_score"] for r in records[:split_chapter]])
    p1_aff_mu, p1_aff_sd = float(np.mean(p1_aff)), max(float(np.std(p1_aff, ddof=1)), 1e-12)
    p1_d_mu, p1_d_sd = float(np.mean(own_dists_p1)), max(float(np.std(own_dists_p1, ddof=1)), 1e-12)
    p2_d_mu, p2_d_sd = float(np.mean(own_dists_p2)), max(float(np.std(own_dists_p2, ddof=1)), 1e-12)

    for i, r in enumerate(records):
        if i < split_chapter:
            r["block_dist_z"] = round((r["dist_part1"] - p1_d_mu) / p1_d_sd, 3)
            r["post80_lean_z"] = round((r["affinity_score"] - p1_aff_mu) / p1_aff_sd, 3)
        else:
            r["block_dist_z"] = round((r["dist_part2"] - p2_d_mu) / p2_d_sd, 3)
            r["post80_lean_z"] = round((r["affinity_score"] - p1_aff_mu) / p1_aff_sd, 3)

    return records
