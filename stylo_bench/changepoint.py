"""Change-Point Detection (CPD) and permutation significance testing for sequential texts.

Implements zero-dependency exact algorithms:
  1. Sliding-Window Stylistic Divergence (Cosine & Burrows' Delta between adjacent windows)
  2. Exact Optimal Partitioning / PELT (Killick et al. 2012) with L2 multivariate cost
  3. Binary Segmentation (BinSeg)
  4. Multivariate Energy / L2-gain single-breakpoint scan + Chapter-Order Permutation Test
  5. Rolling Stylometry (Eder 2016 style) along the chapter sequence
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .delta import delta_distance


def _l2_normalize_rows(Z: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return Z / norms


def sliding_window_divergence(
    Z: np.ndarray,
    window: int = 8,
    metric: str = "cosine",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute stylistic divergence between [t-w+1 .. t] and [t+1 .. t+w].

    Returns:
        boundaries: 1-based chapter boundary indices `t` (split between t and t+1)
        scores: divergence value at each boundary
    """
    n = Z.shape[0]
    boundaries = []
    scores = []
    for t in range(window, n - window + 1):
        left_centroid = np.mean(Z[t - window: t], axis=0)
        right_centroid = np.mean(Z[t: t + window], axis=0)
        boundaries.append(t)
        scores.append(delta_distance(left_centroid, right_centroid, metric=metric))
    return np.array(boundaries, dtype=int), np.array(scores, dtype=float)


def _segment_cost_l2(cumsum: np.ndarray, cumsq: np.ndarray, start: int, end: int) -> float:
    """O(1) multivariate sum of squared deviations from segment mean on [start, end)."""
    length = end - start
    if length <= 1:
        return 0.0
    seg_sum = cumsum[end] - cumsum[start]
    seg_sq = cumsq[end] - cumsq[start]
    return float(seg_sq - np.dot(seg_sum, seg_sum) / length)


def _precompute_l2_stats(Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n, d = Y.shape
    cumsum = np.zeros((n + 1, d), dtype=float)
    cumsum[1:] = np.cumsum(Y, axis=0)
    cumsq = np.zeros(n + 1, dtype=float)
    cumsq[1:] = np.cumsum(np.sum(Y * Y, axis=1))
    return cumsum, cumsq


def optimal_partitioning_pelt(
    Z: np.ndarray,
    penalty: float | None = None,
    min_size: int = 5,
    l2_normalize: bool = True,
) -> List[int]:
    """Exact Optimal Partitioning with PELT pruning (Killick et al. 2012).

    Returns 1-based breakpoint chapter indices (split after chapter `t`).
    """
    Y = _l2_normalize_rows(Z) if l2_normalize else Z
    n, d = Y.shape
    cumsum, cumsq = _precompute_l2_stats(Y)

    # Default calibrated penalty: scale by total variance * log(n) / n
    total_cost = _segment_cost_l2(cumsum, cumsq, 0, n)
    if penalty is None:
        # BIC-like multivariate penalty calibrated to unit-sphere variance
        penalty = (total_cost / max(n, 1)) * 1.0 * np.log(n)

    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    prev = np.zeros(n + 1, dtype=int)
    candidates = [0]

    for t in range(min_size, n + 1):
        best_val = np.inf
        best_s = 0
        valid_s = [s for s in candidates if t - s >= min_size]
        for s in valid_s:
            val = F[s] + _segment_cost_l2(cumsum, cumsq, s, t) + penalty
            if val < best_val:
                best_val = val
                best_s = s
        F[t] = best_val
        prev[t] = best_s

        # PELT pruning (K = 0 for L2 cost)
        new_candidates = []
        for s in candidates:
            if t - s < min_size:
                new_candidates.append(s)
            elif F[s] + _segment_cost_l2(cumsum, cumsq, s, t) <= F[t]:
                new_candidates.append(s)
        new_candidates.append(t)
        candidates = new_candidates

    # Backtrack breakpoints
    bkps: List[int] = []
    curr = n
    while curr > 0:
        s = int(prev[curr])
        if s > 0:
            bkps.append(s)
        curr = s
    bkps.reverse()
    return bkps


def single_breakpoint_scan(
    Z: np.ndarray,
    min_size: int = 10,
    l2_normalize: bool = True,
) -> Tuple[int, float, np.ndarray, np.ndarray]:
    """Find the single split maximizing L2 variance reduction (R^2 gain).

    Returns:
        best_t: 1-based chapter index after which the split occurs
        best_gain: variance reduction fraction at best_t
        ts: candidate split indices
        gains: variance reduction fraction for every candidate t
    """
    Y = _l2_normalize_rows(Z) if l2_normalize else Z
    n = Y.shape[0]
    cumsum, cumsq = _precompute_l2_stats(Y)
    total_cost = max(_segment_cost_l2(cumsum, cumsq, 0, n), 1e-12)

    ts = np.arange(min_size, n - min_size + 1)
    gains = np.zeros(len(ts), dtype=float)
    for idx, t in enumerate(ts):
        split_cost = _segment_cost_l2(cumsum, cumsq, 0, int(t)) + _segment_cost_l2(cumsum, cumsq, int(t), n)
        gains[idx] = (total_cost - split_cost) / total_cost

    best_idx = int(np.argmax(gains))
    return int(ts[best_idx]), float(gains[best_idx]), ts, gains


def binary_segmentation_topk(
    Z: np.ndarray,
    k: int = 3,
    min_size: int = 8,
    l2_normalize: bool = True,
) -> List[Dict[str, float]]:
    """Greedy Binary Segmentation returning top-k breakpoints ordered by gain."""
    Y = _l2_normalize_rows(Z) if l2_normalize else Z
    n = Y.shape[0]
    cumsum, cumsq = _precompute_l2_stats(Y)
    total_cost = max(_segment_cost_l2(cumsum, cumsq, 0, n), 1e-12)

    segments = [(0, n)]
    found: List[Dict[str, float]] = []

    for _ in range(k):
        best_gain = -1.0
        best_split = None
        best_seg_idx = -1
        for s_idx, (a, b) in enumerate(segments):
            if b - a < 2 * min_size:
                continue
            seg_cost = _segment_cost_l2(cumsum, cumsq, a, b)
            for t in range(a + min_size, b - min_size + 1):
                gain = (seg_cost - _segment_cost_l2(cumsum, cumsq, a, t) - _segment_cost_l2(cumsum, cumsq, t, b)) / total_cost
                if gain > best_gain:
                    best_gain = gain
                    best_split = t
                    best_seg_idx = s_idx
        if best_split is None or best_gain <= 0:
            break
        a, b = segments.pop(best_seg_idx)
        segments.append((a, best_split))
        segments.append((best_split, b))
        found.append({"chapter_after": int(best_split), "variance_gain": float(best_gain)})
    return found


def permutation_significance_test(
    Z: np.ndarray,
    n_perm: int = 1000,
    min_size: int = 10,
    seed: int = 42,
    l2_normalize: bool = True,
) -> Dict[str, float]:
    """Chapter-order permutation test for the primary change point.

    Under H0 (exchangeable chapters, no structural break), randomly permute chapter
    order `n_perm` times and measure the distribution of max variance-reduction gain.
    """
    Y = _l2_normalize_rows(Z) if l2_normalize else Z
    obs_t, obs_gain, _, _ = single_breakpoint_scan(Y, min_size=min_size, l2_normalize=False)
    rng = np.random.default_rng(seed)
    n = Y.shape[0]
    null_gains = np.zeros(n_perm, dtype=float)
    for b in range(n_perm):
        perm_Y = Y[rng.permutation(n)]
        _, g, _, _ = single_breakpoint_scan(perm_Y, min_size=min_size, l2_normalize=False)
        null_gains[b] = g
    p_value = float((1 + np.sum(null_gains >= obs_gain)) / (n_perm + 1))
    return {
        "observed_breakpoint": int(obs_t),
        "observed_gain": float(obs_gain),
        "null_mean_gain": float(np.mean(null_gains)),
        "null_99pct_gain": float(np.percentile(null_gains, 99)),
        "p_value": p_value,
        "n_permutations": int(n_perm),
    }


def cusum_pc1(Z: np.ndarray, l2_normalize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 1st Principal Component projection and its CUSUM curve."""
    Y = _l2_normalize_rows(Z) if l2_normalize else Z
    Yc = Y - np.mean(Y, axis=0)
    _, _, vt = np.linalg.svd(Yc, full_matrices=False)
    pc1 = Yc @ vt[0]
    # Orient PC1 so Part 2 (last 40 chapters) has positive mean
    if np.mean(pc1[-40:]) < np.mean(pc1[:80]):
        pc1 = -pc1
    pc1_z = (pc1 - np.mean(pc1)) / max(float(np.std(pc1)), 1e-12)
    cusum = np.cumsum(pc1_z)
    return pc1_z, cusum
