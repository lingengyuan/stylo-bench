"""Canonical stylometric Delta metrics and centroid/rolling classifiers.

Implements:
  - Burrows' Classic Delta (Burrows 2002): L1 distance over z-scored features
  - Cosine Delta / Würzburg Delta (Smith & Aldridge 2011; Evert et al. 2017):
    angular cosine distance over L2-normalized z-vectors
  - Argamon's Quadratic Delta (Argamon 2008): squared L2 distance over z-vectors
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def zscore_matrix(
    X: np.ndarray,
    ref_mean: np.ndarray | None = None,
    ref_std: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise z-score standardization with safe zero-variance handling."""
    mean = np.mean(X, axis=0) if ref_mean is None else ref_mean
    std = np.std(X, axis=0, ddof=1) if ref_std is None else ref_std
    safe_std = np.where(std > 1e-12, std, 1.0)
    Z = (X - mean) / safe_std
    # Zero out constant features so they contribute 0 distance
    Z = np.where(std > 1e-12, Z, 0.0)
    return Z, mean, std


def burrows_delta(z1: np.ndarray, z2: np.ndarray) -> float:
    """Burrows' Classic Delta: (1/n) * sum |z1_i - z2_i|."""
    return float(np.mean(np.abs(z1 - z2)))


def cosine_delta(z1: np.ndarray, z2: np.ndarray) -> float:
    """Würzburg / Cosine Delta: 1 - cos(z1, z2) in [0, 2]."""
    n1 = float(np.linalg.norm(z1))
    n2 = float(np.linalg.norm(z2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 1.0
    cos_sim = float(np.dot(z1, z2) / (n1 * n2))
    cos_sim = max(-1.0, min(1.0, cos_sim))
    return 1.0 - cos_sim


def quadratic_delta(z1: np.ndarray, z2: np.ndarray) -> float:
    """Argamon's Quadratic Delta (mean squared z-difference for scale comparability)."""
    return float(np.mean((z1 - z2) ** 2))


def delta_distance(z1: np.ndarray, z2: np.ndarray, metric: str = "cosine") -> float:
    if metric == "cosine":
        return cosine_delta(z1, z2)
    if metric == "burrows":
        return burrows_delta(z1, z2)
    if metric == "quadratic":
        return quadratic_delta(z1, z2)
    raise ValueError(f"Unknown Delta metric: {metric}")


def pairwise_delta_matrix(Z: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """Compute symmetric N x N pairwise Delta distance matrix."""
    n = Z.shape[0]
    if metric == "cosine":
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        U = Z / norms
        D = 1.0 - np.clip(U @ U.T, -1.0, 1.0)
        np.fill_diagonal(D, 0.0)
        return D
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = delta_distance(Z[i], Z[j], metric=metric)
            D[i, j] = D[j, i] = d
    return D


def fit_author_centroids(
    Z_train: np.ndarray, labels_train: Sequence[str]
) -> Dict[str, np.ndarray]:
    """Compute mean z-vector centroid for each candidate author."""
    centroids: Dict[str, np.ndarray] = {}
    unique_authors = sorted(set(labels_train))
    labels_arr = np.array(labels_train)
    for author in unique_authors:
        centroids[author] = np.mean(Z_train[labels_arr == author], axis=0)
    return centroids


def predict_delta(
    Z_test: np.ndarray,
    centroids: Dict[str, np.ndarray],
    metric: str = "cosine",
) -> Tuple[List[str], List[Dict[str, float]]]:
    """Assign each test document to its nearest author centroid."""
    preds: List[str] = []
    dists_list: List[Dict[str, float]] = []
    for i in range(Z_test.shape[0]):
        dists = {
            author: delta_distance(Z_test[i], c, metric=metric)
            for author, c in centroids.items()
        }
        best = min(dists, key=dists.get)
        preds.append(best)
        dists_list.append(dists)
    return preds, dists_list


def leave_one_out_cv(
    X: np.ndarray,
    labels: Sequence[str],
    metric: str = "cosine",
) -> Tuple[float, List[str]]:
    """Leak-free leave-one-out cross-validation (refits mean/std & centroids per fold)."""
    n = X.shape[0]
    preds: List[str] = []
    correct = 0
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_tr, X_te = X[mask], X[i:i + 1]
        y_tr = [labels[j] for j in range(n) if j != i]
        Z_tr, mu, sd = zscore_matrix(X_tr)
        Z_te, _, _ = zscore_matrix(X_te, ref_mean=mu, ref_std=sd)
        centroids = fit_author_centroids(Z_tr, y_tr)
        p, _ = predict_delta(Z_te, centroids, metric=metric)
        preds.append(p[0])
        if p[0] == labels[i]:
            correct += 1
    return correct / max(n, 1), preds
