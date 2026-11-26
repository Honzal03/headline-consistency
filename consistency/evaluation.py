"""Evaluation: cross-validated predictions, metrics, bootstrap intervals, paired comparisons."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedKFold


def cross_val_oof(build: Callable, X: pd.DataFrame, y, groups=None, n_splits: int = 5,
                  n_repeats: int = 3, seed: int = 42) -> np.ndarray:
    """Out-of-fold probability of the positive class for every row.

    groups=None: repeated stratified k-fold (predictions averaged over the repeats).
    groups given: leave-groups-out (e.g. by outlet) - every pair is predicted by a model that
    never saw that outlet. This is the harder, more honest test of generalisation.
    """
    y = np.asarray(y)
    oof = np.zeros(len(y))
    if groups is None:
        for rep in range(n_repeats):
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
            for train, test in splitter.split(X, y):
                model = clone(build()).fit(X.iloc[train], y[train])
                oof[test] += model.predict_proba(X.iloc[test])[:, 1] / n_repeats
        return oof
    groups = np.asarray(groups)
    splitter = GroupKFold(n_splits=min(n_splits, len(set(groups))))
    for train, test in splitter.split(X, y, groups):
        if len(set(y[train])) < 2:
            raise ValueError("A training fold contains only one class.")
        model = clone(build()).fit(X.iloc[train], y[train])
        oof[test] = model.predict_proba(X.iloc[test])[:, 1]
    return oof


def pr_auc(y, p) -> float:
    return float(average_precision_score(y, p))


def roc_auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def best_f1(y, p) -> float:
    """F1 at the best possible threshold. Optimistic (the threshold is chosen on the same data)."""
    prec, rec, _ = precision_recall_curve(y, p)
    return float((2 * prec * rec / np.maximum(prec + rec, 1e-12)).max())


def binary_metrics(y, p, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    return {
        "pr_auc": pr_auc(y, p), "roc_auc": roc_auc(y, p),
        "f1": float(f1_score(y, pred, zero_division=0)), "f1_best": best_f1(y, p),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
    }


def bootstrap_ci(y, p, metric: Callable = pr_auc, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    """Percentile bootstrap interval of a metric over resampled pairs."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        values.append(metric(y[idx], p[idx]))
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap_diff(y, p_a, p_b, metric: Callable = pr_auc, n_boot: int = 1000,
                          alpha: float = 0.05, seed: int = 42) -> dict:
    """metric(A) - metric(B) on the same resampled pairs: interval and share of resamples A > B."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        diffs.append(metric(y[idx], p_a[idx]) - metric(y[idx], p_b[idx]))
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(metric(y, p_a) - metric(y, p_b)), "lo": float(lo), "hi": float(hi),
            "share_a_better": float(np.mean(np.array(diffs) > 0))}


def ordinal_summary(p_mismatch, label3) -> dict:
    """Does the score also order the three original categories (1 < 2 < 3)?"""
    p_mismatch, label3 = np.asarray(p_mismatch), np.asarray(label3)
    out = {"spearman_vs_3class": float(spearmanr(p_mismatch, label3)[0])}
    for k in (1, 2, 3):
        mask = label3 == k
        out[f"mean_score_class{k}"] = float(1 - p_mismatch[mask].mean()) if mask.any() else float("nan")
    return out


def within_group_auc(y, p, groups, min_pos: int = 3, min_neg: int = 3) -> float:
    """ROC-AUC computed inside each group (e.g. outlet) and averaged, weighted by pos x neg pairs.

    It answers: among headlines of the SAME outlet, does the model rank mismatches above matches?
    Differences between outlets (their base rate of mismatches) cannot help the model here.
    Groups with fewer than min_pos positives or min_neg negatives are skipped; nan if none is left.
    """
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    num, den = 0.0, 0.0
    for g in np.unique(groups):
        m = groups == g
        n_pos, n_neg = int(y[m].sum()), int((1 - y[m]).sum())
        if n_pos < min_pos or n_neg < min_neg:
            continue
        w = n_pos * n_neg
        num += w * roc_auc_score(y[m], p[m])
        den += w
    return float(num / den) if den else float("nan")


def bootstrap_within_group_auc(y, p, groups, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    """Percentile bootstrap interval of within_group_auc (pairs are resampled, groups kept)."""
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        v = within_group_auc(y[idx], p[idx], groups[idx])
        if not np.isnan(v):
            values.append(v)
    if not values:
        return float("nan"), float("nan")
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)