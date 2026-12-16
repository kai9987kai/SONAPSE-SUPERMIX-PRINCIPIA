"""Statistical analysis utilities: bootstrap CIs, Cohen's d, paired tests, Holm-Bonferroni correction."""
from __future__ import annotations

import math
from typing import Sequence
import numpy as np
from scipy import stats


def summarize_seeds(values: Sequence[float], seed: int = 0) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr)) if n > 0 else 0.0
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        half = t_crit * sd / math.sqrt(n)
        ci_low, ci_high = mean - half, mean + half
    else:
        ci_low, ci_high = mean, mean
    return {
        "n": int(n),
        "mean": mean,
        "std": sd,
        "min": float(np.min(arr)) if n > 0 else 0.0,
        "max": float(np.max(arr)) if n > 0 else 0.0,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
    }


def paired_comparison(treatment: Sequence[float], baseline: Sequence[float]) -> dict[str, float]:
    """Compute paired difference, 95% t-CI, Cohen's d (paired), and two-sided paired t-test p-value."""
    a = np.asarray(list(treatment), dtype=np.float64)
    b = np.asarray(list(baseline), dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    if n > 1 and sd_d > 1e-12:
        t_stat, p_val = stats.ttest_rel(a, b)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        half = t_crit * sd_d / math.sqrt(n)
        cohens_d = mean_d / sd_d
        p_val_f = float(p_val)
    else:
        half = 0.0
        cohens_d = 0.0
        p_val_f = 1.0
    return {
        "n": int(n),
        "mean_diff": mean_d,
        "std_diff": sd_d,
        "ci95_low": mean_d - half,
        "ci95_high": mean_d + half,
        "cohens_d": float(cohens_d),
        "p_value": p_val_f,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Adjust p-values using Holm-Bonferroni step-down procedure."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute ROC AUC without external dependency pitfalls when class balance is edge-case."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Mann-Whitney U statistic
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(np.mean(cmp))
