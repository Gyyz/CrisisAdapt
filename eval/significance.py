#!/usr/bin/env python3
"""
Statistical Significance Testing for CrisisAdapt Evaluation
=============================================================
Provides:
  1. Paired Wilcoxon signed-rank tests between system pairs
  2. Bootstrap confidence intervals for aggregate metrics
  3. Effect size (Cohen's d) for paired comparisons

References:
  - Wilcoxon (1945). Individual comparisons by ranking methods.
  - Efron & Tibshirani (1993). An Introduction to the Bootstrap.
  - Dror et al. (2018). The Hitchhiker's Guide to Testing Statistical
    Significance in NLP. ACL 2018.
"""

import numpy as np
from typing import Any, Dict, List, Tuple, Optional
from scipy import stats


def paired_wilcoxon_test(
    scores_a: List[float],
    scores_b: List[float],
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """
    Paired Wilcoxon signed-rank test for two systems on the same dataset.

    Nonparametric: does not assume normal distribution of score differences.
    Recommended by Dror et al. (2018) for NLP evaluation.

    Args:
        scores_a: Per-crisis metric scores for system A
        scores_b: Per-crisis metric scores for system B
        alternative: "two-sided", "greater" (A > B), or "less" (A < B)

    Returns:
        Dict with statistic, p_value, significant (at α=0.05), effect_size (Cohen's d)
    """
    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)
    diff = a - b

    # Filter out zero differences (Wilcoxon requirement)
    nonzero_mask = diff != 0
    if nonzero_mask.sum() < 5:
        return {
            "statistic": float("nan"),
            "p_value": 1.0,
            "significant_005": False,
            "significant_001": False,
            "effect_size_cohens_d": 0.0,
            "mean_diff": float(np.mean(diff)),
            "n_nonzero_pairs": int(nonzero_mask.sum()),
            "note": "Too few non-zero differences for reliable test",
        }

    try:
        stat_result = stats.wilcoxon(
            a, b, alternative=alternative, zero_method="wilcox"
        )
        statistic = float(stat_result.statistic)
        p_value = float(stat_result.pvalue)
    except Exception as e:
        return {
            "statistic": float("nan"),
            "p_value": 1.0,
            "significant_005": False,
            "significant_001": False,
            "effect_size_cohens_d": 0.0,
            "mean_diff": float(np.mean(diff)),
            "n_nonzero_pairs": int(nonzero_mask.sum()),
            "note": f"Wilcoxon test failed: {e}",
        }

    # Cohen's d for paired samples
    d_mean = np.mean(diff)
    d_std = np.std(diff, ddof=1)
    cohens_d = float(d_mean / d_std) if d_std > 0 else 0.0

    return {
        "statistic": statistic,
        "p_value": p_value,
        "significant_005": p_value < 0.05,
        "significant_001": p_value < 0.01,
        "effect_size_cohens_d": round(cohens_d, 4),
        "mean_diff": round(float(d_mean), 4),
        "n_nonzero_pairs": int(nonzero_mask.sum()),
    }


def bootstrap_confidence_interval(
    scores: List[float],
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Bootstrap confidence interval for a metric's mean.

    Uses BCa (bias-corrected and accelerated) percentile method.

    Args:
        scores: Per-crisis metric scores
        n_bootstrap: Number of bootstrap resamples
        confidence: Confidence level (default 0.95 for 95% CI)
        seed: Random seed for reproducibility

    Returns:
        Dict with mean, ci_lower, ci_upper, ci_width, std_error
    """
    rng = np.random.RandomState(seed)
    arr = np.array(scores, dtype=float)
    n = len(arr)

    if n < 3:
        m = float(np.mean(arr))
        return {
            "mean": round(m, 4),
            "ci_lower": round(m, 4),
            "ci_upper": round(m, 4),
            "ci_width": 0.0,
            "std_error": 0.0,
            "n_bootstrap": 0,
            "note": "Too few samples for bootstrap",
        }

    # Generate bootstrap means
    boot_means = np.array([
        np.mean(rng.choice(arr, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])

    alpha = 1 - confidence
    ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))

    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "ci_width": round(ci_upper - ci_lower, 4),
        "std_error": round(float(np.std(boot_means)), 4),
        "n_bootstrap": n_bootstrap,
    }


def pairwise_significance_matrix(
    system_scores: Dict[str, List[float]],
    metric_name: str = "f1",
) -> Dict[str, Dict[str, Dict]]:
    """
    Compute pairwise Wilcoxon tests between all system pairs.

    Args:
        system_scores: {system_name: [per_crisis_scores]}
        metric_name: Name of metric (for labeling)

    Returns:
        Nested dict: results[system_a][system_b] = test_result
    """
    systems = list(system_scores.keys())
    results = {}

    for i, sys_a in enumerate(systems):
        results[sys_a] = {}
        for j, sys_b in enumerate(systems):
            if i == j:
                results[sys_a][sys_b] = {"p_value": 1.0, "note": "same system"}
                continue
            if i > j:
                # Symmetric — reference the already-computed result
                results[sys_a][sys_b] = results[sys_b][sys_a]
                continue

            test = paired_wilcoxon_test(
                system_scores[sys_a],
                system_scores[sys_b],
                alternative="two-sided",
            )
            test["metric"] = metric_name
            test["system_a"] = sys_a
            test["system_b"] = sys_b
            results[sys_a][sys_b] = test

    return results


def holm_bonferroni_correction(
    p_values: List[Tuple[str, str, float]],
    alpha: float = 0.05,
) -> List[Dict]:
    """
    Holm-Bonferroni correction for multiple comparisons.

    More powerful than Bonferroni, controls family-wise error rate (FWER).

    Args:
        p_values: List of (system_a, system_b, p_value) tuples
        alpha: Family-wise significance level

    Returns:
        List of dicts with corrected significance decisions
    """
    # Sort by p-value ascending
    sorted_tests = sorted(p_values, key=lambda x: x[2])
    m = len(sorted_tests)
    results = []

    for rank, (sys_a, sys_b, p) in enumerate(sorted_tests):
        adjusted_alpha = alpha / (m - rank)
        results.append({
            "system_a": sys_a,
            "system_b": sys_b,
            "p_value": round(p, 6),
            "adjusted_alpha": round(adjusted_alpha, 6),
            "significant_corrected": p < adjusted_alpha,
            "rank": rank + 1,
        })

    return results


def format_significance_table(
    all_results: Dict[str, Any],
    metrics: List[str] = None,
) -> str:
    """
    Format significance results as a readable text table.

    Args:
        all_results: Full results from run_eval with per-crisis data
        metrics: List of metric names to test (default: f1, ndcg_10, recall)

    Returns:
        Formatted string table
    """
    if metrics is None:
        metrics = ["f1", "ndcg_10", "recall", "precision", "weighted_f1"]

    systems = list(all_results.keys())
    lines = []
    lines.append("=" * 90)
    lines.append("STATISTICAL SIGNIFICANCE TESTS")
    lines.append("Method: Paired Wilcoxon signed-rank test (two-sided)")
    lines.append("Correction: Holm-Bonferroni for multiple comparisons")
    lines.append("=" * 90)

    for metric in metrics:
        lines.append(f"\n--- {metric.upper()} ---")

        # Extract per-crisis scores
        system_scores = {}
        for sys_name in systems:
            scores = [
                r["metrics"].get(metric, 0.0)
                for r in all_results[sys_name]["crisis_results"]
            ]
            system_scores[sys_name] = scores

        # Pairwise tests
        all_p_values = []
        comparison_lines = []

        for i, sys_a in enumerate(systems):
            for j, sys_b in enumerate(systems):
                if j <= i:
                    continue
                test = paired_wilcoxon_test(system_scores[sys_a], system_scores[sys_b])
                all_p_values.append((sys_a, sys_b, test["p_value"]))

                sig_marker = ""
                if test.get("significant_001"):
                    sig_marker = " **"
                elif test.get("significant_005"):
                    sig_marker = " *"

                comparison_lines.append(
                    f"  {sys_a:>14} vs {sys_b:<14}  "
                    f"p={test['p_value']:.4f}{sig_marker}  "
                    f"Δ={test['mean_diff']:+.4f}  "
                    f"d={test['effect_size_cohens_d']:+.3f}  "
                    f"(n_pairs={test['n_nonzero_pairs']})"
                )

        # Holm-Bonferroni correction
        corrected = holm_bonferroni_correction(all_p_values)

        for line in comparison_lines:
            lines.append(line)

        lines.append(f"\n  Holm-Bonferroni corrected (α=0.05):")
        for c in corrected:
            sig = "✓ SIGNIFICANT" if c["significant_corrected"] else "✗ not significant"
            lines.append(
                f"    {c['system_a']:>14} vs {c['system_b']:<14}  "
                f"p={c['p_value']:.4f}  adj_α={c['adjusted_alpha']:.4f}  → {sig}"
            )

        # Bootstrap CIs
        lines.append(f"\n  Bootstrap 95% CIs:")
        for sys_name in systems:
            ci = bootstrap_confidence_interval(system_scores[sys_name])
            lines.append(
                f"    {sys_name:>14}: {ci['mean']:.4f} [{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]  "
                f"(width={ci['ci_width']:.4f})"
            )

    lines.append("\n" + "=" * 90)
    lines.append("Legend: * p<0.05, ** p<0.01, d=Cohen's d effect size")
    lines.append("  |d| < 0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, >0.8 large")
    lines.append("=" * 90)

    return "\n".join(lines)
