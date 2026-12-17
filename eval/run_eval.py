#!/usr/bin/env python3
"""
CrisisAdapt Full Evaluation Script (v2)
========================================
NOTE (2026-12): superseded for reported numbers by
experiments/postreview/run_online_eval.py. This script still (a) lists
CrisisAdapt's items in layer order, so NDCG@10 here does not score the Stage 3
ranking, (b) passes the crisis name where a description is expected, and
(c) overwrites eval/results.json on every run. eval/ablation.py shares (a), (b).

Run evaluation with proper train/test split and explicit online/offline modes.

Changes from v1:
- Loads train/test split and excludes test IDs from retrieval pool
- Explicit ONLINE vs OFFLINE mode detection and reporting
- CrisisAdapt fallback clearly logged, not silently substituted
- Per-crisis results include mode indicator (llm vs fallback)

Usage:
  python eval/run_eval.py                    # Full eval (auto-detect LLM)
  python eval/run_eval.py --offline          # Force offline/fallback mode
  python eval/run_eval.py --no-significance  # Skip significance tests
  python eval/run_eval.py --no-per-type      # Skip per-type breakdown
"""

import json
import sys
import os
import argparse
import logging
from typing import Dict, Any, List, Tuple
from statistics import mean, stdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

from eval.metrics import (
    aspect_precision, aspect_recall, aspect_f1, ndcg_at_k,
    layer_coverage, weighted_f1, gap_recall, gap_precision,
    semantic_similarity,
)
from eval.baselines import (
    StaticFEMA7Baseline, TFIDFRetrievalBaseline, KeywordRuleBaseline,
    ZeroShotLLMBaseline, ChainOfThoughtLLMBaseline,
)
from agents.aspect_adapter import aspect_adapter
from core.similarity import SimilarityFinder
from core.llm_client import LLMClient


def detect_llm_mode() -> bool:
    """Check if Ollama LLM is available."""
    client = LLMClient()
    available = client.is_available()
    if available:
        logger.info("LLM detected: ONLINE mode (Ollama is running)")
    else:
        logger.info("LLM not detected: OFFLINE mode (using fallback heuristics)")
    return available


def load_eval_set() -> Dict[str, Any]:
    """Load eval/eval_dataset.json"""
    eval_path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
    logger.info(f"Loading evaluation dataset from {eval_path}")
    with open(eval_path, "r") as f:
        data = json.load(f)
    logger.info(f"Loaded {data['metadata']['num_crises']} crises")
    return data


def load_train_test_split() -> Dict[str, Any]:
    """Load train/test split indices."""
    split_path = os.path.join(os.path.dirname(__file__), "train_test_split.json")
    if not os.path.exists(split_path):
        logger.warning("No train_test_split.json found. Run create_eval_set.py first.")
        return {"test_ids": []}
    with open(split_path, "r") as f:
        return json.load(f)


def run_crisisadapt(
    crisis_info: Dict[str, Any],
    similar_crises: List[Dict] = None,
    is_online: bool = False,
) -> Dict[str, Any]:
    """
    Run the full CrisisAdapt pipeline.

    Returns result dict with an additional 'mode' field indicating
    whether LLM or fallback was used.
    """
    mode = "fallback"
    try:
        result = aspect_adapter.adapt_aspects(crisis_info, similar_crises or [])

        profile = result.get("profile", {})
        all_aspect_ids = []
        all_weights = {}

        for layer_key in ["universal_aspects", "type_shared_aspects",
                          "crisis_specific_aspects", "gap_aspects"]:
            for aspect in profile.get(layer_key, []):
                aspect_id = aspect.get("id")
                if aspect_id:
                    all_aspect_ids.append(aspect_id)
                    all_weights[aspect_id] = aspect.get("weight", 0.5)

        # Determine if LLM was actually used
        crisis_specific = profile.get("crisis_specific_aspects", [])
        gap_aspects = profile.get("gap_aspects", [])
        if is_online and (
            any(a.get("source") == "llm_discovered" for a in crisis_specific)
        ):
            mode = "llm"

        return {
            "predicted_aspects": all_aspect_ids,
            "predicted_weights": all_weights,
            "predicted_layers": {
                "universal": [a.get("id") for a in profile.get("universal_aspects", [])],
                "type_shared": [a.get("id") for a in profile.get("type_shared_aspects", [])],
                "crisis_specific": [a.get("id") for a in profile.get("crisis_specific_aspects", [])],
                "gap": [a.get("id") for a in profile.get("gap_aspects", [])],
            },
            "mode": mode,
        }
    except Exception as e:
        logger.warning(f"CrisisAdapt pipeline failed: {e}")
        return {
            "predicted_aspects": [
                "life_safety", "medical_health", "shelter_housing", "food_water",
                "communication_info", "transportation_access", "vulnerable_groups", "energy_power",
            ],
            "predicted_weights": {
                "life_safety": 1.0, "medical_health": 0.95,
                "shelter_housing": 0.9, "food_water": 0.9,
                "communication_info": 0.8, "transportation_access": 0.75,
                "vulnerable_groups": 0.7, "energy_power": 0.65,
            },
            "predicted_layers": {
                "universal": [
                    "life_safety", "medical_health", "shelter_housing", "food_water",
                    "communication_info", "transportation_access", "vulnerable_groups", "energy_power",
                ],
                "type_shared": [], "crisis_specific": [], "gap": [],
            },
            "mode": "error_fallback",
        }


def extract_ground_truth_ids(ground_truth: Dict) -> Tuple[List[str], Dict[str, float]]:
    all_ids = []
    weights = {}
    for layer in ["universal", "type_shared", "crisis_specific", "gap"]:
        for aspect in ground_truth.get(layer, []):
            aspect_id = aspect.get("id")
            if aspect_id:
                all_ids.append(aspect_id)
                weights[aspect_id] = aspect.get("weight", 0.5)
    return all_ids, weights


def evaluate_crisis(
    system_name: str,
    result: Dict[str, Any],
    ground_truth: Dict[str, Any]
) -> Dict[str, float]:
    """Evaluate a single crisis prediction."""
    gt_ids, gt_weights = extract_ground_truth_ids(
        ground_truth.get("ground_truth_aspects", {})
    )
    all_gt_ids = ground_truth.get("all_aspect_ids", gt_ids)

    pred_ids = result.get("predicted_aspects", [])
    pred_weights = result.get("predicted_weights", {})
    pred_layers = result.get("predicted_layers", {})

    # Semantic similarity (soft F1)
    sem = semantic_similarity(pred_ids, all_gt_ids)

    metrics = {
        "precision": aspect_precision(pred_ids, all_gt_ids),
        "recall": aspect_recall(pred_ids, all_gt_ids),
        "f1": aspect_f1(pred_ids, all_gt_ids),
        "ndcg_10": ndcg_at_k(pred_ids, gt_weights, k=10),
        "weighted_f1": weighted_f1(pred_ids, pred_weights, all_gt_ids, gt_weights),
        "soft_f1": sem["soft_f1"],
        "soft_precision": sem["soft_precision"],
        "soft_recall": sem["soft_recall"],
        "gap_recall": gap_recall(
            pred_layers.get("gap", []),
            [a["id"] for a in ground_truth.get("ground_truth_aspects", {}).get("gap", [])
             if isinstance(a, dict)]
        ),
    }

    coverage = layer_coverage(
        [{"id": a} for a in pred_ids],
        ground_truth.get("ground_truth_aspects", {})
    )
    for layer, cov in coverage.items():
        # None means layer had no ground-truth aspects; exclude from averages
        if cov is not None:
            metrics[f"coverage_{layer}"] = cov

    return metrics


def evaluate_all(
    eval_data: Dict[str, Any],
    test_ids: set,
    is_online: bool,
) -> Dict[str, Any]:
    """Run all systems on eval set, compute metrics."""
    crises = eval_data.get("crises", [])
    logger.info(f"Evaluating on {len(crises)} crises (mode: {'ONLINE' if is_online else 'OFFLINE'})")

    # Initialize baselines with test IDs excluded from retrieval
    fema7_baseline = StaticFEMA7Baseline()
    tfidf_baseline = TFIDFRetrievalBaseline(exclude_ids=test_ids)
    keyword_baseline = KeywordRuleBaseline()

    # LLM baselines (only meaningful in online mode, but initialized always)
    zeroshot_baseline = ZeroShotLLMBaseline()
    cot_baseline = ChainOfThoughtLLMBaseline()

    # Similarity finder with test IDs excluded
    similarity_finder = SimilarityFinder(
        years_back=50, max_results=3, exclude_ids=test_ids
    )

    results = {
        "crisisadapt": {"crisis_results": [], "mode_counts": {"llm": 0, "fallback": 0, "error_fallback": 0}},
        "fema7": {"crisis_results": []},
        "tfidf": {"crisis_results": []},
        "keyword": {"crisis_results": []},
        "zeroshot_llm": {"crisis_results": []},
        "cot_llm": {"crisis_results": []},
    }

    for idx, crisis in enumerate(crises):
        if (idx + 1) % 10 == 0:
            logger.info(f"Processing crisis {idx + 1}/{len(crises)}: {crisis.get('name')}")

        crisis_info = {
            "id": crisis.get("crisis_id"),
            "name": crisis.get("name"),
            "type": crisis.get("type"),
            "crisis_category": crisis.get("crisis_category", ""),
            "severity": crisis.get("severity", 3),
            "location": crisis.get("location", ""),
            "description": crisis.get("description", "") or crisis.get("name", ""),
            "start_date": crisis.get("start_date", ""),
            "detailed_narrative": crisis.get("detailed_narrative", ""),
        }

        similar_crises = similarity_finder.find_similar_crises(crisis_info)

        # Run systems
        ca_result = run_crisisadapt(crisis_info, similar_crises, is_online)
        fm_result = fema7_baseline.predict(crisis_info)
        tf_result = tfidf_baseline.predict(crisis_info)
        kw_result = keyword_baseline.predict(crisis_info)
        zs_result = zeroshot_baseline.predict(crisis_info)
        ct_result = cot_baseline.predict(crisis_info)

        # Track CrisisAdapt mode
        mode = ca_result.get("mode", "fallback")
        results["crisisadapt"]["mode_counts"][mode] = \
            results["crisisadapt"]["mode_counts"].get(mode, 0) + 1

        # Evaluate
        for system_name, result in [
            ("crisisadapt", ca_result), ("fema7", fm_result),
            ("tfidf", tf_result), ("keyword", kw_result),
            ("zeroshot_llm", zs_result), ("cot_llm", ct_result),
        ]:
            metrics = evaluate_crisis(system_name, result, crisis)
            results[system_name]["crisis_results"].append({
                "crisis_name": crisis.get("name"),
                "metrics": metrics,
                **({"mode": mode} if system_name == "crisisadapt" else {}),
            })

    # Compute aggregates
    metric_keys = set()
    for system in results.values():
        for r in system.get("crisis_results", []):
            metric_keys.update(r["metrics"].keys())

    for system_name, system_data in results.items():
        aggregates = {}
        for metric_key in metric_keys:
            values = [
                r["metrics"].get(metric_key)
                for r in system_data["crisis_results"]
                if metric_key in r["metrics"]
            ]
            values = [v for v in values if v is not None]
            if values:
                aggregates[f"{metric_key}_mean"] = round(mean(values), 4)
                aggregates[f"{metric_key}_stdev"] = round(stdev(values), 4) if len(values) > 1 else 0.0

        system_data["aggregate_metrics"] = aggregates

    return results


def print_results_table(results: Dict[str, Any], is_online: bool):
    """Print formatted results table."""
    mode_str = "ONLINE (LLM)" if is_online else "OFFLINE (Fallback Heuristics)"
    print(f"\n{'=' * 100}")
    print(f"CRISISADAPT EVALUATION RESULTS — {mode_str}")
    print(f"{'=' * 100}")

    # Show CrisisAdapt mode breakdown
    mode_counts = results.get("crisisadapt", {}).get("mode_counts", {})
    if mode_counts:
        print(f"\nCrisisAdapt mode breakdown: {dict(mode_counts)}")

    systems = ["crisisadapt", "fema7", "tfidf", "keyword", "zeroshot_llm", "cot_llm"]
    system_names = ["CrisisAdapt", "FEMA-7", "TF-IDF", "Keyword", "ZeroShot-LLM", "CoT-LLM"]
    # Filter to systems that actually have results
    active = [(s, n) for s, n in zip(systems, system_names) if results.get(s, {}).get("crisis_results")]
    systems = [s for s, _ in active]
    system_names = [n for _, n in active]

    metric_keys = ["precision_mean", "recall_mean", "f1_mean", "soft_f1_mean", "ndcg_10_mean", "weighted_f1_mean"]

    print(f"\n{'Metric':<20} | ", end="")
    for name in system_names:
        print(f"{name:<22} | ", end="")
    print()
    print("-" * 115)

    for metric_key in metric_keys:
        metric_display = metric_key.replace("_mean", "").replace("_", " ").title()
        print(f"{metric_display:<20} | ", end="")
        for system in systems:
            val = results[system]["aggregate_metrics"].get(metric_key, 0.0)
            std = results[system]["aggregate_metrics"].get(metric_key.replace("_mean", "_stdev"), 0.0)
            print(f"{val:.4f} ± {std:.4f}   | ", end="")
        print()

    print("\nLayer Coverage (only crises with ground-truth aspects in that layer):")
    print("-" * 115)
    for layer in ["universal", "type_shared", "crisis_specific", "gap"]:
        metric_key = f"coverage_{layer}_mean"
        # Count how many crises have this metric (non-None ground truth)
        sample_system = systems[0]
        n_crises = sum(
            1 for r in results[sample_system]["crisis_results"]
            if f"coverage_{layer}" in r["metrics"]
        )
        print(f"  {layer:<18} | ", end="")
        for system in systems:
            val = results[system]["aggregate_metrics"].get(metric_key, 0.0)
            std = results[system]["aggregate_metrics"].get(metric_key.replace("_mean", "_stdev"), 0.0)
            if metric_key in results[system]["aggregate_metrics"]:
                print(f"{val:.4f} ± {std:.4f}   | ", end="")
            else:
                print(f"{'N/A':^22} | ", end="")
        print(f"  (n={n_crises})")

    print(f"\n{'=' * 100}")
    print("Notes:")
    print(f"- Mode: {mode_str}")
    print("- Train/test split enforced: test crises excluded from retrieval pool")
    print("- Ground truth v2: impact-based extraction, decoupled from baselines")
    print(f"{'=' * 100}\n")


def run_kfold_cross_validation(
    eval_data: Dict[str, Any],
    k: int = 5,
    is_online: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    k-fold cross-validation for robustness estimation.

    Splits the eval crises into k folds, runs evaluation k times
    (each fold as test set), and reports mean ± std across folds.
    This provides a more robust estimate of system performance than
    a single train/test split.

    Args:
        eval_data: Full evaluation dataset
        k: Number of folds
        is_online: Whether LLM is available
        seed: Random seed for fold assignment

    Returns:
        Dict with per-fold and aggregate results
    """
    import random
    crises = eval_data.get("crises", [])
    n = len(crises)

    # Create fold assignments
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    fold_size = n // k
    folds = []
    for i in range(k):
        start = i * fold_size
        end = start + fold_size if i < k - 1 else n
        folds.append(indices[start:end])

    logger.info(f"Running {k}-fold cross-validation on {n} crises")

    fold_results = []
    for fold_idx in range(k):
        test_indices = set(folds[fold_idx])
        test_crises = [crises[i] for i in sorted(test_indices)]
        test_ids = {c.get("crisis_id") for c in test_crises}

        # Create a temporary eval_data with only test fold crises
        fold_eval_data = dict(eval_data)
        fold_eval_data["crises"] = test_crises

        logger.info(f"Fold {fold_idx + 1}/{k}: {len(test_crises)} test crises")
        fold_result = evaluate_all(fold_eval_data, test_ids, is_online)
        fold_results.append(fold_result)

    # Aggregate across folds
    systems = list(fold_results[0].keys())
    cv_summary = {}

    for system in systems:
        metric_values = {}
        for fold_result in fold_results:
            agg = fold_result[system].get("aggregate_metrics", {})
            for key, val in agg.items():
                if key.endswith("_mean"):
                    metric_values.setdefault(key, []).append(val)

        cv_agg = {}
        for key, vals in metric_values.items():
            cv_agg[f"cv_{key}"] = round(mean(vals), 4)
            cv_agg[f"cv_{key.replace('_mean', '_std')}"] = round(stdev(vals), 4) if len(vals) > 1 else 0.0

        cv_summary[system] = cv_agg

    return {
        "k": k,
        "n_crises": n,
        "fold_sizes": [len(f) for f in folds],
        "per_fold_results": fold_results,
        "cv_summary": cv_summary,
    }


def print_cv_results(cv_results: Dict[str, Any]):
    """Print cross-validation summary."""
    k = cv_results["k"]
    print(f"\n{'=' * 100}")
    print(f"{k}-FOLD CROSS-VALIDATION RESULTS")
    print(f"{'=' * 100}")

    cv_summary = cv_results["cv_summary"]
    systems = list(cv_summary.keys())
    system_names = {
        "crisisadapt": "CrisisAdapt", "fema7": "FEMA-7", "tfidf": "TF-IDF",
        "keyword": "Keyword", "zeroshot_llm": "ZeroShot", "cot_llm": "CoT",
    }

    metric_keys = ["cv_f1_mean", "cv_soft_f1_mean", "cv_ndcg_10_mean", "cv_weighted_f1_mean"]

    print(f"\n{'Metric':<20} | ", end="")
    for s in systems:
        print(f"{system_names.get(s, s):<22} | ", end="")
    print()
    print("-" * 115)

    for mk in metric_keys:
        label = mk.replace("cv_", "").replace("_mean", "").replace("_", " ").title()
        print(f"{label:<20} | ", end="")
        for s in systems:
            val = cv_summary[s].get(mk, 0.0)
            std_key = mk.replace("_mean", "_std")
            std = cv_summary[s].get(std_key, 0.0)
            print(f"{val:.4f} ± {std:.4f}   | ", end="")
        print()

    print(f"\n{'=' * 100}\n")


def main():
    parser = argparse.ArgumentParser(description="Run CrisisAdapt evaluation v2")
    parser.add_argument("--offline", action="store_true", help="Force offline mode")
    parser.add_argument("--no-significance", action="store_true")
    parser.add_argument("--no-per-type", action="store_true")
    parser.add_argument("--cv", type=int, default=0, help="Run k-fold cross-validation (e.g. --cv 5)")
    args = parser.parse_args()

    # Detect mode
    is_online = False if args.offline else detect_llm_mode()

    # Load data
    eval_data = load_eval_set()
    split_data = load_train_test_split()
    test_ids = set(split_data.get("test_ids", []))
    logger.info(f"Test IDs excluded from retrieval: {len(test_ids)}")

    # Run evaluation
    results = evaluate_all(eval_data, test_ids, is_online)

    # Print results
    print_results_table(results, is_online)

    # Significance tests
    if not args.no_significance:
        try:
            from eval.significance import format_significance_table
            sig_text = format_significance_table(results)
            print(sig_text)
        except Exception as e:
            logger.warning(f"Significance analysis failed: {e}")

    # Per-type analysis
    if not args.no_per_type:
        try:
            from eval.per_type_analysis import (
                group_results_by_type, compute_per_type_aggregates,
                format_per_type_table,
            )
            grouped = group_results_by_type(eval_data, results)
            per_type_agg = compute_per_type_aggregates(grouped)
            print(format_per_type_table(per_type_agg, metric="f1"))
        except Exception as e:
            logger.warning(f"Per-type analysis failed: {e}")

    # Cross-validation (if requested)
    if args.cv > 0:
        cv_results = run_kfold_cross_validation(eval_data, k=args.cv, is_online=is_online)
        print_cv_results(cv_results)

        # Save CV results
        cv_path = os.path.join(os.path.dirname(__file__), "cv_results.json")
        cv_save = {
            "k": cv_results["k"],
            "n_crises": cv_results["n_crises"],
            "fold_sizes": cv_results["fold_sizes"],
            "cv_summary": cv_results["cv_summary"],
        }
        with open(cv_path, "w") as f:
            json.dump(cv_save, f, indent=2)
        logger.info(f"CV results saved to {cv_path}")

    # Save results
    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    save_data = {
        "metadata": {
            "mode": "online" if is_online else "offline",
            "train_test_split": True,
            "gt_version": eval_data.get("metadata", {}).get("version", "unknown"),
            "test_ids_excluded": len(test_ids),
        },
        "system_results": results,
    }
    with open(results_path, "w") as f:
        json.dump(save_data, f, indent=2)

    logger.info(f"Results saved to {results_path}")
    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
