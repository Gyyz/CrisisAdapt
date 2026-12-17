"""
CrisisAdapt Evaluation Metrics
===============================
Metrics for evaluating aspect discovery and prioritization quality.
"""

from typing import List, Dict, Tuple
import math


def aspect_precision(predicted_ids: List[str], ground_truth_ids: List[str]) -> float:
    """
    Of predicted aspects, how many are in ground truth?

    Args:
        predicted_ids: List of aspect IDs predicted by system
        ground_truth_ids: List of ground truth aspect IDs

    Returns:
        Precision score (0.0 - 1.0)
    """
    if not predicted_ids:
        return 0.0 if ground_truth_ids else 1.0

    correct = sum(1 for pred_id in predicted_ids if pred_id in ground_truth_ids)
    return correct / len(predicted_ids)


def aspect_recall(predicted_ids: List[str], ground_truth_ids: List[str]) -> float:
    """
    Of ground truth aspects, how many were predicted?

    Args:
        predicted_ids: List of aspect IDs predicted by system
        ground_truth_ids: List of ground truth aspect IDs

    Returns:
        Recall score (0.0 - 1.0)
    """
    if not ground_truth_ids:
        return 1.0 if not predicted_ids else 0.0

    correct = sum(1 for gt_id in ground_truth_ids if gt_id in predicted_ids)
    return correct / len(ground_truth_ids)


def aspect_f1(predicted_ids: List[str], ground_truth_ids: List[str]) -> float:
    """
    Harmonic mean of precision and recall.

    Args:
        predicted_ids: List of aspect IDs predicted by system
        ground_truth_ids: List of ground truth aspect IDs

    Returns:
        F1 score (0.0 - 1.0)
    """
    prec = aspect_precision(predicted_ids, ground_truth_ids)
    rec = aspect_recall(predicted_ids, ground_truth_ids)

    if prec + rec == 0:
        return 0.0

    return 2 * (prec * rec) / (prec + rec)


def ndcg_at_k(
    predicted_ranked: List[str],
    ground_truth_weights: Dict[str, float],
    k: int = 10
) -> float:
    """
    Normalized Discounted Cumulative Gain @ K for prioritization quality.
    Measures how well the ranking matches ground truth importance.

    Args:
        predicted_ranked: List of aspect IDs in predicted priority order
        ground_truth_weights: Dict of {aspect_id: importance_weight}
        k: Number of top items to consider

    Returns:
        NDCG@K score (0.0 - 1.0)
    """
    # Truncate to top-k
    pred_k = predicted_ranked[:k]

    if not pred_k or not ground_truth_weights:
        return 0.0

    # Calculate DCG (actual ranking)
    dcg = 0.0
    for i, aspect_id in enumerate(pred_k):
        rel = ground_truth_weights.get(aspect_id, 0.0)
        dcg += rel / math.log2(i + 2)  # i+2 because log(1)=0

    # Calculate ideal DCG (perfect ranking)
    ideal_ranking = sorted(ground_truth_weights.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_ranking):
        idcg += rel / math.log2(i + 2)

    if idcg == 0:
        return 0.0

    return dcg / idcg


def layer_coverage(
    predicted_aspects: List[Dict],
    ground_truth: Dict
) -> Dict[str, float]:
    """
    Per-layer coverage: what % of each layer's aspects were found?

    Args:
        predicted_aspects: List of predicted aspect dicts with 'id' and optionally 'layer'
        ground_truth: Dict with 'universal', 'type_shared', 'crisis_specific', 'gap' keys
                     each containing list of aspect dicts with 'id'

    Returns:
        Dict with coverage for each layer. Layers with no ground-truth aspects
        are returned as None (not 1.0) so callers can exclude them from averages.
    """
    pred_ids = {a.get("id") for a in predicted_aspects if isinstance(a, dict)}

    coverage = {}
    for layer in ["universal", "type_shared", "crisis_specific", "gap"]:
        gt_layer = ground_truth.get(layer, [])
        gt_ids = {a.get("id") for a in gt_layer if isinstance(a, dict)}

        if not gt_ids:
            coverage[layer] = None  # No ground-truth items → skip in averaging
        else:
            found = sum(1 for gt_id in gt_ids if gt_id in pred_ids)
            coverage[layer] = found / len(gt_ids)

    return coverage


def weighted_f1(
    predicted: List[str],
    predicted_weights: Dict[str, float],
    gt: List[str],
    gt_weights: Dict[str, float]
) -> float:
    """
    F1 weighted by ground-truth importance weights.

    Args:
        predicted: List of predicted aspect IDs
        predicted_weights: Dict of {aspect_id: weight} for predictions
        gt: List of ground truth aspect IDs
        gt_weights: Dict of {aspect_id: weight} for ground truth

    Returns:
        Weighted F1 score (0.0 - 1.0)
    """
    if not predicted or not gt:
        return 0.0 if predicted != gt else 1.0

    # Weighted precision: sum of weights of correct predictions / sum of all predicted weights
    pred_weight_correct = sum(
        predicted_weights.get(p, 1.0)
        for p in predicted if p in gt
    )
    pred_weight_total = sum(predicted_weights.values())

    weighted_prec = pred_weight_correct / pred_weight_total if pred_weight_total > 0 else 0.0

    # Weighted recall: sum of weights of found ground truths / sum of all ground truth weights
    gt_weight_found = sum(
        gt_weights.get(g, 1.0)
        for g in gt if g in predicted
    )
    gt_weight_total = sum(gt_weights.values())

    weighted_rec = gt_weight_found / gt_weight_total if gt_weight_total > 0 else 0.0

    if weighted_prec + weighted_rec == 0:
        return 0.0

    return 2 * (weighted_prec * weighted_rec) / (weighted_prec + weighted_rec)


def gap_recall(
    predicted_gap_ids: List[str],
    ground_truth_gap_ids: List[str]
) -> float:
    """
    Specifically measures blind-spot detection: of true gaps, how many found?

    Args:
        predicted_gap_ids: List of gap aspect IDs predicted
        ground_truth_gap_ids: List of ground truth gap aspect IDs

    Returns:
        Gap recall score (0.0 - 1.0)
    """
    return aspect_recall(predicted_gap_ids, ground_truth_gap_ids)


def gap_precision(
    predicted_gap_ids: List[str],
    ground_truth_gap_ids: List[str]
) -> float:
    """
    Of predicted gaps, how many were real gaps?

    Args:
        predicted_gap_ids: List of gap aspect IDs predicted
        ground_truth_gap_ids: List of ground truth gap aspect IDs

    Returns:
        Gap precision score (0.0 - 1.0)
    """
    return aspect_precision(predicted_gap_ids, ground_truth_gap_ids)


# ── Semantic Similarity Metric ─────────────────────────────────────────

# Pre-defined semantic similarity groups: aspects within a group are
# considered semantically related.  Used to compute a "soft" F1 that
# gives partial credit for predicting a semantically close aspect.

_SEMANTIC_GROUPS = [
    {"structural_collapse", "infrastructure_damage", "ground_instability"},
    {"water_contamination", "waterborne_disease", "drainage_failure"},
    {"wind_damage", "storm_surge", "coastal_erosion", "power_grid_failure"},
    {"infection_control", "quarantine_measures", "contact_tracing"},
    {"vaccine_distribution", "healthcare_capacity"},
    {"food_water", "crop_damage", "water_rationing", "agricultural_impact"},
    {"life_safety", "evacuation_routes", "emergency_evacuation"},
    {"shelter_housing", "mass_displacement"},
    {"medical_health", "heat_stroke_prevention", "mental_health_support"},
    {"energy_power", "grid_overload"},
    {"communication_info", "information_transparency"},
    {"vulnerable_groups", "outdoor_worker_safety"},
    {"response_timeliness", "inter_agency_coordination"},
    {"resource_equity", "psychological_support_gap"},
    {"environmental_contamination", "chemical_contamination", "air_quality"},
]

# Build a lookup: aspect_id → set of semantically related aspect_ids
_SEMANTIC_NEIGHBORS: Dict[str, set] = {}
for _group in _SEMANTIC_GROUPS:
    for _aid in _group:
        _SEMANTIC_NEIGHBORS.setdefault(_aid, set()).update(_group - {_aid})


def semantic_similarity(
    predicted_ids: List[str],
    ground_truth_ids: List[str],
    full_credit: float = 1.0,
    partial_credit: float = 0.5,
) -> Dict[str, float]:
    """
    Soft F1 that gives partial credit for semantically related aspects.

    If a predicted aspect is not in the ground truth but IS in the same
    semantic group as a ground-truth aspect, it receives `partial_credit`
    instead of 0.  This addresses the strict-ID-matching limitation where
    "structural_collapse" and "infrastructure_damage" are treated as
    completely unrelated.

    Args:
        predicted_ids: List of predicted aspect IDs
        ground_truth_ids: List of ground truth aspect IDs
        full_credit: Score for exact match (default 1.0)
        partial_credit: Score for semantic neighbor match (default 0.5)

    Returns:
        Dict with soft_precision, soft_recall, soft_f1
    """
    if not predicted_ids:
        return {
            "soft_precision": 0.0 if ground_truth_ids else 1.0,
            "soft_recall": 0.0 if ground_truth_ids else 1.0,
            "soft_f1": 0.0 if ground_truth_ids else 1.0,
        }
    if not ground_truth_ids:
        return {"soft_precision": 0.0, "soft_recall": 0.0, "soft_f1": 0.0}

    gt_set = set(ground_truth_ids)
    pred_set = set(predicted_ids)

    # Soft precision: for each prediction, best credit against GT
    prec_scores = []
    for pid in predicted_ids:
        if pid in gt_set:
            prec_scores.append(full_credit)
        elif any(n in gt_set for n in _SEMANTIC_NEIGHBORS.get(pid, set())):
            prec_scores.append(partial_credit)
        else:
            prec_scores.append(0.0)
    soft_prec = sum(prec_scores) / len(prec_scores)

    # Soft recall: for each GT aspect, best credit from predictions
    rec_scores = []
    for gid in ground_truth_ids:
        if gid in pred_set:
            rec_scores.append(full_credit)
        elif any(n in pred_set for n in _SEMANTIC_NEIGHBORS.get(gid, set())):
            rec_scores.append(partial_credit)
        else:
            rec_scores.append(0.0)
    soft_rec = sum(rec_scores) / len(rec_scores)

    if soft_prec + soft_rec == 0:
        soft_f1 = 0.0
    else:
        soft_f1 = 2 * (soft_prec * soft_rec) / (soft_prec + soft_rec)

    return {
        "soft_precision": round(soft_prec, 4),
        "soft_recall": round(soft_rec, 4),
        "soft_f1": round(soft_f1, 4),
    }
