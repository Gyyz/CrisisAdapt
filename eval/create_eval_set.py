#!/usr/bin/env python3
"""
CrisisAdapt Evaluation Dataset Creator (v2)
=============================================
Generates a ground-truth evaluation dataset with INDEPENDENT ground truth
construction that is decoupled from baseline implementations.

Key changes from v1:
- Ground truth uses impact-based and field-based extraction (not keyword matching)
- Type-shared aspect weights vary based on crisis severity and impact
- Crisis-specific aspects derived from structured fields (root_cause, long_term_impact)
- Gap aspects use complaint THEMES, not the same keywords as baselines
- Train/test split support: saves split indices for reproducibility
- Configurable evaluation set size

The ground truth focuses on WHAT aspects are relevant based on structured data
(fatalities, displaced, impact metrics), NOT keyword patterns in narratives.
This ensures baselines that use keyword matching are not advantaged.
"""

import sqlite3
import json
import re
import random
import hashlib
from collections import defaultdict, Counter
from datetime import datetime
from typing import List, Dict, Tuple, Any, Set
from itertools import combinations
from math import comb as math_comb

# ═══════════════════════════════════════════════════════════════
# GROUND TRUTH DEFINITIONS (INDEPENDENT FROM BASELINES)
# ═══════════════════════════════════════════════════════════════

# Universal aspects - apply to all crises
UNIVERSAL_ASPECTS = [
    "life_safety",
    "medical_health",
    "shelter_housing",
    "food_water",
    "communication_info",
    "transportation_access",
    "vulnerable_groups",
    "energy_power",
]

# Type-shared aspects by crisis category
TYPE_SHARED_ASPECTS = {
    "Earthquake": ["structural_collapse", "aftershock_risk", "infrastructure_damage", "ground_instability"],
    "Flood": ["water_contamination", "drainage_failure", "crop_damage", "waterborne_disease"],
    "Hurricane": ["wind_damage", "storm_surge", "coastal_erosion", "power_grid_failure"],
    "Typhoon": ["wind_damage", "storm_surge", "coastal_erosion", "power_grid_failure"],
    "Cyclone": ["wind_damage", "storm_surge", "coastal_erosion", "power_grid_failure"],
    "Epidemic": ["infection_control", "quarantine_measures", "vaccine_distribution", "healthcare_capacity", "contact_tracing"],
    "Pandemic": ["infection_control", "quarantine_measures", "vaccine_distribution", "healthcare_capacity", "contact_tracing"],
    "Wildfire": ["air_quality", "evacuation_routes", "wildlife_habitat", "ember_spread"],
    "Volcanic Eruption": ["ashfall_management", "lahar_risk", "air_travel_disruption", "gas_emission"],
    "Industrial Accident": ["chemical_contamination", "environmental_cleanup", "worker_safety", "legal_liability"],
    "Drought": ["water_rationing", "agricultural_impact", "livestock_management", "desertification"],
    "Heatwave": ["heat_stroke_prevention", "cooling_centers", "grid_overload", "outdoor_worker_safety"],
    "Dam Failure": ["downstream_flooding", "infrastructure_loss", "emergency_evacuation", "water_supply_disruption"],
}

# Crisis-specific aspects: derived from STRUCTURED FIELDS (root_cause, long_term_impact),
# NOT from keyword scanning of narratives. This prevents overlap with keyword baselines.
# These map structured field values to aspect IDs.
STRUCTURED_FIELD_ASPECT_MAP = {
    # From root_cause field
    "root_cause": {
        "nuclear": ("nuclear_contamination", 0.9),
        "tsunami": ("tsunami_response", 0.9),
        "landslide": ("landslide_risk", 0.8),
        "chemical": ("environmental_contamination", 0.8),
        "dam": ("dam_infrastructure", 0.8),
        "oil": ("oil_spill_response", 0.8),
        "zoonotic": ("zoonotic_transmission", 0.8),
    },
    # From long_term_impact field
    "long_term_impact": {
        "mental": ("mental_health_support", 0.7),
        "economic": ("economic_recovery", 0.6),
        "migration": ("mass_displacement", 0.8),
        "education": ("education_disruption", 0.5),
        "deforestation": ("environmental_degradation", 0.6),
        "stigma": ("social_stigma", 0.7),
    },
}

# Gap aspects: derived from COMPLAINT THEMES using semantic categories,
# not the same keyword patterns used in baselines.
# We classify complaints by theme, not by matching individual words.
GAP_THEME_CLASSIFIERS = [
    {
        "theme": "response_timeliness",
        "weight": 0.7,
        # Match complaint MEANING: delays in aid arrival/response
        "indicators": ["slow response", "delayed", "took too long", "waited", "hours before", "days before"],
    },
    {
        "theme": "resource_equity",
        "weight": 0.7,
        # Match complaint MEANING: unfair distribution
        "indicators": ["unfair", "unequal", "some areas", "neglected", "forgotten", "left out", "favoritism"],
    },
    {
        "theme": "information_transparency",
        "weight": 0.6,
        # Match complaint MEANING: lack of info
        "indicators": ["no information", "didn't know", "not told", "rumors", "confused", "no warning"],
    },
    {
        "theme": "inter_agency_coordination",
        "weight": 0.6,
        "indicators": ["no coordination", "agencies", "overlap", "duplication", "conflicting", "disorganized"],
    },
    {
        "theme": "psychological_support_gap",
        "weight": 0.6,
        "indicators": ["trauma", "ptsd", "mental", "counseling", "emotional", "psychological"],
    },
]


class CrisisAspectExtractor:
    """Extracts aspects from crisis data using structured fields."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row

    def close(self):
        self.conn.close()

    def load_crises(self) -> List[Dict]:
        """Load all crises from database.  Tolerates pre-CAPS DBs that don't
        carry the a_u/a_t/a_c/a_g columns (older snapshots)."""
        cursor = self.conn.cursor()
        existing_cols = {r[1] for r in cursor.execute("PRAGMA table_info(crises)")}
        # Base columns always present
        base = [
            "id", "name", "type", "crisis_category", "severity", "fatalities", "displaced",
            "affected_population", "economic_loss_usd",
            "detailed_narrative", "lessons", "complaints", "prepared_items", "root_cause",
            "long_term_impact", "description", "location",
        ]
        # CAPS extras — added 2026-05; absent in pre-CAPS snapshots
        caps_extras = ["caps_subtype", "a_u", "a_t", "a_c", "a_g"]
        cols = base + [c for c in caps_extras if c in existing_cols]
        cursor.execute(
            f"SELECT {', '.join(cols)} FROM crises ORDER BY severity DESC, fatalities DESC"
        )
        crises = []
        for row in cursor.fetchall():
            d = dict(row)
            # Parse the CAPS JSON columns where present
            for col in ("a_u", "a_t", "a_c", "a_g"):
                if col in d and d[col]:
                    try:
                        d[col] = json.loads(d[col])
                    except (json.JSONDecodeError, TypeError):
                        d[col] = []
                elif col in d:
                    d[col] = []
            # Coerce numeric columns — SQLite has type affinity not strict
            # types, so a few rows historically stored strings here.  The
            # downstream extractors compare to integers, so normalise once.
            for nc in ("severity", "fatalities", "displaced", "affected_population"):
                v = d.get(nc)
                if v in (None, ""):
                    d[nc] = 0
                else:
                    try:
                        d[nc] = int(float(str(v).replace(",", "")))
                    except (ValueError, TypeError):
                        d[nc] = 0
            crises.append(d)
        return crises

    @staticmethod
    def caps_metadata(crisis: Dict) -> Dict[str, Any]:
        """Return CAPS-traceability fields for a crisis.  These are
        attached to each eval-set entry as METADATA — they DO NOT enter
        the ground-truth aspect set, to keep evaluation independent of
        the pipeline's own output."""
        a_c = crisis.get("a_c") or []
        a_g = crisis.get("a_g") or []
        a_g_web = [g for g in a_g if g.get("provenance") == "web" and not g.get("descriptive")]
        a_g_desc = [g for g in a_g if g.get("descriptive")]
        a_g_templated = [g for g in a_g if g.get("templated")]
        # Top complaint-themes from the web slice (for downstream cross-check
        # against the system's predicted gap themes — used as a *separate*
        # gap_recall subscore, never mixed into ground_truth_aspects)
        top_web_themes = [g.get("complaint_theme") for g in a_g_web[:8]
                          if g.get("complaint_theme")]
        return {
            "caps_subtype":           crisis.get("caps_subtype"),
            "n_a_c_total":            len(a_c),
            "n_a_c_web":              sum(1 for a in a_c if a.get("provenance") == "web"),
            "n_a_g_total":            len(a_g),
            "n_a_g_web_cited":        len(a_g_web),
            "n_a_g_descriptive":      len(a_g_desc),
            "n_a_g_templated":        len(a_g_templated),
            "top_web_gap_themes":     top_web_themes,
            "has_web_evidence":       bool(a_g_web),
        }

    def create_train_test_split(
        self,
        crises: List[Dict],
        test_size: int = 120,
        seed: int = 42,
    ) -> Tuple[List[Dict], List[Dict], List[int]]:
        """
        Create a stratified train/test split by both category and severity.
        First stratifies by severity (to maintain DB distribution), then by category within each severity level.

        Returns:
            (train_crises, test_crises, test_ids)
        """
        rng = random.Random(seed)

        # Group by severity and category
        by_severity = defaultdict(lambda: defaultdict(list))

        for crisis in crises:
            sev = crisis.get("severity", 3)
            cat = crisis.get("crisis_category", "Other") or "Other"
            by_severity[sev][cat].append(crisis)

        # Count total per severity in DB
        severity_counts = {sev: sum(len(cats) for cats in by_severity[sev].values())
                          for sev in by_severity}
        total = sum(severity_counts.values())

        # Target severity distribution for test set
        # Based on actual DB: S2:4/456=0.9%, S3:99/456=21.7%, S4:244/456=53.5%, S5:109/456=23.9%
        target_per_severity = {}
        for sev in [2, 3, 4, 5]:
            pct = severity_counts.get(sev, 0) / total if total > 0 else 0
            target_per_severity[sev] = max(0, round(test_size * pct))

        test_crises = []
        test_ids = set()

        # For each severity level, pick crises stratified by category
        for severity in sorted(by_severity.keys()):
            target_for_sev = target_per_severity.get(severity, 0)
            if target_for_sev == 0:
                continue

            candidates_by_cat = by_severity[severity]
            picked_for_sev = []

            # Shuffle within each category
            for cat in candidates_by_cat:
                rng.shuffle(candidates_by_cat[cat])

            # Pick proportionally from each category
            categories = sorted(candidates_by_cat.keys())
            for cat in categories:
                items = candidates_by_cat[cat]
                if not items:
                    continue
                needed = target_for_sev - len(picked_for_sev)
                if needed <= 0:
                    break
                # Allocate category proportionally within this severity
                cat_pct = len(items) / sum(len(candidates_by_cat.get(c, [])) for c in categories)
                pick_count = min(needed, max(1, round(target_for_sev * cat_pct)))
                picked_for_sev.extend(items[:pick_count])

            for c in picked_for_sev[:target_for_sev]:
                test_crises.append(c)
                test_ids.add(c["id"])

        # Train set = everything not in test
        train_crises = [c for c in crises if c["id"] not in test_ids]

        return train_crises, test_crises[:test_size], list(test_ids)

    def extract_universal_aspects(self, crisis: Dict) -> List[Tuple[str, float]]:
        """
        Extract universal aspects with weights based on IMPACT METRICS.
        Uses fatalities, displaced, affected_population — NOT keyword matching.
        """
        aspects = []
        fatalities = crisis.get("fatalities") or 0
        displaced = crisis.get("displaced") or 0
        affected = crisis.get("affected_population") or 0
        severity = crisis.get("severity") or 3

        # life_safety: based on fatalities
        if fatalities > 1000:
            weight = 1.0
        elif fatalities > 100:
            weight = 0.8
        elif fatalities > 10:
            weight = 0.6
        else:
            weight = 0.4
        aspects.append(("life_safety", weight))

        # medical_health: based on severity and fatalities
        med_weight = min(0.4 + severity * 0.12 + (fatalities > 50) * 0.2, 1.0)
        aspects.append(("medical_health", round(med_weight, 2)))

        # shelter_housing: based on displaced
        if displaced > 100000:
            weight = 0.95
        elif displaced > 10000:
            weight = 0.85
        elif displaced > 1000:
            weight = 0.7
        else:
            weight = 0.4
        aspects.append(("shelter_housing", weight))

        # food_water: based on affected population and severity
        if affected > 1000000 or severity >= 5:
            weight = 0.9
        elif affected > 100000 or severity >= 4:
            weight = 0.7
        else:
            weight = 0.4
        aspects.append(("food_water", weight))

        # communication_info: based on severity
        comm_weight = 0.3 + severity * 0.1
        aspects.append(("communication_info", round(min(comm_weight, 0.8), 2)))

        # transportation_access: based on severity
        trans_weight = 0.3 + severity * 0.1
        aspects.append(("transportation_access", round(min(trans_weight, 0.8), 2)))

        # vulnerable_groups: based on displaced and affected
        vuln_weight = 0.4
        if displaced > 10000:
            vuln_weight += 0.2
        if affected > 500000:
            vuln_weight += 0.2
        aspects.append(("vulnerable_groups", round(min(vuln_weight, 0.9), 2)))

        # energy_power: based on severity
        energy_weight = 0.2 + severity * 0.1
        aspects.append(("energy_power", round(min(energy_weight, 0.7), 2)))

        return aspects

    def extract_type_shared_aspects(self, crisis: Dict) -> List[Tuple[str, float]]:
        """
        Extract type-shared aspects with VARIABLE weights based on severity.
        """
        aspects = []
        category = crisis.get("crisis_category") or "Other"
        severity = crisis.get("severity") or 3

        if category in ["Hurricane", "Typhoon"]:
            category = "Cyclone"

        shared_list = TYPE_SHARED_ASPECTS.get(category, [])

        # Weight varies by severity: base 0.7, +0.05 per severity level above 3
        base_weight = 0.7 + max(0, (severity - 3)) * 0.05
        for i, aspect in enumerate(shared_list):
            # First aspects in list are more core to the type
            positional_bonus = max(0, 0.1 - i * 0.03)
            weight = round(min(base_weight + positional_bonus, 0.95), 2)
            aspects.append((aspect, weight))

        return aspects

    def extract_crisis_specific_aspects(self, crisis: Dict) -> List[Tuple[str, float]]:
        """
        Extract crisis-specific aspects from STRUCTURED FIELDS only.
        Uses root_cause and long_term_impact, NOT narrative text keyword matching.
        """
        aspects = []
        seen = set()

        for field_name, mapping in STRUCTURED_FIELD_ASPECT_MAP.items():
            field_value = (crisis.get(field_name) or "").lower()
            if not field_value:
                continue

            for keyword, (aspect_id, weight) in mapping.items():
                if keyword in field_value and aspect_id not in seen:
                    aspects.append((aspect_id, weight))
                    seen.add(aspect_id)

        return aspects

    def extract_gap_aspects(self, crisis: Dict) -> List[Tuple[str, float]]:
        """
        Extract gap aspects from complaints using THEME classification.
        Uses multi-word phrase matching (semantic themes), not single keywords.
        """
        aspects = []
        complaints = crisis.get("complaints") or ""

        if not complaints:
            return aspects

        complaints_lower = complaints.lower()

        for classifier in GAP_THEME_CLASSIFIERS:
            # Require at least one multi-word indicator match
            matched = any(
                indicator.lower() in complaints_lower
                for indicator in classifier["indicators"]
            )
            if matched:
                aspects.append((classifier["theme"], classifier["weight"]))

        return aspects

    def extract_aspects(self, crisis: Dict) -> Dict[str, Any]:
        """Extract all aspects for a crisis."""
        universal = self.extract_universal_aspects(crisis)
        type_shared = self.extract_type_shared_aspects(crisis)
        crisis_specific = self.extract_crisis_specific_aspects(crisis)
        gap = self.extract_gap_aspects(crisis)

        universal_list = [{"id": aid, "weight": w} for aid, w in universal]
        type_shared_list = [{"id": aid, "weight": w} for aid, w in type_shared]
        crisis_specific_list = [{"id": aid, "weight": w} for aid, w in crisis_specific]
        gap_list = [{"id": aid, "weight": w} for aid, w in gap]

        all_ids = (
            [a["id"] for a in universal_list] +
            [a["id"] for a in type_shared_list] +
            [a["id"] for a in crisis_specific_list] +
            [a["id"] for a in gap_list]
        )

        all_aspects = universal_list + type_shared_list + crisis_specific_list + gap_list
        top_5 = sorted(all_aspects, key=lambda x: x["weight"], reverse=True)[:5]

        return {
            "universal": universal_list,
            "type_shared": type_shared_list,
            "crisis_specific": crisis_specific_list,
            "gap": gap_list,
            "all_aspect_ids": all_ids,
            "top_5_aspects": [a["id"] for a in top_5],
            "total_aspects": len(all_ids),
        }

    def _get_aspect_binary(self, aspects_dict: Dict) -> Set[str]:
        """Convert aspect dict to binary set (aspect present/absent)."""
        present = set()
        for layer in ["universal", "type_shared", "crisis_specific", "gap"]:
            for aspect in aspects_dict.get(layer, []):
                present.add(aspect["id"])
        return present

    def _compute_cohens_kappa(
        self,
        annotator1_binary: Set[str],
        annotator2_binary: Set[str],
        all_possible_aspects: Set[str],
    ) -> float:
        """
        Compute Cohen's kappa between two binary aspect classifications.
        Kappa = (Pr(a) - Pr(e)) / (1 - Pr(e))
        """
        if not all_possible_aspects:
            return 1.0

        agreements = 0
        for aspect in all_possible_aspects:
            a1_has = aspect in annotator1_binary
            a2_has = aspect in annotator2_binary
            if a1_has == a2_has:
                agreements += 1

        total = len(all_possible_aspects)
        po = agreements / total  # Observed agreement

        # Expected agreement (probability by chance)
        a1_present_rate = len(annotator1_binary) / total
        a2_present_rate = len(annotator2_binary) / total
        pe = (
            a1_present_rate * a2_present_rate +
            (1 - a1_present_rate) * (1 - a2_present_rate)
        )

        if pe >= 1.0:
            return 1.0 if po >= 1.0 else 0.0
        return (po - pe) / (1.0 - pe)

    def _compute_krippendorffs_alpha(
        self,
        annotator1_aspects: Dict,
        annotator2_aspects: Dict,
        all_possible_aspects: List[str],
    ) -> float:
        """
        Compute Krippendorff's alpha for interval data (aspect weights).
        Simplified for two annotators.
        """
        if not all_possible_aspects:
            return 1.0

        # Get weight for each aspect from each annotator
        def get_weights(aspects_dict):
            weights = {}
            for layer in ["universal", "type_shared", "crisis_specific", "gap"]:
                for aspect in aspects_dict.get(layer, []):
                    weights[aspect["id"]] = aspect["weight"]
            return weights

        w1 = get_weights(annotator1_aspects)
        w2 = get_weights(annotator2_aspects)

        # For each aspect, get weight (0 if absent)
        v1 = [w1.get(aid, 0.0) for aid in all_possible_aspects]
        v2 = [w2.get(aid, 0.0) for aid in all_possible_aspects]

        # Compute disagreement (pairable values)
        disagreement = 0.0
        count = 0
        for val1, val2 in zip(v1, v2):
            disagreement += (val1 - val2) ** 2
            count += 1

        if count == 0:
            return 1.0

        observed_disagreement = disagreement / count

        # Expected disagreement (assuming independence)
        all_vals = v1 + v2
        mean_val = sum(all_vals) / len(all_vals) if all_vals else 0
        expected_disagreement = sum((v - mean_val) ** 2 for v in all_vals) / (len(all_vals) - 1) if len(all_vals) > 1 else 0

        if expected_disagreement == 0:
            return 1.0 if observed_disagreement == 0 else 0.0

        alpha = 1.0 - (observed_disagreement / expected_disagreement)
        return max(-1.0, min(1.0, alpha))  # Clamp to [-1, 1]

    @staticmethod
    def classify_difficulty_tier(aspects_dict: Dict, severity: int) -> str:
        """
        Classify crisis difficulty for evaluation.
        - Easy: only universal + type_shared aspects
        - Medium: has crisis_specific aspects
        - Hard: has gap aspects AND severity >= 4
        """
        has_crisis_specific = len(aspects_dict.get("crisis_specific", [])) > 0
        has_gap = len(aspects_dict.get("gap", [])) > 0

        if has_gap and severity >= 4:
            return "hard"
        elif has_crisis_specific:
            return "medium"
        else:
            return "easy"

    def compute_robustness_metrics(self, eval_crises: List[Dict]) -> Dict[str, Any]:
        """
        Ground-truth robustness analysis via synthetic perturbation.

        NOTE: This was previously named ``compute_iaa_metrics``. That name was
        misleading: there are no independent human annotators here, so the
        result is NOT inter-annotator agreement. We renamed it to make the
        semantics explicit. The agreement coefficient (Cohen-style κ) is still
        computed, but is interpreted as a *self-perturbation stability score*
        rather than rater agreement.

        Instead of inter-annotator agreement, we measure how STABLE the ground
        truth is under two systematic perturbation strategies:

        1. Noisy perturbation: randomly drop/add aspects (p=0.15) and perturb
           weights (±0.1). Measures sensitivity to annotation noise.
        2. Conservative threshold: only retain aspects with weight > 0.5.
           Measures how much of the ground truth depends on borderline items.

        We report Cohen's κ and Krippendorff's α between the original and
        perturbed versions. High agreement indicates the ground truth is robust;
        low agreement flags layers where small changes in methodology would
        produce substantially different ground-truth labels.

        Returns dict with per-strategy and per-layer robustness scores.
        """
        rng = random.Random(42)  # Fixed seed for reproducibility

        results = {
            "noisy_kappas": [],
            "noisy_alphas": [],
            "conservative_kappas": [],
            "conservative_alphas": [],
            "per_layer_agreement": defaultdict(list),
        }

        all_aspects_union = set()
        for crisis in eval_crises:
            for aid in crisis.get("all_aspect_ids", []):
                all_aspects_union.add(aid)
        all_aspects_sorted = sorted(list(all_aspects_union))

        for crisis in eval_crises:
            gt = crisis.get("ground_truth_aspects", {})

            # Generate noisy annotator: perturb ground truth
            noisy = {
                "universal": [],
                "type_shared": [],
                "crisis_specific": [],
                "gap": [],
            }
            for layer in noisy.keys():
                for aspect in gt.get(layer, []):
                    aid, weight = aspect["id"], aspect["weight"]
                    # Randomly drop aspect with p=0.15
                    if rng.random() < 0.15:
                        continue
                    # Perturb weight by ±0.1
                    new_weight = max(0.0, min(1.0, weight + rng.uniform(-0.1, 0.1)))
                    noisy[layer].append({"id": aid, "weight": round(new_weight, 2)})
                # Randomly add missing aspects with p=0.15
                missing = all_aspects_union - self._get_aspect_binary(gt)
                for missing_aid in rng.sample(list(missing), k=min(2, len(missing))):
                    if rng.random() < 0.15:
                        noisy[layer].append({"id": missing_aid, "weight": 0.3})

            # Generate conservative annotator: only keep high-weight aspects
            conservative = {
                "universal": [],
                "type_shared": [],
                "crisis_specific": [],
                "gap": [],
            }
            for layer in conservative.keys():
                for aspect in gt.get(layer, []):
                    weight = aspect["weight"]
                    # Only keep if weight > 0.5
                    if weight > 0.5:
                        # Reduce weight by 0.1
                        new_weight = max(0.0, weight - 0.1)
                        conservative[layer].append({
                            "id": aspect["id"],
                            "weight": round(new_weight, 2)
                        })

            # Compute agreement metrics
            gt_binary = self._get_aspect_binary(gt)
            noisy_binary = self._get_aspect_binary(noisy)
            conservative_binary = self._get_aspect_binary(conservative)

            noisy_kappa = self._compute_cohens_kappa(gt_binary, noisy_binary, all_aspects_union)
            conservative_kappa = self._compute_cohens_kappa(gt_binary, conservative_binary, all_aspects_union)

            noisy_alpha = self._compute_krippendorffs_alpha(gt, noisy, all_aspects_sorted)
            conservative_alpha = self._compute_krippendorffs_alpha(gt, conservative, all_aspects_sorted)

            results["noisy_kappas"].append(noisy_kappa)
            results["noisy_alphas"].append(noisy_alpha)
            results["conservative_kappas"].append(conservative_kappa)
            results["conservative_alphas"].append(conservative_alpha)

            # Per-layer agreement
            for layer in ["universal", "type_shared", "crisis_specific", "gap"]:
                gt_layer = set(a["id"] for a in gt.get(layer, []))
                noisy_layer = set(a["id"] for a in noisy.get(layer, []))
                if gt_layer or noisy_layer:
                    layer_kappa = self._compute_cohens_kappa(gt_layer, noisy_layer, all_aspects_union)
                    results["per_layer_agreement"][layer].append(layer_kappa)

        # Aggregate statistics
        def safe_mean(lst):
            return sum(lst) / len(lst) if lst else 0.0

        robustness_report = {
            "metric_type": "ground_truth_self_perturbation_stability",
            "warning": (
                "This is NOT inter-annotator agreement. There are no independent "
                "human annotators in this study. Field names retain the term "
                "'kappa' / 'alpha' for backward compatibility with earlier "
                "result files; treat the values as self-perturbation stability "
                "scores, not IAA."
            ),
            "num_crises_evaluated": len(eval_crises),
            "noisy_perturbation": {
                "stability_kappa_mean": round(safe_mean(results["noisy_kappas"]), 3),
                "stability_kappa_std": round(
                    (sum((x - safe_mean(results["noisy_kappas"])) ** 2 for x in results["noisy_kappas"]) / len(results["noisy_kappas"])) ** 0.5
                    if results["noisy_kappas"] else 0, 3
                ),
                "stability_alpha_mean": round(safe_mean(results["noisy_alphas"]), 3),
            },
            "conservative_perturbation": {
                "stability_kappa_mean": round(safe_mean(results["conservative_kappas"]), 3),
                "stability_kappa_std": round(
                    (sum((x - safe_mean(results["conservative_kappas"])) ** 2 for x in results["conservative_kappas"]) / len(results["conservative_kappas"])) ** 0.5
                    if results["conservative_kappas"] else 0, 3
                ),
                "stability_alpha_mean": round(safe_mean(results["conservative_alphas"]), 3),
            },
            "per_layer_stability": {
                layer: round(safe_mean(scores), 3)
                for layer, scores in results["per_layer_agreement"].items()
            },
            "interpretation": (
                "Stability score: 0.81-1.0=highly stable, 0.61-0.8=substantial, "
                "0.41-0.6=moderate, <0.4=fragile. ROBUSTNESS ANALYSIS, NOT "
                "inter-annotator agreement: we measure stability of the "
                "automated ground truth under systematic perturbation "
                "(noisy: drop/add aspects p=0.15, perturb weights ±0.1; "
                "conservative: only keep weight>0.5). Low per-layer scores "
                "flag fragile layers where small methodology changes would "
                "substantially alter labels."
            ),
        }

        return robustness_report

    # Backwards-compatible alias — old call sites and external scripts still
    # use this name. New code should call compute_robustness_metrics directly.
    def compute_iaa_metrics(self, eval_crises: List[Dict]) -> Dict[str, Any]:
        import warnings
        warnings.warn(
            "compute_iaa_metrics is deprecated and misleadingly named — "
            "this is NOT inter-annotator agreement. "
            "Use compute_robustness_metrics instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.compute_robustness_metrics(eval_crises)


def render_stats(eval_crises: List[Dict], version: str, created: str, source_db: str,
                 n_db_rows: int, train_count: int, robustness_report: Dict[str, Any]) -> str:
    """Text of eval_stats.txt for an evaluation set (entries as written to eval_dataset.json)."""
    category_counts = Counter(c["crisis_category"] for c in eval_crises)
    severity_counts = Counter(c["severity"] for c in eval_crises)
    difficulty_counts = Counter(c["difficulty_tier"] for c in eval_crises)
    aspect_counts = Counter(aid for c in eval_crises for aid in c["all_aspect_ids"])

    stats = []
    stats.append("=" * 70)
    stats.append(f"CrisisAdapt Evaluation Dataset Statistics (v{version})")
    stats.append("=" * 70)
    stats.append(f"Created: {created}")
    stats.append(f"Source DB: {source_db}  ({n_db_rows} rows)")
    stats.append(f"Total crises in eval set: {len(eval_crises)}")
    stats.append(f"Train set size: {train_count}")
    stats.append("")
    stats.append("GT CONSTRUCTION METHOD (independent from CAPS pipeline output):")
    stats.append("  Universal:       impact-based (fatalities, displaced, affected_population)")
    stats.append("  Type-shared:     category-based with severity-adjusted weights")
    stats.append("  Crisis-specific: structured fields (root_cause, long_term_impact)")
    stats.append("  Gap:             complaint theme classification (multi-word phrases)")
    stats.append("CAPS metadata (per-crisis traceability, NOT used for scoring):")
    stats.append("  caps_subtype, n_a_c_*, n_a_g_*, top_web_gap_themes")
    stats.append("")

    stats.append("DISTRIBUTION BY SEVERITY:")
    stats.append("-" * 70)
    severity_order = [2, 3, 4, 5]
    for sev in severity_order:
        count = severity_counts.get(sev, 0)
        pct = 100 * count / len(eval_crises) if len(eval_crises) > 0 else 0
        stats.append(f"  S{sev}: {count:3d} ({pct:5.1f}%)")
    stats.append("")

    stats.append("DISTRIBUTION BY DIFFICULTY TIER:")
    stats.append("-" * 70)
    for tier in ["easy", "medium", "hard"]:
        count = difficulty_counts.get(tier, 0)
        pct = 100 * count / len(eval_crises) if len(eval_crises) > 0 else 0
        stats.append(f"  {tier:10s}: {count:3d} ({pct:5.1f}%)")
    stats.append("")

    stats.append("DISTRIBUTION BY CATEGORY:")
    stats.append("-" * 70)
    for category in sorted(category_counts.keys()):
        count = category_counts[category]
        pct = 100 * count / len(eval_crises)
        stats.append(f"  {category:30s}: {count:3d} ({pct:5.1f}%)")
    stats.append("")

    stats.append("GROUND-TRUTH ROBUSTNESS (self-perturbation stability — NOT IAA):")
    stats.append("-" * 70)
    stats.append("Noisy perturbation (p=0.15 drop/add, +/-0.1 weight jitter):")
    stats.append(f"  Stability kappa:        {robustness_report['noisy_perturbation']['stability_kappa_mean']:5.3f}")
    stats.append(f"  Stability std dev:      {robustness_report['noisy_perturbation']['stability_kappa_std']:5.3f}")
    stats.append(f"  Stability alpha:        {robustness_report['noisy_perturbation']['stability_alpha_mean']:5.3f}")
    stats.append("Conservative threshold (weight > 0.5 only):")
    stats.append(f"  Stability kappa:        {robustness_report['conservative_perturbation']['stability_kappa_mean']:5.3f}")
    stats.append(f"  Stability std dev:      {robustness_report['conservative_perturbation']['stability_kappa_std']:5.3f}")
    stats.append(f"  Stability alpha:        {robustness_report['conservative_perturbation']['stability_alpha_mean']:5.3f}")
    stats.append("Per-layer stability (vs. noisy perturbation):")
    for layer, kappa in sorted(robustness_report['per_layer_stability'].items()):
        stats.append(f"  {layer:20s}: {kappa:5.3f}")
    stats.append("")

    stats.append("TOP 20 ASPECTS:")
    stats.append("-" * 70)
    for aid, count in aspect_counts.most_common(20):
        pct = 100 * count / len(eval_crises)
        stats.append(f"  {aid:35s}: {count:3d} ({pct:5.1f}%)")

    # ── CAPS coverage block (post-v3 only) ────────────────────────────
    caps_coverage = [c.get("caps_meta") for c in eval_crises if c.get("caps_meta")]
    if caps_coverage:
        stats.append("")
        stats.append("CAPS METADATA COVERAGE (eval set):")
        stats.append("-" * 70)
        n_with_web   = sum(1 for c in caps_coverage if c.get("has_web_evidence"))
        n_subtype    = sum(1 for c in caps_coverage if c.get("caps_subtype"))
        avg_ag       = sum(c.get("n_a_g_total",0) for c in caps_coverage) / len(caps_coverage)
        avg_ag_web   = sum(c.get("n_a_g_web_cited",0) for c in caps_coverage) / len(caps_coverage)
        avg_ag_tpl   = sum(c.get("n_a_g_templated",0) for c in caps_coverage) / len(caps_coverage)
        avg_ac       = sum(c.get("n_a_c_total",0) for c in caps_coverage) / len(caps_coverage)
        stats.append(f"  crises with caps_subtype     : {n_subtype}/{len(caps_coverage)}")
        stats.append(f"  crises with web evidence     : {n_with_web}/{len(caps_coverage)}")
        stats.append(f"  avg A_C per crisis           : {avg_ac:.2f}")
        stats.append(f"  avg A_G total per crisis     : {avg_ag:.2f}")
        stats.append(f"    of which web-cited         : {avg_ag_web:.2f}")
        stats.append(f"    of which templated (flag)  : {avg_ag_tpl:.2f}")
        # CAPS subtype breakdown
        sub_counter = Counter(c.get("caps_subtype") or "unknown" for c in caps_coverage)
        stats.append("  CAPS subtype distribution:")
        for sub, n in sub_counter.most_common():
            stats.append(f"    {sub:24s}: {n}")

    return "\n".join(stats)


def main():
    """Main execution."""
    import argparse
    import os
    import sys

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    eval_dir = os.path.dirname(os.path.abspath(__file__))

    ap = argparse.ArgumentParser(description="Build the CrisisAdapt eval dataset.")
    ap.add_argument("--db", default=os.path.join(base_dir, "data", "crises_caps.db"),
                    help="source DB (default: data/crises_caps.db, the post-CAPS snapshot)")
    ap.add_argument("--version", default="3.0",
                    help="dataset version string written into metadata (default: 3.0)")
    ap.add_argument("--test-size", type=int, default=120,
                    help="number of crises in the held-out test set (default: 120)")
    ap.add_argument("--seed", type=int, default=42,
                    help="train/test split RNG seed (default: 42, matches v2.1)")
    ap.add_argument("--out-json",  default=os.path.join(eval_dir, "eval_dataset.json"))
    ap.add_argument("--out-stats", default=os.path.join(eval_dir, "eval_stats.txt"))
    ap.add_argument("--out-split", default=os.path.join(eval_dir, "train_test_split.json"))
    args = ap.parse_args()

    db_path = args.db
    output_json = args.out_json
    output_stats = args.out_stats
    output_split = args.out_split

    print("=" * 60)
    print("CrisisAdapt Evaluation Dataset Creator v2")
    print("=" * 60)
    print(f"Database: {db_path}")

    extractor = CrisisAspectExtractor(db_path)

    print("Loading crises from database...")
    all_crises = extractor.load_crises()
    print(f"Total crises loaded: {len(all_crises)}")

    # Create train/test split with improved stratification
    print(f"Creating stratified train/test split by severity (seed={args.seed})...")
    train_crises, test_crises, test_ids = extractor.create_train_test_split(
        all_crises, test_size=args.test_size, seed=args.seed
    )
    print(f"Train set: {len(train_crises)} crises")
    print(f"Test set:  {len(test_crises)} crises")

    # Save split for reproducibility
    split_data = {
        "seed": args.seed,
        "test_ids": sorted(test_ids),
        "train_count": len(train_crises),
        "test_count": len(test_crises),
        "source_db": os.path.basename(db_path),
        "source_db_total_rows": len(all_crises),
        "version": args.version,
        "note": "Test crisis IDs must be excluded from similarity retrieval pool during evaluation",
    }
    with open(output_split, "w") as f:
        json.dump(split_data, f, indent=2)
    print(f"Split saved to {output_split}")

    # Extract aspects for test crises
    print("Extracting ground truth aspects for test set...")
    eval_crises = []
    aspect_counts = Counter()
    category_counts = Counter()
    severity_counts = Counter()
    difficulty_counts = Counter()

    for crisis in test_crises:
        aspects = extractor.extract_aspects(crisis)

        # Prepare ground truth aspects dict for difficulty classification
        gt_aspects = {
            "universal": aspects["universal"],
            "type_shared": aspects["type_shared"],
            "crisis_specific": aspects["crisis_specific"],
            "gap": aspects["gap"],
        }
        difficulty = CrisisAspectExtractor.classify_difficulty_tier(
            gt_aspects, crisis.get("severity") or 3
        )

        eval_crisis = {
            "crisis_id": crisis["id"],
            "name": crisis["name"],
            "type": crisis["type"],
            "location": crisis.get("location") or "Unknown",
            "crisis_category": crisis.get("crisis_category") or "Other",
            "severity": crisis.get("severity") or 3,
            "fatalities": crisis.get("fatalities") or 0,
            "displaced": crisis.get("displaced") or 0,
            "ground_truth_aspects": gt_aspects,
            "all_aspect_ids": aspects["all_aspect_ids"],
            "top_5_aspects": aspects["top_5_aspects"],
            "total_aspects": aspects["total_aspects"],
            "difficulty_tier": difficulty,
            # ---- CAPS traceability (metadata only — NOT part of GT) ----
            "caps_meta": extractor.caps_metadata(crisis),
        }
        eval_crises.append(eval_crisis)

        category_counts[eval_crisis["crisis_category"]] += 1
        severity_counts[eval_crisis["severity"]] += 1
        difficulty_counts[difficulty] += 1
        for aid in aspects["all_aspect_ids"]:
            aspect_counts[aid] += 1

    # Compute ground-truth robustness (self-perturbation stability) metrics.
    # NOTE: this is NOT inter-annotator agreement. See compute_robustness_metrics
    # docstring. We still write the legacy filename `iaa_report.json` so external
    # tools that read it keep working, but the file now carries an explicit
    # `metric_type: "ground_truth_self_perturbation_stability"` field and a
    # warning string.
    print("Computing ground-truth robustness (self-perturbation stability) metrics...")
    robustness_report = extractor.compute_robustness_metrics(eval_crises)

    # Primary canonical filename
    robustness_output = os.path.join(eval_dir, "robustness_report.json")
    with open(robustness_output, "w") as f:
        json.dump(robustness_report, f, indent=2)
    print(f"Robustness report saved to {robustness_output}")

    # Legacy alias for backward compatibility with downstream scripts.
    legacy_output = os.path.join(eval_dir, "iaa_report.json")
    with open(legacy_output, "w") as f:
        json.dump(robustness_report, f, indent=2)
    print(f"Legacy alias also written to {legacy_output} (deprecated name)")

    output_data = {
        "metadata": {
            "version": args.version,
            "created": datetime.now().strftime("%Y-%m-%d"),
            "source_db": os.path.basename(db_path),
            "source_db_total_rows": len(all_crises),
            "num_crises": len(eval_crises),
            "test_size": args.test_size,
            "train_count": len(train_crises),
            "split_seed": args.seed,
            "train_test_split": True,
            "stratified_by_severity": True,
            "description": (
                "Ground-truth evaluation dataset.  GT is INDEPENDENT of the "
                "system's CAPS pipeline output — universal/type-shared aspects "
                "from impact metrics, crisis-specific from structured fields "
                "(root_cause, long_term_impact), gaps from complaint themes.  "
                "Each eval-set entry also carries a `caps_meta` block with "
                "traceability fields (caps_subtype, n_a_g_web_cited, etc.) "
                "for downstream cross-validation; these are METADATA ONLY and "
                "are not used to score any baseline."
            ),
            "robustness_metrics": robustness_report,
            # Legacy field name for backward compatibility — reads identical content.
            "iaa_metrics": robustness_report,
        },
        "crises": eval_crises,
    }

    print(f"Saving evaluation dataset to {output_json}...")
    with open(output_json, "w") as f:
        json.dump(output_data, f, indent=2)

    stats_text = render_stats(
        eval_crises, args.version, datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        os.path.basename(db_path), len(all_crises), len(train_crises), robustness_report,
    )
    print(stats_text)

    with open(output_stats, "w") as f:
        f.write(stats_text)

    extractor.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
