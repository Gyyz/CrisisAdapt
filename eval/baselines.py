"""
CrisisAdapt Baseline Implementations (v3)
==========================================
Five baseline systems for comparison, including two LLM-based baselines
(zero-shot and chain-of-thought) that test whether the CrisisAdapt pipeline
architecture adds value beyond raw LLM capability.

Changes from v2:
- Added ZeroShotLLMBaseline: single-prompt aspect prediction
- Added ChainOfThoughtLLMBaseline: structured reasoning with self-critique
- All baselines support exclude_ids for train/test split
"""

import json
import re
import sys
import os
import math
import logging
from typing import Dict, Any, List, Tuple
from collections import Counter
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.crisis_db import db
from core.similarity import SimilarityFinder
from core.llm_client import LLMClient

# Temperature of every model baseline. It equals the pipeline stages' 0.3, so
# that decoding temperature does not differ between the compared systems
# (the reviewed version used 0.7 for the baselines).
BASELINE_TEMPERATURE = float(os.environ.get("BASELINE_TEMPERATURE", "0.3"))

logger = logging.getLogger(__name__)

# ── Canonical aspect vocabulary used by ground truth ──────────────────
# These IDs are the labels the ground-truth construction emits. We use
# them as the *target vocabulary* when aligning free-form LLM-baseline
# outputs back to GT. We DO NOT show this list to the LLM baselines —
# doing so was the prompt leakage flagged in an internal review: it
# unfairly hands the baselines the GT vocabulary. The LLM baselines now
# generate free-form aspect names and we align them post-hoc, the same
# treatment that CrisisAdapt itself receives via its taxonomy.
VALID_ASPECT_IDS = {
    # Universal (8)
    "life_safety", "medical_health", "shelter_housing", "food_water",
    "communication_info", "transportation_access", "vulnerable_groups", "energy_power",
    # Type-shared
    "structural_collapse", "aftershock_risk", "infrastructure_damage", "ground_instability",
    "water_contamination", "drainage_failure", "crop_damage", "waterborne_disease",
    "wind_damage", "storm_surge", "coastal_erosion", "power_grid_failure",
    "infection_control", "quarantine_measures", "vaccine_distribution",
    "healthcare_capacity", "contact_tracing",
    "air_quality", "evacuation_routes", "wildlife_habitat", "ember_spread",
    "ashfall_management", "lahar_risk", "air_travel_disruption", "gas_emission",
    "chemical_contamination", "environmental_cleanup", "worker_safety", "legal_liability",
    "water_rationing", "agricultural_impact", "livestock_management", "desertification",
    "heat_stroke_prevention", "cooling_centers", "grid_overload", "outdoor_worker_safety",
    "downstream_flooding", "infrastructure_loss", "emergency_evacuation", "water_supply_disruption",
    # Crisis-specific
    "nuclear_contamination", "tsunami_response", "landslide_risk",
    "environmental_contamination", "dam_infrastructure", "oil_spill_response",
    "zoonotic_transmission",
    "mental_health_support", "economic_recovery", "mass_displacement",
    "education_disruption", "environmental_degradation", "social_stigma",
    # Gap
    "response_timeliness", "resource_equity", "information_transparency",
    "inter_agency_coordination", "psychological_support_gap",
}


class StaticFEMA7Baseline:
    """
    Baseline 1: Always predicts the same 7 FEMA aspects for every crisis.
    No crisis-specific adaptation whatsoever.
    """

    def __init__(self):
        self.fema_aspects = {
            "life_safety": 0.5,
            "food_water": 0.5,
            "shelter_housing": 0.5,
            "medical_health": 0.5,
            "energy_power": 0.5,
            "communication_info": 0.5,
            "transportation_access": 0.5,
        }

    def predict(self, crisis_info: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "predicted_aspects": list(self.fema_aspects.keys()),
            "predicted_weights": self.fema_aspects.copy(),
            "predicted_layers": {
                "universal": list(self.fema_aspects.keys()),
                "type_shared": [],
                "crisis_specific": [],
                "gap": [],
            }
        }


class TFIDFRetrievalBaseline:
    """
    Baseline 2: Retrieves similar historical crises, learns aspect mappings
    from their prepared_items using frequency-based category inference.

    This version does NOT use a hand-curated keyword_to_aspect dictionary.
    Instead, it maps prepared_items to broad FEMA-style categories using
    a simple heuristic: item text is matched against category descriptions.
    """

    # Broad category descriptions (for soft matching, not exact keywords)
    CATEGORY_DESCRIPTIONS = {
        "life_safety": ["rescue", "safety", "evacuation", "detection", "search"],
        "shelter_housing": ["tent", "shelter", "blanket", "housing", "tarp", "sleeping"],
        "food_water": ["food", "water", "nutrition", "rice", "bread", "meal"],
        "medical_health": ["medical", "medicine", "first aid", "vaccine", "hospital", "health"],
        "energy_power": ["generator", "battery", "fuel", "solar", "power", "light"],
        "communication_info": ["radio", "phone", "satellite", "communication", "signal"],
        "transportation_access": ["vehicle", "truck", "helicopter", "ambulance", "boat", "transport"],
    }

    def __init__(self, exclude_ids: set = None):
        self.similarity_finder = SimilarityFinder(
            years_back=10, max_results=5, exclude_ids=exclude_ids or set(),
            reference_date="2026-08-25",  # date of the first reported run; keeps the window fixed
        )

    def _categorize_item(self, item_text: str) -> str:
        """Categorize a supply item into an aspect using soft matching."""
        item_lower = item_text.lower()
        best_cat = None
        best_score = 0

        for category, descriptors in self.CATEGORY_DESCRIPTIONS.items():
            score = sum(1 for d in descriptors if d in item_lower)
            if score > best_score:
                best_score = score
                best_cat = category

        return best_cat

    def predict(self, crisis_info: Dict[str, Any]) -> Dict[str, Any]:
        similar_crises = self.similarity_finder.find_similar_crises(crisis_info)

        if not similar_crises:
            return {
                "predicted_aspects": ["life_safety", "food_water", "shelter_housing", "medical_health"],
                "predicted_weights": {
                    "life_safety": 0.7, "food_water": 0.6,
                    "shelter_housing": 0.6, "medical_health": 0.6,
                },
                "predicted_layers": {
                    "universal": ["life_safety", "food_water", "shelter_housing", "medical_health"],
                    "type_shared": [], "crisis_specific": [], "gap": [],
                }
            }

        aspect_counts = Counter()

        for similar_crisis in similar_crises:
            prepared_items = similar_crisis.get("prepared_items", [])
            if isinstance(prepared_items, str):
                try:
                    prepared_items = json.loads(prepared_items)
                except (json.JSONDecodeError, ValueError):
                    prepared_items = []

            if isinstance(prepared_items, dict):
                # Flatten dict values
                flat_items = []
                for v in prepared_items.values():
                    if isinstance(v, list):
                        flat_items.extend(v)
                    elif isinstance(v, str):
                        flat_items.append(v)
                prepared_items = flat_items

            if not isinstance(prepared_items, list):
                prepared_items = []

            for item in prepared_items:
                category = self._categorize_item(str(item))
                if category:
                    aspect_counts[category] += 1

        # Normalize
        num_similar = len(similar_crises)
        aspect_weights = {
            aid: min(count / num_similar, 1.0)
            for aid, count in aspect_counts.items()
        }

        # Ensure minimum universal coverage
        for aspect in ["life_safety", "food_water", "shelter_housing", "medical_health"]:
            if aspect not in aspect_weights:
                aspect_weights[aspect] = 0.5

        return {
            "predicted_aspects": list(aspect_weights.keys()),
            "predicted_weights": aspect_weights,
            "predicted_layers": {
                "universal": [a for a in aspect_weights if a in self.CATEGORY_DESCRIPTIONS],
                "type_shared": [],
                "crisis_specific": [],
                "gap": [],
            }
        }


class KeywordRuleBaseline:
    """
    Baseline 3: Keyword matching on crisis TYPE and NAME (not narrative text).
    Uses its OWN keyword dictionary that is NOT shared with ground truth rules.

    Key difference from v1: Only scans crisis_name + crisis_type + location,
    NOT the detailed narrative or root_cause/long_term_impact fields that
    the ground truth uses.
    """

    def __init__(self):
        # Type-based aspect mapping (independent from GT extraction)
        self.type_to_aspects = {
            "earthquake": {
                "structural_collapse": 0.95,
                "aftershock_risk": 0.85,
                "infrastructure_damage": 0.8,
            },
            "flood": {
                "water_contamination": 0.9,
                "waterborne_disease": 0.8,
                "crop_damage": 0.7,
            },
            "typhoon": {
                "wind_damage": 0.9,
                "storm_surge": 0.85,
                "power_grid_failure": 0.8,
            },
            "hurricane": {
                "wind_damage": 0.9,
                "storm_surge": 0.85,
                "coastal_erosion": 0.75,
            },
            "cyclone": {
                "wind_damage": 0.9,
                "storm_surge": 0.85,
                "power_grid_failure": 0.8,
            },
            "epidemic": {
                "infection_control": 0.95,
                "quarantine_measures": 0.85,
                "healthcare_capacity": 0.8,
            },
            "pandemic": {
                "infection_control": 0.95,
                "vaccine_distribution": 0.9,
                "quarantine_measures": 0.85,
            },
            "wildfire": {
                "air_quality": 0.9,
                "evacuation_routes": 0.85,
                "wildlife_habitat": 0.6,
            },
            "volcanic": {
                "ashfall_management": 0.9,
                "gas_emission": 0.8,
                "lahar_risk": 0.75,
            },
            "drought": {
                "water_rationing": 0.9,
                "agricultural_impact": 0.85,
                "livestock_management": 0.7,
            },
        }

        # Universal aspects (always predicted)
        self.universal_aspects = {
            "life_safety": 0.7,
            "medical_health": 0.6,
            "shelter_housing": 0.6,
            "food_water": 0.6,
        }

    def predict(self, crisis_info: Dict[str, Any]) -> Dict[str, Any]:
        crisis_name = (crisis_info.get("name") or "").lower()
        crisis_type = (crisis_info.get("type") or "").lower()
        category = (crisis_info.get("crisis_category") or "").lower()

        # Combine type and name for type detection
        type_text = f"{crisis_name} {crisis_type} {category}"

        # Find matching type
        predicted = dict(self.universal_aspects)
        type_shared = []

        for type_key, aspects in self.type_to_aspects.items():
            if type_key in type_text:
                for aspect_id, weight in aspects.items():
                    if aspect_id not in predicted:
                        predicted[aspect_id] = weight
                        type_shared.append(aspect_id)
                break  # Only match first type

        universal = [a for a in predicted if a in self.universal_aspects]

        return {
            "predicted_aspects": list(predicted.keys()),
            "predicted_weights": predicted,
            "predicted_layers": {
                "universal": universal,
                "type_shared": type_shared,
                "crisis_specific": [],
                "gap": [],
            }
        }


# ── Helper for LLM baselines ─────────────────────────────────────────

_NAME_KEYS = ("name", "id", "aspect", "title", "label")
_CHILD_KEYS = ("aspects", "items", "sub_aspects", "subaspects", "children", "needs", "elements")
_LAYER_KEYS = {"universal", "type_shared", "crisis_specific", "gap", "type-shared", "crisis-specific", "gaps"}
_TRAILING_COMMA = re.compile(r",\s*([\]}])")


def _json_values(text: str) -> List[Tuple[int, Any]]:
    """Every top-level JSON object or array that can be decoded from ``text``,
    with its start offset. Spans inside an earlier decoded value are skipped."""
    decoder = json.JSONDecoder()
    found, pos, n = [], 0, len(text)
    while pos < n:
        m = re.compile(r"[\[{]").search(text, pos)
        if not m:
            break
        start = m.start()
        try:
            value, end = decoder.raw_decode(text, start)
        except (json.JSONDecodeError, RecursionError):
            pos = start + 1
            continue
        found.append((start, value))
        pos = end
    return found


def _items_from(value: Any, layer_hint: str = "") -> List[Dict[str, Any]]:
    """Aspect entries in a decoded JSON value. Group entries that carry a nested
    list of aspects are replaced by their children; bare strings become names."""
    out: List[Dict[str, Any]] = []
    if isinstance(value, dict):
        if isinstance(value.get("aspects"), list):
            return _items_from(value["aspects"], layer_hint)
        layered = {k: v for k, v in value.items() if isinstance(k, str) and k.lower() in _LAYER_KEYS and isinstance(v, list)}
        if layered:
            for k, v in layered.items():
                out.extend(_items_from(v, k.lower().replace("-", "_").rstrip("s") if k.lower() == "gaps" else k.lower().replace("-", "_")))
            return out
        return out
    if not isinstance(value, list):
        return out
    for item in value:
        if isinstance(item, str):
            if item.strip():
                out.append({"name": item.strip(), **({"layer": layer_hint} if layer_hint else {})})
            continue
        if not isinstance(item, dict):
            continue
        children = next((item[k] for k in _CHILD_KEYS if isinstance(item.get(k), list) and item[k]), None)
        if children is not None:
            hint = item.get("layer") if isinstance(item.get("layer"), str) else layer_hint
            out.extend(_items_from(children, hint))
            continue
        name = next((item[k] for k in _NAME_KEYS if isinstance(item.get(k), str) and item[k].strip()), "")
        if not name:
            continue
        entry = dict(item)
        entry["name"] = name.strip()
        if layer_hint and not isinstance(entry.get("layer"), str):
            entry["layer"] = layer_hint
        out.append(entry)
    return out


_NAME_FIELD = re.compile(r'"name"\s*:\s*"((?:[^"\\]|\\.)+)"')


def _parse_llm_aspects_with_status(raw_response: str) -> Tuple[List[Dict[str, Any]], str]:
    """Parse a model answer into aspect dicts (each with a "name") and a status.

    The answer may be bare JSON, JSON inside markdown fences, or reasoning
    text followed by JSON (the chain-of-thought format). Every decodable
    JSON value is collected and the LAST one that yields at least one named
    aspect is used, because a chain-of-thought answer puts its final JSON
    after the reasoning. If nothing decodes, trailing commas are removed and
    the search repeated; if that fails too, "name" fields are salvaged from
    the (for example truncated) JSON text after the last "aspects" key.

    Status: "json" (decoded), "json-fixed" (after removing trailing commas),
    "salvaged" (name fields only), "no-json" (nothing usable), "empty".
    """
    if not isinstance(raw_response, str) or not raw_response.strip():
        return [], "empty"
    text = raw_response.strip()
    for status, t in (("json", text), ("json-fixed", _TRAILING_COMMA.sub(r"\1", text))):
        best: List[Dict[str, Any]] = []
        for _pos, value in _json_values(t):
            items = _items_from(value)
            if items:
                best = items
        if best:
            return best, status
    tail = text[text.rfind('"aspects"'):] if '"aspects"' in text else text
    names = [m.group(1).strip() for m in _NAME_FIELD.finditer(tail) if m.group(1).strip()]
    if names:
        return [{"name": n} for n in names], "salvaged"
    return [], "no-json"


def _parse_llm_aspects(raw_response: str) -> List[Dict[str, Any]]:
    return _parse_llm_aspects_with_status(raw_response)[0]


_UNIVERSAL_IDS = {
    "life_safety", "medical_health", "shelter_housing", "food_water",
    "communication_info", "transportation_access", "vulnerable_groups", "energy_power",
}
_GAP_IDS = {
    "response_timeliness", "resource_equity", "information_transparency",
    "inter_agency_coordination", "psychological_support_gap",
}


_ALIGN_STOPWORDS = {
    "and", "the", "for", "with", "of", "to", "in", "on", "by", "or", "an",
    "support", "response", "risk", "management", "system", "issue",
    "issues", "needs", "general", "related",
}


def _tokenize_for_align(s: str) -> set:
    """Content-token bag for cheap lexical alignment between free-form
    names and canonical IDs. Drops short and stop tokens so generic
    framing words (``and``, ``support``, ``response``...) do not dilute
    the Jaccard score."""
    toks = re.split(r"[^a-z0-9]+", s.lower())
    return {tok for tok in toks if len(tok) >= 3 and tok not in _ALIGN_STOPWORDS}


# Pre-tokenised canonical-vocab table built once at import time.
# Sorted, so that ties are broken the same way under every hash seed.
_CANONICAL_TOKEN_INDEX = {
    aid: _tokenize_for_align(aid.replace("_", " "))
    for aid in sorted(VALID_ASPECT_IDS)
}


# Synonym hints for cases where pure lexical overlap fails because the
# canonical ID and the natural English phrasing share no surface tokens
# (e.g. "search and rescue" -> life_safety, "medical care" -> medical_health).
# Each entry maps a single content token to a canonical ID it should boost.
# Kept small and explicit so the alignment is auditable.
_ALIGN_SYNONYMS = {
    "rescue": "life_safety",
    "search": "life_safety",
    "evacuation": "life_safety",
    "evacuate": "life_safety",
    "casualty": "life_safety",
    "casualties": "life_safety",
    "care": "medical_health",
    "treatment": "medical_health",
    "healthcare": "medical_health",
    "hospital": "medical_health",
    "vulnerable": "vulnerable_groups",
    "elderly": "vulnerable_groups",
    "disabled": "vulnerable_groups",
    "children": "vulnerable_groups",
    "power": "energy_power",
    "electricity": "energy_power",
    "fuel": "energy_power",
    "communication": "communication_info",
    "communications": "communication_info",
    "information": "communication_info",
    "transport": "transportation_access",
    "transportation": "transportation_access",
    "road": "transportation_access",
    "roads": "transportation_access",
    # Added after the first post-review run: frequent baseline wordings for
    # identifiers that exist in the reference but share no token with them.
    "delay": "response_timeliness",
    "delays": "response_timeliness",
    "delayed": "response_timeliness",
    "coordination": "inter_agency_coordination",
    "vaccination": "vaccine_distribution",
    "psychosocial": "mental_health_support",
    "inequity": "resource_equity",
    "transparency": "information_transparency",
}


def _align_to_canonical(free_form_name: str, threshold: float = 0.25) -> str:
    """
    Map a free-form aspect name (e.g. "search and rescue") onto the closest
    canonical aspect ID using normalised token overlap (Jaccard) plus a
    small auditable synonym table.

    Returns the best canonical ID if the overlap exceeds ``threshold``,
    otherwise returns an empty string. Threshold 0.25 = at least one
    shared content token in a 4-token phrase, which lets reasonable
    paraphrases pass while keeping false positives low.

    This is intentionally a lexical/Jaccard aligner rather than a sentence-
    embedding aligner: zero extra dependencies, microsecond runtime,
    deterministic (identifiers are scanned in sorted order, so ties are
    broken the same way under every hash seed), fully auditable. As an internal review recommended, swap in
    a sentence-transformers aligner once that dependency is acceptable.
    """
    if not free_form_name:
        return ""
    name_tokens = _tokenize_for_align(free_form_name)
    if not name_tokens:
        return ""

    # First try exact normalised-snake_case match — cheap and unambiguous.
    snake = re.sub(r"[^a-z0-9_]+", "_", free_form_name.strip().lower()).strip("_")
    if snake in VALID_ASPECT_IDS:
        return snake

    best_id, best_score = "", 0.0
    for aid, aid_tokens in _CANONICAL_TOKEN_INDEX.items():
        if not aid_tokens:
            continue
        intersection = name_tokens & aid_tokens
        if not intersection:
            continue
        union = name_tokens | aid_tokens
        score = len(intersection) / len(union)
        # Ties go to the alphabetically first identifier (the index is sorted).
        if score > best_score:
            best_id, best_score = aid, score

    if best_score >= threshold:
        return best_id

    # Synonym fallback: if Jaccard didn't pass, look for any high-signal
    # synonym token that maps to a canonical ID. Only fires when there's
    # exactly one such hint, to avoid double-mapping ambiguity.
    synonym_hits = {_ALIGN_SYNONYMS[t] for t in name_tokens if t in _ALIGN_SYNONYMS}
    if len(synonym_hits) == 1:
        return next(iter(synonym_hits))
    return ""


def _normalize_aspects(raw_aspects: List[Dict]) -> Dict[str, Any]:
    """
    Normalise parsed LLM aspects: align free-form names to canonical IDs,
    clamp weights, assign layers. Returns a standard prediction dict.

    The LLM baselines now produce free-form ``name`` strings (not canonical
    ``id``s) per P0-5. We accept either field for backward compatibility:
    ``id`` is treated as a hint, ``name`` is preferred when both are present.
    Anything that fails to align to a canonical ID above threshold is
    reported in ``unmapped_predictions`` so the fairness audit is visible.
    """
    predicted = {}
    layers = {"universal": [], "type_shared": [], "crisis_specific": [], "gap": []}
    unmapped: List[str] = []

    for item in raw_aspects:
        if not isinstance(item, dict):
            continue

        # Prefer free-form name, fall back to id-as-hint.
        candidate = item.get("name") or item.get("id") or ""
        candidate = candidate.strip() if isinstance(candidate, str) else ""
        if not candidate:
            continue

        aid = _align_to_canonical(candidate)
        if not aid:
            unmapped.append(candidate)
            continue

        try:
            weight = max(0.0, min(1.0, float(item.get("weight", 0.5))))
        except (TypeError, ValueError):
            weight = 0.5
        # If the same canonical ID appears multiple times (e.g. LLM said
        # "rescue" and "search and rescue"), keep the higher weight.
        predicted[aid] = max(predicted.get(aid, 0.0), weight)

        # Layer assignment: GT-derived membership wins; otherwise honor
        # the LLM's stated layer; otherwise default to type_shared.
        layer_hint = item.get("layer") if isinstance(item.get("layer"), str) else ""
        layer_hint = layer_hint.strip().lower()
        if aid in _UNIVERSAL_IDS:
            assigned = "universal"
        elif aid in _GAP_IDS:
            assigned = "gap"
        elif layer_hint in layers:
            assigned = layer_hint
        else:
            assigned = "type_shared"

        if aid not in layers[assigned]:
            layers[assigned].append(aid)

    return {
        "predicted_aspects": list(predicted.keys()),
        "predicted_weights": predicted,
        "predicted_layers": layers,
        # Diagnostic: how many free-form aspects fell outside the canonical
        # vocabulary. A high number means the LLM is generating concepts
        # the GT doesn't cover — interesting for analysis, not necessarily bad.
        "unmapped_predictions": unmapped,
    }


# ── Fallback result when LLM is unavailable ──────────────────────────

_LLM_FALLBACK = {
    "predicted_aspects": [],
    "predicted_weights": {},
    "predicted_layers": {
        "universal": [], "type_shared": [],
        "crisis_specific": [], "gap": [],
    },
    "note": "LLM unavailable — empty prediction",
}


class ZeroShotLLMBaseline:
    """
    Baseline 4: Zero-shot LLM aspect prediction.
    A single prompt asks the LLM to list relevant preparedness aspects
    with importance weights. No pipeline, no taxonomy, no retrieval.
    Tests whether the CrisisAdapt pipeline adds value beyond raw LLM.
    """

    PROMPT_TEMPLATE = """\
You are an emergency management expert. Given the following crisis, identify \
the most important preparedness aspects that responders should address.

Crisis: {name}
Type: {type}
Category: {category}
Severity: {severity}/5
Location: {location}
Description: {description}

Return a JSON object with an "aspects" array. Each element must have:
- "name": a short human-readable aspect name in your own words
  (e.g. "search and rescue", "infection control", "evacuation routes")
- "weight": importance from 0.0 to 1.0
- "layer": one of "universal", "type_shared", "crisis_specific", "gap"

Use whatever wording you think best describes each aspect. Do not feel
constrained to any particular vocabulary or naming convention.

Only output JSON, no explanation.
"""

    def __init__(self, model: str = None):
        self.llm = LLMClient()
        self.model = model  # None = use default from config

    def predict(self, crisis_info: Dict[str, Any]) -> Dict[str, Any]:
        if not self.llm.is_available():
            return dict(_LLM_FALLBACK)

        prompt = self.PROMPT_TEMPLATE.format(
            name=crisis_info.get("name", "Unknown"),
            type=crisis_info.get("type", "Unknown"),
            category=crisis_info.get("crisis_category", "Unknown"),
            severity=crisis_info.get("severity", 3),
            location=crisis_info.get("location", "Unknown"),
            description=crisis_info.get("description") or "(none given)",
        )

        try:
            response = self.llm.chat_safe(prompt, temperature=BASELINE_TEMPERATURE, model=self.model)
            if not response or isinstance(response, dict) and "error" in response:
                return dict(_LLM_FALLBACK)
            if isinstance(response, str) and response.startswith("Error:"):
                failed = dict(_LLM_FALLBACK)
                failed["error"] = response[:300]
                return failed
            raw_text = response if isinstance(response, str) else json.dumps(response)
            raw_aspects, parse_status = _parse_llm_aspects_with_status(raw_text)
            result = _normalize_aspects(raw_aspects)
            result["raw_response"] = raw_text
            result["parse_status"] = parse_status
            # Tag as zero-shot
            result["mode"] = "zero_shot_llm"
            return result
        except Exception as e:
            logger.warning(f"ZeroShotLLM failed: {e}")
            return dict(_LLM_FALLBACK)


class RAGLLMBaseline:
    """
    Baseline 6: retrieval-augmented LLM aspect prediction.

    The end-to-end alternative to the taxonomy pipeline: the model is given the
    crisis description and the similar past crises that CrisisAdapt itself
    retrieves (with their recorded lessons and complaints), and asked for the
    checklist in free text. No taxonomy, no stages, no fallback.

    Unlike the zero-shot and chain-of-thought baselines, this one sees the
    description, as CrisisAdapt does.
    """

    PROMPT_TEMPLATE = """\
You are an emergency management expert. Given the following crisis and the \
similar past crises retrieved for it, identify the most important preparedness \
aspects that responders should address, including problems that were overlooked \
in the past crises and may recur.

Crisis: {name}
Type: {type}
Category: {category}
Severity: {severity}/5
Location: {location}
Description: {description}

Similar past crises:
{retrieved}

Return a JSON object with an "aspects" array. Each element must have:
- "name": a short human-readable aspect name in your own words
  (e.g. "search and rescue", "infection control", "evacuation routes")
- "weight": importance from 0.0 to 1.0
- "layer": one of "universal", "type_shared", "crisis_specific", "gap"

Use whatever wording you think best describes each aspect. Do not feel
constrained to any particular vocabulary or naming convention.

Only output JSON, no explanation.
"""

    def __init__(self, model: str = None, max_cases: int = 3):
        self.llm = LLMClient()
        self.model = model
        self.max_cases = max_cases

    @staticmethod
    def _as_list(raw) -> List[str]:
        if not raw:
            return []
        try:
            val = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError, ValueError):
            val = raw
        items = val if isinstance(val, list) else [val]
        return [str(i) for i in items if isinstance(i, str) and i.strip()]

    def format_retrieved(self, similar_crises: List[Dict[str, Any]]) -> str:
        blocks = []
        for i, hc in enumerate((similar_crises or [])[: self.max_cases], 1):
            lines = [f"{i}. {hc.get('name', 'Unknown')} ({hc.get('type', '')}, severity {hc.get('severity', '?')}/5, {hc.get('location', '')})"]
            desc = (hc.get("description") or "").strip()
            if desc:
                lines.append(f"   Description: {desc[:400]}")
            lessons = self._as_list(hc.get("lessons"))[:3]
            if lessons:
                lines.append("   Lessons: " + " | ".join(lessons))
            complaints = self._as_list(hc.get("complaints"))[:3]
            if complaints:
                lines.append("   Complaints: " + " | ".join(complaints))
            blocks.append("\n".join(lines))
        return "\n".join(blocks) if blocks else "None retrieved."

    def predict(self, crisis_info: Dict[str, Any], similar_crises: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.llm.is_available():
            return dict(_LLM_FALLBACK)
        prompt = self.PROMPT_TEMPLATE.format(
            name=crisis_info.get("name", "Unknown"),
            type=crisis_info.get("type", "Unknown"),
            category=crisis_info.get("crisis_category", "Unknown"),
            severity=crisis_info.get("severity", 3),
            location=crisis_info.get("location", "Unknown"),
            description=(crisis_info.get("description") or "None available"),
            retrieved=self.format_retrieved(similar_crises or []),
        )
        try:
            response = self.llm.chat_safe(prompt, temperature=BASELINE_TEMPERATURE, model=self.model)
            if not response or isinstance(response, dict) and "error" in response:
                return dict(_LLM_FALLBACK)
            if isinstance(response, str) and response.startswith("Error:"):
                failed = dict(_LLM_FALLBACK)
                failed["error"] = response[:300]
                return failed
            raw_text = response if isinstance(response, str) else json.dumps(response)
            raw_aspects, parse_status = _parse_llm_aspects_with_status(raw_text)
            result = _normalize_aspects(raw_aspects)
            result["raw_response"] = raw_text
            result["parse_status"] = parse_status
            result["mode"] = "rag_llm"
            return result
        except Exception as e:
            logger.warning(f"RAGLLM failed: {e}")
            return dict(_LLM_FALLBACK)


class ChainOfThoughtLLMBaseline:
    """
    Baseline 5: Chain-of-thought LLM aspect prediction.
    A structured prompt that asks the LLM to reason step-by-step about
    what aspects are needed, then self-critique for gaps. No retrieval,
    no taxonomy engine, no multi-stage pipeline.
    Tests whether structured prompting alone can match the full pipeline.
    """

    PROMPT_TEMPLATE = """\
You are an emergency management expert. Analyze the following crisis step by step.

Crisis: {name}
Type: {type}
Category: {category}
Severity: {severity}/5
Location: {location}
Description: {description}

Think step by step:
1. What are the universal needs that ANY crisis requires? (life safety, medical, shelter, food/water, communication, transport, vulnerable populations, energy)
2. What needs are SPECIFIC to this type of crisis? (e.g., earthquakes need structural collapse assessment, epidemics need infection control)
3. What is UNIQUE about THIS particular crisis instance? (consider location, severity, root causes)
4. What response gaps are commonly OVERLOOKED in this type of crisis? (delays, inequity, information gaps, coordination failures, psychological support)

After reasoning, provide your final answer as a JSON object with an "aspects" array.
Each element must have:
- "name": a short human-readable aspect name in your own words
- "weight": importance from 0.0 to 1.0
- "layer": one of "universal", "type_shared", "crisis_specific", "gap"

Use whatever wording you think best describes each aspect. Do not feel
constrained to any particular vocabulary or naming convention.

Output your step-by-step reasoning first, then the JSON object.
"""

    def __init__(self, model: str = None):
        self.llm = LLMClient()
        self.model = model

    def predict(self, crisis_info: Dict[str, Any]) -> Dict[str, Any]:
        if not self.llm.is_available():
            return dict(_LLM_FALLBACK)

        prompt = self.PROMPT_TEMPLATE.format(
            name=crisis_info.get("name", "Unknown"),
            type=crisis_info.get("type", "Unknown"),
            category=crisis_info.get("crisis_category", "Unknown"),
            severity=crisis_info.get("severity", 3),
            location=crisis_info.get("location", "Unknown"),
            description=crisis_info.get("description") or "(none given)",
        )

        try:
            response = self.llm.chat_safe(prompt, temperature=BASELINE_TEMPERATURE, model=self.model)
            if not response or isinstance(response, dict) and "error" in response:
                return dict(_LLM_FALLBACK)
            if isinstance(response, str) and response.startswith("Error:"):
                failed = dict(_LLM_FALLBACK)
                failed["error"] = response[:300]
                return failed
            raw_text = response if isinstance(response, str) else json.dumps(response)
            raw_aspects, parse_status = _parse_llm_aspects_with_status(raw_text)
            result = _normalize_aspects(raw_aspects)
            result["raw_response"] = raw_text
            result["parse_status"] = parse_status
            result["mode"] = "cot_llm"
            return result
        except Exception as e:
            logger.warning(f"CoTLLM failed: {e}")
            return dict(_LLM_FALLBACK)


class Universal8Baseline:
    """Control: the eight universal aspects, the same for every crisis, in a
    fixed order. The reference contains all eight for every crisis, so this
    list shows how much of any score comes from the universal layer alone."""

    IDS = ["life_safety", "medical_health", "shelter_housing", "food_water",
           "communication_info", "transportation_access", "vulnerable_groups", "energy_power"]

    def predict(self, crisis_info: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "predicted_aspects": list(self.IDS),
            "predicted_weights": {a: 1.0 for a in self.IDS},
            "predicted_layers": {"universal": list(self.IDS), "type_shared": [], "crisis_specific": [], "gap": []},
            "mode": "universal8",
        }


def _closed_vocabulary() -> List[Tuple[str, str, str]]:
    """The identifiers CrisisAdapt can emit in its two fixed layers, with
    their English names and layer: the vocabulary of the closed-vocabulary
    baseline. Built from the taxonomy, so it always matches the system."""
    # TYPE_SHARED_TEMPLATES already holds the extended subtypes it uses
    # (core.aspect_taxonomy merges them at import), so it is the full set of
    # Layer-2 identifiers the system can emit.
    from core.aspect_taxonomy import UNIVERSAL_ASPECTS, TYPE_SHARED_TEMPLATES
    vocab = {}
    for a in UNIVERSAL_ASPECTS:
        vocab[a.id] = (a.name_en or a.id, "universal")
    for entries in TYPE_SHARED_TEMPLATES.values():
        for a in entries:
            vocab.setdefault(a["id"], (a.get("name_en") or a["id"], "type_shared"))
    return sorted((i, n, l) for i, (n, l) in vocab.items())


class ClosedVocabularyLLMBaseline:
    """Baseline: the same model chooses and ranks aspects from CrisisAdapt's
    own closed vocabulary (the identifiers of its two fixed layers), with the
    same constrained decoding and temperature as the pipeline stages. No
    templates, stages, retrieval or fallback. It separates what the pipeline
    adds from what the vocabulary alone gives a model: no name mapping is
    needed, so the scoring is the same as for CrisisAdapt."""

    PROMPT_TEMPLATE = """\
You are an emergency management expert. Given the following crisis, choose the \
preparedness aspects that responders should address, and order them from most \
to least important.

Crisis: {name}
Type: {type}
Category: {category}
Severity: {severity}/5
Location: {location}
Description: {description}

Choose only from these aspects (identifier: name):
{vocabulary}

Return a JSON object with an "aspects" array of identifiers from the list, \
most important first. Include every aspect that applies and no others.
"""

    def __init__(self, model: str = None):
        self.llm = LLMClient()
        self.model = model
        self.vocab = _closed_vocabulary()
        self.ids = [i for i, _, _ in self.vocab]
        self.layer = {i: l for i, _, l in self.vocab}
        self.schema = {
            "type": "object",
            "properties": {"aspects": {"type": "array", "items": {"type": "string", "enum": self.ids}, "maxItems": len(self.ids)}},
            "required": ["aspects"],
        }

    def predict(self, crisis_info: Dict[str, Any]) -> Dict[str, Any]:
        if not self.llm.is_available():
            return dict(_LLM_FALLBACK)
        prompt = self.PROMPT_TEMPLATE.format(
            name=crisis_info.get("name", "Unknown"),
            type=crisis_info.get("type", "Unknown"),
            category=crisis_info.get("crisis_category", "Unknown"),
            severity=crisis_info.get("severity", 3),
            location=crisis_info.get("location", "Unknown"),
            description=crisis_info.get("description") or "(none given)",
            vocabulary="\n".join(f"- {i}: {n}" for i, n, _ in self.vocab),
        )
        original = self.llm.model
        try:
            if self.model:
                self.llm.model = self.model
            parsed = self.llm.chat_with_json(prompt, temperature=BASELINE_TEMPERATURE, json_schema=self.schema)
        except Exception as e:
            failed = dict(_LLM_FALLBACK)
            failed["error"] = repr(e)[:300]
            return failed
        finally:
            self.llm.model = original
        if isinstance(parsed, dict) and "raw_response" in parsed:
            failed = dict(_LLM_FALLBACK)
            failed["error"] = str(parsed.get("error") or parsed.get("raw_response"))[:300]
            failed["raw_response"] = parsed.get("raw_response")
            failed["parse_status"] = "no-json"
            return failed
        raw = parsed.get("aspects") if isinstance(parsed, dict) else parsed
        chosen = [i for i in dict.fromkeys(raw if isinstance(raw, list) else []) if i in self.layer]
        n = len(chosen)
        return {
            "predicted_aspects": chosen,
            "predicted_weights": {a: round(1.0 - k / max(n, 1), 4) for k, a in enumerate(chosen)},
            "predicted_layers": {
                "universal": [a for a in chosen if self.layer[a] == "universal"],
                "type_shared": [a for a in chosen if self.layer[a] == "type_shared"],
                "crisis_specific": [], "gap": [],
            },
            "raw_response": json.dumps(parsed, ensure_ascii=False),
            "parse_status": "json",
            "mode": "vocab_llm",
        }
