"""
Aspect Differentiator Agent
============================
Compares the aspects of the NEW crisis against similar HISTORICAL crises to:
1. Identify which aspects are SHARED (common across similar crises)
2. Identify which aspects are UNIQUE to this particular crisis
3. Identify which aspects were problematic in history and need extra attention
4. Generate a "differentiation report" showing the delta

This gives the user a clear picture: "Here's what's standard for this type of
crisis, and here's what's NEW/DIFFERENT about this one."
"""

import json
import logging
import re
from typing import Dict, Any, List, Tuple
from agents.base_agent import BaseAgent
from core.schemas import DIFFERENTIATION_SCHEMA
from core.aspect_taxonomy import (
    INDUSTRIAL_VARIANT_TEMPLATES, OUTBREAK_SUBTYPES, build_base_profile, detect_crisis_subtype,
    is_related_crisis, same_hazard, template_subtype,
)
from agents.aspect_discoverer import history_theme

logger = logging.getLogger(__name__)


class AspectDifferentiatorAgent(BaseAgent):
    def __init__(self):
        system_prompt = """You are a crisis comparison analysis expert. Your specialty is comparing new crises with similar historical crises,
identifying common aspects and differences in focus areas (Aspects).

Your analysis dimensions (each is a label on an aspect, not on a crisis):
1. Shared Aspects: aspects of the new crisis that at least one historical crisis also had to address
2. Unique Aspects: aspects of the new crisis that none of the historical crises had to address (what is new about this event)
3. Reinforced Aspects: shared aspects for which a historical crisis records a complaint or lesson (what past responders got wrong)
4. Emerging Risks: aspects that related historical crises (the same kind of crisis, or a hazard it often sets off) had to address but that are missing from the new crisis's identified aspects (candidates the planner may have overlooked)

Please respond in strict JSON format."""
        super().__init__("Aspect Differentiation Expert", system_prompt)

    def differentiate(
        self,
        crisis_info: Dict[str, Any],
        current_aspects: List[Dict[str, Any]],
        similar_crises: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Compare new crisis aspects against historical similar crises.

        Args:
            crisis_info: New crisis info
            current_aspects: Currently identified aspects for the new crisis
            similar_crises: Historical similar crises

        Returns:
            Differentiation report
        """
        aspect_names = [a.get("name_en", a.get("id", "")) for a in current_aspects]

        historical_data = self._extract_historical_data(similar_crises)
        # Emerging risks may come only from related crises: the same kind of
        # hazard, or a hazard this kind of crisis often sets off
        # (is_related_crisis), and of the same kind only when routed to the
        # same template (contributes_emerging).
        for entry, crisis in zip(historical_data, similar_crises[:5]):
            entry["related"] = contributes_emerging(crisis_info, crisis)

        prompt = f"""Please compare and analyze the aspects (Aspects) differences between the new crisis and similar historical crises.

## New Crisis
- Name: {crisis_info.get('name', '')}
- Type: {crisis_info.get('type', '')}
- Severity: {crisis_info.get('severity', 3)}/5
- Location: {crisis_info.get('location', '')}
- Description: {crisis_info.get('description', '')}

## Identified Aspects for New Crisis
{json.dumps(aspect_names, ensure_ascii=False)}

## Historical Similar Crisis Data
{json.dumps(historical_data, ensure_ascii=False, indent=2)}

Historical crises marked "related": true are of the same kind as the new crisis or of a hazard it often sets off. Take Emerging Risks only from those; if none is marked, return an empty emerging_risks list.

Please analyze and return JSON:
{{
    "shared_aspects": [
        {{
            "aspect_name": "Aspect name",
            "shared_with": ["Historical crisis 1 name", "Historical crisis 2 name"],
            "confidence": 0.0-1.0,
            "note": "Why this is shared"
        }}
    ],
    "unique_aspects": [
        {{
            "aspect_name": "Aspect name",
            "reason": "Why this is unique to this crisis",
            "importance": "high/medium/low"
        }}
    ],
    "reinforced_aspects": [
        {{
            "aspect_name": "Aspect name",
            "historical_issue": "What was the problem in history",
            "recommendation": "How to strengthen this aspect",
            "source_crisis": "Which historical case this comes from"
        }}
    ],
    "emerging_risks": [
        {{
            "risk_name": "Name of the aspect seen in a related historical crisis but missing here",
            "description": "Why it may also matter for the new crisis",
            "related_aspect": "Related aspect",
            "urgency": "critical/high/medium/low"
        }}
    ],
    "summary": "A summary of the core differences between this crisis and history"
}}"""

        result = self.invoke_json(prompt, json_schema=DIFFERENTIATION_SCHEMA)

        if isinstance(result, dict) and "raw_response" in result:
            logger.warning("AspectDifferentiator.differentiate: LLM returned unparseable JSON, falling back to heuristic differentiation")
            fb = self._fallback_differentiate(crisis_info, current_aspects, similar_crises)
            fb["source"] = "rule"
            return fb

        if not isinstance(result, dict):
            logger.warning("AspectDifferentiator.differentiate: unexpected LLM response shape, falling back to heuristic differentiation")
            fb = self._fallback_differentiate(crisis_info, current_aspects, similar_crises)
            fb["source"] = "rule"
            return fb

        # Keep only well-formed entries so later stages can rely on the shape.
        for key in ("shared_aspects", "unique_aspects", "reinforced_aspects", "emerging_risks"):
            items = result.get(key)
            result[key] = [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []
            for i in result[key]:
                if "aspect_name" in i and not isinstance(i["aspect_name"], str):
                    i["aspect_name"] = str(i["aspect_name"] or "")
        # The model's items name no source crisis, so they cannot be checked
        # one by one; with no related crisis there is nothing to take them from.
        if not any(entry["related"] for entry in historical_data):
            result["emerging_risks"] = []
        # Radiological protective actions (iodine thyroid blocking) are never
        # suggested for a crisis whose template is not the radiological one.
        if template_subtype(crisis_info) != "radiological":
            result["emerging_risks"] = [e for e in result["emerging_risks"] if not _mentions_radiological(e)]
        # A reinforced entry rests on a problem recorded for a retrieved crisis.
        # Without any record in the input (the default: the records are off)
        # the model's entries are invented and are dropped. Otherwise the
        # model's account of a record is replaced as on the rule path.
        if not _has_records(similar_crises[:5]):
            result["reinforced_aspects"] = []
        for r in result["reinforced_aspects"]:
            r.update(_record_summary(str(r.get("historical_issue") or "")))
        result["source"] = "llm"
        return result

    def _extract_historical_data(self, crises: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract structured data from historical crises for comparison."""
        data = []
        for crisis in crises[:5]:
            entry = {
                "name": crisis.get("name", ""),
                "type": crisis.get("type", ""),
                "severity": crisis.get("severity", 0),
                "location": crisis.get("location", ""),
                "aspects": [],
                "lessons": [],
                "complaints": [],
                "prepared_items": [],
            }

            # Extract aspects
            if crisis.get("matched_aspects"):
                try:
                    ma = json.loads(crisis["matched_aspects"]) if isinstance(crisis["matched_aspects"], str) else crisis["matched_aspects"]
                    if isinstance(ma, dict):
                        entry["aspects"] = list(ma.keys())
                    elif isinstance(ma, list):
                        entry["aspects"] = ma
                except (json.JSONDecodeError, TypeError, ValueError) as e:
                    logger.debug(f"Failed to parse field: {e}")

            if crisis.get("predicted_aspects"):
                try:
                    pa = json.loads(crisis["predicted_aspects"]) if isinstance(crisis["predicted_aspects"], str) else crisis["predicted_aspects"]
                    if isinstance(pa, dict) and "priority_aspects" in pa:
                        entry["aspects"].extend(pa["priority_aspects"])
                    elif isinstance(pa, list):
                        entry["aspects"].extend(pa)
                except (json.JSONDecodeError, TypeError, ValueError) as e:
                    logger.debug(f"Failed to parse field: {e}")

            # Extract lessons
            if crisis.get("lessons"):
                try:
                    l = json.loads(crisis["lessons"]) if isinstance(crisis["lessons"], str) else crisis["lessons"]
                    entry["lessons"] = l if isinstance(l, list) else [l]
                except (json.JSONDecodeError, TypeError, ValueError):
                    entry["lessons"] = [crisis["lessons"]]

            # Extract complaints
            if crisis.get("complaints"):
                try:
                    c = json.loads(crisis["complaints"]) if isinstance(crisis["complaints"], str) else crisis["complaints"]
                    entry["complaints"] = c if isinstance(c, list) else [c]
                except (json.JSONDecodeError, TypeError, ValueError):
                    entry["complaints"] = [crisis["complaints"]]

            # Extract prepared items
            if crisis.get("prepared_items"):
                try:
                    p = json.loads(crisis["prepared_items"]) if isinstance(crisis["prepared_items"], str) else crisis["prepared_items"]
                    if isinstance(p, dict):
                        all_items = []
                        for v in p.values():
                            if isinstance(v, list):
                                all_items.extend(v)
                        entry["prepared_items"] = all_items
                    elif isinstance(p, list):
                        entry["prepared_items"] = p
                except (json.JSONDecodeError, TypeError, ValueError) as e:
                    logger.debug(f"Failed to parse field: {e}")

            data.append(entry)

        return data

    def _fallback_differentiate(
        self,
        crisis_info: Dict[str, Any],
        current_aspects: List[Dict[str, Any]],
        similar_crises: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Deterministic differentiation, used when the LLM is unavailable.

        Each retrieved crisis is given the same base profile (universal plus
        type-shared template) the pipeline would build for it, and the four
        lists follow their definitions directly:

          shared      aspect of the current crisis that is also in the base
                      profile of at least one retrieved crisis
          unique      aspect of the current crisis found in none of them
          reinforced  shared aspect for which a retrieved crisis records a
                      complaint or lesson (what past responders got wrong)
          emerging    aspect in the base profile of a related retrieved
                      crisis (the same kind of hazard, or a hazard this kind
                      of crisis often sets off: core.aspect_taxonomy.
                      is_related_crisis) that is missing from the current
                      profile (a candidate the planner may have overlooked).
                      A retrieved crisis of the same kind counts only if it
                      is routed to the same template (contributes_emerging):
                      burial teams from an Ebola outbreak are not a candidate
                      for a dengue outbreak, nor iodine tablets from a
                      nuclear release for a chemical leak. Items of the
                      radiological template are never emerging for a crisis
                      with another template.

        The previous heuristic compared display names against the (empty)
        ``matched_aspects`` column, so every aspect came out "unique", every
        reinforced entry was named "Needs strengthened focus" and never
        matched an aspect, and the emerging list was always empty.
        """
        history = similar_crises[:5]
        current_ids = {a.get("id", "") for a in current_aspects}

        # Base profile of each retrieved crisis: id -> Aspect
        hist_profiles: Dict[str, Dict[str, Any]] = {}
        for crisis in history:
            name = crisis.get("name", "Unknown")
            try:
                base = build_base_profile(crisis)
                hist_profiles[name] = {a.id: a for a in base.all_aspects()}
            except Exception as e:  # a malformed historical row must not break the stage
                logger.debug(f"Could not build base profile for '{name}': {e}")
                hist_profiles[name] = {}

        shared, unique = [], []
        for a in current_aspects:
            aid = a.get("id", "")
            a_name = a.get("name_en", aid)
            matching = [cn for cn, prof in hist_profiles.items() if aid in prof]
            if matching:
                shared.append({
                    "aspect_id": aid,
                    "aspect_name": a_name,
                    "shared_with": matching,
                    "confidence": round(len(matching) / max(len(history), 1), 2),
                    "note": f"Also in the base profile of {len(matching)} of {len(history)} similar past crises",
                })
            else:
                layer = a.get("layer", "")
                reason = (
                    "Derived from this crisis's own context; in the base profile of no similar past crisis"
                    if layer == "crisis_specific"
                    else "Not in the base profile of any similar past crisis retrieved"
                )
                unique.append({
                    "aspect_id": aid,
                    "aspect_name": a_name,
                    "reason": reason,
                    "importance": "high" if a.get("urgency") in ("critical", "high") else "medium",
                })

        # Reinforced: attach each historical complaint / lesson to the current
        # aspect it most plausibly concerns. The entry shows the theme of the
        # record, not the record (see _record_summary).
        shared_ids = {x["aspect_id"] for x in shared}
        reinforced = []
        seen_pairs = set()
        per_aspect: Dict[str, int] = {}
        for crisis in history:
            for field_name in ("complaints", "lessons"):
                for text in _as_text_list(crisis.get(field_name)):
                    aspect = _best_aspect_for_text(text, [a for a in current_aspects if a.get("id") in shared_ids])
                    if aspect is None:
                        continue
                    aid = aspect.get("id", "")
                    key = (aid, text)
                    if key in seen_pairs or per_aspect.get(aid, 0) >= 2:
                        continue
                    seen_pairs.add(key)
                    per_aspect[aid] = per_aspect.get(aid, 0) + 1
                    reinforced.append({
                        "aspect_id": aid,
                        "aspect_name": aspect.get("name_en", aid),
                        **_record_summary(text),
                        "source_crisis": crisis.get("name", ""),
                    })

        # Emerging: in the base profile of a related retrieved crisis, missing
        # here. An unrelated crisis may be retrieved for its place or wording,
        # but its template does not apply (a tornado must not inherit the
        # items of an Ebola outbreak).
        subtype = detect_crisis_subtype(crisis_info)
        radiological = template_subtype(crisis_info) == "radiological"
        emerging = []
        seen_emerging = set()
        for crisis in history:
            if not contributes_emerging(crisis_info, crisis):
                continue
            cn = crisis.get("name", "Unknown")
            source = ("a similar past crisis" if same_hazard(subtype, detect_crisis_subtype(crisis))
                      else "a past crisis of a hazard this kind of crisis can set off")
            for aid, aspect in hist_profiles.get(cn, {}).items():
                if aid in current_ids or aid in seen_emerging or (aid in _RADIOLOGICAL_IDS and not radiological):
                    continue
                seen_emerging.add(aid)
                emerging.append({
                    "risk_name": aspect.name_en,
                    "description": f"In the checklist template of {source} ({cn}) but not in this profile: {aspect.description}",
                    "related_aspect": aid,
                    "urgency": aspect.urgency,
                })

        return {
            "shared_aspects": shared,
            "unique_aspects": unique,
            "reinforced_aspects": reinforced[:8],
            "emerging_risks": emerging[:8],
            "summary": (
                f"{crisis_info.get('name', 'This crisis')} shares {len(shared)} aspects with "
                f"{len(history)} similar past crises, has {len(unique)} aspects of its own, "
                f"{len(reinforced[:8])} aspects with recorded past problems and "
                f"{len(emerging[:8])} candidate aspects seen only in related past crises."
            ),
        }


def _template_key(crisis_info: Dict[str, Any]) -> str:
    """Template key of a crisis (template_subtype). The two detected outbreak
    subtypes (infectious_disease, epidemic) share the general template, so
    both read "general"."""
    template = template_subtype(crisis_info)
    return "general" if template in OUTBREAK_SUBTYPES else template


def contributes_emerging(crisis_info: Dict[str, Any], past_crisis: Dict[str, Any]) -> bool:
    """True if a retrieved ``past_crisis`` may contribute emerging risks to
    ``crisis_info``: it is related (is_related_crisis: the same kind of hazard
    or a knock-on hazard) and, when it is of the same kind, it is routed to
    the same template. Outbreaks are routed by transmission group, industrial
    accidents (chemical, radiological, explosion, collapse, dam failure) and
    severe storms (convective, winter) by variant: an Ebola outbreak's burial
    teams are no candidate for a dengue outbreak, a nuclear release's iodine
    tablets none for a chemical leak, a tornado's lightning shelters none for
    a blizzard."""
    subtype = detect_crisis_subtype(crisis_info)
    if not is_related_crisis(subtype, past_crisis):
        return False
    if same_hazard(subtype, detect_crisis_subtype(past_crisis)):
        return _template_key(crisis_info) == _template_key(past_crisis)
    return True


# Items of the radiological template, and words that mark a model's emerging
# risk as radiological.
_RADIOLOGICAL_IDS = frozenset(e["id"] for e in INDUSTRIAL_VARIANT_TEMPLATES["radiological"])
_RADIOLOGICAL_WORDS = re.compile(r"\b(?:radiolog\w*|radiation|radioactiv\w*|nuclear|iodine|thyroid|caesium|cesium)\b",
                                 re.IGNORECASE)


def _mentions_radiological(entry: Dict[str, Any]) -> bool:
    """True if a model's emerging risk names a radiological item or speaks of
    radiation, nuclear material or iodine."""
    if entry.get("related_aspect") in _RADIOLOGICAL_IDS:
        return True
    text = " ".join(str(entry.get(k) or "") for k in ("risk_name", "description", "related_aspect"))
    return bool(_RADIOLOGICAL_WORDS.search(text))


# A recorded problem that matches none of the warning themes (GAP_THEMES).
UNMATCHED_RECORD = "Problem not matched to a known theme"


def _record_summary(text: str) -> Dict[str, str]:
    """How a reinforced entry describes a record of a past crisis.

    The record itself is never shown: it is model-drafted and unverified, and
    some records accuse named governments or agencies. The entry names the
    warning theme the record matches and that theme's first action instead."""
    theme = history_theme(text)
    if theme is None:
        return {"historical_issue": UNMATCHED_RECORD, "recommendation": ""}
    actions = theme["gap"].get("suggested_actions") or [""]
    return {"historical_issue": theme["gap"]["name_en"], "recommendation": actions[0]}


def _has_records(crises: List[Dict[str, Any]]) -> bool:
    """True if a crisis carries a complaint or lesson (only when config.USE_HISTORY_RECORDS is on)."""
    return any(_as_text_list(c.get(f)) for c in crises for f in ("complaints", "lessons"))


def _as_text_list(value: Any) -> List[str]:
    """Parse a complaints / lessons cell (JSON list, list or plain string)."""
    if not value:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError, ValueError):
            return [value] if len(value) > 3 else []
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str) and len(v) > 3]
    return [value] if isinstance(value, str) and len(value) > 3 else []


# Extra vocabulary for the eight universal aspects, whose ids and names alone
# are too terse to match the wording of complaints and lessons.
_ASPECT_VOCAB = {
    "life_safety": {"rescue", "search", "evacuation", "evacuate", "casualties", "deaths", "trapped", "warning"},
    "medical_health": {"hospital", "hospitals", "medical", "health", "healthcare", "clinic", "clinics", "ppe",
                       "patients", "treatment", "vaccine", "vaccination", "nosocomial", "infection"},
    "shelter_housing": {"shelter", "shelters", "housing", "tents", "tent", "displaced", "homeless", "camp", "camps"},
    "food_water": {"food", "water", "drinking", "nutrition", "famine", "rations", "sanitation"},
    "communication_info": {"communication", "information", "warning", "warnings", "alert", "alerts", "reporting",
                           "underreporting", "denial", "rumors", "rumours", "messaging", "transparency"},
    "transportation_access": {"road", "roads", "transport", "access", "bridge", "bridges", "airport", "logistics",
                              "border", "travel"},
    "vulnerable_groups": {"elderly", "children", "disabled", "vulnerable", "homeless", "migrants", "minorities",
                          "excluded", "poor", "women"},
    "energy_power": {"power", "electricity", "energy", "fuel", "blackout", "grid", "outage"},
}

# "risk" is generic ("high-risk zones", "risk briefing") and occurs in aspect
# names such as "Protection and Groups at Risk"; it must not decide a match.
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "were", "was", "are", "not", "had", "has", "have",
    "into", "after", "before", "during", "than", "their", "there", "which", "been", "being", "its", "also",
    "management", "response", "support", "plan", "planning", "control", "system", "systems", "crisis",
    "disaster", "emergency", "early", "weeks", "case", "cases", "risk", "risks",
}


def _tokens(text: str) -> set:
    out = set()
    for raw in str(text).lower().replace("_", " ").replace("-", " ").replace("/", " ").split():
        w = "".join(ch for ch in raw if ch.isalnum())
        if len(w) > 2 and w not in _STOPWORDS:
            out.add(w)
    return out


def _best_aspect_for_text(text: str, aspects: List[Dict[str, Any]]):
    """Return the aspect whose vocabulary overlaps ``text`` the most, or None."""
    text_tokens = _tokens(text)
    best, best_score = None, 0
    for a in aspects:
        vocab = _tokens(a.get("id", "")) | _tokens(a.get("name_en", ""))
        for sub in a.get("sub_aspects", []) or []:
            vocab |= _tokens(sub)
        vocab |= _ASPECT_VOCAB.get(a.get("id", ""), set())
        score = len(vocab & text_tokens)
        if score > best_score:
            best, best_score = a, score
    return best


aspect_differentiator = AspectDifferentiatorAgent()
