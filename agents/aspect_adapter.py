"""
Aspect Adapter Agent — The Orchestrator
=========================================
This is the main entry point for the enhanced aspect intelligence pipeline.
It orchestrates the 3-stage pipeline:

  Stage 1: BUILD BASE PROFILE
    - Load universal aspects (always present)
    - Load type-shared aspects (based on crisis type)

  Stage 2: DISCOVER & DIFFERENTIATE
    - AspectDiscovererAgent finds crisis-specific aspects via LLM
    - AspectDiscovererAgent finds gap aspects from historical lessons
    - AspectDifferentiatorAgent compares with similar crises

  Stage 3: PRIORITIZE & SYNTHESIZE
    - AspectPrioritizerAgent produces final ranked list with action plan
    - Package everything into a complete AspectProfile

The result is a comprehensive, 3-layer aspect analysis that clearly shows:
- What aspects EVERY crisis shares
- What aspects THIS TYPE of crisis shares
- What aspects are UNIQUE to THIS crisis
- What aspects might be OVERLOOKED (gap aspects)
"""

import config
import json
import logging
from typing import Dict, Any, List
from agents.base_agent import BaseAgent
from core.aspect_taxonomy import (
    Aspect, AspectProfile, GapEvidence, NO_TEMPLATE_NOTICE,
    build_base_profile, detect_crisis_subtype, is_related_crisis,
)
from core.aspect_taxonomy import resolve_type_shared_template
from agents.aspect_discoverer import aspect_discoverer
from agents.aspect_differentiator import aspect_differentiator
from agents.aspect_prioritizer import aspect_prioritizer
from agents.aspect_differentiator import _best_aspect_for_text
from core.aspects import aspects_def
import re as _re


def _num(value, default: float) -> float:
    """A weight from untrusted output: a number in [0, 1], else the default."""
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _text(value, default: str = "") -> str:
    return value.strip() if isinstance(value, str) and value.strip() else default


def _str_list(value) -> List[str]:
    return [v for v in value if isinstance(v, str) and v.strip()] if isinstance(value, list) else []


_URGENCIES = ("critical", "high", "medium", "low")


def _urgency(value, default: str = "medium") -> str:
    return value if value in _URGENCIES else default


def _slug(text: str) -> str:
    return _re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48]


def _unique_id(raw, name: str, prefix: str, taken: set) -> str:
    """A usable, unused id: the model's own if it is a plain new identifier,
    otherwise one built from the display name."""
    cand = _slug(raw) if isinstance(raw, str) else ""
    # Ids copied from the prompt's own example text are not identifiers.
    if not cand or "snake_case" in cand or "descriptive" in cand or cand in ("id", "gap", "unknown"):
        cand = _slug(name) or prefix
        if prefix == "gap" and not cand.startswith("gap_"):
            cand = f"gap_{cand}"
    base, n = cand, 2
    while cand in taken:
        cand = f"{base}_{n}"; n += 1
    taken.add(cand)
    return cand


def normalise_crisis_info(crisis_info: Any) -> Dict[str, Any]:
    """Coerce user-supplied crisis fields to the types the pipeline expects,
    so that a string severity or a missing name cannot crash a stage."""
    info = dict(crisis_info) if isinstance(crisis_info, dict) else {}
    for key in ("name", "type", "location", "description", "crisis_category", "start_date"):
        v = info.get(key)
        info[key] = v if isinstance(v, str) else ("" if v is None else str(v))
    try:
        info["severity"] = max(1, min(5, int(float(info.get("severity")))))
    except (TypeError, ValueError):
        info["severity"] = 3
    return info


def records_for_pipeline(crisis_info: Dict[str, Any], crises: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Retrieved crises as the pipeline may read them.

    Unverified, model-drafted records of past crises (config.HISTORY_RECORD_KEYS)
    are read only when config.USE_HISTORY_RECORDS is on, and then only for
    crises related to this one: the same kind of hazard, or a hazard this kind
    of crisis often sets off (core.aspect_taxonomy.is_related_crisis). Other
    rows are copies without them, so the caller's rows stay intact."""
    if not config.USE_HISTORY_RECORDS:
        return [config.without_history_records(c) for c in crises]
    subtype = detect_crisis_subtype(crisis_info)
    return [c if is_related_crisis(subtype, c) else config.without_history_records(c) for c in crises]


logger = logging.getLogger(__name__)


class AspectAdapterAgent(BaseAgent):
    def __init__(self):
        system_prompt = """You are a professional crisis Aspects adaptation expert. You coordinate multiple sub-agents
to generate comprehensive, layered Aspects analysis for each new crisis."""
        super().__init__("Aspects Adaptation Coordinator", system_prompt)

    def adapt_aspects(
        self,
        crisis_info: Dict[str, Any],
        historical_crises: List[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Full pipeline: discover, differentiate, prioritize aspects for a crisis.

        Args:
            crisis_info: Current crisis information
            historical_crises: Similar historical crises

        Returns:
            Complete aspect analysis result (serializable dict)
        """
        crisis_info = normalise_crisis_info(crisis_info)
        historical_crises = [c for c in (historical_crises or []) if isinstance(c, dict)]
        # Records of past crises: none when config.USE_HISTORY_RECORDS is off,
        # otherwise only those of related crises (see records_for_pipeline).
        historical_crises = records_for_pipeline(crisis_info, historical_crises)
        subtype = detect_crisis_subtype(crisis_info)

        # ─── Stage 1: Build Base Profile ─────────────────────────
        logger.info(f"[Pipeline] Stage 1: Building base profile for '{crisis_info.get('name', '')}'")
        profile = build_base_profile(crisis_info)

        # ─── Stage 2a: Discover crisis-specific aspects via LLM ──
        logger.info("[Pipeline] Stage 2a: Discovering crisis-specific aspects")
        existing_aspect_names = [a.name_en for a in profile.all_aspects()]

        # Collect historical lessons for discovery context
        historical_lessons = self._collect_historical_lessons(historical_crises)

        discovery_stats: Dict[str, Any] = {}
        discovered_raw = aspect_discoverer.discover(
            crisis_info=crisis_info,
            existing_aspects=existing_aspect_names,
            historical_lessons=historical_lessons,
            stats=discovery_stats,
        )
        # Model items dropped because their name only repeats the prompt's considerations.
        dropped_heading_like = list(discovery_stats.get("dropped_heading_like", []))

        # Convert discovered dicts to Aspect objects
        taken_ids = {a.id for a in profile.all_aspects()}
        for d in discovered_raw if isinstance(discovered_raw, list) else []:
            if isinstance(d, dict):
                name_en = _text(d.get("name_en"), _text(d.get("id"), "Unknown Aspect"))
                aspect = Aspect(
                    id=_unique_id(d.get("id"), name_en, "discovered", taken_ids),
                    name=_text(d.get("description"), name_en),
                    name_en=name_en,
                    description=_text(d.get("description")),
                    layer="crisis_specific",
                    category=_text(d.get("category"), "general"),
                    weight=_num(d.get("weight"), 0.6),
                    urgency=_urgency(d.get("urgency")),
                    source="llm_discovered",
                    # Carry the runtime LLM-vs-rule tag stamped by AspectDiscoverer.
                    provenance="rule" if d.get("source") == "rule" else "llm",
                    sub_aspects=_str_list(d.get("sub_aspects")),
                    suggested_actions=_str_list(d.get("suggested_actions")),
                    historical_issues=[_text(d.get("reason"))],
                )
                profile.crisis_specific_aspects.append(aspect)

        # ─── Stage 2b: Discover gap evidence ─────────────────────
        # Per the round-1 internal review: a gap is a piece of evidence
        # attached to an existing Aspect, not a fourth Aspect layer.
        # We collect GapEvidence rows here, and *also* keep the legacy
        # `profile.gap_aspects` list populated as a denormalised view
        # so the running app's UI/API contract doesn't break.
        logger.info("[Pipeline] Stage 2b: Discovering gap evidence from historical lessons")
        existing_aspect_ids = {a.id for a in profile.all_aspects()}
        # The stage runs when there is historical evidence OR a description:
        # a blind spot stated in the description must surface even when no
        # similar crisis was retrieved.
        if historical_crises or (crisis_info.get("description") or "").strip():
            current_names = [a.name_en for a in profile.all_aspects()]
            gap_raw = aspect_discoverer.discover_gap_aspects(
                crisis_info=crisis_info,
                current_aspects=current_names,
                historical_crises=historical_crises,
            )

            for g in gap_raw if isinstance(gap_raw, list) else []:
                if not isinstance(g, dict):
                    continue
                gap_name = _text(g.get("name_en"), "Blind spot")
                # ── Canonical: a GapEvidence row ─────────────────
                # If the discoverer's id matches an existing Aspect,
                # attach the evidence to it. Otherwise, the discoverer
                # has surfaced a complaint theme that doesn't yet bind
                # to a known Aspect — record it as evidence with a
                # synthetic aspect_id so it remains queryable.
                raw_gap_id = g.get("id") if isinstance(g.get("id"), str) else ""
                if raw_gap_id in existing_aspect_ids:
                    # The stage named an aspect already in the profile: the
                    # evidence attaches to it; the warning card gets its own id.
                    g.setdefault("related_aspects", [raw_gap_id])
                    raw_gap_id = f"gap_{raw_gap_id}"
                aspect_id = _unique_id(raw_gap_id, gap_name, "gap", taken_ids)
                # Bind the evidence to an Aspect already in the profile
                # when the discoverer names one (rule path: an ordered
                # list of candidates); otherwise it stays floating
                # under its own gap id.
                related = g.get("related_aspects") or []
                if isinstance(related, str):
                    related = [related]
                bound_to = next(
                    (r for r in related if r in existing_aspect_ids),
                    None,
                )
                if bound_to is None:
                    # No candidate named: attach to the existing aspect whose
                    # vocabulary overlaps the gap's text most, if any does.
                    closest = _best_aspect_for_text(
                        " ".join(str(g.get(k, "")) for k in ("name_en", "description", "evidence")),
                        [a.to_dict() for a in profile.all_aspects() if a.layer != "gap"],
                    )
                    if closest:
                        bound_to = closest.get("id")
                source_crisis_id = g.get("source_crisis_id")
                evidence = GapEvidence(
                    aspect_id=bound_to or aspect_id,
                    complaint_theme=gap_name if g.get("name_en") else _text(g.get("description")),
                    source_crisis_id=source_crisis_id if isinstance(source_crisis_id, int) else None,
                    source_quote_url=_text(g.get("evidence_url")) or None,
                    weight=_num(g.get("weight"), 0.5),
                )
                profile.gap_evidence.append(evidence)

                # ── Legacy denormalised view: synthesised Aspect ─
                # Kept ONLY for backward compat with the running app
                # and existing eval scripts. New code should consume
                # `profile.gap_evidence`.
                gap_aspect = Aspect(
                    id=aspect_id,
                    name=_text(g.get("description"), gap_name),
                    name_en=gap_name,
                    description=_text(g.get("description")),
                    layer="gap",
                    category=_text(g.get("category"), "general"),
                    weight=_num(g.get("weight"), 0.5),
                    urgency=_urgency(g.get("urgency")),
                    source="gap_detection",
                    provenance="rule" if g.get("source") == "rule" else "llm",
                    sub_aspects=_str_list(g.get("sub_aspects")),
                    suggested_actions=_str_list(g.get("suggested_actions")),
                    historical_issues=[_text(g.get("evidence"))],
                )
                profile.gap_aspects.append(gap_aspect)
        # End-of-stage diagnostic so we can correlate gap_evidence
        # binding to existing Aspects vs floating ones.
        bound = sum(
            1 for ev in profile.gap_evidence
            if ev.aspect_id in existing_aspect_ids
        )
        logger.info(
            "[Pipeline] Gap evidence: %d total, %d bound to existing Aspects, "
            "%d floating (treated as new gap-only Aspects in legacy view)",
            len(profile.gap_evidence), bound,
            len(profile.gap_evidence) - bound,
        )

        # ─── Stage 2c: Differentiate with historical crises ─────
        logger.info("[Pipeline] Stage 2c: Differentiating with historical crises")
        all_aspects_dicts = [a.to_dict() for a in profile.all_aspects()]
        differentiation = {}
        if historical_crises:
            differentiation = aspect_differentiator.differentiate(
                crisis_info=crisis_info,
                current_aspects=all_aspects_dicts,
                similar_crises=historical_crises,
            )
        else:
            differentiation = {
                "shared_aspects": [],
                "unique_aspects": [{"aspect_name": a.name_en, "reason": "No historical comparison available", "importance": "medium"}
                                   for a in profile.crisis_specific_aspects],
                "reinforced_aspects": [],
                "emerging_risks": [],
                "summary": "No similar historical cases for comparison"
            }

        # Update profile with differentiation results
        self._apply_differentiation(profile, differentiation)

        # ─── Stage 3: Prioritize ─────────────────────────────────
        logger.info("[Pipeline] Stage 3: Prioritizing and generating action plan")
        prioritization = aspect_prioritizer.prioritize(
            crisis_info=crisis_info,
            profile=profile,
            differentiation=differentiation,
        )

        # ─── Package final result ────────────────────────────────
        # Per-stage provenance so ablation can tell whether LLM or rule-based
        # fallback produced each layer's contribution.
        provenance_summary = {
            "discoverer": "rule" if any(
                a.provenance == "rule" for a in profile.crisis_specific_aspects
            ) and not any(
                a.provenance == "llm" for a in profile.crisis_specific_aspects
            ) else ("llm" if any(a.provenance == "llm" for a in profile.crisis_specific_aspects) else "none"),
            "gap_detector": "rule" if any(
                a.provenance == "rule" for a in profile.gap_aspects
            ) and not any(
                a.provenance == "llm" for a in profile.gap_aspects
            ) else ("llm" if any(a.provenance == "llm" for a in profile.gap_aspects) else "none"),
            "differentiator": differentiation.get("source", "none") if isinstance(differentiation, dict) else "none",
            "prioritizer": prioritization.get("source", "none") if isinstance(prioritization, dict) else "none",
            "counts": {
                "crisis_specific_llm": sum(1 for a in profile.crisis_specific_aspects if a.provenance == "llm"),
                "crisis_specific_rule": sum(1 for a in profile.crisis_specific_aspects if a.provenance == "rule"),
                "gap_llm": sum(1 for a in profile.gap_aspects if a.provenance == "llm"),
                "gap_rule": sum(1 for a in profile.gap_aspects if a.provenance == "rule"),
                "crisis_specific_heading_like_dropped": len(dropped_heading_like),
            },
            # Names of those dropped items, so that an evaluation can audit the guard.
            "discoverer_dropped_heading_like": dropped_heading_like,
        }

        result = {
            "profile": profile.to_dict(),
            "differentiation": differentiation,
            "prioritization": prioritization,
            "provenance": provenance_summary,
            "crisis_subtype": subtype,
            # The Layer-2 template used and why, e.g. label "vector-borne (matched dengue)"
            "type_shared_template": resolve_type_shared_template(crisis_info),
            # Shown above the checklist when no template applies.
            "template_notice": NO_TEMPLATE_NOTICE if subtype == "unknown" else "",
            "pipeline_stages_completed": 3,
            # Legacy compatibility fields
            "predicted_aspects": [a.id for a in profile.all_aspects_sorted()[:10]],
            "aspect_weights": {a.id: a.weight for a in profile.all_aspects()},
            "sub_aspects": {a.id: a.sub_aspects for a in profile.all_aspects()},
            "specific_needs": aspects_def.get_supplies_suggestions(crisis_info),
            # Defensive: LLMs occasionally emit a JSON list when the prompt
            # expects a dict; coerce so the legacy fields stay well-formed.
            "adaptation_strategy": (
                prioritization.get("top_warnings", []) if isinstance(prioritization, dict) else []
            ),
            "action_recommendations": (
                (prioritization.get("action_timeline") or {}).get("immediate_0_24h", [])
                if isinstance(prioritization, dict) else []
            ),
        }

        logger.info(f"[Pipeline] Complete. Total aspects: {len(profile.all_aspects())}, "
                     f"Gaps: {len(profile.gap_aspects)}, "
                     f"Crisis-specific: {len(profile.crisis_specific_aspects)}")

        return result

    def _collect_historical_lessons(self, crises: List[Dict[str, Any]]) -> List[str]:
        """Extract lessons and complaints from historical crises."""
        lessons = []
        for crisis in crises:
            for field in ["lessons", "complaints"]:
                if crisis.get(field):
                    try:
                        data = json.loads(crisis[field]) if isinstance(crisis[field], str) else crisis[field]
                        if isinstance(data, list):
                            lessons.extend(data)
                        elif isinstance(data, str):
                            lessons.append(data)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        if isinstance(crisis[field], str):
                            lessons.append(crisis[field])
        return lessons

    def _apply_differentiation(self, profile: AspectProfile, diff: Dict[str, Any]):
        """Update the profile with differentiation results."""
        # Mark shared aspects
        if not isinstance(diff, dict):
            return

        def _entries(key):
            items = diff.get(key)
            return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []

        for shared in _entries("shared_aspects"):
            aspect_name = _text(shared.get("aspect_name"))
            if aspect_name:
                profile.shared_with_similar[aspect_name] = _str_list(shared.get("shared_with"))

        # Mark unique aspects
        for unique in _entries("unique_aspects"):
            profile.unique_to_this.append(_text(unique.get("aspect_name")))

        # Boost weights for reinforced aspects
        reinforced_names = [_text(r.get("aspect_name")) for r in _entries("reinforced_aspects")]
        for aspect in profile.all_aspects():
            if aspect.name_en in reinforced_names:
                aspect.weight = min(aspect.weight + 0.1, 1.0)
                if aspect.urgency == "medium":
                    aspect.urgency = "high"

    def get_aspects_visualization(self, aspects_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate visualization data from the pipeline result.
        """
        profile = aspects_result.get("profile", {})

        viz_data = {
            "layers": {
                "universal": [],
                "type_shared": [],
                "crisis_specific": [],
                "gap": [],
            },
            "categories": {},
            "priority_ranking": [],
        }

        # Organize by layer
        for layer_key in ["universal_aspects", "type_shared_aspects", "crisis_specific_aspects", "gap_aspects"]:
            layer_name = layer_key.replace("_aspects", "")
            for a in profile.get(layer_key, []):
                entry = {
                    "id": a.get("id", ""),
                    "name_en": a.get("name_en", ""),
                    "weight": a.get("weight", 0.5),
                    "urgency": a.get("urgency", "medium"),
                    "category": a.get("category", "general"),
                }
                viz_data["layers"][layer_name].append(entry)

                # Also group by category
                cat = a.get("category", "general")
                if cat not in viz_data["categories"]:
                    viz_data["categories"][cat] = []
                viz_data["categories"][cat].append(entry)

        # Priority ranking from prioritization
        prioritization = aspects_result.get("prioritization", {})
        viz_data["priority_ranking"] = prioritization.get("prioritized_aspects", [])

        return viz_data


aspect_adapter = AspectAdapterAgent()
