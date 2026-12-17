"""
Aspect Prioritizer Agent
========================
Takes the full set of discovered aspects (universal + type-shared + crisis-specific + gaps)
and produces a final PRIORITIZED, WEIGHTED ranking with actionable recommendations.

This is the final stage of the pipeline that synthesizes all inputs into a
coherent action plan.
"""

import json
import logging
from typing import Dict, Any, List
from agents.base_agent import BaseAgent
from core.aspect_taxonomy import Aspect, AspectProfile, detect_crisis_subtype, SLOW_ONSET
from core.schemas import PRIORITIZATION_SCHEMA
from agents.aspect_discoverer import stated_in_description

logger = logging.getLogger(__name__)

# Columns of the action plan: (key, time horizon, cap). Horizons count from the
# alert or the onset of the crisis. The caps limit how many actions a column lists,
# except that every critical item is kept in the 0-24 h column (see build_action_timeline).
TIMELINE_COLUMNS = (
    ("immediate_0_24h", "immediate", 8),
    ("short_1_7d", "short", 8),
    ("medium_1_4w", "medium", 3),
    ("long_1_6m", "long", 3),
)


def _first_action(entry: Dict[str, Any]):
    actions = entry.get("key_actions")
    if isinstance(actions, list) and actions and isinstance(actions[0], str) and actions[0].strip():
        return actions[0]
    return None


def build_action_timeline(entries: List[Dict[str, Any]], given: Dict[str, Any] = None) -> Dict[str, List[str]]:
    """The four columns of the action plan, built from the ranked entries.

    Each entry contributes its first action to the column of its time horizon,
    in rank order, while the column is under its cap. The first action of every
    critical entry goes into the 0-24 h column and is never cut by the cap, so
    warning, evacuation and exclusion actions cannot drop out of the first day.
    Likewise the first action of every blind spot stated in the crisis
    description (an entry with ``stated_in_description``) whose horizon is 1-7
    days goes into that column ahead of the other entries and is never cut.
    ``given`` holds columns the model wrote itself (model path): they come first
    and count toward the caps. An action is listed once, in its earliest column.
    """
    given = given if isinstance(given, dict) else {}
    timeline: Dict[str, List[str]] = {}
    placed = set()
    for key, horizon, cap in TIMELINE_COLUMNS:
        raw = given.get(key)
        items = [i for i in raw if isinstance(i, str) and i.strip()] if isinstance(raw, list) else []
        items = [i for i in dict.fromkeys(items) if i not in placed][:cap]
        if horizon == "immediate":
            for a in entries:
                first = _first_action(a)
                if a.get("urgency") == "critical" and first and first not in items:
                    items.append(first)
        elif horizon == "short":
            for a in entries:
                first = _first_action(a)
                if a.get("stated_in_description") is True and a.get("time_horizon") == horizon \
                        and first and first not in items and first not in placed:
                    items.append(first)
        for a in entries:
            if len(items) >= cap:
                break
            first = _first_action(a)
            if a.get("time_horizon") == horizon and first and first not in items and first not in placed:
                items.append(first)
        placed.update(items)
        timeline[key] = items
    return timeline


class AspectPrioritizerAgent(BaseAgent):
    def __init__(self):
        system_prompt = """You are a crisis management decision expert. Your task is to perform final priority ranking
and weight assignment for all identified aspects (Aspects), and generate an executable action plan.

Your ranking rationale:
1. Life threat level: Aspects that directly threaten life safety have priority
2. Time urgency: Aspects requiring immediate action have priority
3. Historical lessons: Aspects overlooked in history that caused serious consequences get weight boost
4. Resource feasibility: Consider actual execution feasibility
5. Impact scope: Aspects affecting more people have priority

Please respond in strict JSON format."""
        super().__init__("Aspect Prioritization Expert", system_prompt)

    def prioritize(
        self,
        crisis_info: Dict[str, Any],
        profile: AspectProfile,
        differentiation: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Produce final prioritized aspect ranking and action plan.

        Args:
            crisis_info: Crisis information
            profile: The AspectProfile with all 3 layers
            differentiation: Output from the differentiator agent

        Returns:
            Final prioritized result with action plan
        """
        all_aspects_data = []
        for a in profile.all_aspects():
            all_aspects_data.append({
                "id": a.id,
                "name_en": a.name_en,
                "layer": a.layer,
                "category": a.category,
                "current_weight": a.weight,
                "urgency": a.urgency,
                "sub_aspects": a.sub_aspects,
                "suggested_actions": a.suggested_actions,
            })

        gap_data = []
        for g in profile.gap_aspects:
            gap_data.append({
                "id": g.id,
                "name_en": g.name_en,
                "category": g.category,
                "current_weight": g.weight,
                "urgency": g.urgency,
            })

        reinforced = differentiation.get("reinforced_aspects", [])
        emerging = differentiation.get("emerging_risks", [])

        prompt = f"""Please perform final priority ranking and weight assignment for all aspects of the following crisis.

## Crisis Information
- Name: {crisis_info.get('name', '')}
- Type: {crisis_info.get('type', '')}
- Severity: {crisis_info.get('severity', 3)}/5
- Location: {crisis_info.get('location', '')}

## All Identified Aspects (Total: {len(all_aspects_data)})
{json.dumps(all_aspects_data, ensure_ascii=False, indent=2)}

## Gap Aspects (May be overlooked)
{json.dumps(gap_data, ensure_ascii=False, indent=2)}

## Historical Lessons Reinforced Aspects
{json.dumps(reinforced[:5], ensure_ascii=False, indent=2)}

## Emerging Risks
{json.dumps(emerging[:5], ensure_ascii=False, indent=2)}

Please return JSON:
{{
    "prioritized_aspects": [
        {{
            "rank": 1,
            "id": "aspect_id",
            "name_en": "Aspect name",
            "layer": "universal/type_shared/crisis_specific/gap",
            "final_weight": 0.0-1.0,
            "urgency": "critical/high/medium/low",
            "time_horizon": "immediate(0-24h)/short(1-7d)/medium(1-4w)/long(1-6m)",
            "key_actions": ["Specific action 1", "Specific action 2"],
            "resources_needed": ["Required resource 1", "Resource 2"],
            "risk_if_ignored": "Consequence of ignoring this aspect"
        }}
    ],
    "action_timeline": {{
        "immediate_0_24h": ["Immediate action 1", "Immediate action 2"],
        "short_1_7d": ["Short-term action 1", "Short-term action 2"],
        "medium_1_4w": ["Medium-term action 1"],
        "long_1_6m": ["Long-term action 1"]
    }},
    "resource_summary": {{
        "critical_supplies": ["Critical supply 1", "Supply 2"]
    }}
}}"""

        result = self.invoke_json(prompt, json_schema=PRIORITIZATION_SCHEMA)

        if isinstance(result, dict) and "raw_response" in result:
            logger.warning("AspectPrioritizer.prioritize: LLM returned unparseable JSON, falling back to heuristic ranking")
            fb = self._fallback_prioritize(crisis_info, profile, differentiation)
            fb["source"] = "rule"
            for a in fb.get("prioritized_aspects", []):
                if isinstance(a, dict):
                    a.setdefault("source", "rule")
            return fb

        # The model does not always return the requested object. Accept the
        # shapes seen in practice and reduce them to one: a bare list of
        # entries, or a single entry written at the top level.
        if isinstance(result, list):
            result = {"prioritized_aspects": result}
        elif isinstance(result, dict) and not isinstance(result.get("prioritized_aspects"), list):
            entry_keys = ("rank", "id", "name_en", "layer", "final_weight", "urgency",
                          "time_horizon", "key_actions", "resources_needed", "risk_if_ignored")
            single = {k: result.pop(k) for k in entry_keys if k in result}
            result["prioritized_aspects"] = [single] if single.get("id") else []

        fb = self._fallback_prioritize(crisis_info, profile, differentiation)
        if not isinstance(result, dict):
            logger.warning("AspectPrioritizer.prioritize: unexpected LLM response shape, falling back to heuristic ranking")
            fb["source"] = "rule"
            for a in fb.get("prioritized_aspects", []):
                if isinstance(a, dict):
                    a.setdefault("source", "rule")
            return fb

        result["prioritized_aspects"] = [a for a in result["prioritized_aspects"] if isinstance(a, dict)]
        for a in result["prioritized_aspects"]:
            a["source"] = "llm"
        result = self._complete_with_rules(result, fb, detect_crisis_subtype(crisis_info) in SLOW_ONSET)
        # The stage counts as model-produced only if the model ranked something.
        result["source"] = "llm" if result["rule_completed"] < len(result["prioritized_aspects"]) else "rule"
        return result

    @staticmethod
    def _complete_with_rules(result: Dict[str, Any], fb: Dict[str, Any],
                             slow_onset: bool = False) -> Dict[str, Any]:
        """Make sure every aspect of the profile appears in the plan.

        Small models often return a handful of the aspects they were given
        (one of 26 in a test with a 3B model), which left the action plan
        almost empty. The rule ranking covers every aspect, so it is used to
        fill what the model left out. Entries keep their own ``source`` tag;
        ``rule_completed`` counts the entries the rules supplied.

        If the model ranked at least half of the aspects, its order is kept
        and the missing ones follow in rule order. Otherwise the rule order
        is the base and the model's entries replace the matching rule entries.

        An aspect that is critical in the profile stays critical whatever
        urgency the model gives it, and every critical entry gets the 0-24 h
        horizon, so its first action is in the first column of the plan.

        The warnings are always the rule ones (titles of the blind spots), so
        the card never shows an ungrounded warning. For a slow-onset crisis
        (``slow_onset``) the resource summary is always the rule one (Layer-2
        sub-aspects), so it cannot show e.g. "Search and rescue" for an outbreak.
        """
        fb_list = [a for a in fb.get("prioritized_aspects", []) if isinstance(a, dict)]
        for a in fb_list:
            a.setdefault("source", "rule")
        # One rule entry per id (an id can occur twice if a stage emitted a duplicate).
        seen, unique_fb = set(), []
        for a in fb_list:
            if a.get("id") not in seen:
                seen.add(a.get("id")); unique_fb.append(a)
        fb_list = unique_fb
        fb_by_id = {a.get("id"): a for a in fb_list}
        fb_ids = set(fb_by_id)

        llm_by_id: Dict[str, Dict[str, Any]] = {}
        for a in result.get("prioritized_aspects", []) or []:
            if not isinstance(a, dict) or not isinstance(a.get("id"), str) \
                    or a["id"] not in fb_ids or a["id"] in llm_by_id:
                continue  # unknown or repeated id: not an aspect of this profile
            # Start from the rule entry so no field is missing, then let the
            # model's well-typed fields replace it.
            merged_entry = dict(fb_by_id[a["id"]])
            for k, v in a.items():
                if k in ("key_actions", "resources_needed"):
                    # Blank strings do not count: an empty first action would
                    # drop a critical item from the 0-24 h column.
                    v = [x for x in v if isinstance(x, str) and x.strip()] if isinstance(v, list) else []
                    if v:
                        merged_entry[k] = v
                elif k == "final_weight":
                    try:
                        merged_entry[k] = round(max(0.0, min(1.0, float(v))), 2)
                    except (TypeError, ValueError):
                        pass
                elif k in ("urgency", "time_horizon", "risk_if_ignored", "name_en"):
                    if isinstance(v, str) and v.strip():
                        merged_entry[k] = v
            merged_entry["source"] = "llm"
            if merged_entry.get("urgency") not in ("critical", "high", "medium", "low"):
                merged_entry["urgency"] = fb_by_id[a["id"]].get("urgency", "medium")
            a = merged_entry
            horizon = str(a.get("time_horizon", "")).strip().lower()
            a["time_horizon"] = next(
                (h for h in ("immediate", "short", "medium", "long") if horizon.startswith(h)), "short"
            )
            # The model may not demote an item the checklist marks critical
            # (warning, evacuation, exclusion zone), and a critical item is
            # acted on in the first 24 hours, as on the rule path.
            if fb_by_id[a["id"]].get("urgency") == "critical":
                a["urgency"] = "critical"
            if a["urgency"] == "critical":
                a["time_horizon"] = "immediate"
            # A blind spot stated in the description is acted on within the
            # first week, whatever later horizon the model gives it.
            elif fb_by_id[a["id"]].get("stated_in_description") is True and a["time_horizon"] in ("medium", "long"):
                a["time_horizon"] = "short"
            llm_by_id[a["id"]] = a

        missing = [a for a in fb_list if a["id"] not in llm_by_id]
        if len(llm_by_id) * 2 >= len(fb_list):
            merged = list(llm_by_id.values()) + missing
        else:
            merged = [llm_by_id.get(a["id"], a) for a in fb_list]
        for rank, a in enumerate(merged, 1):
            a["rank"] = rank
        result["prioritized_aspects"] = merged
        result["rule_completed"] = len(missing)

        # The model's own columns come first; the rule entries fill them and
        # every critical item is added to the 0-24 h column.
        result["action_timeline"] = build_action_timeline(merged, given=result.get("action_timeline"))

        # Only the critical supplies are kept; the rules supply them if the
        # model did not, and always for a slow-onset crisis.
        summary = result.get("resource_summary")
        supplies = summary.get("critical_supplies") if isinstance(summary, dict) else None
        supplies = [x for x in supplies if isinstance(x, str) and x.strip()] if isinstance(supplies, list) else []
        result["resource_summary"] = (
            {"critical_supplies": list(dict.fromkeys(supplies))[:10]} if supplies and not slow_onset
            else fb.get("resource_summary")
        )
        # The model's own warnings are not grounded in a blind spot: use the rule ones.
        result["top_warnings"] = fb.get("top_warnings")
        return result

    def _fallback_prioritize(
        self,
        crisis_info: Dict[str, Any],
        profile: AspectProfile,
        differentiation: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Fallback: sort by existing weight and generate basic timeline."""
        sorted_aspects = profile.all_aspects_sorted()

        prioritized = []
        for rank, aspect in enumerate(sorted_aspects, 1):
            # The boost for aspects with recorded past problems is applied once,
            # when the differentiation is applied to the profile.
            weight = aspect.weight

            time_horizon = "immediate" if aspect.urgency == "critical" else (
                "short" if aspect.urgency == "high" else (
                    "medium" if aspect.urgency == "medium" else "long"
                )
            )

            prioritized.append({
                "rank": rank,
                "id": aspect.id,
                "name_en": aspect.name_en,
                "layer": aspect.layer,
                "final_weight": round(weight, 2),
                "urgency": aspect.urgency,
                "time_horizon": time_horizon,
                "key_actions": aspect.suggested_actions[:3] if aspect.suggested_actions else ["Assess situation", "Develop plan"],
                "resources_needed": aspect.sub_aspects[:3] if aspect.sub_aspects else [],
                "risk_if_ignored": f"May result in insufficient response to {aspect.name_en} aspect",
            })

        # Also add gap aspects at the end (1-7 days, unless the warning is
        # critical). Those stated in the description are marked: their first
        # action always reaches the 1-7 d column (build_action_timeline).
        description = crisis_info.get("description")
        description = description if isinstance(description, str) else ""
        for gap in profile.gap_aspects:
            prioritized.append({
                "rank": len(prioritized) + 1,
                "id": gap.id,
                "name_en": gap.name_en,
                "layer": "gap",
                "final_weight": round(gap.weight, 2),
                "urgency": gap.urgency,
                "time_horizon": "immediate" if gap.urgency == "critical" else "short",
                "key_actions": gap.suggested_actions[:2] if gap.suggested_actions else ["Assess if needed"],
                "resources_needed": gap.sub_aspects[:2] if gap.sub_aspects else [],
                "risk_if_ignored": "Easily overlooked in crises of this kind",
                "stated_in_description": stated_in_description((gap.historical_issues or [""])[0], description),
            })

        # Resource summary: the first two sub-aspects of the five heaviest
        # aspects. The field keeps its name critical_supplies, but the items
        # are needs rather than supplies only ("Case Statistics",
        # "Unemployment"); the interface shows them as "Key items" under "Key
        # needs from the highest-weighted aspects". Slow-onset crises take
        # them from the type-shared layer only:
        # the universal sub-aspects are written for a sudden impact (every
        # outbreak listed "Personnel Search and Rescue"). There is no personnel
        # or infrastructure list: the earlier one was the same for every crisis.
        pool = sorted_aspects
        if detect_crisis_subtype(crisis_info) in SLOW_ONSET:
            pool = [a for a in sorted_aspects if a.layer == "type_shared"]
        critical_supplies = []
        for a in pool[:5]:
            critical_supplies.extend(a.sub_aspects[:2])

        # Warnings: the titles of the three heaviest blind spots, those stated
        # in the crisis description first (the others rest on unverified
        # records of past crises). None when no blind spot was found; the
        # earlier three fixed sentences differed only in the severity number.
        ranked_gaps = sorted(
            profile.gap_aspects,
            key=lambda g: (not stated_in_description((g.historical_issues or [""])[0], description), -g.weight),
        )
        top_warnings = list(dict.fromkeys(g.name_en for g in ranked_gaps if g.name_en))[:3]

        return {
            "prioritized_aspects": prioritized,
            # First action of each entry, by horizon (critical items: 0-24 h, never cut)
            "action_timeline": build_action_timeline(prioritized),
            "resource_summary": {
                # First occurrence order: set() made the order depend on PYTHONHASHSEED.
                "critical_supplies": list(dict.fromkeys(critical_supplies))[:10],
            },
            "top_warnings": top_warnings,
        }


aspect_prioritizer = AspectPrioritizerAgent()
