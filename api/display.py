"""What the web demo shows of a pipeline result.

Two steps, both applied by api/routes.py to the result of
``aspect_adapter.adapt_aspects`` before it is returned; neither changes the
pipeline or the evaluation, which never pass through the route.

``drop_placeholders`` removes text that a model copied from the example JSON
of a prompt ("Immediate action 1", "Critical supply 1", "Warning 2", ...)
from every list of strings in the result, and lists each string once.

``display_view`` adds what the page needs to show the checklist in order and
the origin of every item it lists:
  checklist     every item (Layers 1-3 and the warnings) in layer order, the
                default order, with its provenance and its place in the
                ranking of the priority stage;
  priority      the ranking of the priority stage (Stage 3), with who ranked
                each entry (model or rules); shown only as an option;
  action_plan   the four columns of the action plan, each entry with the
                item it belongs to and the origin of its text.
"""
import re
from typing import Any, Dict, List, Optional

from agents.aspect_prioritizer import TIMELINE_COLUMNS, build_action_timeline

LAYERS = (
    ("universal", "universal_aspects"),
    ("type_shared", "type_shared_aspects"),
    ("crisis_specific", "crisis_specific_aspects"),
    ("gap", "gap_aspects"),
)

# Example text of the prompts in agents/*.py, as a model may echo it.
_NUMBERED = re.compile(
    r"^(?:(?:immediate|short[- ]term|medium[- ]term|long[- ]term|specific|suggested|required|"
    r"critical|personnel|most important|key)\s+)?"
    r"(?:action|sub-aspect|resource|supply|requirement|warning|item|step)\s*\d+$",
    re.IGNORECASE,
)
_EXACT = {
    "sub-aspect...", "suggestion...", "aspect name", "historical crisis 1 name", "historical crisis 2 name",
    "english identifier_snake_case", "aspect_id",
}


def is_placeholder(text: str) -> bool:
    t = " ".join(text.split()).strip().rstrip(".")
    return bool(_NUMBERED.match(t)) or t.lower() in _EXACT or text.strip().lower() in _EXACT


def _clean_list(items: list) -> list:
    """A list of strings without placeholders, each string once; other lists unchanged."""
    if not items or not all(isinstance(x, str) for x in items):
        return items
    return list(dict.fromkeys(x for x in items if not is_placeholder(x)))


def _count_placeholders(obj) -> int:
    if isinstance(obj, dict):
        return sum(_count_placeholders(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_placeholders(v) for v in obj)
    return int(isinstance(obj, str) and is_placeholder(obj))


def _walk(obj):
    if isinstance(obj, dict):
        return {k: _walk(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return _clean_list([_walk(v) for v in obj])
    return obj


def drop_placeholders(result: Dict[str, Any]) -> Dict[str, Any]:
    """The result without prompt placeholders. If any were removed from the
    ranking, an entry left without actions gets its item's own suggested
    actions back, and the action plan is rebuilt from the cleaned entries."""
    if not isinstance(result, dict):
        return result
    cleaned = _walk(result)
    prio = cleaned.get("prioritization")
    if not isinstance(prio, dict) or not _count_placeholders(result.get("prioritization")):
        return cleaned
    actions = {a.get("id"): a.get("suggested_actions") for _, key in LAYERS
               for a in _aspects(cleaned.get("profile"), key)}
    entries = [e for e in prio.get("prioritized_aspects") or [] if isinstance(e, dict)]
    for e in entries:
        if not e.get("key_actions"):
            own = [x for x in actions.get(e.get("id")) or [] if isinstance(x, str)]
            if own:
                e["key_actions"] = own[:3]
    timeline = prio.get("action_timeline") if isinstance(prio.get("action_timeline"), dict) else {}
    prio["action_timeline"] = build_action_timeline(entries, given=timeline)
    return cleaned


def _aspects(profile, key) -> List[Dict[str, Any]]:
    items = profile.get(key) if isinstance(profile, dict) else None
    return [a for a in items if isinstance(a, dict) and a.get("id")] if isinstance(items, list) else []


def _strings(v) -> List[str]:
    return [x for x in v if isinstance(x, str) and x.strip()] if isinstance(v, list) else []


def display_view(result: Dict[str, Any]) -> Dict[str, Any]:
    profile = result.get("profile") if isinstance(result.get("profile"), dict) else {}
    prio = result.get("prioritization") if isinstance(result.get("prioritization"), dict) else {}
    entries = [e for e in prio.get("prioritized_aspects") or [] if isinstance(e, dict) and e.get("id")]

    items: Dict[str, Dict[str, Any]] = {}
    for layer, key in LAYERS:
        for a in _aspects(profile, key):
            items.setdefault(a["id"], {
                "id": a["id"], "name": a.get("name_en") or a["id"], "layer": layer,
                "provenance": a.get("provenance") if a.get("provenance") in ("system", "rule", "llm") else "unknown",
                "urgency": a.get("urgency"), "actions": _strings(a.get("suggested_actions")),
            })

    priority, seen = [], set()
    for e in entries:
        if e["id"] in items and e["id"] not in seen:
            seen.add(e["id"])
            priority.append({"id": e["id"], "rank": len(priority) + 1,
                             "ranked_by": "llm" if e.get("source") == "llm" else "rule",
                             "urgency": e.get("urgency"), "time_horizon": e.get("time_horizon")})
    # Items the ranking left out follow in layer order (as in the evaluation driver).
    for i in items:
        if i not in seen:
            priority.append({"id": i, "rank": len(priority) + 1, "ranked_by": "none",
                             "urgency": items[i]["urgency"], "time_horizon": None})
    rank_of = {p["id"]: p["rank"] for p in priority}

    checklist = []
    for n, item in enumerate(items.values(), 1):
        checklist.append({"rank": n, "id": item["id"], "name": item["name"], "layer": item["layer"],
                          "provenance": item["provenance"], "urgency": item["urgency"],
                          "priority_rank": rank_of.get(item["id"])})

    # Origin of each action in the plan: the item whose first action it is,
    # otherwise any item that lists it; text found in the item's own actions
    # has the item's provenance, other text came from the ranking stage.
    first_of: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        acts = _strings(e.get("key_actions"))
        if acts and acts[0] not in first_of and e["id"] in items:
            first_of[acts[0]] = e
    listed_by: Dict[str, str] = {}
    for item in items.values():
        for act in item["actions"]:
            listed_by.setdefault(act, item["id"])
    stage_source = "llm" if prio.get("source") == "llm" else "rule"

    def origin(text: str) -> Dict[str, Any]:
        entry = first_of.get(text)
        aspect_id = entry["id"] if entry else listed_by.get(text)
        item = items.get(aspect_id) if aspect_id else None
        if item and text in item["actions"]:
            prov = item["provenance"]
        elif entry:
            prov = "llm" if entry.get("source") == "llm" else "rule"
        else:
            prov = stage_source
        return {"text": text, "aspect_id": aspect_id, "aspect_name": item["name"] if item else None,
                "provenance": prov}

    timeline = prio.get("action_timeline") if isinstance(prio.get("action_timeline"), dict) else {}
    action_plan = {key: [origin(t) for t in _strings(timeline.get(key))] for key, _, _ in TIMELINE_COLUMNS}

    return {
        "default_order": "layer",
        "checklist": checklist,
        "priority": priority,
        "priority_ranked_by": {
            "llm": sum(1 for p in priority if p["ranked_by"] == "llm"),
            "rule": sum(1 for p in priority if p["ranked_by"] == "rule"),
        },
        "action_plan": action_plan,
    }
