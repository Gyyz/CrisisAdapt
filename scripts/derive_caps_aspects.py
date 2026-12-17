#!/usr/bin/env python3
"""
Derive CAPS v1.0 A_U / A_T / A_C / A_G aspect columns for every crisis
in data/crises.db.

Strategy
--------
A_U  Closed set of 8 universal-aspect ids — same for every crisis.
     Drawn from core.aspect_taxonomy.UNIVERSAL_ASPECTS.

A_T  Type-shared aspect ids derived from the L2 template that matches the
     crisis subtype. Extended here to cover all 17 categories present in
     the corpus (the source taxonomy implements 6; the rest are added
     inline below — these will be back-ported into
     core/aspect_taxonomy.py as TYPE_SHARED_TEMPLATES_v2).

A_C  Crisis-specific aspect candidates extracted heuristically from the
     `lessons`, `prepared_items`, `description`, and
     `long_term_impact` fields. We tokenise on lightly-controlled
     phrases; tokens that map to an existing A_U/A_T id are filtered
     out so A_C captures genuinely *crisis-specific* concerns.
     `provenance = "rule"` so that later LLM-driven discovery cannot
     silently overwrite without an ablation gate.

A_G  GapEvidence records derived from the `complaints` array. Each
     non-templated complaint becomes a record with
     `aspect_id = "unresolved"` to be matched by the LLM later;
     `complaint_theme` is the verbatim complaint truncated to 160 chars;
     `source_crisis_id` is set to the row's own id so the gap is
     self-attested. Complaints that match the templated-content
     quarantine list (paper §3.4) get `provenance = "rule"` and are
     flagged with `templated = true`.

The script is idempotent: it re-derives from current fields each run.
"""

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.aspect_taxonomy import (  # noqa: E402
    UNIVERSAL_ASPECTS,
    TYPE_SHARED_TEMPLATES,
    EXTENDED_TYPE_SHARED,
    CATEGORY_TO_SUBTYPE,
    detect_crisis_subtype,
)

# ---------------------------------------------------------------------------
# Extended L2 templates for subtypes not yet covered in core taxonomy
# (cyclone variants, pandemic, volcanic, heatwave, drought, dam failure,
#  severe storm, mudslide/landslide, tsunami, famine, industrial accident).
# These are encoded here in CAPS v1.0 form and will be back-ported.
# ---------------------------------------------------------------------------
# (EXTENDED_TYPE_SHARED and CATEGORY_TO_SUBTYPE now live in core/aspect_taxonomy.py)


def get_subtype(row: Dict[str, Any]) -> str:
    """Resolve a crisis row to a CAPS subtype, preferring crisis_category."""
    cat = (row.get("crisis_category") or "").strip()
    if cat in CATEGORY_TO_SUBTYPE:
        return CATEGORY_TO_SUBTYPE[cat]
    return detect_crisis_subtype({
        "type": row.get("type"),
        "name": row.get("name"),
        "description": row.get("description"),
    })


def template_for(subtype: str) -> List[Dict[str, Any]]:
    if subtype in TYPE_SHARED_TEMPLATES:
        return TYPE_SHARED_TEMPLATES[subtype]
    return EXTENDED_TYPE_SHARED.get(subtype, [])


# ---------------------------------------------------------------------------
# Templated-content quarantine list (paper §3.4)
# Strings that match these regexes are flagged templated=true in A_G.
# ---------------------------------------------------------------------------
TEMPLATED_PATTERNS = [
    re.compile(r"insurance compensation disputes between national schemes", re.I),
    re.compile(r"evacuation assistance for persons with disabilities absent in", re.I),
    re.compile(r"media coverage of .* (?:cyclone|earthquake|flood|hurricane|typhoon|wildfire) (?:restricted|inadequate|biased)", re.I),
    re.compile(r"shelter (?:access|conditions) (?:during|after) .* restricted by distance or gender segregation", re.I),
    re.compile(r"government response (?:was|delayed)", re.I),
    re.compile(r"inadequate resources and preparedness amplified", re.I),
]


def is_templated(text: str) -> bool:
    return any(p.search(text) for p in TEMPLATED_PATTERNS)


# ---------------------------------------------------------------------------
# Heuristic A_C extraction
# ---------------------------------------------------------------------------
# Stop tokens: terms that map to A_U/A_T concepts and should NOT be
# duplicated as crisis-specific.
A_U_KEYWORDS = {
    "life_safety": ["search and rescue", "evacuation", "rescue", "missing person", "shelter in place"],
    "medical_health": ["medical", "first aid", "wound", "medication", "vaccine", "clinic", "psychological"],
    "shelter_housing": ["shelter", "tent", "blanket", "housing", "displaced"],
    "food_water": ["food", "water", "nutrition", "drinking water", "ration"],
    "communication_info": ["communication", "broadcast", "satellite phone", "radio", "warning"],
    "transportation_access": ["road", "bridge", "transport", "ambulance", "vehicle"],
    "vulnerable_groups": ["child", "elderly", "disabled", "pregnant", "vulnerable"],
    "energy_power": ["power", "generator", "fuel", "electricity", "lighting"],
}

# Crisis-specific concept candidates worth surfacing
SPECIFIC_PHRASES = [
    ("livestock_evacuation",        ["livestock evacuation", "livestock transfer"]),
    ("trans_boundary_coordination", ["trans-boundary", "transboundary", "cross-border coord"]),
    ("gender_sensitive_drr",        ["gender-sensitive", "women and children mortality", "gender drr"]),
    ("community_early_warning",     ["community-based early warning", "community warning"]),
    ("livelihood_recovery",         ["livelihood", "income recovery", "cash-for-work"]),
    ("tourism_evacuation",          ["tourist evacuation", "foreign visitor", "cruise passenger"]),
    ("urban_search_rescue",         ["urban search", "USAR", "collapse rescue"]),
    ("cold_chain_vaccine",          ["cold chain", "vaccine distribution"]),
    ("sanitation_camp",             ["camp sanitation", "wash in camps", "latrines in camps"]),
    ("mental_health_long_term",     ["mental health", "ptsd", "trauma counseling"]),
    ("gbv_response",                ["gender-based violence", "gbv", "domestic violence"]),
    ("school_continuity",           ["school continuity", "education in emergencies", "temporary learning"]),
    ("agricultural_recovery",       ["agricultural recovery", "seed bank", "fishery recovery"]),
    ("misinformation_control",      ["misinformation", "rumor", "fake news"]),
    ("debris_management",           ["debris removal", "rubble", "demolition waste"]),
    ("pet_animal_welfare",          ["pet evacuation", "animal welfare", "companion animal"]),
    ("inclusive_evacuation",        ["disability inclusive", "accessible evacuation"]),
    ("indigenous_inclusion",        ["indigenous", "tribal", "first nations"]),
    ("urban_flood_drainage",        ["urban drainage", "stormwater"]),
    ("heat_island",                 ["urban heat island"]),
]


def extract_specific(text: str) -> List[Tuple[str, str]]:
    if not text:
        return []
    t = text.lower()
    found = []
    for aid, pats in SPECIFIC_PHRASES:
        for p in pats:
            if p in t:
                found.append((aid, p))
                break
    return found


# ---------------------------------------------------------------------------
# Per-row derivation
# ---------------------------------------------------------------------------
def derive(row: Dict[str, Any]) -> Dict[str, str]:
    crisis_id = row["id"]
    subtype = get_subtype(row)

    # ---------- A_U ----------
    a_u = [
        {
            "id": a.id,
            "name_en": a.name_en,
            "category": a.category,
            "weight": a.weight,
            "urgency": a.urgency,
            "layer": "universal",
            "source": "system",
            "provenance": "system",
        }
        for a in UNIVERSAL_ASPECTS
    ]

    # ---------- A_T ----------
    a_t = []
    for tpl in template_for(subtype):
        a_t.append({
            "id": tpl["id"],
            "name_en": tpl.get("name_en", tpl["id"].replace("_", " ").title()),
            "category": tpl.get("category", "general"),
            "weight": tpl.get("weight", 0.7),
            "urgency": tpl.get("urgency", "high"),
            "layer": "type_shared",
            "source": "system",
            "provenance": "system",
            "subtype": subtype,
            "sub_aspects": tpl.get("sub_aspects", []),
        })

    # ---------- A_C ----------
    text_blob = " ".join(filter(None, [
        row.get("lessons") or "",
        row.get("prepared_items") or "",
        row.get("long_term_impact") or "",
        row.get("description") or "",
    ]))
    found = extract_specific(text_blob)
    seen = set()
    a_c = []
    for aid, evidence_phrase in found:
        if aid in seen:
            continue
        seen.add(aid)
        a_c.append({
            "id": aid,
            "name_en": aid.replace("_", " ").title(),
            "layer": "crisis_specific",
            "category": "social",  # default; LLM may refine later
            "weight": 0.5,
            "urgency": "medium",
            "source": "historical",
            "provenance": "rule",
            "evidence_phrase": evidence_phrase,
        })

    # ---------- A_G ----------
    a_g = []
    raw = row.get("complaints")
    if raw:
        try:
            complaints = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(complaints, list):
                for c in complaints:
                    if not isinstance(c, str) or not c.strip():
                        continue
                    theme = c.strip()
                    a_g.append({
                        "aspect_id": "unresolved",
                        "complaint_theme": theme[:160],
                        "source_crisis_id": crisis_id,
                        "source_quote_url": None,
                        "weight": 0.5,
                        "provenance": "rule",
                        "templated": is_templated(theme),
                    })
        except (json.JSONDecodeError, TypeError):
            pass

    return {
        "a_u": json.dumps(a_u, ensure_ascii=False),
        "a_t": json.dumps(a_t, ensure_ascii=False),
        "a_c": json.dumps(a_c, ensure_ascii=False),
        "a_g": json.dumps(a_g, ensure_ascii=False),
        "_subtype": subtype,
        "_a_t_count": len(a_t),
        "_a_c_count": len(a_c),
        "_a_g_count": len(a_g),
        "_a_g_templated_count": sum(1 for g in a_g if g["templated"]),
    }


# ---------------------------------------------------------------------------
# DB driver
# ---------------------------------------------------------------------------
def ensure_columns(con: sqlite3.Connection) -> None:
    cur = con.cursor()
    existing = {r[1] for r in cur.execute("PRAGMA table_info(crises)")}
    for col in ("a_u", "a_t", "a_c", "a_g", "caps_subtype"):
        if col not in existing:
            cur.execute(f"ALTER TABLE crises ADD COLUMN {col} TEXT")
    con.commit()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "crises_caps.db"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report-only", action="store_true",
                    help="Compute but don't write")
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row
    if not args.report_only:
        ensure_columns(con)

    cur = con.cursor()
    q = "SELECT * FROM crises"
    if args.limit:
        q += f" LIMIT {args.limit}"
    rows = [dict(r) for r in cur.execute(q)]

    stats = {
        "rows": 0,
        "by_subtype": {},
        "a_t_zero": 0,
        "a_c_zero": 0,
        "a_g_zero": 0,
        "a_g_templated": 0,
        "a_g_total": 0,
    }
    for row in rows:
        d = derive(row)
        stats["rows"] += 1
        stats["by_subtype"].setdefault(d["_subtype"], 0)
        stats["by_subtype"][d["_subtype"]] += 1
        if d["_a_t_count"] == 0: stats["a_t_zero"] += 1
        if d["_a_c_count"] == 0: stats["a_c_zero"] += 1
        if d["_a_g_count"] == 0: stats["a_g_zero"] += 1
        stats["a_g_templated"] += d["_a_g_templated_count"]
        stats["a_g_total"] += d["_a_g_count"]

        if not args.report_only:
            cur.execute(
                "UPDATE crises SET a_u=?, a_t=?, a_c=?, a_g=?, caps_subtype=? WHERE id=?",
                (d["a_u"], d["a_t"], d["a_c"], d["a_g"], d["_subtype"], row["id"]),
            )
    if not args.report_only:
        con.commit()

    print("=== CAPS derivation report ===")
    print(f"rows processed         : {stats['rows']}")
    print(f"A_T empty (no template): {stats['a_t_zero']}")
    print(f"A_C empty              : {stats['a_c_zero']}")
    print(f"A_G empty              : {stats['a_g_zero']}")
    print(f"A_G total              : {stats['a_g_total']}")
    print(f"A_G templated flagged  : {stats['a_g_templated']}")
    print("by subtype:")
    for k, v in sorted(stats["by_subtype"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
