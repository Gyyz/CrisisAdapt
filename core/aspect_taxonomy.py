"""
Dynamic 3-Layer Aspect Taxonomy Engine
=======================================
Layer 1 (Universal): Aspects ALL crises share (safety, medical, shelter, communication, ...)
Layer 2 (Type-Shared): Aspects shared by crises of the SAME TYPE (e.g., all earthquakes need search-and-rescue)
Layer 3 (Crisis-Specific): Aspects UNIQUE to THIS particular crisis instance (e.g., a winter earthquake adds hypothermia/heating)

The taxonomy enables:
- Discovering aspects dynamically via LLM rather than relying on static dictionaries
- Clearly separating what's universal vs. what's crisis-specific
- Learning new aspects from each crisis and feeding them back

──────────────────────────────────────────────────────────────────────
Note on the "Gap" concept (refactored 2026-04-27, P1-9 round 1)
──────────────────────────────────────────────────────────────────────
Per the round-1 internal review: a "gap" is
*not* a fourth Aspect layer in the same partition as
{universal, type_shared, crisis_specific}. A gap is a piece of
*evidence* (a complaint theme, a lessons-learned snippet from a past
crisis) that an existing Aspect was historically under-served. It is
a cross-cutting annotation, not a category mate. The original
schema's `gap_aspects: List[Aspect]` is therefore a category mistake
(the review gives the full ontological argument).

This module now models that distinction explicitly:

  - `GapEvidence` is the proper data model: each row links an existing
    Aspect to the historical complaint / lesson that justifies
    flagging it as gap-prone.
  - `AspectProfile.gap_evidence` carries the structured form.
  - `AspectProfile.gap_aspects` is retained as a *denormalised view*
    (a list of Aspect dicts derived from `gap_evidence`) so the
    running app's existing UI / API contract keeps working.

When the running app eventually consumes `gap_evidence` directly, the
denormalised `gap_aspects` field can be dropped without further
migration.
"""

import re
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
import json


@dataclass
class Aspect:
    """A single aspect with metadata."""
    id: str
    name: str
    name_en: str
    description: str
    layer: str  # "universal", "type_shared", "crisis_specific"
    category: str  # e.g., "medical", "logistics", "social", "environmental"
    weight: float = 0.5  # 0.0 - 1.0 importance
    urgency: str = "medium"  # "critical", "high", "medium", "low"
    source: str = "system"  # ontological origin: "system", "llm_discovered", "historical", "media"
    # Runtime provenance — was this aspect produced by the actual LLM call or by
    # the rule-based fallback? Required by the ablation framework so that an
    # ablation labelled "-LLM" cannot be silently rescued by heuristics.
    # Allowed values: "llm", "rule", "system" (taxonomy-defined, no LLM/fallback distinction).
    provenance: str = "system"
    sub_aspects: List[str] = field(default_factory=list)
    suggested_actions: List[str] = field(default_factory=list)
    historical_issues: List[str] = field(default_factory=list)  # known problems from past crises

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GapEvidence:
    """A single piece of evidence that an existing Aspect was
    historically under-served and is at risk of being under-served
    again on the current crisis.

    Per the round-1 ontology review: this is the *correct*
    data model for "gap". A gap is provenance attached to an Aspect,
    not a separate kind of Aspect.

    Fields
    ------
    aspect_id
        ID of the Aspect (Universal / TypeShared / CrisisSpecific) that
        the historical complaint or lesson points to. Required.
    complaint_theme
        Short label classifying the failure pattern (e.g.
        "slow_distribution", "info_blackout", "ppe_shortage"). Free
        text but encouraged to come from a small controlled vocabulary
        once one is established.
    source_crisis_id
        ID of the historical crisis the evidence comes from. NULL when
        the evidence is from outside the corpus (e.g. a Sphere
        appendix).
    source_quote_url
        URL of the verbatim quote (a `complaints` field cell, an IFRC
        AAR PDF, etc.). NULL pending verification but encouraged.
    weight
        How strongly this evidence supports flagging the Aspect; in
        [0, 1].
    """
    aspect_id: str
    complaint_theme: str
    source_crisis_id: Optional[int] = None
    source_quote_url: Optional[str] = None
    weight: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AspectProfile:
    """Complete aspect profile for a crisis — the output of the discovery pipeline."""
    crisis_id: Optional[int]
    crisis_name: str
    crisis_type: str
    universal_aspects: List[Aspect] = field(default_factory=list)
    type_shared_aspects: List[Aspect] = field(default_factory=list)
    crisis_specific_aspects: List[Aspect] = field(default_factory=list)
    shared_with_similar: Dict[str, List[str]] = field(default_factory=dict)  # aspect_id -> list of similar crisis names
    unique_to_this: List[str] = field(default_factory=list)  # aspect_ids unique to this crisis
    # Cross-cutting evidence that an Aspect was historically
    # under-served. The canonical form of the "gap" concept.
    gap_evidence: List["GapEvidence"] = field(default_factory=list)
    # Legacy denormalised view: callers (UI/API) that pre-date the
    # round-1 refactor still expect a list of Aspect-shaped objects
    # under `gap_aspects`. We keep populating it from `gap_evidence`
    # in `AspectAdapter` so no UI breaks; new code should read
    # `gap_evidence` directly.
    gap_aspects: List[Aspect] = field(default_factory=list)

    def all_aspects(self) -> List[Aspect]:
        return self.universal_aspects + self.type_shared_aspects + self.crisis_specific_aspects

    def all_aspects_sorted(self) -> List[Aspect]:
        """All aspects sorted by weight (highest first)."""
        return sorted(self.all_aspects(), key=lambda a: a.weight, reverse=True)

    def critical_aspects(self) -> List[Aspect]:
        return [a for a in self.all_aspects() if a.urgency == "critical"]

    def by_category(self) -> Dict[str, List[Aspect]]:
        result = {}
        for a in self.all_aspects_sorted():
            result.setdefault(a.category, []).append(a)
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "crisis_id": self.crisis_id,
            "crisis_name": self.crisis_name,
            "crisis_type": self.crisis_type,
            "universal_aspects": [a.to_dict() for a in self.universal_aspects],
            "type_shared_aspects": [a.to_dict() for a in self.type_shared_aspects],
            "crisis_specific_aspects": [a.to_dict() for a in self.crisis_specific_aspects],
            "shared_with_similar": self.shared_with_similar,
            "unique_to_this": self.unique_to_this,
            # Canonical form of the "gap" concept (see GapEvidence).
            "gap_evidence": [g.to_dict() for g in self.gap_evidence],
            # Denormalised legacy view, derived from gap_evidence.
            "gap_aspects": [a.to_dict() for a in self.gap_aspects],
            "summary": {
                "total_aspects": len(self.all_aspects()),
                "critical_count": len(self.critical_aspects()),
                "universal_count": len(self.universal_aspects),
                "type_shared_count": len(self.type_shared_aspects),
                "crisis_specific_count": len(self.crisis_specific_aspects),
                "gap_count": len(self.gap_aspects),
                "unique_count": len(self.unique_to_this),
                "categories": list(self.by_category().keys()),
            }
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


# ═══════════════════════════════════════════════════════
# Universal Aspects — these apply to virtually ALL crises
# ═══════════════════════════════════════════════════════

# Carbon monoxide from fuel burned indoors kills after power cuts and in cold
# weather. The warning is the second energy_power action of the default wording
# and of every wording family (cards show the first three actions, so it is
# always visible), the second action of power_outage, and the first action of
# the matching warning theme (agents/aspect_discoverer.py). DRAFT wording, not
# yet reviewed by a practitioner.
CARBON_MONOXIDE_WARNING = "Warn against running generators, grills or charcoal stoves indoors (carbon monoxide)"

# DRAFT wording, not yet reviewed by a practitioner: the names, sub-aspects and
# actions of shelter_housing, food_water and vulnerable_groups (sanitation and
# hygiene, protection, shelter options), and the carbon monoxide action of
# energy_power.
UNIVERSAL_ASPECTS = [
    Aspect(
        id="life_safety",
        name="Life Safety & Rescue",
        name_en="Life Safety & Rescue",
        description="Protecting human life, search and rescue, evacuation",
        layer="universal",
        category="safety",
        weight=1.0,
        urgency="critical",
        source="system",
        sub_aspects=["Personnel Search and Rescue", "Evacuation", "Shelter in Place", "Missing Person Search", "Life Sign Monitoring"],
        suggested_actions=["Launch Search and Rescue", "Establish Hazard Zone", "Establish Evacuation Routes"],
    ),
    Aspect(
        id="medical_health",
        name="Medical & Health Response",
        name_en="Medical & Health Response",
        description="Emergency medical care, public health, disease prevention",
        layer="universal",
        category="medical",
        weight=0.95,
        urgency="critical",
        source="system",
        sub_aspects=["First Aid", "Wound Treatment", "Medication Supply", "Medical Equipment", "Public Health", "Psychological Support"],
        suggested_actions=["Deploy Medical Team", "Establish Temporary Medical Facility", "Activate Medication Reserve"],
    ),
    Aspect(
        id="shelter_housing",
        name="Shelter & Temporary Housing",
        name_en="Shelter & Temporary Housing",
        description="Emergency shelter, temporary housing, displacement management",
        layer="universal",
        category="logistics",
        weight=0.9,
        urgency="high",
        source="system",
        # Supplies first: the resource summary reads the first two sub-aspects.
        sub_aspects=["Repair kits", "Household items", "Host-family support", "Collective centres"],
        suggested_actions=["Assess shelter needs; support host families or repairs where safe; open collective centres or sites only when needed, with site management",
                           "Distribute shelter kits, blankets and household items, or cash where markets work",
                           "Assess Housing Damage"],
    ),
    Aspect(
        id="food_water",
        name="Food, Water, Sanitation and Hygiene",
        name_en="Food, Water, Sanitation and Hygiene",
        description="Food distribution, safe drinking water, nutrition, sanitation and hygiene",
        layer="universal",
        category="logistics",
        weight=0.9,
        urgency="high",
        source="system",
        # Cards show the first six sub-aspects and the resource summary the
        # first two, so the sanitation sub-aspects follow the first two. The
        # sanitation action comes third: cards show it once they show three
        # actions (web/static/js/app.js).
        sub_aspects=["Ready-to-Eat Food", "Drinking Water", "Latrines", "Handwashing points", "Hygiene kits",
                     "Nutrition Supplement", "Baby Food", "Food Safety", "Distribution", "Solid waste"],
        suggested_actions=["Activate Food Reserve", "Establish Water Supply Point",
                           "Provide latrines, handwashing points and hygiene kits, with separate lockable facilities for women and girls",
                           "Assess Food Safety"],
    ),
    Aspect(
        id="communication_info",
        name="Communication & Information",
        name_en="Communication & Information",
        description="Emergency communications, public information, early warning",
        layer="universal",
        category="infrastructure",
        weight=0.8,
        urgency="high",
        source="system",
        sub_aspects=["Emergency Broadcast", "Mobile Communication", "Satellite Phone", "Information Release", "Rumor Control"],
        suggested_actions=["Restore Communication Infrastructure", "Establish Information Channel", "Set Up Help Hotline"],
    ),
    Aspect(
        id="transportation_access",
        name="Transportation & Access",
        name_en="Transportation & Access",
        description="Road access, transport for relief, evacuation routes",
        layer="universal",
        category="infrastructure",
        weight=0.75,
        urgency="high",
        source="system",
        sub_aspects=["Road Opening", "Bridge Repair", "Emergency Vehicle", "Supply Transport", "Evacuation Vehicle"],
        suggested_actions=["Assess Road Condition", "Prioritize Emergency Access", "Allocate Transport Vehicle"],
    ),
    Aspect(
        id="vulnerable_groups",
        name="Protection and Groups at Risk",
        name_en="Protection and Groups at Risk",
        description="Children, older people, persons with disabilities, pregnant and breastfeeding women",
        layer="universal",
        category="social",
        weight=0.7,
        urgency="high",
        source="system",
        sub_aspects=["Child Protection", "Elderly Care", "Disability Support", "Maternal Care", "Psychological Support"],
        suggested_actions=["Identify people with specific needs together with community and disability organisations; record only what services need and protect the data",
                           "Make distributions, latrines and shelters safe and accessible, including for women and girls, and refer survivors of gender-based violence to existing services",
                           "Trace families and register separated and unaccompanied children through child-protection actors",
                           "Set up a safe feedback and complaints channel, including for sexual exploitation and abuse"],
    ),
    Aspect(
        id="energy_power",
        name="Energy & Power Supply",
        name_en="Energy & Power Supply",
        description="Electricity, fuel, heating/cooling",
        layer="universal",
        category="infrastructure",
        weight=0.65,
        urgency="medium",
        source="system",
        sub_aspects=["Generator", "Battery", "Fuel", "Solar Energy", "Heating", "Lighting"],
        suggested_actions=["Assess Power Infrastructure Damage", CARBON_MONOXIDE_WARNING,
                           "Deploy Emergency Generator", "Distribute Lighting Equipment"],
    ),
]


# ═══════════════════════════════════════════════════════════════
# Type-Shared Aspect Templates — common patterns for crisis types
# (The LLM can add to these dynamically)
# Several sub-aspects use current field terms (e.g. "Victim detection
# equipment (USAR)", "N95/P2 respirators"); that wording is DRAFT, not yet
# reviewed by a practitioner.
# ═══════════════════════════════════════════════════════════════

TYPE_SHARED_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "earthquake": [
        {"id": "structural_collapse", "name_en": "Building Collapse and Search and Rescue", "category": "safety",
         "description": "Building collapse, trapped persons, structural assessment",
         "sub_aspects": ["Victim detection equipment (USAR)", "Demolition Tools", "Heavy Machinery", "Building Safety Assessment", "Aftershock safety"],
         "weight": 0.95, "urgency": "critical"},
        {"id": "aftershock_risk", "name_en": "Aftershock and Secondary Disaster", "category": "safety",
         "description": "Aftershock monitoring, secondary disasters (landslides, fires)",
         "sub_aspects": ["Aftershock Monitoring", "Landslide", "Landslide dam", "Fire", "Chemical Leak"],
         "weight": 0.85, "urgency": "high"},
        {"id": "infrastructure_damage", "name_en": "Infrastructure Damage and Repair", "category": "infrastructure",
         "description": "Roads, bridges, utilities damage and restoration",
         "sub_aspects": ["Roads", "Bridges", "Pipelines", "Water Supply System", "Drainage System", "Power Grid"],
         "weight": 0.8, "urgency": "high"},
    ],
    "flood": [
        {"id": "water_rescue", "name_en": "Water Rescue", "category": "safety",
         "description": "Water rescue, boat deployment, drowning prevention",
         "sub_aspects": ["Life Raft", "Life Jacket", "Water Pump", "Pumping Equipment", "Sandbag"],
         "weight": 0.95, "urgency": "critical"},
        {"id": "waterborne_disease", "name_en": "Waterborne Disease Prevention", "category": "medical",
         "description": "Waterborne disease prevention, water purification",
         "sub_aspects": ["Water Purification", "Disinfectant", "ORS and zinc", "Health Inspection"],
         "weight": 0.85, "urgency": "high"},
        {"id": "agricultural_loss", "name_en": "Agricultural Loss and Food Security", "category": "economic",
         "description": "Crop damage, livestock loss, food supply chain disruption",
         "sub_aspects": ["Submerged Cropland", "Livestock Transfer", "Seed Reserve", "Food Supply Chain"],
         "weight": 0.7, "urgency": "medium"},
    ],
    "typhoon": [
        {"id": "wind_damage", "name_en": "Wind Damage Prevention and Reinforcement", "category": "safety",
         "description": "High wind protection, structural reinforcement",
         "sub_aspects": ["Building Reinforcement", "Wind-Proof Material", "Temporary Covering", "Fallen Trees"],
         "weight": 0.9, "urgency": "critical"},
        {"id": "storm_surge", "name_en": "Storm Surge and Rainfall Flooding", "category": "safety",
         "description": "Coastal storm surge and inland flooding from heavy rainfall",
         "sub_aspects": ["Coastal Evacuation", "Coastal flood defences", "Securing boats", "Sea Water Backflow"],
         "weight": 0.85, "urgency": "critical"},
        # DRAFT: "Battery or solar lights" replaced "Candle" (a fire risk).
        {"id": "power_outage", "name_en": "Large Scale Blackout Response", "category": "infrastructure",
         "description": "Extended power outages, emergency power",
         "sub_aspects": ["Generator", "Solar Energy", "Battery or solar lights", "Emergency Lighting", "Power Grid Repair"],
         "weight": 0.8, "urgency": "high"},
    ],
    "wildfire": [
        {"id": "fire_suppression", "name_en": "Fire Suppression and Control", "category": "safety",
         "description": "Fire containment, firefighting resources",
         "sub_aspects": ["Wildland fire crews and equipment", "Firebreak", "Air Suppression"],
         "weight": 0.95, "urgency": "critical"},
        {"id": "air_quality", "name_en": "Air Quality and Respiratory Protection", "category": "medical",
         "description": "Smoke inhalation, air purification, respiratory protection",
         "sub_aspects": ["N95/P2 respirators", "Air Purifier", "Air Quality Monitoring"],
         "weight": 0.9, "urgency": "critical"},
        {"id": "wildlife_ecosystem", "name_en": "Ecology and Wildlife", "category": "environmental",
         "description": "Wildlife displacement, ecosystem damage",
         "sub_aspects": ["Animal Rescue", "Ecosystem Restoration", "Water Source Protection", "Soil Recovery"],
         "weight": 0.5, "urgency": "low"},
    ],
    # Outbreaks (subtypes infectious_disease and epidemic) are added below from
    # OUTBREAK_TEMPLATES: they are routed by how the disease spreads.
}

# ---------------------------------------------------------------------------
# Extended L2 templates (CAPS v1.0): the nine subtypes beyond the six core
# ones. They were previously defined only in scripts/derive_caps_aspects.py,
# i.e. on the dataset side; the runtime pipeline had six templates and fell
# back to the *earthquake* template for every other category (droughts,
# heatwaves, famines, industrial accidents, ...). They are merged into
# TYPE_SHARED_TEMPLATES below so the pipeline and the dataset use one table.
# Entries without an urgency are "high". The entries marked "critical" start
# with a warning, evacuation or exclusion-zone action that belongs in the first
# 24 hours; the urgency places that action in the 0-24 h column of the action
# plan (agents/aspect_prioritizer.py).
# ---------------------------------------------------------------------------
EXTENDED_TYPE_SHARED: Dict[str, List[Dict[str, Any]]] = {
    "volcanic": [
        {"id": "ashfall_air_quality", "category": "medical",
         "sub_aspects": ["Ashfall masks", "Respiratory protection", "Air quality monitoring"]},
        {"id": "lava_pyroclastic_zone", "category": "safety", "urgency": "critical",
         "sub_aspects": ["Exclusion zone", "Pyroclastic flow path", "Mass evacuation"]},
        {"id": "lahar_secondary_flow", "category": "safety", "urgency": "critical",
         "sub_aspects": ["Lahar early warning", "Drainage clearance", "Bridge protection"]},
    ],
    "drought": [
        {"id": "water_scarcity_supply", "category": "logistics",
         "sub_aspects": ["Water rationing", "Tanker supply", "Borehole drilling"]},
        {"id": "agricultural_drought", "category": "economic",
         "sub_aspects": ["Crop failure", "Livestock loss", "Seed reserves"]},
        {"id": "food_insecurity", "category": "social",
         "sub_aspects": ["Food aid", "Cash transfer", "Nutrition surveillance"]},
    ],
    "tsunami": [
        {"id": "coastal_evacuation", "category": "safety", "urgency": "critical",
         "sub_aspects": ["Tsunami warning siren", "Vertical evacuation", "Inundation mapping"]},
        {"id": "debris_field_clearance", "category": "infrastructure",
         "sub_aspects": ["Marine debris", "Coastal infrastructure", "Body recovery"]},
        {"id": "saltwater_inundation", "category": "environmental",
         "sub_aspects": ["Soil salinity", "Freshwater contamination", "Agriculture recovery"]},
    ],
    "landslide": [
        {"id": "slope_stabilization", "category": "safety", "urgency": "critical",
         "sub_aspects": ["Slope stability assessment", "Retaining wall", "Slope monitoring"]},
        {"id": "buried_persons_search", "category": "safety",
         "sub_aspects": ["Heavy excavation", "Search dogs", "Probing equipment"]},
        {"id": "road_blockage", "category": "infrastructure",
         "sub_aspects": ["Debris removal", "Detour route", "Bridge inspection"]},
    ],
    "industrial_accident": [
        {"id": "chemical_release_containment", "category": "environmental", "urgency": "critical",
         "sub_aspects": ["HAZMAT response", "Spill containment", "Decontamination"]},
        {"id": "exposure_health_screening", "category": "medical",
         "sub_aspects": ["Toxicology screening", "Antidote stock", "Long-term health registry"]},
        {"id": "industrial_evacuation", "category": "safety", "urgency": "critical",
         "sub_aspects": ["Plume modelling", "Shelter-in-place", "Evacuation perimeter"]},
    ],
    "heatwave": [
        {"id": "heat_illness_response", "category": "medical",
         "sub_aspects": ["Cooling centers", "Heat stroke triage", "Hydration distribution"]},
        {"id": "vulnerable_heat_protection", "category": "social",
         "sub_aspects": ["Elderly check-ins", "Outdoor-worker protection", "Power-grid reliability"]},
        {"id": "power_grid_strain", "category": "infrastructure",
         "sub_aspects": ["Peak load management", "AC subsidy", "Brownout response"]},
    ],
    "famine": [
        {"id": "therapeutic_feeding", "category": "medical",
         "sub_aspects": ["RUTF distribution", "Severe malnutrition treatment", "Pediatric feeding"]},
        {"id": "livelihood_collapse", "category": "economic",
         "sub_aspects": ["Cash-for-work", "Livestock destocking", "Market intervention"]},
        {"id": "displacement_food_security", "category": "social",
         "sub_aspects": ["IDP food rations", "Camp nutrition surveillance", "Relocation of displaced people"]},
    ],
    "dam_failure": [
        {"id": "downstream_flood_evacuation", "category": "safety", "urgency": "critical",
         "sub_aspects": ["Inundation map", "Dam-break wave warning", "Evacuation route"]},
        {"id": "structural_breach_repair", "category": "infrastructure",
         "sub_aspects": ["Coffer dam", "Spillway repair", "Reservoir drawdown"]},
        {"id": "downstream_water_supply", "category": "logistics",
         "sub_aspects": ["Alternative water source", "Sediment-water treatment", "Bottled-water distribution"]},
    ],
    "severe_storm": [
        {"id": "wind_hail_damage", "category": "safety",
         "sub_aspects": ["Roof reinforcement", "Vehicle protection", "Window protection"]},
        {"id": "lightning_safety", "category": "safety",
         "sub_aspects": ["Lightning shelter", "Outdoor event suspension"]},
        {"id": "localised_flash_flood", "category": "infrastructure",
         "sub_aspects": ["Drainage clearance", "Underpass closure", "Debris flow"]},
    ],
}

# ---------------------------------------------------------------------------
# Industrial accidents. The industrial_accident template above is written for
# chemical releases. Radiological releases, explosions and structural or mine
# collapses need other first actions, so they have templates of their own,
# chosen by template_key() from whole words in the type, name and description
# (mentions that do not report the hazard, such as "thermal radiation", do not
# count; see _industrial_variant for the order). An industrial accident that
# names a dam (a tailings or other dam) together with its collapse or failure
# gets the dam_failure template: it needs downstream warning and evacuation,
# not plume modelling. "radiological", "explosion" and "collapse" are template
# keys, not subtypes: detect_crisis_subtype() still returns
# "industrial_accident" for them, so tables keyed by subtype (such as
# SLOW_ONSET) apply to all of them. Every other industrial accident keeps the
# chemical template. In the radiological template only the sheltering and
# evacuation item is critical; in the explosion and collapse templates the
# search of collapsed structures is critical (INSARAG: search and rescue in
# the first 24-72 hours; the action itself waits until the scene is declared
# safe). The others keep the default urgency (high). None of the ids below is
# an identifier of the evaluation reference.
# DRAFT wording, not yet reviewed by a practitioner.
# ---------------------------------------------------------------------------
INDUSTRIAL_VARIANT_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "radiological": [
        {"id": "radiological_protective_actions", "name_en": "Radiological Protective Actions",
         "category": "safety", "urgency": "critical",
         "sub_aspects": ["Sheltering and evacuation zones", "Iodine thyroid blocking", "Public instructions"]},
        {"id": "radiological_food_water_control", "name_en": "Food, Milk and Water Restrictions",
         "category": "logistics",
         "sub_aspects": ["Local food and milk", "Drinking water", "Replacement supplies"]},
        {"id": "radiation_monitoring_dose_control", "name_en": "Radiation Monitoring and Dose Control",
         "category": "environmental",
         "sub_aspects": ["Radiation monitoring", "Contamination control", "Worker dose limits"]},
    ],
    "explosion": [
        {"id": "blast_collapse_search", "name_en": "Search of Collapsed Structures",
         "category": "safety", "urgency": "critical",
         "sub_aspects": ["USAR teams", "Scene safety", "Missing-persons list"]},
        {"id": "blast_injury_care", "name_en": "Hospital Care for Blast Injuries",
         "category": "medical",
         "sub_aspects": ["Trauma and burns care", "Glass and eye injuries", "Hospital preparation"]},
        {"id": "blast_site_safety", "name_en": "Damaged Structures and Hazardous Stocks",
         "category": "infrastructure",
         "sub_aspects": ["Structural assessment", "Remaining hazardous stocks", "Secondary explosion risk"]},
    ],
    # Collapsed buildings and bridges, and mine disasters (collapse, fire or
    # flooding underground). The universal life-safety wording stays the
    # default one ("Launch Search and Rescue" first): the hazmat wording would
    # put plume and shelter-in-place actions first. Crush injury and crush
    # syndrome are the injuries of people trapped under rubble.
    "collapse": [
        {"id": "collapse_search_rescue", "name_en": "Search and Rescue in Collapsed Structures or Mine Workings",
         "category": "safety", "urgency": "critical",
         "sub_aspects": ["USAR or mine-rescue teams", "Scene and structural safety", "Missing-persons list"]},
        {"id": "collapse_injury_care", "name_en": "Hospital Care for Crush and Trauma Injuries",
         "category": "medical",
         "sub_aspects": ["Crush injury and crush syndrome care", "Trauma care", "Hospital preparation"]},
        {"id": "collapse_site_safety", "name_en": "Unstable Structures and Site Hazards",
         "category": "infrastructure",
         "sub_aspects": ["Assessment of damaged and adjacent structures", "Gas, power and water isolation",
                         "Mine air monitoring"]},
    ],
}

# Iodine counts only as a radioactive isotope: plain iodine is also an
# industrial chemical. The dam_failure variant has no keyword list: it needs a
# dam and its collapse or failure in one clause (_DAM_FAILURE).
INDUSTRIAL_VARIANT_KEYWORDS: List[Tuple[str, List[str]]] = [
    ("radiological", ["nuclear", "radiation", "radioactive", "radiological", "reactor",
                      "caesium", "cesium", "radioiodine", "iodine-131", "iodine 131", "i-131"]),
    ("explosion", ["explosion", "exploded", "blast"]),
    ("collapse", ["collapse", "collapsed", "collapsing", "cave-in", "caved in", "mine", "miner", "colliery",
                  "trapped"]),
]

# Words that place an accident in a mine, or report people trapped, without
# saying what happened. They select the collapse template only when no
# explosion, dam failure or collapse is reported anywhere: "Upper Big Branch
# Mine Disaster" with "coal mine explosion" in its description is an explosion.
_COLLAPSE_WEAK_WORDS = ["mine", "miner", "colliery", "trapped"]


def _whole_words(kws: List[str]) -> "re.Pattern":
    # Whole words, optionally plural ("explosions", "reactors"), as in SUBTYPE_KEYWORDS.
    return re.compile(r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")(?:e?s)?\b")


_INDUSTRIAL_VARIANT_PATTERNS = {
    key: _whole_words([k for k in kws if k not in _COLLAPSE_WEAK_WORDS]) for key, kws in INDUSTRIAL_VARIANT_KEYWORDS
}
_COLLAPSE_WEAK = _whole_words(_COLLAPSE_WEAK_WORDS)
# A dam and its collapse or failure in one clause, or a tailings dam (named in
# an industrial accident, it is the dam that failed).
_DAM_FAILURE = re.compile(
    r"\btailings[\s-]+dams?\b|"
    r"\bdams?\b[^.;:!?]{0,60}?\b(?:collaps\w*|fail\w*|burst\w*|breach\w*|broke|break\w*)\b"
    r"|\b(?:collaps\w*|fail\w*|burst\w*|breach\w*|broke|break\w*)\b[^.;:!?]{0,40}?\bdams?\b")
# Chemical or toxic releases. A name that reports one keeps the chemical
# template even when the description mentions an explosion, a mine or a
# collapse ("Deepwater Horizon oil spill": "An oil rig blowout and explosion
# ... spilled oil"). A release in the name or the description, or a chemical
# substance named anywhere, also comes before a collapse word in the
# description and before the weak words ("trapped", "mine"): "a toxic plume;
# residents were trapped in their homes" and "part of the roof collapsed" in a
# chemical warehouse fire are hazmat events, where the first action is to
# warn, evacuate or shelter people, not to send rescuers into the toxic zone.
# A substance alone ("Chemical plant", "Ammonia plant") names the site, not a
# release, so in the name it does not outrank an explosion in the description.
# "gas" counts only when it is released ("gas leak", "gas cloud", "the gas
# escaped"): "gas, power and water were cut" in a building collapse is not a
# release. "release" counts through what is released (toxic, gas, ammonia ...).
_CHEMICAL_RELEASE = re.compile(r"\b(?:spill(?:s|ed|age|ing)?|plumes?|contamination)\b")
_CHEMICAL_SUBSTANCE = re.compile(
    r"\b(?:(?:petro)?chemicals?|ammonia|chlorine|phosgene|cyanide|benzene|hydrogen\s+sul(?:ph|f)ide"
    r"|sul(?:ph|f)ur\s+dioxide|methyl\s+isocyanate|hazardous\s+(?:materials?|substances?)|hazmat)\b")
# Words that also describe the air in a mine after a fire or an explosion
# (toxic gas, fumes, carbon monoxide poisoning) or water entering a mine
# ("water leaked into the workings"). In a mine (mine, miner, colliery) they
# do not report a release to the public: the people at risk are underground
# and the response is mine rescue, so there only _CHEMICAL_RELEASE and
# _CHEMICAL_SUBSTANCE count.
_CHEMICAL_ATMOSPHERE = re.compile(
    r"\b(?:toxic|poisonous|noxious|fumes?|poisoning|leak(?:s|ed|age|ing)?)\b"
    r"|\bgas(?:es)?\s+(?:leak\w*|clouds?|releas\w*|escap\w*|plumes?)\b"
    r"|\b(?:releas\w*|escap\w*|vent(?:s|ed|ing))\b[^.;:!?]{0,30}?\bgas(?:es)?\b"
    r"|\bgas(?:es)?\b[^.;:!?]{0,30}?\b(?:escap\w*|releas\w*|spread\w*|drift\w*)\b")
_MINE_WORDS = re.compile(r"\b(?:mines?|miners?|collier(?:y|ies))\b")
# A release that is denied does not count: "no chemicals were involved",
# "non-toxic".
_NOT_A_RELEASE = re.compile(
    r"\bno\s+(?:\w+\s+)?(?:(?:petro)?chemicals?|toxic\w*|gas(?:es)?|leaks?|spills?|fumes?|plumes?|contamination)\b"
    r"|\bnon[\s-]+toxic\b")


def _chemical_release(text: str, whole: str, substances: bool) -> Optional[str]:
    """The word in ``text`` that reports a chemical or toxic release, or None.
    With ``substances`` a named chemical substance counts too. ``whole``
    (type, name and description) decides whether the accident is in a mine,
    where the _CHEMICAL_ATMOSPHERE words do not count."""
    text = _NOT_A_RELEASE.sub(" ", text)
    patterns = [_CHEMICAL_RELEASE] + ([_CHEMICAL_SUBSTANCE] if substances else [])
    if not _MINE_WORDS.search(whole):
        patterns.append(_CHEMICAL_ATMOSPHERE)
    for rx in patterns:
        m = rx.search(text)
        if m:
            return m.group(0)
    return None
# Mentions that do not report a radiological release, an explosion or a
# collapse are removed before matching.
_ANY_VARIANT_KEYWORD = "|".join(re.escape(k) for _, kws in INDUSTRIAL_VARIANT_KEYWORDS for k in kws)
_NOT_THE_HAZARD = re.compile("|".join([
    # a blast furnace is a kind of furnace
    r"\bblast[\s-]+furnaces?\b",
    # non-ionising radiation: "thermal radiation" is the heat of a fire
    r"\b(?:thermal|heat|solar|uv|ultra-?violet|infra-?red|microwave|electromagnetic|radio-?frequency"
    r"|non-ioni[sz]ing)\s+radiations?\b",
    # a keyword negated by a prefix: "non-nuclear", "anti-nuclear"
    r"\b(?:non|anti)[\s-]+(?:" + _ANY_VARIANT_KEYWORD + r")(?:e?s)?\b",
    # an explosion or a collapse that was only feared or did not happen
    r"\b(?:risks?|dangers?|threats?|fears?|hazards?)\s+of\s+(?:an?\s+)?(?:explosions?|blasts?|collapses?)\b",
    r"\b(?:explosion|collapse)\s+(?:risks?|hazards?|dangers?)\b",
    r"\b(?:prevent|avert)(?:s|ed|ing)?\s+(?:an?\s+)?(?:explosions?|collapses?)\b",
    r"\bno\s+(?:explosions?|collapses?)\b",
    r"\bfear(?:s|ed|ing)?\s+(?:an?\s+|further\s+|more\s+)?(?:explosions?|blasts?|collapses?)\b",
    r"\b(?:could|may|might|threatens?\s+to|threatened\s+to|about\s+to)\s+(?:explode|collapse)\b",
    # a collapse that is not of a structure
    r"\b(?:economic|financial|market|price|currency|government|state|ecosystem|fisher(?:y|ies)|stock|power[\s-]+grid)"
    r"\s+collapses?\b",
    r"\bcollapse\s+of\s+(?:the\s+)?(?:economy|economies|markets?|prices?|currency|government|power[\s-]+grid)\b",
    # a land mine or sea mine is not a mine working
    r"\b(?:land|sea)[\s-]?mines?\b",
]))
# In a chemical plant a reactor is a chemical reactor: "reactor" does not count
# when the text mentions chemicals, a reaction or a process industry.
_CHEMICAL_PROCESS = re.compile(
    r"\b(?:(?:petro)?chemicals?|reactions?|refiner(?:y|ies)|fertili[sz]ers?|pesticides?"
    r"|pharmaceuticals?|polymers?|plastics?)\b"
)
_REACTOR = re.compile(r"\breactors?\b")

# Map crisis_category strings (DB values) → CAPS subtype key
CATEGORY_TO_SUBTYPE: Dict[str, str] = {
    "Earthquake": "earthquake",
    "Flood": "flood",
    "Hurricane": "typhoon",
    "Typhoon": "typhoon",
    "Cyclone": "typhoon",
    "Severe Storm": "severe_storm",
    "Wildfire": "wildfire",
    "Volcanic Eruption": "volcanic",
    "Tsunami": "tsunami",
    "Drought": "drought",
    "Heatwave": "heatwave",
    "Famine": "famine",
    "Mudslide": "landslide",
    "Dam Failure": "dam_failure",
    "Industrial Accident": "industrial_accident",
    "Epidemic": "epidemic",
    "Pandemic": "infectious_disease",
}


def _complete_template(entry: Dict[str, Any], rank: int) -> Dict[str, Any]:
    """Fill the display fields the runtime needs for an extended template."""
    out = dict(entry)
    out.setdefault("name_en", entry["id"].replace("_", " ").title())
    out.setdefault("description", ", ".join(entry.get("sub_aspects", [])))
    out.setdefault("weight", round(0.85 - 0.05 * rank, 2))
    out.setdefault("urgency", "high")
    return out


# ---------------------------------------------------------------------------
# Severe storms. The severe_storm template above is written for convective
# storms (tornado, hail, thunderstorm). A winter storm (blizzard, ice storm,
# heavy snow) kills through cold and through carbon monoxide from fuel burned
# indoors during long power cuts, so it gets a template of its own, chosen by
# _storm_variant(). "winter_storm" is a template key, not a subtype:
# detect_crisis_subtype() still returns "severe_storm". The power cut item is
# power_outage of the tropical cyclone template (its second action is the
# carbon monoxide warning). The other two ids are new and are not identifiers
# of the evaluation reference. Practice followed: public-health cold-weather
# advice (WHO Regional Office for Europe on cold and health; US CDC winter
# weather guidance): warming centres, checks on older and isolated people,
# early care of hypothermia and frostbite, no unvented heating indoors.
# DRAFT wording, not yet reviewed by a practitioner.
# ---------------------------------------------------------------------------
STORM_VARIANT_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "winter_storm": [
        {"id": "cold_exposure_warming", "name_en": "Cold Exposure and Warming Centres", "category": "safety",
         "urgency": "critical",
         "sub_aspects": ["Warming centres", "Checks on people without heat", "Blankets and warm clothing",
                         "Hypothermia and frostbite care"]},
        dict(TYPE_SHARED_TEMPLATES["typhoon"][2]),  # power_outage
        {"id": "snow_ice_roads", "name_en": "Snow and Ice on Roads", "category": "infrastructure",
         "sub_aspects": ["Snow ploughs and gritting", "Priority routes", "Stranded motorists"]},
    ],
}
STORM_VARIANT_KEYWORDS = ["blizzard", "snowstorm", "snow storm", "ice storm", "winter storm", "freezing rain",
                          "heavy snow", "snowfall"]
_WINTER_STORM = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in STORM_VARIANT_KEYWORDS) + r")s?\b")
_CONVECTIVE_STORM = re.compile(r"\b(?:tornado(?:e?s)?|twisters?|thunderstorms?|hail(?:storms?)?|derechos?)\b")

for _subtype, _entries in (list(EXTENDED_TYPE_SHARED.items()) + list(INDUSTRIAL_VARIANT_TEMPLATES.items())
                           + list(STORM_VARIANT_TEMPLATES.items())):
    TYPE_SHARED_TEMPLATES.setdefault(
        _subtype, [_complete_template(e, i) for i, e in enumerate(_entries)]
    )

# ---------------------------------------------------------------------------
# Outbreak templates by transmission group. A crisis whose subtype is
# infectious_disease or epidemic, whichever label it came from (form type,
# database category Epidemic or Pandemic, keywords), gets the template of the
# group of the disease named in its name or description (detect_outbreak_group):
# a dengue outbreak needs vector control, not lockdowns. With no listed disease
# it gets the general template. Every group keeps infection_control and
# epidemiological_tracking with their ids, but their wording differs by group,
# and the group-specific action comes first: cards show the first actions and
# the timeline only the first. New ids are not identifiers of the evaluation
# reference (eval/create_eval_set.py), as for the gap themes in
# agents/aspect_discoverer.py; reusing one would raise recall by construction.
# DRAFT wording, not yet reviewed by a practitioner.
# ---------------------------------------------------------------------------
OUTBREAK_GROUP_KEYWORDS: Dict[str, List[str]] = {
    "vector": ["dengue", "chikungunya", "zika", "malaria", "yellow fever", "west nile"],
    "water_food": ["cholera", "typhoid", "hepatitis e", "e. coli", "shigella"],
    "vhf": ["ebola", "ebolavirus", "sudan virus", "marburg", "lassa", "crimean-congo"],
    "vaccine_preventable": ["measles", "diphtheria", "polio", "poliomyelitis", "poliovirus",
                            "meningitis", "meningococcal", "pertussis", "whooping cough"],
    "respiratory": ["covid", "covid19", "sars", "mers", "influenza", "h1n1", "h5n1", "pneumonic"],
}

# Shown on the type-shared card, e.g. "Template: vector-borne (matched dengue)".
OUTBREAK_GROUP_LABELS: Dict[str, str] = {
    "vector": "vector-borne",
    "water_food": "water- and food-borne",
    "vhf": "haemorrhagic fever",
    "vaccine_preventable": "vaccine-preventable",
    "respiratory": "respiratory",
}

# Template key (subtype) of each group.
OUTBREAK_GROUP_SUBTYPE: Dict[str, str] = {g: f"outbreak_{g}" for g in OUTBREAK_GROUP_KEYWORDS}

_CASE_MANAGEMENT = "Case Management and Infection Prevention"
_DAILY_LINE_LIST = "Activate case reporting from all facilities, including private clinics, with a daily line list"
_HEALTH_WORKER_IPC = "Train and supply health workers in infection prevention and safe waste handling"

# Used when no listed disease is named, and as the base of the respiratory group.
_GENERAL_OUTBREAK: List[Dict[str, Any]] = [
    {"id": "infection_control", "name_en": _CASE_MANAGEMENT, "category": "medical",
     "description": "Care of cases, isolation and infection prevention in health facilities",
     "sub_aspects": ["Isolation Facility", "Personal protective equipment", "Medical masks", "Gloves", "Disinfectant", "Temperature Check"],
     "weight": 0.95, "urgency": "critical"},
    {"id": "epidemiological_tracking", "name_en": "Epidemiological Tracking", "category": "medical",
     "description": "Contact tracing, case tracking, outbreak mapping",
     "sub_aspects": ["Close Contact Tracing", "Case Statistics", "Transmission Chain Analysis", "Genomic surveillance"],
     "weight": 0.9, "urgency": "critical"},
    {"id": "medical_surge", "name_en": "Medical System Surge", "category": "medical",
     "description": "Hospital capacity, ICU beds, ventilators, medical staff",
     "sub_aspects": ["ICU Ward", "Ventilator", "Medical Staff", "Field Hospital", "Telemedicine"],
     "weight": 0.85, "urgency": "high"},
]

OUTBREAK_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "general": _GENERAL_OUTBREAK,
    "respiratory": _GENERAL_OUTBREAK + [
        {"id": "social_distancing", "name_en": "Public Health and Social Measures", "category": "social",
         "description": "Lockdowns, social distancing, public gathering restrictions",
         "sub_aspects": ["Lockdown Management", "Home Isolation", "Gathering Restriction", "Remote Work"],
         "weight": 0.8, "urgency": "high"},
        # The group includes pneumonic plague (bacterial: antibiotics, no vaccine
        # in use) and MERS (no licensed vaccine or antiviral), so the wording
        # does not promise a vaccine or an antiviral. DRAFT wording.
        {"id": "vaccine_treatment", "name_en": "Vaccine and Treatment Plan", "category": "medical",
         "description": "Vaccines and specific treatment where they exist",
         "sub_aspects": ["Vaccines where available", "Specific treatment (antivirals, or antibiotics for plague)", "Cold Chain Transport"],
         "weight": 0.8, "urgency": "high"},
        {"id": "public_compliance", "name_en": "Risk Communication and Community Engagement", "category": "social",
         "description": "Public health messaging, community engagement, rumour management",
         "sub_aspects": ["Health Education", "Rumor Correction", "Psychological Support", "Information Transparency"],
         "weight": 0.7, "urgency": "medium"},
    ],
    "vector": [
        # Malaria is in this group too: the no-antiviral advice names the viruses
        # it applies to, and the second action covers malaria.
        {"id": "infection_control", "name_en": _CASE_MANAGEMENT, "category": "medical",
         "description": "Fluids and warning-sign monitoring, no antivirals; malaria test and treat",
         "sub_aspects": ["Oral and intravenous fluids", "Rapid diagnostic tests", "Bed nets for patients", "Clinical guidelines"],
         "weight": 0.95, "urgency": "critical",
         "suggested_actions": [
             "Give fluids, watch closely for warning signs and refer severe cases early; dengue and other mosquito-borne viruses have no antiviral treatment",
             "Where malaria occurs, test every fever case and treat confirmed malaria promptly",
             "Protect patients from mosquito bites with bed nets so that they do not infect new mosquitoes",
         ]},
        {"id": "vector_control", "name_en": "Vector Control and Larval Source Reduction", "category": "environmental",
         "description": "Removal of mosquito breeding sites, larviciding and protection from bites",
         "sub_aspects": ["Breeding-site clean-up teams", "Larvicides", "Repellents and bed nets", "Targeted spraying where advised"],
         "weight": 0.9, "urgency": "high",
         "suggested_actions": [
             "Remove, cover or treat water containers and other breeding sites with the community, starting where cases cluster",
             "Use larvicides or targeted spraying where the vector-control programme advises it, and give repellents or bed nets to people most at risk",
         ]},
        {"id": "epidemiological_tracking", "name_en": "Epidemiological Tracking", "category": "medical",
         "description": "Case reporting, laboratory confirmation, mapping of cases and mosquitoes",
         "sub_aspects": ["Case Statistics", "Laboratory confirmation", "Case mapping", "Mosquito surveillance"],
         "weight": 0.9, "urgency": "critical",
         "suggested_actions": [
             "Map cases by neighbourhood together with mosquito surveillance to direct vector control",
             _DAILY_LINE_LIST,
         ]},
    ],
    "water_food": [
        {"id": "infection_control", "name_en": _CASE_MANAGEMENT, "category": "medical",
         "description": "Rehydration and treatment of cases; infection prevention in treatment units",
         "sub_aspects": ["Oral rehydration points", "Diarrhoea treatment units", "ORS and zinc", "Intravenous fluids"],
         "weight": 0.95, "urgency": "critical",
         # The disease-specific actions follow the first one, chosen by the
         # matched disease (OUTBREAK_KEYWORD_ACTIONS).
         "suggested_actions": [
             "Open oral rehydration points in affected communities and cholera or diarrhoea treatment units for severe cases",
             _HEALTH_WORKER_IPC,
         ]},
        {"id": "outbreak_wash", "name_en": "Water, Sanitation and Hygiene", "category": "environmental",
         "description": "Safe water, sanitation, hygiene and food safety against faecal-oral spread",
         "sub_aspects": ["Water chlorination", "Household water treatment", "Soap and hygiene kits", "Food safety inspection"],
         "weight": 0.9, "urgency": "critical",
         "suggested_actions": [
             "Chlorinate water supplies and distribute household water treatment, soap and hygiene kits in affected areas",
             "Find the contaminated water or food source and stop its use",
         ]},
        {"id": "epidemiological_tracking", "name_en": "Epidemiological Tracking", "category": "medical",
         "description": "Case reporting, laboratory confirmation, mapping of cases to water and food",
         "sub_aspects": ["Case Statistics", "Laboratory confirmation", "Case mapping", "Water and food testing"],
         "weight": 0.9, "urgency": "critical",
         "suggested_actions": [
             "Map cases against water sources, food outlets and gatherings to find the source",
             _DAILY_LINE_LIST,
         ]},
    ],
    "vhf": [
        {"id": "infection_control", "name_en": _CASE_MANAGEMENT, "category": "medical",
         "description": "Isolation and care in treatment centres with strict infection prevention",
         "sub_aspects": ["Treatment centre beds", "Personal protective equipment", "Triage and screening", "Safe waste disposal"],
         "weight": 0.95, "urgency": "critical",
         "suggested_actions": [
             "Isolate and treat patients in dedicated treatment centres with strict infection prevention and control",
             "Screen everyone arriving at health facilities and isolate suspected cases until tested",
             _HEALTH_WORKER_IPC,
         ]},
        {"id": "safe_burial", "name_en": "Safe and Dignified Burial", "category": "social",
         "description": "Burials by trained teams that stop transmission and respect families",
         "sub_aspects": ["Trained burial teams", "Body bags and protective equipment", "Family consent", "Community engagement"],
         "weight": 0.9, "urgency": "critical",
         "suggested_actions": [
             "Deploy trained and equipped teams for safe and dignified burials, with the family's consent and involvement",
             "Agree with community and religious leaders how funeral practices can be adapted safely",
         ]},
        {"id": "epidemiological_tracking", "name_en": "Epidemiological Tracking", "category": "medical",
         "description": "Contact follow-up, alert and death reporting, laboratory confirmation",
         "sub_aspects": ["21-day contact follow-up", "Alert and death reporting", "Laboratory confirmation", "Case Statistics"],
         "weight": 0.9, "urgency": "critical",
         "suggested_actions": [
             "List the contacts of every case and follow each of them up daily for 21 days after the last exposure",
             "Where a licensed vaccine exists for the virus (such as Zaire ebolavirus), vaccinate contacts and front-line workers",
             _DAILY_LINE_LIST,
         ]},
    ],
    "vaccine_preventable": [
        {"id": "infection_control", "name_en": _CASE_MANAGEMENT, "category": "medical",
         "description": "Treatment of cases and complications; prevention of spread in facilities",
         # The group covers measles, diphtheria, polio, meningitis and pertussis:
         # vitamin A is for measles only, so it is not listed first. DRAFT wording.
         "sub_aspects": ["Isolation rooms", "Treatment of complications", "Vitamin A for measles cases", "Personal protective equipment"],
         "weight": 0.95, "urgency": "critical",
         "suggested_actions": [
             "Treat cases by the national protocol for the disease (vitamin A for every child with measles) and refer severe complications",
             "Set up triage and isolation areas at health facilities and enforce protective-equipment protocols",
         ]},
        {"id": "reactive_vaccination", "name_en": "Reactive Vaccination", "category": "medical",
         "description": "Outbreak response vaccination with an intact cold chain",
         "sub_aspects": ["Vaccine supply", "Cold chain", "Vaccination teams", "Coverage monitoring"],
         "weight": 0.9, "urgency": "high",
         "suggested_actions": [
             "Run reactive vaccination in affected and neighbouring areas, keeping the cold chain intact from store to vaccination site",
             "Monitor vaccination coverage and reach children who missed routine doses",
         ]},
        _GENERAL_OUTBREAK[1],  # epidemiological_tracking: contact tracing applies
    ],
}

# Actions and sub-aspects that depend on the disease matched in the name or
# description (resolve_type_shared_template's matched_keyword), not only on
# its group: cards show three actions, so a cholera card must not spend one on
# typhoid. For each keyword and aspect id: "first" actions go before the
# template's actions, "second" actions right after its first action, and
# "sub_aspects_first" before its sub-aspects. Sources: GTFCC (antibiotics for
# severely dehydrated cholera patients, alongside rehydration; oral cholera
# vaccine), WHO (typhoid conjugate vaccine and susceptibility-guided
# antibiotics; antibiotics for shigellosis; pregnant women at highest risk
# from hepatitis E; reactive mass vaccination against yellow fever with
# vaccine from the International Coordinating Group, ICG). Nothing is added
# for E. coli: antibiotics are not advised for every strain.
# DRAFT wording, not yet reviewed by a practitioner.
OUTBREAK_KEYWORD_ACTIONS: Dict[str, Dict[str, Dict[str, List[str]]]] = {
    "cholera": {"infection_control": {"second": [
        "Give antibiotics to severely dehydrated cholera patients, alongside rehydration, as GTFCC guidance advises",
        "Use oral cholera vaccine where the health authorities advise it"]}},
    "typhoid": {"infection_control": {"second": [
        "Guide typhoid antibiotics by susceptibility testing and use typhoid conjugate vaccine where advised"]}},
    "hepatitis e": {"infection_control": {"second": [
        "Follow up pregnant women closely, as they are at highest risk from hepatitis E"]}},
    "shigella": {"infection_control": {"second": [
        "Treat bloody diarrhoea with the antibiotic national guidance advises, chosen by local resistance patterns"]}},
    "yellow fever": {"epidemiological_tracking": {
        "first": ["Confirm cases by laboratory testing and request vaccine through the ICG for reactive mass "
                  "vaccination in affected and at-risk areas"],
        "sub_aspects_first": ["Yellow fever vaccine (ICG request)"]}},
}

# Both outbreak subtypes share the general template; each group has its own key.
TYPE_SHARED_TEMPLATES["infectious_disease"] = OUTBREAK_TEMPLATES["general"]
TYPE_SHARED_TEMPLATES["epidemic"] = OUTBREAK_TEMPLATES["general"]
for _group, _subtype in OUTBREAK_GROUP_SUBTYPE.items():
    TYPE_SHARED_TEMPLATES[_subtype] = OUTBREAK_TEMPLATES[_group]

# Default actions for the type-shared (Layer 2) aspects, used by the rule-based
# prioritizer when no LLM is available. Two per aspect (three for power_outage,
# one for the radiological and explosion templates), most urgent first. A
# template entry that lists its own suggested_actions keeps them (the outbreak
# group templates above, whose wording depends on the group).
# DRAFT wording: written from general emergency-management practice and not yet
# reviewed by a practitioner. Edit here; nothing else needs to change.
TYPE_SHARED_ACTIONS: Dict[str, List[str]] = {
    # earthquake
    "structural_collapse": ["Deploy urban search and rescue teams to collapsed buildings and mark searched structures",
                            "Run rapid safety inspections and tag buildings as safe, restricted or unsafe"],
    "aftershock_risk": ["Keep people out of damaged buildings and set up open-air assembly areas",
                        "Monitor aftershock, landslide and dam hazards and re-inspect buildings after strong aftershocks"],
    "infrastructure_damage": ["Survey bridges, roads, water, power and telecom lines and rank repairs by lives affected",
                              "Install temporary bypasses, generators and water points while repairs proceed"],
    # flood
    "water_rescue": ["Deploy boat and swift-water rescue teams to the areas with trapped residents",
                     "Evacuate low-lying neighbourhoods ahead of the forecast flood peak"],
    "waterborne_disease": ["Distribute safe drinking water and chlorination supplies and test water sources",
                           "Start surveillance for diarrhoeal disease and pre-position rehydration and cholera kits"],
    "agricultural_loss": ["Assess crop, livestock and seed-stock losses in flooded districts",
                          "Provide emergency feed, seed and cash support before the next planting window"],
    # typhoon / hurricane / cyclone. Many crises are entered after landfall, so an
    # action that only makes sense before it starts with "If landfall is still expected: ".
    "wind_damage": ["If landfall is still expected: secure or remove loose structures, signage and cranes",
                    "Clear fallen trees and debris from priority routes and inspect damaged roofs"],
    # Cyclones kill through rainfall flooding inland as well as through the surge.
    "storm_surge": ["If landfall is still expected: evacuate surge and flood zones according to forecast inundation maps",
                    "Pre-position water-rescue teams and boats for inland flooding"],
    "power_outage": ["Supply backup power to hospitals, water plants and shelters first",
                     CARBON_MONOXIDE_WARNING,
                     "Stage line crews and publish a restoration schedule by area"],
    # wildfire (evacuation first: the action plan lists each aspect's first action)
    "fire_suppression": ["Issue evacuation orders for communities in the projected fire path",
                         "Establish containment lines and assign air and ground crews by sector"],
    "air_quality": ["Issue smoke advisories and open clean-air shelters",
                    "Distribute respirator masks to outdoor workers and people with respiratory illness"],
    "wildlife_ecosystem": ["Coordinate rescue and veterinary care for injured wildlife and livestock",
                           "Plan erosion control and reseeding on burned slopes before the rains"],
    # outbreaks: general and respiratory templates (the other groups carry their own actions)
    "infection_control": ["Set up triage and isolation areas at health facilities and enforce protective-equipment protocols",
                          "Train and supply health workers in infection prevention and safe waste handling"],
    "epidemiological_tracking": ["Activate case reporting from all facilities, including private clinics, with a daily line list",
                                 "Trace contacts of confirmed cases and map clusters to direct the response"],
    "medical_surge": ["Open surge beds and redeploy staff under a hospital surge plan",
                      "Track beds, oxygen, blood products and key medicines daily and redistribute between facilities"],
    "social_distancing": ["Decide and announce criteria for restricting gatherings, schools and markets",
                          "Support households in isolation or quarantine with food and income assistance"],
    "vaccine_treatment": ["Secure supply of vaccines where they exist and of specific treatments, and define priority groups",
                          "Set up cold chain, distribution sites and adverse-event monitoring"],
    "public_compliance": ["Publish regular, consistent guidance through trusted local voices and languages",
                          "Monitor rumours and misinformation and respond quickly"],
    # volcanic eruption
    "ashfall_air_quality": ["Distribute masks and eye protection and advise residents to stay indoors during ashfall",
                            "Clear ash from roofs, roads and water intakes before it accumulates"],
    "lava_pyroclastic_zone": ["Enforce the exclusion zone set by the volcano observatory and evacuate inside it",
                              "Track changes in the alert level and adjust zone boundaries"],
    "lahar_secondary_flow": ["Evacuate river valleys below the volcano when rain is forecast",
                             "Install or check lahar warning sensors and sirens"],
    # drought
    "water_scarcity_supply": ["Start water trucking and rationing for the worst-affected communities",
                              "Repair boreholes and protect remaining water sources from contamination"],
    "agricultural_drought": ["Distribute drought-tolerant seed and livestock feed, and support destocking",
                             "Advise farmers on planting dates using seasonal forecasts"],
    "food_insecurity": ["Scale up food or cash assistance in districts in crisis-level food insecurity",
                        "Screen children under five for acute malnutrition"],
    # tsunami
    "coastal_evacuation": ["Issue an immediate warning and move people to high ground or vertical shelters",
                           "Keep the coast closed until the all-clear, since later waves may be larger"],
    "debris_field_clearance": ["Clear debris from access roads and ports to open routes for rescue",
                               "Search debris fields systematically and separate hazardous waste"],
    "saltwater_inundation": ["Test wells and farmland for salt contamination and supply alternative water",
                             "Pump out and flush flooded wells and fields"],
    # landslide / mudslide
    "slope_stabilization": ["Evacuate homes below unstable slopes and watch for further movement",
                            "Divert drainage and install temporary retaining works"],
    "buried_persons_search": ["Deploy search dogs and listening devices and dig with attention to secondary slides",
                              "Compile a missing-persons list with the community"],
    "road_blockage": ["Clear or bypass blocked roads to reopen access for rescue and supplies",
                      "Use airlift or foot teams to reach cut-off villages"],
    # industrial accident
    "chemical_release_containment": ["Identify the substance, stop the release and establish hot, warm and cold zones",
                                     "Monitor air and water downwind and downstream"],
    "exposure_health_screening": ["Decontaminate and triage exposed people and alert hospitals to the agent",
                                  "Register exposed residents and workers for medical follow-up"],
    "industrial_evacuation": ["Order evacuation or shelter-in-place according to plume modelling",
                              "Account for all site workers and control re-entry"],
    # industrial accident: radiological release (one action per aspect)
    "radiological_protective_actions": ["Protective actions: follow the authorities' sheltering and evacuation "
                                        "zones; iodine tablets only on health-authority instruction"],
    "radiological_food_water_control": ["Restrict local food, milk and water until monitoring clears them"],
    "radiation_monitoring_dose_control": ["Monitor radiation, control contamination and limit worker doses"],
    # industrial accident: explosion (one action per aspect)
    "blast_collapse_search": ["Search collapsed structures with USAR teams, or mine workings with mine-rescue "
                              "teams, once the scene is declared safe"],
    "blast_injury_care": ["Prepare hospitals for trauma, burns, glass and eye injuries"],
    "blast_site_safety": ["Assess structures and secure remaining hazardous stocks"],
    # industrial accident: structural or mine collapse (one action per aspect)
    "collapse_search_rescue": ["Search collapsed structures or mine workings with USAR or mine-rescue teams "
                               "once the scene is declared safe"],
    "collapse_injury_care": ["Prepare hospitals for crush injuries, crush syndrome and trauma"],
    "collapse_site_safety": ["Assess damaged and adjacent structures, isolate gas, power and water, "
                             "and in mines monitor the air before teams enter"],
    # winter storm (power_outage: see the tropical cyclone actions above)
    "cold_exposure_warming": ["Open warming centres and check on people without heat",
                              "Reach older people, people living alone and people sleeping rough, "
                              "and treat hypothermia and frostbite early"],
    "snow_ice_roads": ["Clear and grit priority routes to hospitals, shelters and warming centres",
                       "Advise against non-essential travel and reach stranded motorists"],
    # heatwave
    "heat_illness_response": ["Alert emergency departments and ambulances to heat-stroke protocols",
                              "Open cooling centres and extend their opening hours"],
    "vulnerable_heat_protection": ["Check on elderly, isolated and homeless people through outreach visits and calls",
                                   "Adjust outdoor work and school schedules to avoid peak heat"],
    "power_grid_strain": ["Coordinate with utilities on demand reduction and avoid cutting power to critical facilities",
                          "Prepare backup power for hospitals and cooling centres"],
    # famine
    "therapeutic_feeding": ["Open therapeutic and supplementary feeding centres for acute malnutrition",
                            "Run community screening and referral of malnourished children"],
    "livelihood_collapse": ["Provide cash, seed and livestock support to protect remaining assets",
                            "Keep markets and trade routes open"],
    "displacement_food_security": ["Register displaced households and start general food distribution at arrival sites",
                                   "Ensure water, sanitation and health services in displacement sites"],
    # dam failure
    "downstream_flood_evacuation": ["Trigger downstream warning and evacuate the inundation zone immediately",
                                    "Close roads and bridges in the flood path"],
    "structural_breach_repair": ["Lower the reservoir level where possible and stabilise the breach",
                                 "Inspect other dams and levees in the system"],
    "downstream_water_supply": ["Provide emergency drinking water to communities that relied on the reservoir",
                                "Assess damage to intakes, irrigation and treatment plants"],
    # severe storm
    "wind_hail_damage": ["Assess roof and structural damage and provide tarpaulins and temporary repairs",
                         "Clear fallen trees and power lines from roads"],
    "lightning_safety": ["Issue shelter warnings and suspend outdoor events",
                         "Check for lightning-caused fires and damage to power and telecom equipment"],
    "localised_flash_flood": ["Close flooded underpasses and low crossings and warn drivers",
                              "Clear blocked drains and rescue people from stranded vehicles"],
}

for _entries in TYPE_SHARED_TEMPLATES.values():
    for _e in _entries:
        _e.setdefault("suggested_actions", list(TYPE_SHARED_ACTIONS.get(_e["id"], [])))

# Map English crisis type names to template keys
TYPE_NAME_MAP = {
    "Natural Disaster": None,  # needs subtype
    "Infectious Disease": "infectious_disease",
    "Epidemic": "epidemic",
    "Industrial Disaster": "industrial_accident",
    "Earthquake": "earthquake",
    "Flood": "flood",
    "Typhoon": "typhoon",
    "Hurricane": "typhoon",
    "Wildfire": "wildfire",
    "Fire": "wildfire",
}

# Subtype detection keywords
SUBTYPE_KEYWORDS = {
    "earthquake": ["earthquake", "seismic", "tremor", "quake", "aftershock"],
    "flood": ["flood", "water inundation", "heavy rain", "torrent", "overflow"],
    "typhoon": ["typhoon", "hurricane", "tropical cyclone", "cyclone", "tropical storm", "storm surge"],
    "wildfire": ["fire", "wildfire", "wildfires", "forest fire", "brush fire", "bushfire", "mountain fire"],
    "infectious_disease": ["infectious disease", "infection", "virus", "bacteria", "SARS", "COVID", "avian flu",
                           "MERS", "Ebola", "H1N1", "H5N1", "influenza"],
    "epidemic": ["epidemic", "outbreak", "pandemic", "disease outbreak"],
    "volcanic": ["volcano", "volcanic", "eruption", "lava", "ashfall", "pyroclastic"],
    "drought": ["drought", "water scarcity", "crop failure"],
    "tsunami": ["tsunami"],
    "landslide": ["landslide", "mudslide", "debris flow", "rockfall"],
    "industrial_accident": ["industrial", "chemical plant", "explosion", "toxic release", "gas leak",
                            "oil spill", "nuclear", "factory", "refinery", "mine collapse"],
    "heatwave": ["heatwave", "heat wave", "extreme heat"],
    "famine": ["famine", "starvation", "mass hunger"],
    "dam_failure": ["dam failure", "dam collapse", "dam break", "dam breach"],
    "severe_storm": ["tornado", "hailstorm", "hail", "derecho", "thunderstorm", "blizzard", "severe storm",
                     "windstorm", "snowstorm", "snow storm", "ice storm", "storm", "severe weather"],
}

# Each keyword is matched as a whole word or phrase (optionally plural), so
# "MERS" does not fire on "farmers", "fire" does not fire on "ceasefire" or
# "firewood", and "floods" counts as "flood". "flood" is also a verb, so
# "flooding" and "flooded" count as well.
_VERB_KEYWORDS = frozenset({"flood"})


def _keyword_pattern(kw: str):
    suffix = r"(?:s|ed|ing)?" if kw in _VERB_KEYWORDS else r"(?:e?s)?"
    return re.compile(r"\b" + re.escape(kw.lower()) + suffix + r"\b")


_SUBTYPE_PATTERNS = {
    subtype: [(kw, _keyword_pattern(kw)) for kw in kws]
    for subtype, kws in SUBTYPE_KEYWORDS.items()
}

# "Outbreak" is also the meteorologists' word for many tornadoes or storms in
# a few days ("2011 Super Outbreak", "tornado outbreak", "outbreak of 60
# tornadoes"). In such a phrase it does not count for an epidemic; anywhere
# else it does ("cholera outbreak after the floods" is still an outbreak).
# A disease outbreak can sit next to a storm word too: "post-storm outbreak
# of cholera" and "storm outbreak of diarrhoea" stay outbreaks, so the storm
# word must not follow "post" and the phrase must not go on with "of" and
# something other than storms.
_STORM_WORD = (r"(?:tornado(?:e?s)?|twisters?|derechos?|(?:severe\s+)?(?:thunder)?storms?"
               r"|severe[\s-]+weather|hail(?:storms?)?)")
_STORM_COUNT = r"(?:(?:\d[\d,]*|severe|violent|deadly|damaging)\s+)*"
_STORM_OUTBREAK = re.compile(
    r"\bsuper\s+outbreaks?\b"
    rf"|(?<!post-)(?<!post\s)\b{_STORM_WORD}\s+outbreaks?\b"
    rf"(?!\s+of\s+(?!{_STORM_COUNT}{_STORM_WORD}\b))"
    rf"|\boutbreaks?\s+of\s+{_STORM_COUNT}{_STORM_WORD}\b(?!-)")
_OUTBREAK_WORD = re.compile(r"\boutbreaks?\b")


def _without_storm_outbreaks(text: str) -> str:
    """``text`` (lower case) with "outbreak" removed where it names a storm outbreak."""
    return _STORM_OUTBREAK.sub(lambda m: _OUTBREAK_WORD.sub(" ", m.group(0)), text)


def detect_crisis_subtype(crisis_info: Dict[str, Any], use_category: bool = True) -> str:
    """
    Detect the crisis subtype. Returns a key into TYPE_SHARED_TEMPLATES, or
    "unknown" when nothing matches (the profile then has no type-shared
    layer rather than a wrong one).

    Order of evidence:
      1. ``crisis_category`` (the structured field), when present;
      2. a direct mapping from ``type``;
      3. a listed disease in the name (an outbreak: "epidemic");
      4. keyword scores over type, name and description: whole words only,
         and "outbreak" not inside a storm phrase such as "tornado outbreak".

    The demonstration form sends no category unless the user picks one, so
    for a new crisis steps 2-4 decide.

    Earlier versions ignored ``crisis_category`` and returned "earthquake"
    when no keyword matched, so e.g. droughts and famines received the
    earthquake template. ``use_category=False`` reproduces the
    description-only detector used by the counterfactual probe (E8d).

    An outbreak (infectious_disease or epidemic) is further routed to the
    template of its transmission group; resolve_type_shared_template() gives
    the template a crisis actually receives.
    """
    crisis_type = str(crisis_info.get("type") or "")

    if use_category:
        category = str(crisis_info.get("crisis_category") or "").strip()
        if category in CATEGORY_TO_SUBTYPE:
            return CATEGORY_TO_SUBTYPE[category]
        # A category name supplied as the type (free-text entry in the UI)
        if crisis_type.strip() in CATEGORY_TO_SUBTYPE:
            return CATEGORY_TO_SUBTYPE[crisis_type.strip()]

    # Direct type mapping
    if crisis_type in TYPE_NAME_MAP and TYPE_NAME_MAP[crisis_type]:
        return TYPE_NAME_MAP[crisis_type]

    # A name that names a listed disease (OUTBREAK_GROUP_KEYWORDS) before any
    # hazard word (or names no hazard) makes the crisis an outbreak: "Haiti
    # Cholera Outbreak after Hurricane Matthew" entered with the form's default
    # type "Natural Disaster" is an outbreak. The first mention wins, as in
    # detect_outbreak_group(): "Cyclone Harold during COVID-19" is a cyclone
    # and goes on to the keyword scores below. Only the name counts: a flood
    # whose description fears a cholera outbreak stays a flood.
    if _name_leads_with_disease(crisis_info.get("name")):
        return "epidemic"

    # Keyword-based detection. A match in the type or name counts three
    # times a match in the description; ties go to the more specific
    # (longer) keyword, so "severe storm" beats the generic "storm".
    crisis_name = str(crisis_info.get("name") or "")
    description = str(crisis_info.get("description") or "")
    head = _without_storm_outbreaks(f"{crisis_type} {crisis_name}".lower())
    body = _without_storm_outbreaks(description.lower())
    best, best_key = "unknown", (0, 0)
    for subtype, patterns in _SUBTYPE_PATTERNS.items():
        score, longest = 0, 0
        for kw, rx in patterns:
            in_head, in_body = bool(rx.search(head)), bool(rx.search(body))
            if in_head or in_body:
                score += 3 if in_head else 1
                longest = max(longest, len(kw))
        if score and (score, longest) > best_key:
            best, best_key = subtype, (score, longest)
    return best


def _outbreak_pattern(keyword: str) -> "re.Pattern":
    """Whole-word, case-insensitive pattern for an outbreak keyword. Words may be
    joined by spaces or hyphens ("yellow fever", "Crimean-Congo") and a full stop
    may be left out ("E. coli", "E.coli", "E coli")."""
    words = [re.escape(w).replace(r"\.", r"\.?") for w in re.split(r"[\s\-]+", keyword) if w]
    return re.compile(r"(?<![a-z0-9])" + r"[\s\-]*".join(words) + r"(?![a-z0-9])", re.IGNORECASE)


_OUTBREAK_PATTERNS = [(group, kw, _outbreak_pattern(kw))
                      for group, kws in OUTBREAK_GROUP_KEYWORDS.items() for kw in kws]

# The subtypes detect_crisis_subtype() returns for an outbreak.
OUTBREAK_SUBTYPES = frozenset({"infectious_disease", "epidemic"})


def detect_outbreak_group(name: Any, description: Any = "") -> Tuple[Optional[str], Optional[str]]:
    """Transmission group of the disease an outbreak is about.

    Returns (group, matched keyword), e.g. ("vector", "dengue"), or
    (None, None) when neither text names a disease of OUTBREAK_GROUP_KEYWORDS.
    The name is searched before the description, and within a text the
    disease mentioned first wins: "measles outbreak during a concurrent Ebola
    crisis" is a measles outbreak.
    """
    for text in (name, description):
        best = _first_disease(text)
        if best:
            return best[1], best[2]
    return None, None


def _first_disease(text: Any) -> Optional[Tuple[int, str, str]]:
    """(start, group, keyword) of the listed disease mentioned first in
    ``text``, or None."""
    text = str(text or "")
    best = None
    for group, keyword, rx in _OUTBREAK_PATTERNS:
        m = rx.search(text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), group, keyword)
    return best


# Hazard words of the subtypes that are not outbreaks.
_HAZARD_PATTERNS = [rx for subtype, patterns in _SUBTYPE_PATTERNS.items()
                    if subtype not in OUTBREAK_SUBTYPES for _, rx in patterns]


def _name_leads_with_disease(name: Any) -> bool:
    """True when ``name`` names a listed disease and no hazard word of
    SUBTYPE_KEYWORDS (other than the outbreak subtypes) comes before it."""
    text = str(name or "").lower()
    disease = _first_disease(text)
    if disease is None:
        return False
    starts = [m.start() for rx in _HAZARD_PATTERNS for m in [rx.search(text)] if m]
    return not starts or disease[0] <= min(starts)


def is_outbreak_subtype(subtype: Optional[str]) -> bool:
    """True for an outbreak subtype: as detected (infectious_disease, epidemic)
    or as routed to a transmission group (outbreak_vector, ...). The one test
    for "is an outbreak", used by the template routing below and by the stigma
    rule in agents/aspect_discoverer.py."""
    return subtype in OUTBREAK_SUBTYPES or subtype in OUTBREAK_GROUP_SUBTYPE.values()


# Display names of templates whose key does not read well on its own.
_TEMPLATE_LABELS = {"typhoon": "tropical cyclone", "volcanic": "volcanic eruption",
                    "industrial_accident": "industrial accident (chemical)",
                    "radiological": "radiological release", "explosion": "industrial explosion",
                    "collapse": "structural or mine collapse", "dam_failure": "dam failure",
                    "winter_storm": "winter storm"}


def _industrial_variant(crisis_info: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """(template key, matched words) for an industrial accident, or (None,
    None) for the chemical template. Keywords are whole words (see
    INDUSTRIAL_VARIANT_KEYWORDS); mentions that do not report the hazard
    ("thermal radiation", "non-nuclear", "blast furnace", "risk of
    explosion", "economic collapse", a land mine, a chemical reactor) do not
    count. Order:

      1. a radiological keyword anywhere: a reactor explosion is a
         radiological release;
      2. the type and name: an explosion, then a dam with its collapse or
         failure (dam_failure), then words that report a chemical or toxic
         release (spill, leak, toxic ...: the chemical template), then a
         collapse keyword;
      3. the description: an explosion, a dam failure, a collapse;
      4. a word that only places the accident in a mine or reports people
         trapped (_COLLAPSE_WEAK_WORDS), in the type, name or description.

    A collapse (steps 2 and 3) and the weak words (step 4) give way to a
    chemical or toxic release, or a named chemical substance, anywhere in
    the type, name or description (_chemical_release): the chemical
    template. The name goes first because it says what the event is:
    "Deepwater Horizon oil spill" stays a spill although its description
    reports the explosion of the rig. A release comes before a collapse: a
    chemical warehouse fire whose roof collapsed is a hazmat event first,
    where rescuers must not enter before the substance is known."""
    head = _NOT_THE_HAZARD.sub(" ", " ".join(str(crisis_info.get(k) or "") for k in ("type", "name")).lower())
    body = _NOT_THE_HAZARD.sub(" ", str(crisis_info.get("description") or "").lower())
    whole = f"{head} {body}"
    if _CHEMICAL_PROCESS.search(whole):
        head, body, whole = (_REACTOR.sub(" ", t) for t in (head, body, whole))
    m = _INDUSTRIAL_VARIANT_PATTERNS["radiological"].search(whole)
    if m:
        return "radiological", m.group(0)
    for text, is_name in ((head, True), (body, False)):
        m = _INDUSTRIAL_VARIANT_PATTERNS["explosion"].search(text)
        if m:
            return "explosion", m.group(0)
        m = _DAM_FAILURE.search(text)
        if m:
            return "dam_failure", m.group(0)
        if is_name and _chemical_release(text, whole, substances=False):
            return None, None
        m = _INDUSTRIAL_VARIANT_PATTERNS["collapse"].search(text)
        if m:
            if _chemical_release(whole, whole, substances=True):
                return None, None
            return "collapse", m.group(0)
    if _chemical_release(whole, whole, substances=True):
        return None, None
    m = _COLLAPSE_WEAK.search(head) or _COLLAPSE_WEAK.search(body)
    if m:
        return "collapse", m.group(0)
    return None, None


def _storm_variant(crisis_info: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """("winter_storm", matched words) for a severe storm that is a winter
    storm (STORM_VARIANT_KEYWORDS), or (None, None) for the convective-storm
    template. The type and name are read first: a name that names a winter
    storm decides, and so does one that names a tornado, thunderstorm, hail
    or derecho; otherwise a winter-storm word in the description decides."""
    head = " ".join(str(crisis_info.get(k) or "") for k in ("type", "name")).lower()
    body = str(crisis_info.get("description") or "").lower()
    m = _WINTER_STORM.search(head)
    if m:
        return "winter_storm", m.group(0)
    if _CONVECTIVE_STORM.search(head):
        return None, None
    m = _WINTER_STORM.search(body)
    if m:
        return "winter_storm", m.group(0)
    return None, None


def resolve_type_shared_template(crisis_info: Dict[str, Any]) -> Dict[str, Any]:
    """Which type-shared (Layer 2) template a crisis receives, and why.

    Keys of the returned dict:
      subtype          detect_crisis_subtype(crisis_info)
      template         key into TYPE_SHARED_TEMPLATES: for an outbreak naming
                       a listed disease, its group's template (e.g.
                       "outbreak_vector"); for an industrial accident,
                       "radiological", "explosion", "dam_failure" or
                       "collapse" when its words say so (_industrial_variant);
                       for a winter storm, "winter_storm" (_storm_variant);
                       otherwise the subtype
      outbreak_group   the group, or None
      matched_keyword  the keyword that selected the group or variant, or None
      label            text for the type-shared card, e.g. "vector-borne
                       (matched dengue)"; "" when there is no template
    """
    subtype = detect_crisis_subtype(crisis_info)
    out = {"subtype": subtype, "template": subtype, "outbreak_group": None,
           "matched_keyword": None, "label": ""}
    if is_outbreak_subtype(subtype):
        group, keyword = detect_outbreak_group(crisis_info.get("name"), crisis_info.get("description"))
        if group:
            out.update(template=OUTBREAK_GROUP_SUBTYPE[group], outbreak_group=group, matched_keyword=keyword,
                       label=f"{OUTBREAK_GROUP_LABELS[group]} (matched {keyword})")
        else:
            out["label"] = "general outbreak (no recognised disease named)"
    elif subtype in ("industrial_accident", "severe_storm"):
        variant = _industrial_variant if subtype == "industrial_accident" else _storm_variant
        key, keyword = variant(crisis_info)
        if key:
            out.update(template=key, matched_keyword=keyword,
                       label=f"{_TEMPLATE_LABELS[key]} (matched {keyword})")
        else:
            out["label"] = _TEMPLATE_LABELS.get(subtype, subtype.replace("_", " "))
    elif subtype in TYPE_SHARED_TEMPLATES:
        out["label"] = _TEMPLATE_LABELS.get(subtype, subtype.replace("_", " "))
    return out


def template_subtype(crisis_info: Dict[str, Any]) -> str:
    """Key of the type-shared template a crisis receives (see resolve_type_shared_template)."""
    return resolve_type_shared_template(crisis_info)["template"]


# The default actions of the universal aspects above are written for sudden-onset
# disasters (earthquake, flood, storm). For crises that build up over days or
# months they read wrongly ("launch search and rescue" for a dengue outbreak),
# so these families get their own wording. Eruptions (family "volcanic") and
# chemical, radiological and explosion accidents (family "hazmat") are
# sudden-onset, but there the default would send rescuers into a zone that is
# still dangerous, so their life-safety actions put warning, evacuation or
# shelter-in-place and an assessed hazard zone first. Eruptions have their own
# family because sheltering in place is not survivable in the path of
# pyroclastic flows or lahars: evacuation comes first there. Structural and mine
# collapses (template "collapse") and dam failures keep the default wording,
# whose first action is search and rescue. Only the action text changes:
# aspect ids, weights and urgency stay the same. The table is keyed by subtype
# or template key (get_universal_aspects receives template_subtype()); a new
# key for these hazards needs its own entry here.
# DRAFT wording, not yet reviewed by a practitioner.
SUBTYPE_ACTION_FAMILY: Dict[str, str] = {
    "infectious_disease": "outbreak",
    "epidemic": "outbreak",
    "outbreak_vector": "outbreak",
    "outbreak_water_food": "outbreak",
    "outbreak_vhf": "outbreak",
    "outbreak_vaccine_preventable": "outbreak",
    "outbreak_respiratory": "outbreak",
    "heatwave": "heatwave",
    # No "drought" entry: a drought gets the food-crisis wording when it is a
    # food crisis, otherwise the drought wording (see action_family).
    "famine": "food_crisis",
    "volcanic": "volcanic",
    "industrial_accident": "hazmat",
    # template keys of industrial accidents (template_subtype), same family;
    # "collapse" and "dam_failure" have no entry (default wording)
    "radiological": "hazmat",
    "explosion": "hazmat",
}

# Signs that a drought is also a food crisis: malnutrition or undernutrition,
# food insecurity, famine, the IPC scale (Integrated Food Security Phase
# Classification, matched in capitals only) and plain synonyms such as "food
# crisis", which several database rows use instead ("hunger strike" excluded).
_FOOD_CRISIS_WORDS = re.compile(
    r"\b(malnutrition|malnourish\w*|undernutrition|undernourish\w*|food[- ]insecur\w*|famines?"
    r"|food (security )?cris[ie]s|food shortages?|hunger(?! strikes?)|starvation)\b", re.IGNORECASE)
_IPC = re.compile(r"\bIPC\b")


def is_food_crisis(crisis_info: Optional[Dict[str, Any]]) -> bool:
    """True if the category is Famine or the name or description mentions
    malnutrition, food insecurity, famine, a food crisis or the IPC scale."""
    info = crisis_info if isinstance(crisis_info, dict) else {}
    if str(info.get("crisis_category") or "").strip() == "Famine":
        return True
    text = f"{info.get('name') or ''} {info.get('description') or ''}"
    return bool(_FOOD_CRISIS_WORDS.search(text) or _IPC.search(text))


def action_family(subtype: Optional[str], crisis_info: Optional[Dict[str, Any]] = None) -> str:
    """The wording family of the universal actions for a subtype, or "" for
    the default wording. A drought uses the food-crisis wording when
    is_food_crisis(crisis_info), otherwise the drought wording: the default
    wording is written for sudden-onset disasters (search and rescue, housing
    damage) and does not fit a drought."""
    if subtype == "drought":
        return "food_crisis" if is_food_crisis(crisis_info) else "drought"
    return SUBTYPE_ACTION_FAMILY.get(subtype or "", "")


# Subtypes with no single moment of impact. Rules written for a sudden impact
# (mass casualties, search and rescue) skip them. Deliberately separate from
# SUBTYPE_ACTION_FAMILY, which only groups the wording of actions: a hazard can
# get its own action wording and still be sudden-onset (an explosion).
SLOW_ONSET = frozenset({"infectious_disease", "epidemic", "heatwave", "drought", "famine",
                        "outbreak_vector", "outbreak_water_food", "outbreak_vhf",
                        "outbreak_vaccine_preventable", "outbreak_respiratory"})

def same_hazard(subtype_a: str, subtype_b: str) -> bool:
    """True if two detected subtypes are the same kind of hazard. Used for the
    subtype factor of retrieval (core.similarity) and by is_related_crisis.
    "unknown" is no kind of hazard.

    The two outbreak subtypes count as one hazard: the database files
    outbreaks under Epidemic or Pandemic and the form offers Epidemic or
    Infectious Disease, so these labels do not separate kinds of event. A
    dengue outbreak entered as Infectious Disease must still retrieve, and
    read, the dengue outbreaks filed under Epidemic."""
    if "unknown" in (subtype_a, subtype_b):
        return False
    return subtype_a == subtype_b or (is_outbreak_subtype(subtype_a) and is_outbreak_subtype(subtype_b))


# Hazards that a crisis of the key subtype often sets off ("typhoon" covers
# cyclones and hurricanes); this direction only. "waterborne_outbreak" is not
# a subtype: it stands for an outbreak of a water-borne disease
# (is_waterborne_outbreak). See is_related_crisis.
KNOCK_ON_HAZARDS: Dict[str, tuple] = {
    "earthquake": ("tsunami", "landslide"),
    "typhoon": ("flood",),
    "heatwave": ("wildfire",),
    "flood": ("waterborne_outbreak",),
}

# Water-borne diseases, plus leptospirosis, which spreads through contact
# with flood water and commonly follows floods.
_WATERBORNE_DISEASE = re.compile(
    r"\b(?:cholera|typhoid|hepatitis e|e\. coli|shigell(?:a|osis)|dysentery|"
    r"diarrhoea|diarrhea|diarrhoeal|diarrheal|water-?borne|leptospirosis)\b")


def is_waterborne_outbreak(crisis_info: Dict[str, Any]) -> bool:
    """True for an outbreak whose name or description names a water-borne
    disease (or leptospirosis, see _WATERBORNE_DISEASE)."""
    if not is_outbreak_subtype(detect_crisis_subtype(crisis_info)):
        return False
    text = f"{crisis_info.get('name') or ''} {crisis_info.get('description') or ''}".lower()
    return bool(_WATERBORNE_DISEASE.search(text))


def is_related_crisis(subtype: str, past_crisis: Dict[str, Any]) -> bool:
    """True if a retrieved ``past_crisis`` bears on a new crisis of ``subtype``:
    it is the same kind of hazard (same_hazard) or a knock-on hazard of it
    (KNOCK_ON_HAZARDS). Only related crises contribute emerging items
    (agents.aspect_differentiator) and, when config.USE_HISTORY_RECORDS is
    on, records used as evidence (agents.aspect_adapter.records_for_pipeline).
    Retrieval itself may return unrelated crises (same place, similar
    wording). A crisis of unknown kind has no related crises."""
    if subtype == "unknown":
        return False
    knock_on = KNOCK_ON_HAZARDS.get(subtype, ())
    past = detect_crisis_subtype(past_crisis)
    if same_hazard(subtype, past) or past in knock_on:
        return True
    return "waterborne_outbreak" in knock_on and is_waterborne_outbreak(past_crisis)


# Subtypes whose impact zone is the coast itself. The island/coastal rule of
# the discoverer fires for them, not for any location that mentions a coast.
COASTAL_HAZARDS = frozenset({"typhoon", "tsunami"})

UNIVERSAL_ACTIONS_BY_FAMILY: Dict[str, Dict[str, List[str]]] = {
    "outbreak": {
        "life_safety": ["Identify severe cases early and set up rapid referral to hospital care",
                        "Protect health workers and responders with protective equipment and training",
                        "Define warning signs for the public and when to seek care"],
        "medical_health": ["Issue a case definition and treatment protocol to all facilities, public and private",
                           "Expand laboratory testing and diagnostic capacity",
                           "Secure stocks of key medicines, blood products and oxygen"],
        "shelter_housing": ["Arrange isolation or recovery space for patients who cannot isolate at home",
                            "Reduce transmission risk in crowded housing, shelters and informal settlements",
                            "Remove or treat sources of infection around homes, such as standing water or unsafe waste"],
        "food_water": ["Ensure safe water and sanitation in affected neighbourhoods and health facilities",
                       "Deliver food to households in isolation or quarantine",
                       "Inspect food and water sources linked to transmission"],
        "communication_info": ["Publish daily case figures and guidance from a single official source",
                               "Set up a hotline and community channels for questions and symptom reporting",
                               "Make sure the national IHR focal point is informed so that WHO can be notified",
                               "Agree a shared reporting schedule between all agencies involved"],
        "transportation_access": ["Arrange safe patient transport and sample transport to laboratories",
                                  "Keep supply routes open for medicines and protective equipment",
                                  "Follow WHO advice on travel measures and avoid restrictions not justified by public-health evidence"],
        "vulnerable_groups": ["Reach children, the elderly, pregnant women and people with chronic illness with targeted outreach",
                              "Extend services to informal settlements and people outside formal health coverage",
                              "Remove cost and documentation barriers to testing and treatment"],
        "energy_power": ["Secure backup power for hospitals, laboratories and the vaccine cold chain",
                         CARBON_MONOXIDE_WARNING,
                         "Check fuel and generator readiness at treatment sites",
                         "Keep power supplied to water and sanitation plants"],
    },
    "heatwave": {
        "life_safety": ["Issue heat warnings with clear thresholds and protective advice",
                        "Open cooling centres and public drinking-water points",
                        "Run welfare checks on people living alone"],
        "medical_health": ["Alert hospitals and ambulances to heat-stroke protocols and expected surge",
                           "Stock rehydration supplies and cooling equipment",
                           "Monitor heat-related illness and deaths daily"],
        "shelter_housing": ["Identify housing without cooling or ventilation and offer daytime refuge",
                            "Extend opening hours of air-conditioned public buildings",
                            "Provide shade and water at homeless shelters and encampments"],
        "food_water": ["Guarantee drinking-water supply and distribute water in the hottest districts",
                       "Check food safety and refrigeration at markets and shelters",
                       "Prepare for water-pressure drops and rationing"],
        "communication_info": ["Broadcast heat advice in all local languages, including for outdoor workers",
                               "Set up a hotline for reporting people at risk",
                               "Coordinate messages between health, weather and utility agencies"],
        "transportation_access": ["Provide transport to cooling centres for people with limited mobility",
                                  "Check rails and roads for heat damage and warn of delays",
                                  "Keep public transport cooled and running at peak heat"],
        "vulnerable_groups": ["Visit or call elderly, isolated and chronically ill residents",
                              "Protect outdoor workers with rest breaks, shade and adjusted hours",
                              "Check on infants, pregnant women and people in care homes"],
        "energy_power": ["Coordinate with utilities to prevent outages and protect critical facilities",
                         CARBON_MONOXIDE_WARNING,
                         "Prepare backup power for hospitals and cooling centres",
                         "Ask the public to reduce non-essential demand at peak hours"],
    },
    "food_crisis": {
        "life_safety": ["Find the areas with the highest mortality and malnutrition and send teams there first",
                        "Screen children under five and pregnant women for acute malnutrition",
                        "Track deaths and displacement to detect deterioration early"],
        "medical_health": ["Open treatment for severe acute malnutrition and its medical complications",
                           "Run measles vaccination and disease surveillance, since outbreaks follow malnutrition",
                           "Supply rehydration salts and essential medicines to clinics"],
        "shelter_housing": ["Prepare reception sites for people displaced in search of food and water",
                            "Provide shelter materials and sanitation at displacement sites",
                            "Support host communities receiving displaced families"],
        "food_water": ["Scale up food or cash assistance according to food-security assessments",
                       "Truck water and repair boreholes in the worst-affected areas",
                       "Monitor market prices and food availability"],
        "communication_info": ["Publish early-warning and food-security updates on a regular schedule",
                               "Tell communities when and where assistance will be distributed",
                               "Share assessment data between government and aid agencies"],
        "transportation_access": ["Secure road, river or air access for food convoys",
                                  "Pre-position stocks before roads become impassable",
                                  "Negotiate access to areas cut off by conflict or distance"],
        "vulnerable_groups": ["Prioritise children, pregnant and nursing women and the elderly in distributions",
                              "Reach pastoralist, landless and displaced households",
                              "Guard against exclusion and exploitation at distribution points"],
        "energy_power": ["Supply fuel or solar power for water pumps and boreholes",
                         CARBON_MONOXIDE_WARNING,
                         "Keep power at health centres and cold storage",
                         "Provide cooking fuel or fuel-efficient stoves to displaced families"],
    },
    # A drought that is not (yet) described as a food crisis: slow onset, so no
    # search and rescue or housing damage; water, livelihoods, heat and fire.
    # DRAFT wording, not yet reviewed by a practitioner.
    "drought": {
        "life_safety": ["Identify communities at risk of running out of drinking water and plan for them first",
                        "Assess wildfire risk where vegetation is dry and prepare fire warnings",
                        "Track drought-related deaths, illness and displacement to detect deterioration early"],
        "medical_health": ["Monitor water-borne disease, heat illness and malnutrition at health facilities",
                           "Keep water, sanitation and infection control working in health facilities",
                           "Supply rehydration salts and essential medicines to clinics in affected areas"],
        "shelter_housing": ["Prepare reception sites with water and sanitation for people who move in search of water or pasture",
                            "Support host communities receiving displaced households",
                            "Offer shade or cooling to people in poorly ventilated housing during heat"],
        "food_water": ["Set water-rationing priorities: drinking water, health facilities and sanitation first",
                       "Truck water and repair boreholes and water points in the worst-affected areas",
                       "Keep sanitation and hygiene going under rationing, with handwashing points and hygiene kits",
                       "Monitor harvests, food prices and nutrition for signs of a food crisis"],
        "communication_info": ["Publish drought and water-supply updates on a regular schedule",
                               "Explain water restrictions, rationing schedules and water-point locations to the public",
                               "Share drought, water and livelihood assessments between agencies"],
        "transportation_access": ["Plan water-trucking routes and keep access to remote water points",
                                  "Secure transport for livestock feed and other relief supplies",
                                  "Check river transport for low water levels"],
        "vulnerable_groups": ["Support farmers and pastoralists with livestock feed, water for animals, seeds or cash",
                              "Make water points and distributions safe and accessible, including for women and girls",
                              "Check on older people, young children and people with chronic illness during heat"],
        "energy_power": ["Supply fuel or solar power for water pumps and boreholes",
                         CARBON_MONOXIDE_WARNING,
                         "Plan for reduced hydropower and cooling water for power plants",
                         "Prepare for peak electricity demand during heat"],
    },
    # Volcanic eruptions: evacuation of the exclusion zone and of lahar paths
    # first; sheltering indoors only from ashfall outside them, following the
    # exclusion zones set by the volcano observatory and civil protection
    # (for example USGS Volcano Hazards Program advice; IVHHN for ash). Only
    # life safety differs; the other aspects keep the default wording. DRAFT.
    "volcanic": {
        "life_safety": ["Evacuate the exclusion zone and lahar-prone valleys set by the volcano observatory; "
                        "outside them, shelter indoors from ashfall",
                        "Keep rescuers out of the hazard zone until it has been assessed",
                        "Account for missing people and search only where the zone is declared safe"],
    },
    # Chemical, radiological and explosion accidents. Only life safety
    # differs; the other aspects keep the default wording.
    "hazmat": {
        "life_safety": ["Warn and evacuate, or shelter people in place, on the authorities' advice",
                        "Keep rescuers out of the hazard zone until it has been assessed",
                        "Account for missing people and search only where the zone is declared safe"],
    },
    # A crisis that matches no subtype ("unknown"): nothing is known about its
    # impact, so these actions assess first and presume no particular hazard
    # (no search and rescue, no tents). Transport and vulnerable groups keep the
    # default actions, which presume none either. DRAFT wording, like the rest.
    "neutral": {
        "life_safety": ["Find out who is in danger now and from what, before choosing protective actions",
                        "Agree evacuation or shelter-in-place decisions with the authorities and tell people which applies",
                        "Set up one point where people can report someone missing or at risk"],
        "medical_health": ["Assess health needs and whether local health services can cope",
                           "Send medical teams or supplies where local capacity falls short",
                           "Keep essential medicines and routine care available"],
        "shelter_housing": ["Check whether people have lost their homes or cannot safely stay in them",
                            "Arrange shelter only where it is needed, preferring host families and existing buildings",
                            "Keep track of where displaced people are staying"],
        "food_water": ["Check whether people still have safe water, food and sanitation",
                       "Fill the gaps the crisis has caused, through existing suppliers and markets where they still work",
                       "Monitor the safety of food and water supplies"],
        "communication_info": ["Publish official updates from a single source on a fixed schedule",
                               "Set up a help hotline",
                               "Check that warning and communication systems work in the affected area"],
        "energy_power": ["Check whether power, fuel, heating or cooling supplies are affected, and where",
                         CARBON_MONOXIDE_WARNING,
                         "Secure backup power for hospitals, water plants and shelters if supply is at risk"],
    },
}

# Per-subtype order of the family wording: within the aspect named here, the
# first action containing the given words moves to the front (cards show the
# first actions, the timeline only the first). For vector-borne outbreaks,
# removing standing water around homes leads the shelter actions.
UNIVERSAL_ACTION_FIRST: Dict[str, Dict[str, str]] = {
    "outbreak_vector": {"shelter_housing": "standing water"},
}

# For a crisis of unknown kind the default name, description and sub-aspects
# of two universal aspects presume a sudden impact as well (search and rescue,
# life signs, tents), and they reach the checklist and the resource summary,
# so they are replaced too. Other fields and the other aspects stay as they
# are. DRAFT wording, like the actions.
NEUTRAL_UNIVERSAL_FIELDS: Dict[str, Dict[str, Any]] = {
    "life_safety": {
        "name": "Life Safety",
        "name_en": "Life Safety",
        "description": "Protecting human life: finding out who is at risk, evacuation or shelter in place",
        "sub_aspects": ["Risk Assessment", "Evacuation", "Shelter in Place",
                        "Missing Person Reports", "Safe Assembly Points"],
    },
    "shelter_housing": {
        "sub_aspects": ["Host Family Support", "Temporary Shelter", "Blanket", "Sleeping Bag",
                        "Tarp", "Settlement Management"],
    },
}

# Shown above the checklist when detect_crisis_subtype returns "unknown".
# Layer 3 items and warnings can still appear (they come from the date, place
# and description, or from the model), hence the second clause.
NO_TEMPLATE_NOTICE = ("No template for this kind of crisis; only universal aspects are shown, "
                      "plus any items based on this crisis's own details.")


def get_universal_aspects(subtype: Optional[str] = None,
                          crisis_info: Optional[Dict[str, Any]] = None) -> List[Aspect]:
    """Return a copy of the universal aspects, with action wording suited to the
    subtype (a key of SUBTYPE_ACTION_FAMILY, e.g. a template key from
    template_subtype(); for a drought, also to whether ``crisis_info`` is a food
    crisis, see action_family()). A crisis of unknown kind ("unknown") gets the
    neutral wording, including neutral names, descriptions and sub-aspects
    (NEUTRAL_UNIVERSAL_FIELDS)."""
    import copy
    aspects = copy.deepcopy(UNIVERSAL_ASPECTS)
    family = "neutral" if subtype == "unknown" else action_family(subtype, crisis_info)
    overrides = UNIVERSAL_ACTIONS_BY_FAMILY.get(family, {})
    fields = NEUTRAL_UNIVERSAL_FIELDS if family == "neutral" else {}
    first = UNIVERSAL_ACTION_FIRST.get(subtype or "", {})
    for a in aspects:
        if a.id in overrides:
            a.suggested_actions = list(overrides[a.id])
        for key, value in fields.get(a.id, {}).items():
            setattr(a, key, copy.deepcopy(value))
        if a.id in first:
            lead = [x for x in a.suggested_actions if first[a.id] in x][:1]
            a.suggested_actions = lead + [x for x in a.suggested_actions if x not in lead]
    return aspects


def template_key(crisis_info: Dict[str, Any]) -> str:
    """The TYPE_SHARED_TEMPLATES key for a crisis. Same as template_subtype();
    kept under this name for the industrial-variant callers and tests."""
    return template_subtype(crisis_info)


def get_type_shared_aspects(crisis_info: Dict[str, Any]) -> List[Aspect]:
    """
    Get type-shared aspects from the template chosen by template_subtype()
    (outbreaks by transmission group, industrial accidents and severe storms
    by variant), converted to Aspect objects. For an outbreak, actions and
    sub-aspects of the matched disease are added (OUTBREAK_KEYWORD_ACTIONS).
    """
    resolved = resolve_type_shared_template(crisis_info)
    templates = TYPE_SHARED_TEMPLATES.get(resolved["template"], [])
    by_disease = OUTBREAK_KEYWORD_ACTIONS.get(resolved["matched_keyword"] or "", {}) \
        if resolved["outbreak_group"] else {}

    aspects = []
    for t in templates:
        extra = by_disease.get(t["id"], {})
        actions = list(t.get("suggested_actions", []))
        actions = extra.get("first", []) + actions[:1] + extra.get("second", []) + actions[1:]
        aspects.append(Aspect(
            id=t["id"],
            name=t.get("description", t["name_en"]),
            name_en=t["name_en"],
            description=t.get("description", ""),
            layer="type_shared",
            category=t.get("category", "general"),
            weight=t.get("weight", 0.5),
            urgency=t.get("urgency", "medium"),
            source="system",
            # templates are shared: never hand out their lists
            sub_aspects=extra.get("sub_aspects_first", []) + list(t.get("sub_aspects", [])),
            suggested_actions=actions,
        ))

    return aspects


def build_base_profile(crisis_info: Dict[str, Any]) -> AspectProfile:
    """
    Build a base AspectProfile with universal + type-shared aspects.
    The crisis-specific layer will be filled in by the LLM discovery pipeline.
    Used for the current crisis and, by the differentiator, for each retrieved
    one, so both are routed the same way (outbreaks by transmission group).
    """
    return AspectProfile(
        crisis_id=crisis_info.get("id"),
        crisis_name=crisis_info.get("name", "Unknown"),
        crisis_type=crisis_info.get("type", "Unknown"),
        universal_aspects=get_universal_aspects(template_subtype(crisis_info), crisis_info),
        type_shared_aspects=get_type_shared_aspects(crisis_info),
        crisis_specific_aspects=[],  # To be filled by LLM
        gap_aspects=[],  # To be filled by LLM
    )
