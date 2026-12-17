"""
Aspect Discovery Agent
======================
Uses LLM to dynamically discover crisis-specific aspects that go BEYOND
the predefined universal and type-shared templates.

This agent answers: "What aspects are UNIQUE to THIS particular crisis
that wouldn't appear in a generic template?"

Examples:
- A winter earthquake → discovers "hypothermia prevention", "heating fuel"
- A flood in a chemical factory zone → discovers "toxic water contamination"
- COVID in a densely populated city → discovers "mass testing logistics"
"""

import json
import logging
import re
from typing import Dict, Any, List, Optional
from agents.base_agent import BaseAgent
from core.aspect_taxonomy import (Aspect, AspectProfile, detect_crisis_subtype, SLOW_ONSET,
                                  CARBON_MONOXIDE_WARNING, COASTAL_HAZARDS, is_outbreak_subtype)
from core.schemas import DISCOVER_ASPECTS_SCHEMA, GAP_ASPECTS_SCHEMA

logger = logging.getLogger(__name__)

# Words that report deaths or missing people, for the mass-casualty rule:
# dead, killed, deaths, fatalities, bodies and missing, plus the other forms
# that descriptions use to report deaths (deadliest, killing, died, death toll).
# A single "death" does not count.
_DEATH_WORD_LIST = ["dead", "deadliest", "killed", "killing", "died", "deaths", r"death\s+toll",
                    "fatalities", "bodies", "missing"]
_DEATH_WORDS = "(?:" + "|".join(_DEATH_WORD_LIST) + ")"
_DEATHS_RX = re.compile(r"\b" + _DEATH_WORDS + r"\b", re.IGNORECASE)

# Mentions that report no deaths do not count: a negation placed before the
# death word, and bodies of water. The negation covers the death word only if
# nothing but the words below stands between them, so its scope ends at the
# first other word or punctuation mark. "No one is reported missing", "no
# injuries or deaths" and "officials have not confirmed any deaths" report
# none; "no warning was given; 40 people died" and "no deaths, but 3 are
# missing" still report deaths. "Further", "more", "new", "other" and "else"
# are not among the words: "no further deaths" implies earlier ones. Nor can
# a negation cancel "death toll", "deadliest" or "killing" ("no official death
# toll yet" implies deaths). A negation after the word ("deaths: none") is not
# recognised.
_NEGATABLE = "(?:" + "|".join(["dead", "killed", "died", "deaths", "fatalities", "bodies", "missing"]) + ")"
_NEGATION = (r"(?:\b(?:no|zero|nobody|none|no-one|neither|nor|without|not\s+(?:a\s+single|one))"
             r"|(?:\bnot|n['’]t)(?:\s+(?:yet|been|be|there|report(?:s|ed)?|confirm(?:s|ed)?|record(?:s|ed)?"
             r"|cause[sd]?|suffer(?:s|ed)?|find|found))*\s+any)\b")
_IN_NEGATION_SCOPE = (r"(?:one|people|persons?|residents|workers|staff|employees|passengers|civilians|children|crew"
                      r"|is|are|was|were|has|have|had|been|be|remains?|remained|still|yet|so\s+far|to\s+have|to\s+be"
                      r"|reported|confirmed|known|believed|thought|recorded|listed|found|officially|immediately"
                      r"|any|serious|immediate|official|human|civilian|reports\s+of)\b")
# A coordinated list ending in "or" or "nor" may stand around the death word:
# "no injuries or deaths", "no deaths, injuries or missing people".
_LISTED = "(?:injuries|injured|casualties|victims|" + _NEGATABLE + ")"
_LIST_BEFORE = r"(?:(?:" + _LISTED + r"\s*,\s*)*" + _LISTED + r"\s*,?\s+(?:or|nor)\s+)?"
_LIST_AFTER = r"(?:(?:\s*,\s*" + _LISTED + r")*\s*,?\s+(?:or|nor)\s+" + _LISTED + r"\b)?"
# Deaths of animals, crops or trees are not deaths of people: "livestock are
# dead", "thousands of cattle died", "killed hundreds of fish", "dead fish".
_NON_HUMAN = (r"(?:livestock|cattle|cows?|animals?|fish|birds?|sheep|goats?|camels?|poultry|chickens?|pigs?"
              r"|horses?|herds?|wildlife|crops?|trees?|coral|bees|dogs?|cats?|pets?)")
_NOT_HUMAN_DEATHS = (
    r"\b" + _NON_HUMAN + r"\s+(?:(?:were|was|are|is|have|had|has|been|also|all|reported|found|left)\s+){0,3}"
    r"(?:dead|died|killed|missing|deaths)\b"
    r"|\b(?:dead|died|killed|killing)\s+(?:(?:\d[\d,]*|thousands|hundreds|millions|dozens|many|some|of|the|about"
    r"|over|more|than|at|least|an|estimated|their)\s+){0,5}" + _NON_HUMAN + r"\b")
_NOT_DEATHS_RX = re.compile(
    _NEGATION + r"(?:\s+" + _IN_NEGATION_SCOPE + r")*\s+" + _LIST_BEFORE + _NEGATABLE + r"\b" + _LIST_AFTER
    + r"|\bwater\s+bodies\b|\bbodies\s+of\s+water\b|" + _NOT_HUMAN_DEATHS,
    re.IGNORECASE,
)
_ISLAND_RX = re.compile(r"\bislands?\b", re.IGNORECASE)
# A tsunami or storm surge reported in the description puts the coast in the
# impact zone (a tsunami-generating earthquake), unless it is negated or
# called off ("no tsunami warning was issued", "the tsunami alert was lifted").
_COASTAL_HAZARD_TEXT = re.compile(r"\b(?:tsunamis?|storm\s+surges?)\b", re.IGNORECASE)
_NOT_COASTAL_HAZARD = re.compile(
    r"\b(?:no|without|not\s+(?:a|any)|nor)\s+(?:[a-z-]+\s+){0,2}?(?:tsunamis?|storm\s+surges?)(?:\s+(?:warnings?"
    r"|alerts?|threats?|advisor(?:y|ies)|risk))?\b"
    r"|\btsunami\s+(?:warnings?|alerts?|threats?|advisor(?:y|ies))\s+(?:was|were|has\s+been|have\s+been|is|are)\s+"
    r"(?:lifted|cancell?ed|withdrawn|not\s+issued)\b",
    re.IGNORECASE)


def _reports_deaths(text: str) -> bool:
    """True if the text reports deaths or missing people (see _NOT_DEATHS_RX
    for the mentions that do not count, including deaths of animals)."""
    return bool(_DEATHS_RX.search(_NOT_DEATHS_RX.sub(" ", text or "")))


# Mass casualties: a count of at least MASS_CASUALTY_COUNT dead, injured,
# missing or trapped people, or words that say there are many ("dozens",
# "hundreds", "thousands", "mass casualties", "many injured", "heavy
# casualties", "deadliest"). One or two deaths are not a mass-casualty
# incident: the triage item would overstate a small event.
MASS_CASUALTY_COUNT = 10
_CASUALTY = (r"(?:dead|deaths?|died|killed|fatalities|casualties|injured|injuries|wounded|hurt|missing|bodies"
             r"|victims|trapped|lives)")
_NUMBER_WORDS = {"ten": 10, "eleven": 11, "twelve": 12, "dozen": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
                 "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100}
_COUNT = (r"(?P<n>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|" + "|".join(_NUMBER_WORDS) + r")"
          r"(?:\s*(?P<scale>million|thousand|hundred))?\+?")
_MASS_COUNT_RX = (
    # "1,134 people were killed", "~7,800 dead", "40+ deaths", "300 miners trapped"
    re.compile(r"(?<![\w.,])" + _COUNT + r"\s+(?:[a-z-]+\s+){0,3}?" + _CASUALTY + r"\b", re.IGNORECASE),
    # "killed 218 people", "claimed 30 lives", "death toll of 40", "left 300 dead"
    re.compile(r"\b(?:killed|killing|claimed|left|injured|injuring|trapped|trapping|toll\s+(?:of|at|rose\s+to|reached|to|is|was))"
    r"\s+(?:(?:at\s+least|more\s+than|over|nearly|almost|about|around|some|up\s+to|an\s+estimated|roughly"
    r"|approximately|a)\s+)?~?" + _COUNT + r"(?![\w,])", re.IGNORECASE),
)
_MASS_WORDS_RX = re.compile(
    r"\b(?:dozens|hundreds|thousands|scores|millions)\s+(?:of\s+)?(?:[a-z-]+\s+){0,3}?" + _CASUALTY + r"\b"
    r"|\b(?:killed|killing|injured|injuring|trapped|trapping)\s+(?:[a-z-]+\s+){0,2}?(?:dozens|hundreds|thousands"
    r"|scores|millions)\b"
    r"|\bmass[\s-]+casualt\w*|\bheavy\s+(?:casualties|loss\s+of\s+life)\b|\bdeadliest\b"
    r"|\bmany\s+(?:people\s+)?(?:(?:were|are|have\s+been)\s+)?(?:dead|killed|injured|missing|hurt|wounded|trapped)\b"
    r"|\b(?:high|heavy|massive|large)\s+death\s+tolls?\b",
    re.IGNORECASE)


# A year is not a count ("an earthquake in 2023 killed 3 people"): a plain
# four-digit number from 1800 to 2100 counts only before a noun for people.
_PEOPLE_AFTER = re.compile(r"\s+(?:people|persons|residents|workers|deaths|dead|casualties|fatalities|victims)\b",
                           re.IGNORECASE)


def _count_value(m: "re.Match") -> float:
    raw = m.group("n").lower()
    if re.fullmatch(r"\d{4}", raw) and 1800 <= int(raw) <= 2100 and not m.group("scale") \
            and not _PEOPLE_AFTER.match(m.string, m.end("n")):
        return 0

    value = _NUMBER_WORDS.get(raw)
    if value is None:
        value = float(raw.replace(",", ""))
    scale = (m.group("scale") or "").lower()
    return value * {"million": 1e6, "thousand": 1e3, "hundred": 1e2}.get(scale, 1)


def _reports_mass_casualties(text: str) -> bool:
    """True if the text reports at least MASS_CASUALTY_COUNT dead, injured,
    missing or trapped people, or uses words that say there are many (see
    _MASS_WORDS_RX). Negated mentions and deaths of animals do not count."""
    text = _NOT_DEATHS_RX.sub(" ", text or "")
    if _MASS_WORDS_RX.search(text):
        return True
    return any(_count_value(m) >= MASS_CASUALTY_COUNT for rx in _MASS_COUNT_RX for m in rx.finditer(text))


def _reports_coastal_hazard(text: str) -> bool:
    """True if the text reports a tsunami or storm surge (negated or called-off
    mentions removed, see _NOT_COASTAL_HAZARD)."""
    return bool(_COASTAL_HAZARD_TEXT.search(_NOT_COASTAL_HAZARD.sub(" ", text or "")))


# Ids of the rule items whose trigger is in the crisis description or its
# detected kind (description_rule_items). On the model path they are added
# when the model's items do not include them (AspectDiscovererAgent.discover).
DESCRIPTION_RULE_IDS = ("mass_casualty_triage", "management_of_the_dead", "stigma_discrimination")


def description_rule_items(crisis_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Crisis-specific rule items triggered by the description or by the kind
    of crisis, untagged (the caller stamps the source):

    mass_casualty_triage    a mass-casualty count or words in the description
                            (_reports_mass_casualties: at least 10 dead,
                            injured, missing or trapped, or "dozens",
                            "hundreds", "thousands", "mass casualties", ...)
    management_of_the_dead  any reported death or missing person
                            (_reports_deaths; negated mentions and deaths of
                            animals excluded)
    stigma_discrimination   every outbreak

    The first two are only for sudden-onset crises of a known kind: outbreaks,
    heatwaves and food crises bring no trauma surge, and for an outbreak the
    advice on burial would be wrong; nothing is known about the impact of a
    crisis of unknown kind, and the statement on burial is about natural
    disasters. Source given for the advice on the dead: the ICRC/PAHO/WHO/IFRC
    field manual "Management of Dead Bodies after Disasters" (2nd ed., 2016).
    Its statement on epidemics is about natural disasters, and it warns that
    bodies in contact with drinking water can spread diarrhoeal disease.
    Industrial accidents (which also cover structural collapses and mine
    disasters) get a second action without it, as remains of a chemical or
    radiological release may be contaminated. DRAFT wording (including the
    psychological first aid action), not yet reviewed by a practitioner."""
    subtype = detect_crisis_subtype(crisis_info)
    description = str(crisis_info.get("description") or "")
    items: List[Dict[str, Any]] = []
    if subtype not in SLOW_ONSET and subtype != "unknown":
        if _reports_mass_casualties(description):
            items.append({
                "id": "mass_casualty_triage",
                "name_en": "Mass Casualties: Triage and Trauma Surge",
                "description": "Many dead, injured or missing are reported; many injured may need care at once",
                "category": "medical",
                "weight": 0.75,
                "urgency": "critical",
                "sub_aspects": ["Field triage", "Hospital surge capacity", "Casualty tracking", "Patient transfer between hospitals"],
                "suggested_actions": ["Activate mass-casualty triage and hospital surge plans",
                                      "Track casualties between scene and hospitals"],
                "reason": "The description reports mass casualties"
            })
        if _reports_deaths(description):
            if subtype == "industrial_accident":
                remains_action = ("Avoid hasty mass burial; if remains may be contaminated, "
                                  "get specialist advice before release or burial")
            else:
                remains_action = ("Avoid hasty mass burial: bodies of people killed by natural disasters generally "
                                  "do not cause epidemics; keep them away from drinking-water sources")
            items.append({
                "id": "management_of_the_dead",
                "name_en": "Management of the Dead",
                "description": "Identification of the dead, information to families and dignified handling",
                "category": "social",
                "weight": 0.7,
                "urgency": "high",
                "sub_aspects": ["Body recovery and identification", "Information to families", "Temporary storage of bodies", "Psychological first aid for families"],
                "suggested_actions": ["Identify the dead, inform families and handle bodies with dignity",
                                      remains_action,
                                      "Provide psychological first aid through trained staff and volunteers"],
                "reason": "The description reports deaths or missing people"
            })
    # Stigma: for every outbreak, by subtype rather than by the type label,
    # so an outbreak entered as "Natural Disaster" (or detected from its
    # category) gets it too; is_outbreak_subtype is the same test the
    # outbreak template routing uses. DRAFT wording.
    if is_outbreak_subtype(subtype):
        items.append({
            "id": "stigma_discrimination",
            "name_en": "Social Discrimination and Stigma",
            "description": "People with the disease, their families and health workers may face discrimination",
            "category": "social",
            "weight": 0.6,
            "urgency": "medium",
            "sub_aspects": ["Anti-discrimination campaigns", "Patient privacy protection", "Community support", "Psychological counseling"],
            "suggested_actions": ["Launch anti-discrimination campaigns", "Protect patient information privacy"],
            "reason": "Social psychological impact unique to infectious diseases"
        })
    return items


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") if isinstance(value, str) else ""


def _covered_by(rule_item: Dict[str, Any], model_items: List[Any]) -> bool:
    """True if a model item already is ``rule_item``: same id, or an id or name
    that reads the same as the rule item's id or name once lower-cased with
    punctuation and spaces as underscores."""
    wanted = {_key(rule_item["id"]), _key(rule_item["name_en"])}
    return any(isinstance(m, dict) and wanted & {_key(m.get("id")), _key(m.get("name_en"))} - {""}
               for m in model_items)


def _tag_source(aspects: List[Dict[str, Any]], source: str) -> List[Dict[str, Any]]:
    """Stamp each aspect dict with its provenance ('llm' or 'rule').

    Required by the ablation framework so that "-LLM" runs do not get silently
    rescued by the heuristic fallback. Every aspect leaving this module must
    carry a `source` key; downstream metric code groups by it.
    """
    for a in aspects:
        if isinstance(a, dict):
            a["source"] = source  # overwrite: the model must not choose its own provenance
    return aspects


# Why this exists: earlier discover prompts listed their considerations as
# headings ("Geographic specificity", "Compound risks", "Historical lessons",
# ...), and Qwen2.5-7B often named its items after those headings instead of a
# need ("Terrain and Climate", "Local Economic Structure": 494 of its 1,134
# crisis-specific items in eval/results_online_postreview2_seed{1,2,3}.json).
# Such an item tells a responder nothing. A model item whose name consists only
# of the words below is dropped (see is_heading_like). The list holds the words
# of those considerations, their plural forms, and function words. It is
# deliberately narrow: any other word keeps the item, so "Seasonal Flooding of
# Riverside Camps" and "Lahar Risk" are kept.
HEADING_VOCABULARY = frozenset({
    # words of the considerations
    "geographic", "specificity", "temporal", "scale", "compound", "risk", "social",
    "vulnerability", "historical", "lesson", "terrain", "climate", "population", "density",
    "economic", "structure", "season", "seasonal", "weather", "pattern", "local", "overlooked",
    # plural forms
    "risks", "vulnerabilities", "lessons", "terrains", "climates", "populations", "densities",
    "structures", "seasons", "patterns", "scales",
    # function words
    "a", "an", "the", "and", "or", "nor", "but", "of", "in", "on", "at", "for", "to", "from",
    "with", "by", "as", "into", "within", "across", "during", "after", "before", "between",
    "among", "under", "over", "per", "its", "their", "this", "that", "these", "those",
})


def is_heading_like(name: str) -> bool:
    """True if ``name`` has words and every one of them is in HEADING_VOCABULARY."""
    words = _words(name)
    return bool(words) and all(w in HEADING_VOCABULARY for w in words)


def _shown_name(item: Dict[str, Any]) -> str:
    """The name the pipeline shows for a model item: name_en, else the id."""
    for key in ("name_en", "id"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


class AspectDiscovererAgent(BaseAgent):
    def __init__(self):
        # The considerations are questions in the discover prompt, not headings:
        # the model used to name its items after headings (see HEADING_VOCABULARY).
        system_prompt = """You are a crisis response analyst. For a new crisis, you find the needs and hazards that a generic checklist for its type of crisis would miss but that matter for this particular crisis.

Name every item after the concrete need, hazard or group affected, so that a responder knows what to deal with.

You must respond in strict JSON format."""
        super().__init__("Aspect Discovery Expert", system_prompt)

    def discover(
        self,
        crisis_info: Dict[str, Any],
        existing_aspects: List[str],
        historical_lessons: List[str] = None,
        stats: Dict[str, Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        Discover crisis-specific aspects that aren't in the existing template.

        Model items whose name only repeats the prompt's considerations
        (is_heading_like) are dropped and logged. Rule items are never dropped.
        If the guard drops every model item, the rule items are used, as when
        the model gives no usable answer. Otherwise the rule items whose
        trigger is in the description or the kind of crisis
        (description_rule_items: mass casualties, management of the dead,
        stigma) are added, tagged 'rule', when the model's items do not
        include them, as the gap stage does for blind spots stated in the
        description.

        Args:
            crisis_info: Full crisis information dict
            existing_aspects: Names of aspects already covered (universal + type-shared)
            historical_lessons: Lessons from similar historical crises
            stats: Optional dict; receives "dropped_heading_like", the names
                of the dropped model items (empty on the rule path), and
                "rule_items_added", the ids of the rule items added to the
                model's items (empty when the rule path ran)

        Returns:
            List of discovered aspect dicts
        """
        if stats is not None:
            stats["dropped_heading_like"] = []
            stats["rule_items_added"] = []
        crisis_name = crisis_info.get("name", "")
        crisis_type = crisis_info.get("type", "")
        severity = crisis_info.get("severity", 3)
        location = crisis_info.get("location", "")
        description = crisis_info.get("description", "")
        start_date = crisis_info.get("start_date", "")

        lessons_text = ""
        if historical_lessons:
            lessons_text = "\n".join(f"- {l}" for l in historical_lessons[:15])

        prompt = f"""Please analyze the following crisis and find the needs and hazards that the existing generic aspects do not cover.

## Crisis Information
- Name: {crisis_name}
- Type: {crisis_type}
- Severity: {severity}/5
- Location: {location}
- Time: {start_date}
- Description: {description}

## Existing Generic Aspects (Do not repeat)
{json.dumps(existing_aspects, ensure_ascii=False)}

## Notes Recorded for Similar Past Crises
{lessons_text if lessons_text else "None available"}

## Questions to ask yourself
Think through these questions. They are not aspects: do not write one aspect per question, and skip a question that does not apply.
- What about this place (its land, settlements and livelihoods) creates a need or a hazard here?
- Is it cold, hot, wet or dry there at this time of year, and does the time of day or a holiday matter?
- What does the size and severity of this crisis add?
- What could follow from it: a second hazard, or a failure that spreads to other services?
- Who here is least able to cope, and why?
- What went wrong in similar past crises that could go wrong here too?

## How to name each aspect
Name each aspect after the specific need, hazard or group affected, never after the questions above or the topics they ask about.
- Bad name: "Terrain and Climate" (a thing to think about, not a need)
- Good name: "Cholera risk in flooded camps" (a hazard and the people it threatens)
These two names only illustrate the rule; use a name that fits this crisis.

Please return a JSON array where each element includes:
{{
    "id": "English identifier_snake_case",
    "name_en": "English display name: the specific need, hazard or group affected",
    "description": "Why this aspect is particularly important for this crisis",
    "category": "Category (safety/medical/logistics/infrastructure/social/economic/environmental)",
    "weight": 0.0 to 1.0 importance weight,
    "urgency": "critical/high/medium/low",
    "sub_aspects": ["Specific sub-aspect 1", "Specific sub-aspect 2", ...],
    "suggested_actions": ["Suggested action 1", "Suggested action 2", ...],
    "reason": "Why the generic template is insufficient, why this aspect is unique to this crisis"
}}

Discover 3-8 unique aspects. Return only the JSON array, nothing else."""

        result = self.invoke_json(prompt, json_schema=DISCOVER_ASPECTS_SCHEMA)

        if isinstance(result, dict) and "raw_response" in result:
            logger.warning("AspectDiscoverer.discover: LLM returned unparseable JSON, falling back to rule-based discovery")
            return _tag_source(self._fallback_discover(crisis_info, existing_aspects), "rule")

        # Handle both list and dict responses
        items = None
        if isinstance(result, dict):
            # LLM might wrap it in a key
            items = next((result[key] for key in ["aspects", "discovered_aspects", "crisis_specific_aspects", "results"]
                          if key in result and isinstance(result[key], list)), [result])
        elif isinstance(result, list):
            items = result

        if items is None:
            logger.warning("AspectDiscoverer.discover: unexpected LLM response shape, falling back to rule-based discovery")
            return _tag_source(self._fallback_discover(crisis_info, existing_aspects), "rule")

        # Drop model items named only after the prompt's considerations (HEADING_VOCABULARY).
        kept, dropped = [], []
        for d in items:
            if isinstance(d, dict) and is_heading_like(_shown_name(d)):
                dropped.append(_shown_name(d))
            else:
                kept.append(d)
        if dropped:
            logger.info("AspectDiscoverer.discover: dropped %d model item(s) named only after the prompt's "
                        "considerations: %s", len(dropped), "; ".join(dropped))
        if stats is not None:
            stats["dropped_heading_like"] = dropped
        if dropped and not kept:
            logger.info("AspectDiscoverer.discover: every model item was dropped; using the rule items")
            return _tag_source(self._fallback_discover(crisis_info, existing_aspects), "rule")
        kept = _tag_source(kept, "llm")
        added = [item for item in description_rule_items(crisis_info) if not _covered_by(item, kept)]
        if stats is not None:
            stats["rule_items_added"] = [item["id"] for item in added]
        return kept + _tag_source(added, "rule")

    def _fallback_discover(
        self, crisis_info: Dict[str, Any], existing_aspects: List[str]
    ) -> List[Dict[str, Any]]:
        """Fallback: generate basic crisis-specific aspects from heuristics."""
        crisis_name = (crisis_info.get("name") or "").lower()
        crisis_type = crisis_info.get("type") or ""
        location = crisis_info.get("location") or ""
        description = (crisis_info.get("description") or "").lower()
        subtype = detect_crisis_subtype(crisis_info)

        discovered = []

        # Season reminder. The month does not tell whether it is cold or hot at
        # the location (hemisphere, altitude, tropics), so one item asks to check
        # the forecast instead of assuming winter or summer. It fires in the
        # months of winter in one hemisphere and summer in the other, only for a
        # real start date (see _season_month), and never for a heatwave, whose
        # template covers heat. The evaluation inputs carry no date, so the
        # evaluation does not exercise this rule.
        # DRAFT wording, not yet reviewed by a practitioner.
        month = _season_month(crisis_info.get("start_date"))
        if month in (12, 1, 2, 6, 7, 8) and subtype != "heatwave":
            discovered.append({
                "id": "temperature_exposure",
                "name_en": "Temperature Exposure",
                "description": "Depending on hemisphere and climate, cold or heat may add to the harm",
                "category": "environmental",
                "weight": 0.7,
                "urgency": "high",
                "sub_aspects": ["Local weather forecast",
                                "Cold: safe heating (vented stoves only; never generators, grills or charcoal indoors), "
                                "blankets, warm clothing",
                                "Heat: cooling, drinking water, shade"],
                "suggested_actions": ["Check the forecast for the affected area and plan for cold (heating, blankets) or heat (cooling, water)"],
                "reason": "The crisis began in a month of temperature extremes; the location decides whether cold or heat matters"
            })

        discovered.extend(description_rule_items(crisis_info))

        # Location-based hints. Isolation comes with islands (the whole word in
        # the location); a coast matters when the hazard strikes the coast
        # itself, not whenever the location mentions one: a coastal hazard
        # (COASTAL_HAZARDS), or a sudden-onset crisis whose description reports
        # a tsunami or storm surge (a tsunami-generating earthquake).
        if (_ISLAND_RX.search(location) or subtype in COASTAL_HAZARDS
                or (subtype not in SLOW_ONSET and _reports_coastal_hazard(description))):
            discovered.append({
                "id": "island_isolation",
                "name_en": "Island/Coastal Area Special Challenge",
                "description": "Island or coastal areas may face resource transport difficulties and isolation during crisis",
                "category": "logistics",
                "weight": 0.7,
                "urgency": "high",
                "sub_aspects": ["Sea transport", "Helicopter rescue", "Supply air drop", "Communication assurance"],
                "suggested_actions": ["Arrange sea/air supply transport", "Strengthen communication assurance"],
                "reason": "Coastal/island geography increases resource transport difficulty"
            })

        if any(kw in location for kw in ["Mountain", "mountain", "Highland", "Rural", "rural"]):
            discovered.append({
                "id": "remote_access",
                "name_en": "Remote Area Access Difficulty",
                "description": "Mountainous or remote areas have poor road conditions, rescue access difficulties",
                "category": "logistics",
                "weight": 0.7,
                "urgency": "high",
                "sub_aspects": ["Helicopter dispatch", "Simple road repair", "Walking rescue team", "Supply air drop"],
                "suggested_actions": ["Prioritize air rescue", "Organize walking rescue teams"],
                "reason": "Remote terrain increases rescue difficulty"
            })

        return discovered

    def discover_gap_aspects(
        self,
        crisis_info: Dict[str, Any],
        current_aspects: List[str],
        historical_crises: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Discover GAP aspects: things that are at risk of being overlooked.

        Two evidence origins are used:
          * the crisis description itself (a blind spot the reporter states
            outright, e.g. "cases are underreported in informal settlements");
          * the ``complaints`` / ``lessons`` fields of similar historical crises.

        Earlier versions read only the historical fields, so a blind spot that
        was spelled out in the description produced no output at all, and the
        stage returned nothing whenever the retrieved crises carried no
        complaints. Both are fixed here.

        Args:
            crisis_info: Current crisis info
            current_aspects: Currently identified aspects
            historical_crises: Similar historical crises with their lessons/complaints

        Returns:
            List of gap aspect dicts, each tagged with ``source`` ('llm' / 'rule')
            and ``evidence_origin`` ('description' / 'history' / 'description+history').
        """
        complaints: List[str] = []
        lessons: List[str] = []
        history_items: List[Dict[str, Any]] = []
        for hc in historical_crises or []:
            for field_name, bucket in (("complaints", complaints), ("lessons", lessons)):
                raw = hc.get(field_name)
                if not raw:
                    continue
                try:
                    val = json.loads(raw) if isinstance(raw, str) else raw
                except (json.JSONDecodeError, TypeError, ValueError):
                    val = raw
                items = val if isinstance(val, list) else [val]
                for item in items:
                    if isinstance(item, str) and item.strip():
                        bucket.append(item)
                        history_items.append({
                            "text": item,
                            "crisis_name": hc.get("name", ""),
                            "crisis_id": hc.get("id"),
                        })

        description = (crisis_info.get("description") or "").strip()

        if not complaints and not lessons and not description:
            return []

        prompt = f"""Find aspects of the response to the current crisis that are at risk of being overlooked ("blind spots").

Use two kinds of evidence:
(A) the description of the current crisis: any gap, under-served group, reporting or coordination problem that it states or clearly implies;
(B) complaints and lessons recorded for similar historical crises.

## Current Crisis
- Name: {crisis_info.get('name', '')}
- Type: {crisis_info.get('type', '')}
- Severity: {crisis_info.get('severity', 3)}/5
- Location: {crisis_info.get('location', '')}
- Description: {description if description else "None available"}

## Covered Aspects
{json.dumps(current_aspects, ensure_ascii=False)}

## Historical Similar Crisis Complaints (public complaints)
{json.dumps(complaints[:20], ensure_ascii=False)}

## Historical Similar Crisis Experience Lessons
{json.dumps(lessons[:20], ensure_ascii=False)}

Find 3-5 blind spot aspects. Every blind spot must be supported by evidence of kind (A) or (B); quote that evidence. Do not invent evidence, and do not repeat an aspect that is already covered unless the evidence shows it is under-served.

Return JSON array:
[{{
    "id": "<snake_case id that names this particular blind spot>",
    "name_en": "Aspect name",
    "description": "Why this is a blind spot for this crisis",
    "category": "Category",
    "weight": 0.0-1.0,
    "urgency": "Level",
    "evidence": "Quoted sentence from the description, or the historical complaint/lesson",
    "evidence_origin": "description or history",
    "sub_aspects": ["Sub-aspect..."],
    "suggested_actions": ["Suggestion..."]
}}]

Return only the JSON array."""

        result = self.invoke_json(prompt, json_schema=GAP_ASPECTS_SCHEMA)

        llm_gaps = None
        if isinstance(result, dict) and "raw_response" in result:
            logger.warning("AspectDiscoverer.discover_gap_aspects: LLM returned unparseable JSON, falling back to keyword gap detection")
        elif isinstance(result, dict):
            for key in ["gaps", "gap_aspects", "results"]:
                if key in result and isinstance(result[key], list):
                    llm_gaps = result[key]
                    break
        elif isinstance(result, list):
            llm_gaps = result

        if llm_gaps is None:
            if not (isinstance(result, dict) and "raw_response" in result):
                logger.warning("AspectDiscoverer.discover_gap_aspects: unexpected LLM response shape, falling back to keyword gap detection")
            return _tag_source(
                self._fallback_gaps(complaints, lessons, description=description, history_items=history_items),
                "rule",
            )

        llm_gaps = _tag_source([g for g in llm_gaps if isinstance(g, dict)], "llm")
        # Keep a model gap only if its quoted evidence really occurs in the
        # description or in a historical record. Small models otherwise invent
        # gaps whose "evidence" is that something is not mentioned.
        sources = [description] + [h["text"] for h in history_items]
        grounded = [g for g in llm_gaps if _evidence_is_grounded(str(g.get("evidence", "")), sources)]
        if len(grounded) < len(llm_gaps):
            logger.info("AspectDiscoverer.discover_gap_aspects: dropped %d model gap(s) with no quoted evidence",
                        len(llm_gaps) - len(grounded))
        if not grounded:
            return _tag_source(
                self._fallback_gaps(complaints, lessons, description=description, history_items=history_items),
                "rule",
            )
        llm_gaps = _canonicalise_llm_gaps(grounded)
        # A model gap never shows a record of a past crisis (model-drafted,
        # unverified): evidence that quotes one is rewritten as on the rule
        # path, keeping only the description sentences it also quotes. Done
        # after naming the themes, which reads the quote.
        for g in llm_gaps:
            evidence = str(g.get("evidence", ""))
            records = [h for h in history_items if _evidence_is_grounded(evidence, [h["text"]])]
            if records:
                g["evidence"], g["evidence_origin"] = _evidence_without_records(evidence, description, records)
            # A theme that is an immediate threat to life when the description
            # states it (carbon monoxide) keeps that urgency on the model path.
            theme = _GAP_THEME_BY_ID.get(g.get("id"))
            if theme and theme.get("stated_urgency") and stated_in_description(str(g.get("evidence", "")), description):
                g["urgency"] = theme["stated_urgency"]

        # Deterministic guard: a blind spot that the description states outright
        # must not depend on the model noticing it. Add any description-stated
        # theme the LLM output does not already cover, tagged as rule-derived.
        stated = self._fallback_gaps([], [], description=description, history_items=history_items,
                                     description_only=True)
        for gap in stated:
            # Covered only if a model gap carries this theme's id after
            # canonicalisation; quoting the sentence under another theme does
            # not count, since one sentence can state two problems.
            covered = any(g.get("id") == gap["id"] for g in llm_gaps)
            if not covered:
                llm_gaps.append(_tag_source([gap], "rule")[0])
        return llm_gaps

    def _fallback_gaps(
        self,
        complaints: List[str],
        lessons: List[str],
        description: str = "",
        history_items: List[Dict[str, Any]] = None,
        description_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Rule-based gap detection over the crisis description and the
        complaints / lessons of similar historical crises.

        A theme is emitted when its patterns match the description, the
        historical text, or both. The ``evidence`` string quotes the sentence
        of the description that matched; for historical text it only says how
        many past events carry a matching record (see history_note), since
        those records are model-drafted and unverified.
        """
        if history_items is None:
            history_items = [{"text": t, "crisis_name": "", "crisis_id": None}
                             for t in list(complaints) + list(lessons)]
        sentences = _split_sentences(description)
        gaps = []

        for theme in GAP_THEMES:
            stated = next((sent for sent in sentences if _theme_matches(theme, sent)), None)

            hist_hits = []
            if not description_only:
                for item in history_items:
                    if _history_matches(theme, item["text"]):
                        hist_hits.append(item)

            if not stated and not hist_hits:
                continue

            evidence_parts = []
            if stated:
                evidence_parts.append(f'{_STATED_PREFIX} "{stated}"')
            if hist_hits:
                # The records are model-drafted and unverified, and some accuse
                # named governments or agencies: say how many past events carry
                # a matching record, never quote one.
                evidence_parts.append(history_note(hist_hits))
            origin = "description+history" if (stated and hist_hits) else ("description" if stated else "history")

            gap = dict(theme["gap"])
            gap["sub_aspects"] = list(gap.get("sub_aspects", []))
            gap["suggested_actions"] = list(gap.get("suggested_actions", []))
            gap["evidence"] = _join_evidence(evidence_parts)
            gap["evidence_origin"] = origin
            if stated and theme.get("stated_urgency"):
                gap["urgency"] = theme["stated_urgency"]
            gap["related_aspects"] = list(theme.get("related_aspects", []))
            gap["source_crisis_id"] = hist_hits[0]["crisis_id"] if hist_hits else None
            gap["source_crises"] = [h["crisis_name"] for h in hist_hits if h["crisis_name"]][:5]
            if stated and hist_hits:
                gap["weight"] = round(min(gap["weight"] + 0.1, 1.0), 2)
            gaps.append(gap)

        return gaps


def _season_month(start_date: Any) -> Optional[int]:
    """The month of a start date written YYYY-MM or YYYY-MM-DD, or None.

    1 January counts as no date: 38 database rows carry YYYY-01-01 as a
    placeholder for an unknown day, and it would otherwise read as winter.
    """
    m = re.match(r"\s*\d{4}-(\d{1,2})(?:-(\d{1,2}))?", str(start_date or ""))
    if not m:
        return None
    month = int(m.group(1))
    if not 1 <= month <= 12 or (month == 1 and m.group(2) is not None and int(m.group(2)) == 1):
        return None
    return month


def _split_sentences(text: str) -> List[str]:
    """Split a description into sentences for evidence quoting."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?;])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _evidence_is_grounded(evidence: str, sources: List[str], run: int = 5) -> bool:
    """True if ``evidence`` shares a run of ``run`` consecutive words with a source text."""
    ev = _words(evidence)
    if not ev:
        return False
    if len(ev) < run:  # a short quote must occur verbatim
        needle = " ".join(ev)
        return len(ev) >= 3 and any(needle in " ".join(_words(src)) for src in sources)
    grams = {tuple(ev[i:i + run]) for i in range(len(ev) - run + 1)}
    for src in sources:
        w = _words(src)
        if any(tuple(w[i:i + run]) in grams for i in range(len(w) - run + 1)):
            return True
    return False


def _theme_hits(theme: Dict[str, Any], text: str) -> int:
    return sum(1 for rx in theme["patterns"] if rx.search(text)) if text else 0


def _canonicalise_llm_gaps(gaps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Name each model-proposed gap after the theme its evidence supports.

    Small models quote the right sentence but label it badly (an inter-agency
    reporting gap came back as "Terrain Climate Impact"). When the quoted
    evidence matches a known theme, the gap takes that theme's id and name
    and its list of aspects to attach to; the model's own description, weight
    and actions are kept, and its original label is stored in ``llm_label``.

    One sentence can match several themes, so themes are assigned jointly:
    each gap gets a different theme where possible, choosing the assignment
    with the most gaps named and then the most pattern matches. A gap whose
    themes are all taken is dropped as a duplicate; a gap that matches no
    theme is returned unchanged.
    """
    from itertools import product

    gaps, overflow = gaps[:6], gaps[6:]  # the joint search below is exponential in the number of gaps
    hits = [[_theme_hits(t, str(g.get("evidence", ""))) for t in GAP_THEMES] for g in gaps]
    options = [[None] + [j for j, h in enumerate(row) if h] for row in hits]
    best, best_key = None, (-1, -1)
    for choice in product(*options):
        used = [c for c in choice if c is not None]
        if len(used) != len(set(used)):
            continue
        key = (len(used), sum(hits[i][c] for i, c in enumerate(choice) if c is not None))
        if key > best_key:
            best, best_key = choice, key

    out: List[Dict[str, Any]] = []
    for g, row, c in zip(gaps, hits, best or [None] * len(gaps)):
        if c is None:
            if any(row):
                continue  # only matched themes already taken by another gap
            out.append(g)
            continue
        theme = GAP_THEMES[c]
        g["llm_label"] = g.get("name_en", "")
        g["id"] = theme["gap"]["id"]
        g["name_en"] = theme["gap"]["name_en"]
        g["related_aspects"] = list(theme.get("related_aspects", []))
        if not g.get("suggested_actions"):
            g["suggested_actions"] = list(theme["gap"].get("suggested_actions", []))
        out.append(g)
    return out + overflow


def _theme_matches(theme: Dict[str, Any], text: str) -> bool:
    if not theme or not text:
        return False
    return any(rx.search(text) for rx in theme["patterns"])


_CLAUSE_SPLIT = re.compile(r"[.;:!?\n]+")


def _keyword_hit(keyword, low_text: str) -> bool:
    """A history keyword occurs in the (lower-cased) text: a plain substring, or
    a tuple of substrings that must all occur in the same sentence or clause
    (split at . ; : ! ? and line breaks), so that "distribution" and a problem
    word in unrelated parts of a record do not combine."""
    if isinstance(keyword, tuple):
        return any(all(k in part for k in keyword) for part in _CLAUSE_SPLIT.split(low_text))
    return keyword in low_text


def _history_matches(theme: Dict[str, Any], text: str) -> bool:
    """A record of a past crisis is about ``theme``: one of its patterns or of
    its looser ``history_keywords`` occurs in it (_keyword_hit: a tuple keyword
    needs all its parts in one sentence or clause)."""
    low = (text or "").lower()
    return _theme_matches(theme, text) or any(_keyword_hit(kw, low) for kw in theme.get("history_keywords", []))


def history_theme(text: str):
    """The gap theme a record of a past crisis is about, or None.

    A theme matched by its patterns is preferred to one matched only by its
    history keywords; ties go to the order of GAP_THEMES."""
    if not isinstance(text, str) or not text.strip():
        return None
    return (next((t for t in GAP_THEMES if _theme_matches(t, text)), None)
            or next((t for t in GAP_THEMES if _history_matches(t, text)), None))


# How a warning's evidence starts when it quotes the crisis description.
_STATED_PREFIX = "Stated in the crisis description:"


def stated_in_description(evidence: str, description: str) -> bool:
    """True if a warning's evidence comes from the crisis description: the rule
    path's quoted sentence, or a model's quote of the description."""
    evidence = evidence if isinstance(evidence, str) else ""
    description = description if isinstance(description, str) else ""
    return evidence.startswith(_STATED_PREFIX) or _evidence_is_grounded(evidence, [description])


def _evidence_without_records(evidence: str, description: str, records: List[Dict[str, Any]]):
    """A model's evidence that quotes records of past crises, in the rule path's
    form: the description sentences it also quotes, then history_note(records).
    Returns (evidence, evidence_origin)."""
    quoted = [s for s in _split_sentences(description) if _evidence_is_grounded(evidence, [s])]
    if not quoted and _evidence_is_grounded(evidence, [description]):
        quoted = [description]  # the quoted words run across a sentence boundary
    parts = [f'{_STATED_PREFIX} "{" ".join(quoted)}"'] if quoted else []
    return _join_evidence(parts + [history_note(records)]), ("description+history" if quoted else "history")


def _join_evidence(parts: List[str]) -> str:
    """Join evidence parts with ". ", or with a space after a quote that already
    ends a sentence (no '."' followed by another period)."""
    out = ""
    for part in parts:
        if out:
            out += " " if out.rstrip('"').endswith((".", "!", "?")) else ". "
        out += part
    return out


def history_note(items: List[Dict[str, Any]]) -> str:
    """What a warning says about matching records of past crises, in place of
    quoting them: they are model-drafted and unverified.

    ``items`` carry ``crisis_id`` and ``crisis_name``. Rows linked by
    ``is_duplicate_of`` describe one event and count once; items without an id
    count by name (all anonymous items together count once)."""
    from core.similarity import event_of  # imported here: core.similarity opens the database
    events = set()
    for h in items or []:
        cid = h.get("crisis_id")
        if isinstance(cid, int) and not isinstance(cid, bool):
            events.add(("event", event_of(cid)))
        else:
            events.add(("name", h.get("crisis_name") or ""))
    n = max(len(events), 1)
    return f"Recorded for {n} retrieved past {'crisis' if n == 1 else 'crises'} (model-drafted, unverified)"


def _rx(*patterns: str):
    return [re.compile(p, re.IGNORECASE) for p in patterns]


# Parts of the carbon monoxide theme's patterns: a fuel-burning device, a verb
# saying it was run or burned, and an enclosed place.
_CO_FUEL = r"\b(generators?|grills?|barbecues?|charcoal|braziers?|stoves?)\b"
_CO_USE = (r"\b(ran|runs?|running|use[ds]?|using|burn\w*|operat\w*|lit|light(s|ed|ing)?|cook\w*"
           r"|heat(s|ed|ing)?|brought|bring(s|ing)?)\b")
_CO_PLACE = (r"\b(indoors?|inside|enclosed spaces?|in(side)? (their |the |a )?"
             r"(homes?|houses?|garages?|tents?|basements?|rooms?|apartments?|flats?|shelters?))\b")


# Gap themes recognised by the rule path. ``patterns`` are applied to the crisis
# description and to historical complaints/lessons. ``stated_urgency``, where
# given, replaces the urgency when the description states the theme.
# ``history_keywords`` keep the looser word triggers of the original three themes, applied to historical
# text only; a tuple of words fires only when all of them occur (the fairness
# theme requires "distribution" with a problem word, as its patterns do for
# description and history alike). ``related_aspects`` lists, in order of
# preference, the existing aspect the evidence is attached to (GapEvidence.aspect_id).
# The ids are deliberately NOT aligned with the evaluation reference's gap
# theme ids (eval/create_eval_set.py); doing so would tune the system to the
# metric.
GAP_THEMES: List[Dict[str, Any]] = [
    {
        "patterns": _rx(
            r"under-?\s?report", r"under-?\s?count", r"\bunreported\b",
            r"(do|does|did) not report", r"not report(ed|ing)\b",
            r"report(ing)? (gap|lag|delay)s?", r"official denial",
            r"surveillance (gap|blind spot|failure)s?",
            r"(numbers?|figures?|counts?|data|statistics) (lag|are incomplete|is incomplete)",
            r"\blag(s|ged|ging)? (by|behind)\b",
        ),
        "related_aspects": ["epidemiological_tracking", "communication_info"],
        "gap": {
            "id": "gap_surveillance_underreporting",
            "name_en": "Under-Reporting and Surveillance Gaps",
            "description": "Official counts may miss cases or damage outside the formal reporting network, so plans sized on them under-allocate resources",
            "category": "social",
            "weight": 0.75,
            "urgency": "high",
            "sub_aspects": ["Sentinel or community-based reporting", "Reconciliation of counts across reporting systems", "Reporting from private and informal providers"],
            "suggested_actions": [
                "Treat official counts as lower bounds in situation reports and planning figures",
                "Add reporting channels for areas and providers outside the formal network",
                "Reconcile counts across reporting systems on a fixed schedule",
            ],
        },
    },
    {
        "patterns": _rx(
            r"inter-?\s?agency", r"coordination (gap|failure|problem|breakdown)s?",
            r"(lack|absence) of coordination", r"(poor|weak|no) coordination",
            r"uncoordinated", r"fragmented (response|coordination|command|governance|system|effort|mandate|reporting)s?", r"\bsilo(s|ed)?\b",
            r"conflicting (guidance|instructions|orders|mandates)",
            r"jurisdiction(al)? (dispute|overlap|confusion|gap)s?",
            r"(reporting|information|data) gaps? between",
            r"duplicat(ion|ed) of (effort|work)",
        ),
        "related_aspects": ["communication_info"],
        "gap": {
            "id": "gap_interagency_coordination",
            "name_en": "Inter-Agency Coordination and Data Sharing",
            "description": "Responsibilities and information are split across agencies, so no single body holds a complete and current picture",
            "category": "social",
            "weight": 0.7,
            "urgency": "high",
            "sub_aspects": ["Shared situation picture", "Agreed data-sharing schedule", "Single designated lead per function"],
            "suggested_actions": [
                "Name a lead agency and a shared reporting schedule for each function",
                "Set up one shared line list or situation report across the agencies involved",
            ],
        },
    },
    {
        "patterns": _rx(
            r"informal settlement", r"\bslums?\b", r"\bhomeless", r"\bmigrant",
            r"undocumented", r"unregistered", r"marginali[sz]ed", r"excluded from",
            r"hard-to-reach", r"\bleft out\b", r"no access to (formal|official|public)",
        ),
        "related_aspects": ["vulnerable_groups"],
        "gap": {
            "id": "gap_marginalised_access",
            "name_en": "Coverage of Informal and Marginalised Populations",
            "description": "People outside formal systems (informal settlements, unregistered or excluded groups) are easily missed by services and by the data used to plan them",
            "category": "social",
            "weight": 0.7,
            "urgency": "high",
            "sub_aspects": ["Outreach through community organisations", "Services that do not require registration", "Mapping of unserved areas"],
            "suggested_actions": [
                "Map areas and groups not reached by formal services and assign outreach teams",
                "Work through community health workers and local organisations trusted by these groups",
            ],
        },
    },
    {
        "patterns": _rx(
            # unfairness must be about who receives aid, not any unevenness
            r"(uneven|unequal|unfair|inequitable)\w* (distribution|allocation|access|treatment|share)",
            r"(distribution|allocation|aid|relief|supplies|assistance|compensation)\b[^.;]{0,40}\b(uneven|unequal|unfair|inequit)",
            r"favou?ritism", r"(aid|relief|supplies) (did not|never) reach(ed)?",
        ),
        # A past record counts only if it pairs distribution with a problem;
        # "distribution" or "uneven" alone also fired on unrelated records.
        "history_keywords": [("distribution", problem) for problem in (
            "unfair", "favorit", "favourit", "excluded", "cannot get", "did not reach", "diverted")],
        "related_aspects": ["food_water", "vulnerable_groups"],
        "gap": {
            "id": "gap_distribution_fairness",
            "name_en": "Resource Distribution Fairness",
            "description": "Historical complaints show uneven resource distribution is a common problem",
            "category": "logistics",
            "weight": 0.7,
            "urgency": "high",
            "sub_aspects": ["Distribution system", "Supervision mechanism", "Vulnerable group priority"],
            # DRAFT wording
            "suggested_actions": [
                "Publish who is eligible and what they will receive; involve community representatives in targeting",
                "Set up a community feedback and complaints mechanism with a safe channel for reports of sexual exploitation and abuse",
            ],
        },
    },
    {
        "patterns": _rx(
            r"rumou?rs?\b", r"misinformation", r"disinformation",
            r"no (official )?(information|warning)", r"conflicting (information|messages|reports)",
            r"lack of (information|transparency)", r"not (told|informed)", r"untimely",
        ),
        "history_keywords": ["information", "don't know", "news", "notification", "untimely"],
        "related_aspects": ["communication_info"],
        "gap": {
            "id": "gap_info_transparency",
            "name_en": "Information Transparency and Timeliness",
            "description": "Late or unclear information fuels rumours and loss of trust",  # DRAFT wording
            "category": "social",
            "weight": 0.65,
            "urgency": "high",
            "sub_aspects": ["Information release frequency", "Multi-channel notification", "Rumor identification"],
            "suggested_actions": ["Establish scheduled information release mechanism", "Open multi-channel notification"],
        },
    },
    {
        "patterns": _rx(
            r"psycholog", r"\bpanic", r"\banxiety", r"(?<!tropical )\bdepress(ion|ed|ive)\b", r"\btraumati[sz]", r"psychological trauma", r"\btrauma (counsel|support|among|of survivors)", r"\bptsd\b", r"mental health",
        ),
        "history_keywords": ["psychology", "panic", "anxiety", "depression", "trauma"],
        "related_aspects": ["medical_health"],
        "gap": {
            "id": "gap_mental_health",
            "name_en": "Long-term Mental Health Focus",
            "description": "Mental health issues often appear in later stages of crisis, easily overlooked",
            "category": "medical",
            "weight": 0.6,
            "urgency": "medium",
            # DRAFT wording, not yet reviewed by a practitioner.
            "sub_aspects": ["Psychological first aid", "Referral for severe distress", "Community and family supports"],
            "suggested_actions": ["Provide psychological first aid and refer people with severe distress to specialised care"],
        },
    },
    {
        "patterns": _rx(
            r"slow response", r"delayed (response|aid|relief|deployment|evacuation|warning)",
            r"response (was|were|is|has been) (slow|delayed|late)",
            r"took (days|weeks|too long)", r"late (warning|evacuation|response)",
        ),
        "related_aspects": ["life_safety"],
        "gap": {
            "id": "gap_response_delay",
            "name_en": "Response Timeliness",
            "description": "Aid, warnings or deployment arrived later than the situation required",
            "category": "logistics",
            "weight": 0.65,
            "urgency": "high",
            "sub_aspects": ["Pre-positioned stock and teams", "Decision triggers for deployment", "Early-warning lead time"],
            "suggested_actions": [
                "Define explicit triggers for deployment instead of waiting for confirmation",
                "Pre-position teams and stock where delays were reported",
            ],
        },
    },
    # The two themes below are triggered by the description (and, with the
    # history flag on, by historical text). Their wording is DRAFT, not yet
    # reviewed by a practitioner.
    {
        # "separated" alone is too common ("separated by a river"), so it is
        # matched only next to children, families or carers.
        "patterns": _rx(
            r"\bharass", r"\brap(e|es|ed|ing|ists?)\b",
            r"sexual (violence|abuse|exploitation|assault)", r"gender[- ]based", r"\bGBV\b",
            r"\b(domestic|intimate[- ]partner)[- ]violence\b",
            r"\bseparated (children|minors|famil(y|ies))\b", r"\b(children|minors|famil(y|ies))\b[^.;,]{0,25}\bseparated\b",
            r"\bseparated from (their |the )?(parents|famil(y|ies)|relatives|caregivers|carers)\b",
            r"\bfamil(y|ies)'? separation", r"\bunaccompanied\b", r"\btraffick",
        ),
        "related_aspects": ["vulnerable_groups"],
        "gap": {
            "id": "gap_protection_risks",
            "name_en": "Protection Risks",
            "description": "Violence, exploitation, trafficking and family separation increase in crises and displacement, and survivors are easily missed by general relief",
            "category": "social",
            "weight": 0.7,
            "urgency": "high",
            "sub_aspects": ["Referral of survivors of gender-based violence", "Family tracing for separated children",
                            "Safe feedback and complaints channel"],
            "suggested_actions": [
                "Make distributions, latrines and shelters safe and accessible, including for women and girls, and refer survivors of gender-based violence to existing services",
                "Trace families and register separated and unaccompanied children through child-protection actors",
                "Set up a safe feedback and complaints channel, including for sexual exploitation and abuse",
            ],
        },
    },
    {
        # Fuel burned indoors, or carbon monoxide named outright. Where a
        # generator stands, or how it failed, is not enough ("backup generators
        # in the basement were flooded"): apart from "indoors" and "enclosed
        # spaces", the clause must also say the fuel was run, used or burned.
        "patterns": _rx(
            r"\bcarbon[- ]monoxide\b", r"\bCO poisoning",
            _CO_FUEL + r"[^.;,]{0,40}" + _CO_USE + r"[^.;,]{0,30}" + _CO_PLACE,
            _CO_USE + r"[^.;,]{0,30}" + _CO_FUEL + r"[^.;,]{0,40}" + _CO_PLACE,
            _CO_FUEL + r"[^.;,]{0,40}\b(indoors|enclosed spaces?)\b",
            r"\bindoor (use of )?(generators?|grills?|barbecues?|charcoal|braziers?|stoves?)\b",
        ),
        "related_aspects": ["power_outage", "energy_power"],
        # Stated in the description (people are burning fuel indoors now, or
        # have been poisoned), it is an immediate threat to life: critical, so
        # its first action is in the 0-24 h column of the action plan. From
        # records of past crises only, it keeps the urgency below.
        "stated_urgency": "critical",
        "gap": {
            "id": "gap_carbon_monoxide",
            "name_en": "Carbon Monoxide Poisoning Risk",
            "description": "Generators, grills and charcoal stoves used indoors or in enclosed spaces give off carbon monoxide, an odourless gas that can kill",
            "category": "safety",
            "weight": 0.75,
            "urgency": "high",
            "sub_aspects": ["Generators outdoors only", "Safe heating and cooking", "Recognising poisoning symptoms"],
            "suggested_actions": [
                CARBON_MONOXIDE_WARNING,
                "Advise placing generators outdoors, away from doors, windows and vents",
            ],
        },
    },
]

_GAP_THEME_BY_ID = {t["gap"]["id"]: t for t in GAP_THEMES}


aspect_discoverer = AspectDiscovererAgent()
