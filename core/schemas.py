"""
JSON Schemas for LLM-structured outputs.
========================================

These schemas are passed to ``LLMClient.chat_with_json(..., json_schema=...)``
which forwards them to vLLM as ``guided_json`` (grammar-constrained decoding)
and to Ollama as ``format``. This is what stops 0.5B / 1.5B models from
emitting malformed JSON that the four-layer regex fallback then has to
reverse-engineer.

Schemas are intentionally permissive (``additionalProperties: true``) so
that LLM-suggested fields beyond the required core do not cause hard
validation failures — we only constrain the structure of the fields we
read downstream.
"""

# Core fields that every aspect dict produced by the discoverer must have.
ASPECT_OBJECT = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "name_en": {"type": "string"},
        "description": {"type": "string"},
        "category": {"type": "string"},
        "weight": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "urgency": {"type": "string", "enum": ["critical", "high", "medium", "low"]},
        "sub_aspects": {"type": "array", "items": {"type": "string"}},
        "suggested_actions": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["id", "name_en", "category", "weight", "urgency"],
    "additionalProperties": True,
}

DISCOVER_ASPECTS_SCHEMA = {
    "title": "discovered_aspects",
    "type": "array",
    "items": ASPECT_OBJECT,
    "minItems": 0,
    "maxItems": 12,
}


GAP_ASPECT_OBJECT = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "name_en": {"type": "string"},
        "description": {"type": "string"},
        "category": {"type": "string"},
        "weight": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "urgency": {"type": "string", "enum": ["critical", "high", "medium", "low"]},
        "evidence": {"type": "string"},
        "sub_aspects": {"type": "array", "items": {"type": "string"}},
        "suggested_actions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["id", "name_en", "category", "weight", "urgency"],
    "additionalProperties": True,
}

GAP_ASPECTS_SCHEMA = {
    "title": "gap_aspects",
    "type": "array",
    "items": GAP_ASPECT_OBJECT,
    "minItems": 0,
    "maxItems": 8,
}


DIFFERENTIATION_SCHEMA = {
    "title": "differentiation_report",
    "type": "object",
    "properties": {
        "shared_aspects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "aspect_name": {"type": "string"},
                    "shared_with": {"type": "array", "items": {"type": "string"}},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "note": {"type": "string"},
                },
                "required": ["aspect_name"],
                "additionalProperties": True,
            },
        },
        "unique_aspects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "aspect_name": {"type": "string"},
                    "reason": {"type": "string"},
                    "importance": {"type": "string"},
                },
                "required": ["aspect_name"],
                "additionalProperties": True,
            },
        },
        "reinforced_aspects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "aspect_name": {"type": "string"},
                    "historical_issue": {"type": "string"},
                    "recommendation": {"type": "string"},
                    "source_crisis": {"type": "string"},
                },
                "additionalProperties": True,
            },
        },
        "emerging_risks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "risk_name": {"type": "string"},
                    "description": {"type": "string"},
                    "related_aspect": {"type": "string"},
                    "urgency": {"type": "string"},
                },
                "additionalProperties": True,
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["shared_aspects", "unique_aspects"],
    "additionalProperties": True,
}


PRIORITIZED_ASPECT_OBJECT = {
    "type": "object",
    "properties": {
        "rank": {"type": "integer", "minimum": 1},
        "id": {"type": "string"},
        "name_en": {"type": "string"},
        "layer": {"type": "string"},
        "final_weight": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "urgency": {"type": "string", "enum": ["critical", "high", "medium", "low"]},
        "time_horizon": {"type": "string"},
        "key_actions": {"type": "array", "items": {"type": "string"}},
        "resources_needed": {"type": "array", "items": {"type": "string"}},
        "risk_if_ignored": {"type": "string"},
    },
    "required": ["rank", "id", "name_en", "final_weight", "urgency"],
    "additionalProperties": True,
}

PRIORITIZATION_SCHEMA = {
    "title": "prioritization_result",
    "type": "object",
    "properties": {
        "prioritized_aspects": {
            "type": "array",
            "items": PRIORITIZED_ASPECT_OBJECT,
        },
        "action_timeline": {
            "type": "object",
            "properties": {
                "immediate_0_24h": {"type": "array", "items": {"type": "string"}},
                "short_1_7d": {"type": "array", "items": {"type": "string"}},
                "medium_1_4w": {"type": "array", "items": {"type": "string"}},
                "long_1_6m": {"type": "array", "items": {"type": "string"}},
            },
            "additionalProperties": True,
        },
        "resource_summary": {
            "type": "object",
            "properties": {
                "critical_supplies": {"type": "array", "items": {"type": "string"}},
            },
            "additionalProperties": True,
        },
        "top_warnings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["prioritized_aspects"],
    "additionalProperties": True,
}
