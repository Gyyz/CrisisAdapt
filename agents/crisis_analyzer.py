"""
Crisis Analyzer Agent - Analyze historical crises, provide preparation suggestions for new crises
Enhanced version: Support Aspects prediction and detailed analysis
"""
import json
from typing import Dict, Any, List
import config
from agents.base_agent import BaseAgent
from core.crisis_db import db
from core.aspects import aspects_def


def _severity(value: Any) -> int:
    """A severity from 1 to 5 from user input: forms send it as a string
    ("4"); anything unreadable counts as 3."""
    try:
        return max(1, min(5, int(float(value))))
    except (TypeError, ValueError):
        return 3


class CrisisAnalyzerAgent(BaseAgent):
    def __init__(self):
        system_prompt = """You are a senior disaster response expert and crisis management consultant. Your specialties are:
1. Analyze historical disaster data and summarize lessons learned
2. Based on disaster type and characteristics, predict needed supplies and Aspects (key aspects)
3. Identify aspects historically underprepared for
4. Provide practical disaster prevention and mitigation suggestions

Please return results in JSON format with the following fields:
- predicted_aspects: Predicted key aspects (based on FEMA-7 and OHCA-2022 standards)
- prepared_items: Supplies checklist to prepare (organized by Aspects)
- difficult_aspects: Which aspects are difficult to prepare for
- insufficient_aspects: Which aspects were historically under-prepared
- complaints: Aspects that public might complain about
- warnings: Items needing special attention
- critical_items: Absolutely critical items to prepare
- recommendations: Comprehensive suggestions
- adaptation_strategy: Adaptation strategy (adjust preparation based on historical experience)

Each field should be a concrete, actionable list of items."""
        super().__init__("Crisis Analysis Expert", system_prompt)

    def predict_aspects(self, crisis_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict key Aspects for a disaster

        Args:
            crisis_info: Crisis information

        Returns:
            Predicted Aspects
        """
        crisis_name = crisis_info.get('name', '')
        crisis_type = crisis_info.get('type', '')
        severity = _severity(crisis_info.get('severity', 3))
        location = crisis_info.get('location', '')

        aspects_info = self.format_crisis_info(crisis_info)

        prompt = f"""Based on the following disaster information, predict key Aspects (aspects) that need attention:

{aspects_info}

Please reference the following standards for prediction:
1. FEMA-7: Safety and Security, Food Water and Shelter, Health and Medical, Energy, Communication, Transportation, Hazardous Materials
2. OHCA-2022: Education, Protection, Food Security, Shelter and NFI, Health, Water, Environmental Sanitation, Cash Assistance, Infrastructure

Please return in JSON format:
{{
    "priority_aspects": ["Safety and Security", "Health and Medical", ...],  // Most important Aspects, ordered by priority
    "aspect_weights": {{"Safety and Security": 0.9, "Health and Medical": 0.8, ...}},  // Weight for each Aspect
    "sub_aspects": {{"Safety and Security": ["Search and rescue", "Evacuation", ...], ...}},  // Sub-aspects for each Aspect
    "rationale": "Prediction rationale"
}}
"""

        result = self.invoke_json(prompt)

        if 'raw_response' in result:
            return self._fallback_aspects(crisis_type, severity)

        return result

    def _fallback_aspects(self, crisis_type: str, severity: int) -> Dict[str, Any]:
        """Fallback Aspects prediction when LLM call fails"""
        base_aspects = ["Safety and Security", "Health and Medical", "Food Water and Shelter"]

        if severity >= 4:
            base_aspects.extend(["Energy", "Communication", "Transportation"])

        if crisis_type == "Natural Disaster":
            base_aspects.extend(["Infrastructure", "Hazardous Materials"])
        elif crisis_type == "Infectious Disease" or crisis_type == "Epidemic":
            base_aspects.extend(["Environmental Sanitation and Personal Hygiene", "Protection"])

        weights = {a: 0.8 - i*0.1 for i, a in enumerate(base_aspects[:5])}

        return {
            "priority_aspects": base_aspects[:5],
            "aspect_weights": weights,
            "sub_aspects": {},
            "rationale": "Default prediction based on disaster type and severity"
        }

    def analyze_crisis(self, new_crisis: Dict[str, Any],
                       similar_crises: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Analyze new crisis and generate preparation suggestions

        Args:
            new_crisis: New crisis information
            similar_crises: List of similar historical crises

        Returns:
            Analysis result dictionary
        """
        # A crisis posted to /api/analyze comes straight from the request body,
        # where a form sends the severity as a string.
        new_crisis = dict(new_crisis) if isinstance(new_crisis, dict) else {}
        new_crisis['severity'] = _severity(new_crisis.get('severity', 3))
        predicted_aspects = self.predict_aspects(new_crisis)

        similar_info = ""
        if similar_crises:
            similar_info = self._format_similar_crises(similar_crises)

        new_crisis_info = self.format_crisis_info(new_crisis)

        aspects_suggestions = aspects_def.get_supplies_suggestions(new_crisis)

        prompt = f"""Please analyze the following new crisis and provide preparation suggestions based on similar historical crises:

New Crisis Information:
{new_crisis_info}

Similar Historical Crises:
{similar_info}

Suggested Supply Classification (based on Aspects analysis):
{json.dumps(aspects_suggestions, ensure_ascii=False, indent=2)}

Predicted Key Aspects:
{json.dumps(predicted_aspects, ensure_ascii=False, indent=2)}

Based on the above information, generate detailed preparation suggestions. Must include:
1. Specific supply suggestions for each Aspect
2. Lessons from historical experience
3. Items needing special attention
4. Adaptation strategy (how to adjust preparation based on historical experience)"""

        result = self.invoke_json(prompt)

        if 'raw_response' in result and 'error' in result:
            return self._fallback_analysis(new_crisis, similar_crises, predicted_aspects)

        result['predicted_aspects'] = predicted_aspects

        return result

    def _format_similar_crises(self, crises: List[Dict[str, Any]]) -> str:
        """Format list of similar crises. The unverified, model-drafted records
        of past crises (config.HISTORY_RECORD_KEYS) are shown only when
        config.USE_HISTORY_RECORDS is on, whoever passed the rows."""
        formatted = []
        if not config.USE_HISTORY_RECORDS:
            crises = [config.without_history_records(c) for c in crises]
        for i, crisis in enumerate(crises, 1):
            matched_aspects = ""
            if crisis.get('matched_aspects'):
                try:
                    matched = json.loads(crisis['matched_aspects']) if isinstance(crisis['matched_aspects'], str) else crisis['matched_aspects']
                    matched_aspects = f"Matched Aspects: {', '.join(matched.keys())}"
                except:
                    pass

            info = f"""
--- Similar Crisis {i} ---
Name: {crisis.get('name')}
Type: {crisis.get('type')}
Location: {crisis.get('location')}
Severity: {crisis.get('severity')}/5
Description: {crisis.get('description', 'None')}
{matched_aspects}

Prepared Items: {crisis.get('prepared_items', 'No record')}
Experience Lessons: {crisis.get('lessons', 'No record')}
Public Complaints: {crisis.get('complaints', 'No record')}
"""
            formatted.append(info)

        return "\n".join(formatted)

    def _fallback_analysis(self, new_crisis: Dict[str, Any],
                           similar_crises: List[Dict[str, Any]],
                           predicted_aspects: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback analysis when LLM call fails"""
        crisis_type = new_crisis.get('type', '')

        default_prepared = {
            'Natural Disaster': {
                'Supplies': ['Tent', 'Blanket', 'Clothing', 'Flashlight', 'Battery', 'Radio'],
                'Medical': ['Bandage', 'Disinfectant', 'Tourniquet', 'Common medications'],
                'Food': ['Instant noodles', 'Cookies', 'Bottled water', 'Canned food']
            },
            'Infectious Disease': {
                'Supplies': ['Mask', 'Gloves', 'Protective suit', 'Disinfectant'],
                'Medical': ['Fever reducer', 'Cold medicine', 'Vitamin', 'Thermometer'],
                'Food': ['Fresh fruits and vegetables', 'Bottled water', 'Immune boosting foods']
            },
            'Epidemic': {
                'Supplies': ['Mask', 'Gloves', 'Eye protection', 'Disinfection supplies'],
                'Medical': ['Fever reducer', 'Cough suppressant', 'Antibiotic', 'Test kit'],
                'Food': ['Long-life foods', 'Bottled water', 'Nutritional supplements']
            }
        }

        prepared_items = default_prepared.get(crisis_type, default_prepared['Natural Disaster'])

        return {
            'predicted_aspects': predicted_aspects,
            'prepared_items': prepared_items,
            'difficult_aspects': ['Medical resource allocation', 'Transportation support'],
            'insufficient_aspects': ['Needs assessment based on actual situation'],
            'complaints': ['Uneven resource distribution', 'Untimely information'],
            'warnings': ['Pay attention to hygiene protection', 'Avoid crowd gathering'],
            'critical_items': prepared_items.get('Supplies', [])[:3],
            'recommendations': ['Recommend consulting local emergency management for more accurate information'],
            'adaptation_strategy': ['Adjust based on local resources and capacity', 'Establish emergency supply reserves']
        }

    def analyze_from_history(self, crisis_id: int) -> Dict[str, Any]:
        """
        Analyze specified historical crisis

        Args:
            crisis_id: Crisis ID

        Returns:
            Analysis result
        """
        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return {'error': 'Crisis does not exist'}

        similar_crises = db.get_all_crises(
            crisis_type=crisis.get('type'),
            status='completed'
        )
        similar_crises = [c for c in similar_crises if c.get('id') != crisis_id][:5]

        return self.analyze_crisis(crisis, similar_crises)


crisis_analyzer = CrisisAnalyzerAgent()
