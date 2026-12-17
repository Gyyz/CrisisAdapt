"""
Summarizer Agent - Generate experience summary after disaster ends
"""
import json
from typing import Dict, Any, List
from agents.base_agent import BaseAgent
from core.crisis_db import db
from core.knowledge_base import knowledge_base
from core.similarity import similarity_finder
from agents.aspect_adapter import records_for_pipeline


class SummarizerAgent(BaseAgent):
    def __init__(self):
        system_prompt = """You are an experience summarization expert. Your specialties are:
1. Analyze gains and losses in crisis response process
2. Summarize what was done well and what was insufficient
3. Propose improvement recommendations

Please respond in JSON format with the following fields:
- summary: Overall summary
- good_aspects: List of aspects that were handled well
- insufficient_aspects: List of insufficient aspects
- lessons_learned: List of experience lessons learned
- recommendations: List of improvement recommendations"""
        super().__init__("Summarization Expert", system_prompt)

    def generate_summary(self, crisis_id: int) -> Dict[str, Any]:
        """
        Generate summary for specified crisis

        Args:
            crisis_id: Crisis ID

        Returns:
            Summary result
        """
        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return {'error': 'Crisis does not exist'}

        if crisis.get('status') != 'completed':
            return {'error': 'Crisis has not ended, cannot generate summary'}

        # The three most similar past crises (retrieval, as for the
        # checklist). Their unverified, model-drafted records (lessons) are
        # read only when config.USE_HISTORY_RECORDS is on, and then only for
        # related crises (records_for_pipeline); otherwise only their names
        # reach the prompt. The summary is written to the user's row and to
        # the knowledge base, so a record must not leak through it.
        similar_crises = [c for c in similarity_finder.find_similar_crises(crisis)
                          if isinstance(c, dict) and c.get('id') != crisis_id]
        similar_crises = records_for_pipeline(crisis, similar_crises)[:3]

        crisis_info = self.format_crisis_info(crisis)

        similar_info = "\n".join(
            f"- {c.get('name')}: {c['lessons']}" if c.get('lessons') else f"- {c.get('name')}"
            for c in similar_crises
        )

        prompt = f"""Please generate an experience summary for the following completed crisis:

Crisis Information:
{crisis_info}

Related Historical Disaster Experience:
{similar_info}

Please analyze the gains and losses in this crisis response and provide a summary."""

        result = self.invoke_json(prompt)

        if 'raw_response' in result:
            return self._fallback_summary(crisis)

        return result

    def _fallback_summary(self, crisis: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback summary generation"""
        return {
            'summary': f"{crisis.get('name', 'Crisis')} has ended, recommend post-event review.",
            'good_aspects': ['Needs to be filled with actual data'],
            'insufficient_aspects': ['Needs to be filled with actual data'],
            'lessons_learned': ['Every crisis is a learning opportunity'],
            'recommendations': ['Recommend detailed recording of this crisis response process']
        }

    def save_to_knowledge_base(self, crisis_id: int, summary_data: Dict[str, Any]) -> int:
        """
        Save summary to knowledge base

        Args:
            crisis_id: Crisis ID
            summary_data: Summary data

        Returns:
            Knowledge base entry ID
        """
        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return None

        return knowledge_base.add_crisis_lesson(
            crisis_id=crisis_id,
            crisis_type=crisis.get('type', ''),
            analysis=json.loads(crisis.get('analysis_result', '{}')),
            summary=summary_data.get('summary', '')
        )

    def complete_crisis(self, crisis_id: int, end_date: str = None) -> Dict[str, Any]:
        """
        Complete crisis and generate summary

        Args:
            crisis_id: Crisis ID
            end_date: End date

        Returns:
            Summary result
        """
        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return {'error': 'Crisis does not exist'}

        if end_date:
            db.update_crisis(crisis_id, {'end_date': end_date})

        db.update_crisis(crisis_id, {'status': 'completed'})

        summary_result = self.generate_summary(crisis_id)

        db.update_crisis(crisis_id, {'summary': summary_result.get('summary', '')})

        self.save_to_knowledge_base(crisis_id, summary_result)

        return summary_result


# Global Summarizer Agent instance
summarizer = SummarizerAgent()
