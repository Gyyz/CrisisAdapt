"""
Knowledge Base Management Module
"""
import json
from typing import List, Dict, Any, Optional
from core.crisis_db import db


class KnowledgeBase:
    def __init__(self):
        pass

    def add_crisis_lesson(self, crisis_id: int, crisis_type: str,
                          analysis: Dict[str, Any], summary: str) -> int:
        """
        Add crisis lessons and experience to knowledge base

        Args:
            crisis_id: Crisis ID
            crisis_type: Crisis Type
            analysis: Analysis Results
            summary: Summary

        Returns:
            Knowledge base entry ID
        """
        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return None

        title = f"{crisis.get('name', 'Unknown Crisis')} - Experience Summary"

        content_parts = []

        if analysis.get('prepared_items'):
            content_parts.append(f"Prepared Supplies: {', '.join(analysis.get('prepared_items', []))}")

        if analysis.get('difficult_aspects'):
            content_parts.append(f"Difficult Aspects: {', '.join(analysis.get('difficult_aspects', []))}")

        if analysis.get('insufficient_aspects'):
            content_parts.append(f"Insufficient Aspects: {', '.join(analysis.get('insufficient_aspects', []))}")

        if analysis.get('complaints'):
            content_parts.append(f"Public Complaints: {', '.join(analysis.get('complaints', []))}")

        if analysis.get('warnings'):
            content_parts.append(f"Warnings: {', '.join(analysis.get('warnings', []))}")

        if summary:
            content_parts.append(f"\nSummary:\n{summary}")

        content = "\n\n".join(content_parts)

        tags = [
            crisis_type,
            crisis.get('location', ''),
            f"severity_{crisis.get('severity', 3)}"
        ]

        return db.add_knowledge(crisis_type, title, content, tags)

    def search_lessons(self, crisis_type: str = None, keyword: str = None) -> List[Dict[str, Any]]:
        """
        Search lessons and experience

        Args:
            crisis_type: Crisis Type
            keyword: Keyword

        Returns:
            Knowledge base entry list
        """
        return db.search_knowledge(crisis_type, keyword)

    def get_all_lessons(self) -> List[Dict[str, Any]]:
        """Get all lessons and experience"""
        return db.get_all_knowledge()

    def get_lessons_by_type(self, crisis_type: str) -> List[Dict[str, Any]]:
        """Get lessons by crisis type"""
        return db.search_knowledge(crisis_type=crisis_type)


# Global knowledge base instance
knowledge_base = KnowledgeBase()
