"""
Crisis Database Module
"""
import json
import sqlite3
from datetime import datetime
from typing import List, Dict, Any, Optional
from dateutil import parser as date_parser
import config
import os


class CrisisDB:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.DATABASE_PATH
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        """Initialize database tables"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS crises (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT,
                location TEXT,
                severity INTEGER DEFAULT 3,
                description TEXT,
                prepared_items TEXT,
                lessons TEXT,
                complaints TEXT,
                analysis_result TEXT,
                summary TEXT,
                status TEXT DEFAULT 'active',
                predicted_aspects TEXT,
                matched_aspects TEXT,
                adaptation_result TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                crisis_id INTEGER,
                alert_type TEXT,
                content TEXT,
                severity INTEGER DEFAULT 3,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (crisis_id) REFERENCES crises(id)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                crisis_type TEXT,
                title TEXT,
                content TEXT,
                tags TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def create_crisis(self, crisis_data: Dict[str, Any]) -> int:
        """Create new crisis record"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO crises (
                name, type, crisis_category, start_date, end_date, location,
                severity, description, prepared_items, status,
                predicted_aspects, matched_aspects, adaptation_result
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            crisis_data.get('name'),
            crisis_data.get('type'),
            crisis_data.get('crisis_category') or None,
            crisis_data.get('start_date'),
            crisis_data.get('end_date'),
            crisis_data.get('location'),
            crisis_data.get('severity', 3),
            crisis_data.get('description'),
            json.dumps(crisis_data.get('prepared_items', [])),
            crisis_data.get('status', 'active'),
            json.dumps(crisis_data.get('predicted_aspects', {})),
            json.dumps(crisis_data.get('matched_aspects', {})),
            json.dumps(crisis_data.get('adaptation_result', {}))
        ))

        crisis_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return crisis_id

    def get_crisis(self, crisis_id: int) -> Optional[Dict[str, Any]]:
        """Get crisis details"""
        conn = self._get_connection()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute('SELECT * FROM crises WHERE id = ?', (crisis_id,))
        row = cursor.fetchone()
        conn.close()

        if row:
            return dict(row)
        return None

    def get_all_crises(self, status: str = None, crisis_type: str = None) -> List[Dict[str, Any]]:
        """Get crisis list"""
        conn = self._get_connection()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        query = 'SELECT * FROM crises WHERE 1=1'
        params = []

        if status:
            query += ' AND status = ?'
            params.append(status)
        if crisis_type:
            query += ' AND type = ?'
            params.append(crisis_type)

        query += ' ORDER BY created_at DESC'

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def update_crisis(self, crisis_id: int, update_data: Dict[str, Any]) -> bool:
        """Update crisis information"""
        conn = self._get_connection()
        cursor = conn.cursor()

        fields = []
        values = []

        for key, value in update_data.items():
            if key in ['name', 'type', 'start_date', 'end_date', 'location',
                       'severity', 'description', 'prepared_items', 'lessons',
                       'complaints', 'analysis_result', 'summary', 'status',
                       'predicted_aspects', 'matched_aspects', 'adaptation_result']:
                fields.append(f"{key} = ?")
                if key in ['prepared_items', 'predicted_aspects', 'matched_aspects', 'adaptation_result']:
                    values.append(json.dumps(value))
                else:
                    values.append(value)

        if not fields:
            return False

        fields.append('updated_at = ?')
        values.append(datetime.now().isoformat())
        values.append(crisis_id)

        query = f"UPDATE crises SET {', '.join(fields)} WHERE id = ?"

        cursor.execute(query, values)
        conn.commit()
        affected = cursor.rowcount > 0
        conn.close()

        return affected

    def delete_crisis(self, crisis_id: int) -> bool:
        """Delete crisis"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('DELETE FROM crises WHERE id = ?', (crisis_id,))
        conn.commit()
        affected = cursor.rowcount > 0
        conn.close()

        return affected

    def delete_entered_crises(self) -> int:
        """Delete every crisis that was entered through the interface (rows
        without a verification status) and its alerts; the compiled rows stay.
        Returns the number of crises deleted."""
        conn = self._get_connection()
        cursor = conn.cursor()
        entered = "SELECT id FROM crises WHERE verification_status IS NULL OR verification_status = ''"
        cursor.execute(f'DELETE FROM alerts WHERE crisis_id IN ({entered})')
        cursor.execute("DELETE FROM crises WHERE verification_status IS NULL OR verification_status = ''")
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        return deleted

    def search_crises_by_date_range(self, start_date: str, end_date: str = None) -> List[Dict[str, Any]]:
        """Search crises by date range"""
        conn = self._get_connection()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        if end_date:
            cursor.execute('''
                SELECT * FROM crises
                WHERE start_date >= ? AND start_date <= ?
                ORDER BY start_date DESC
            ''', (start_date, end_date))
        else:
            cursor.execute('''
                SELECT * FROM crises
                WHERE start_date >= ?
                ORDER BY start_date DESC
            ''', (start_date,))

        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def add_alert(self, crisis_id: int, alert_type: str, content: str, severity: int = 3) -> int:
        """Add alert"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO alerts (crisis_id, alert_type, content, severity)
            VALUES (?, ?, ?, ?)
        ''', (crisis_id, alert_type, content, severity))

        alert_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return alert_id

    def get_alerts(self, crisis_id: int = None) -> List[Dict[str, Any]]:
        """Get alert list"""
        conn = self._get_connection()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        if crisis_id:
            cursor.execute('''
                SELECT * FROM alerts
                WHERE crisis_id = ?
                ORDER BY created_at DESC
            ''', (crisis_id,))
        else:
            cursor.execute('SELECT * FROM alerts ORDER BY created_at DESC')

        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def add_knowledge(self, crisis_type: str, title: str, content: str, tags: List[str] = None) -> int:
        """Add knowledge base entry"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO knowledge_base (crisis_type, title, content, tags)
            VALUES (?, ?, ?, ?)
        ''', (crisis_type, title, content, json.dumps(tags or [])))

        knowledge_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return knowledge_id

    def search_knowledge(self, crisis_type: str = None, keyword: str = None) -> List[Dict[str, Any]]:
        """Search knowledge base"""
        conn = self._get_connection()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        query = 'SELECT * FROM knowledge_base WHERE 1=1'
        params = []

        if crisis_type:
            query += ' AND crisis_type = ?'
            params.append(crisis_type)
        if keyword:
            query += ' AND (title LIKE ? OR content LIKE ?)'
            params.extend([f'%{keyword}%', f'%{keyword}%'])

        query += ' ORDER BY created_at DESC'

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def get_all_knowledge(self) -> List[Dict[str, Any]]:
        """Get all knowledge base entries"""
        conn = self._get_connection()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute('SELECT * FROM knowledge_base ORDER BY created_at DESC')
        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]


# Global database instance
db = CrisisDB()
