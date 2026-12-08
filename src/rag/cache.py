"""SQLite caching for RAG operations."""

import sqlite3
import json
from typing import Optional, Any
from pathlib import Path


class SQLiteCache:
    """Simple SQLite-based cache for RAG operations."""

    def __init__(self, db_path: Path, table_name: str = "cache"):
        self.db_path = db_path
        self.table_name = table_name
        self._init_db()

    def _init_db(self):
        """Initialize the database and table."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()

    def get(self, key: str) -> Optional[Any]:
        """Get cached value by key."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT value FROM {self.table_name} WHERE key = ?",
            (key,)
        )
        result = cursor.fetchone()
        conn.close()

        if result:
            return json.loads(result[0])
        return None

    def set(self, key: str, value: Any):
        """Cache a value by key."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            f"INSERT OR REPLACE INTO {self.table_name} (key, value) VALUES (?, ?)",
            (key, json.dumps(value))
        )
        conn.commit()
        conn.close()

    def delete(self, key: str):
        """Delete a cached value."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            f"DELETE FROM {self.table_name} WHERE key = ?",
            (key,)
        )
        conn.commit()
        conn.close()

    def count(self) -> int:
        """Count cached entries."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(f"SELECT COUNT(*) FROM {self.table_name}")
        count = cursor.fetchone()[0]
        conn.close()
        return count


def create_fingerprint(data: str) -> str:
    """Create a deterministic hash from string data."""
    import hashlib
    return hashlib.sha256(data.encode("utf-8")).hexdigest()