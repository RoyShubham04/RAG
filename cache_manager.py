
import sqlite3
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

class SQLiteCache:
    """
    Persistent SQLite cache for JSON-serializable data.
    """
    def __init__(self, db_path, table_name="cache"):
        self.db_path = Path(db_path)
        self.table_name = table_name

        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Table name is an internal fixed identifier.
        if not table_name.replace("_", "").isalnum():
            raise ValueError("Invalid table name")
        self._initialize_database()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _initialize_database(self):
        with self._connect() as conn:
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    cache_key TEXT PRIMARY KEY,
                    cache_value TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

    def get(self, key):
        """Return cached JSON data, or None if not found."""

        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                SELECT cache_value
                FROM {self.table_name}
                WHERE cache_key = ?
                """,
                (key,)
            )

            result = cursor.fetchone()

        if result is None:
            return None

        return json.loads(result[0])

    def set(self, key, value):
        """Save JSON-serializable data in the database."""

        serialized = json.dumps(
            value,
            ensure_ascii=False
        )

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT OR REPLACE INTO {self.table_name}
                (cache_key, cache_value, created_at)
                VALUES (?, ?, ?)
                """,
                (key, serialized, timestamp)
            )

    def delete(self, key):
        """Delete a specific cache entry."""

        with self._connect() as conn:
            conn.execute(
                f"""
                DELETE FROM {self.table_name}
                WHERE cache_key = ?
                """,
                (key,)
            )

    def clear(self):
        """Clear all entries in this cache."""

        with self._connect() as conn:
            conn.execute(
                f"DELETE FROM {self.table_name}"
            )

    def count(self):
        """Return number of cached entries."""

        with self._connect() as conn:
            cursor = conn.execute(
                f"SELECT COUNT(*) FROM {self.table_name}"
            )
            return cursor.fetchone()[0]


def create_fingerprint(content):
    """
    Generate a SHA-256 fingerprint.
    """

    if isinstance(content, str):
        content = content.encode("utf-8")

    return hashlib.sha256(content).hexdigest()

# Separate persistent databases
generation_cache = SQLiteCache(
    "generation_cache.db",
    table_name="generation_cache"
)
qa_cache = SQLiteCache(
    "qa_cache.db",
    table_name="qa_cache"
)
if __name__ == "__main__":

    # Simple cache test
    test_key = create_fingerprint(
        "This is a cache test"
    )
    generation_cache.set(
        test_key,
        {"message": "Cache is working!"}
    )
    result = generation_cache.get(test_key)
    print("Retrieved:", result)
    print(
        "Generation cache entries:",
        generation_cache.count()
    )
