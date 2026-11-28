
import sqlite3
import hashlib
import pickle
from pathlib import Path

class SQLiteCache:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value BLOB
                )
            """)

    def get_or_compute(self, key, compute_fn):
        cache_key = hashlib.sha256(key.encode()).hexdigest()

        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT value FROM cache WHERE key = ?",
                (cache_key,)
            ).fetchone()

            if row is not None:
                return pickle.loads(row[0])

        result = compute_fn()

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
                (cache_key, pickle.dumps(result))
            )

        return result
