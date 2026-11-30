
import sqlite3, hashlib, pickle
from pathlib import Path

class SQLiteCache:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value BLOB)")

    @staticmethod
    def _bad(v):
        """Failed results must never be stored (a timeout would poison the cache)."""
        if v is None:
            return True
        return isinstance(v, (tuple, list)) and any(x is None for x in v)

    def get_or_compute(self, key, compute_fn):
        k = hashlib.sha256(key.encode()).hexdigest()
        with sqlite3.connect(self.db_path) as c:
            row = c.execute("SELECT value FROM cache WHERE key=?", (k,)).fetchone()
        if row is not None:
            return pickle.loads(row[0])
        v = compute_fn()
        if not self._bad(v):
            with sqlite3.connect(self.db_path) as c:
                c.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (k, pickle.dumps(v)))
        return v
