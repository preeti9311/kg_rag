"""WebQSP / Freebase KG adapter backed by SQLite edge store."""

import json
import sqlite3
from typing import List, Optional

from .base import EntityInfo, KGAdapter

_NB = """
SELECT eh.name, rr.name, et.name FROM (
    SELECT h, r, t FROM edges WHERE qidx=? AND h=?
    UNION
    SELECT h, r, t FROM edges WHERE qidx=? AND t=?) x
JOIN entities eh ON eh.id = x.h
JOIN relations rr ON rr.id = x.r
JOIN entities et ON et.id = x.t
"""

_DEG = """
SELECT COUNT(*) FROM (
    SELECT h, r, t FROM edges WHERE qidx=? AND h=?
    UNION
    SELECT h, r, t FROM edges WHERE qidx=? AND t=?)
"""

_Q_ENTITIES = """
SELECT DISTINCT name FROM (
    SELECT e.name AS name FROM edges ed JOIN entities e ON e.id = ed.h WHERE ed.qidx=? AND e.is_cvt=0
    UNION
    SELECT e.name AS name FROM edges ed JOIN entities e ON e.id = ed.t WHERE ed.qidx=? AND e.is_cvt=0
) ORDER BY name
"""


class FreebaseAdapter(KGAdapter):
    """WebQSP. Entity id = entity name. Graphs are per-question: call set_question(qid)."""

    name = "webqsp"

    def __init__(self, db_path, qid=None):
        self.con = sqlite3.connect(db_path)
        self.qidx = None
        if qid is not None:
            self.set_question(qid)

    def close(self) -> None:
        self.con.close()

    # ---- question access ----
    def set_question(self, qid):
        r = self.con.execute("SELECT qidx FROM questions WHERE qid=?", (qid,)).fetchone()
        if r is None:
            raise KeyError(qid)
        self.qidx = r[0]

    def question_ids(self, split=None):
        q = "SELECT qid FROM questions" + (" WHERE split=?" if split else "") + " ORDER BY qidx"
        return [r[0] for r in self.con.execute(q, (split,) if split else ())]

    def question(self, qid):
        r = self.con.execute(
            "SELECT question, answers, q_entities, split FROM questions WHERE qid=?",
            (qid,),
        ).fetchone()
        if r is None:
            raise KeyError(qid)
        return {
            "question": r[0],
            "answer": json.loads(r[1]),
            "q_entity": json.loads(r[2]),
            "split": r[3],
        }

    def subgraph_entities(self) -> List[str]:
        """Return non-CVT entity names present in the current question's subgraph."""
        if self.qidx is None:
            raise RuntimeError("call set_question(qid) first")
        return [r[0] for r in self.con.execute(_Q_ENTITIES, (self.qidx, self.qidx))]

    # ---- KGAdapter interface ----
    def aliases(self):
        """GLOBAL pool over all questions/splits; CVT nodes excluded (no readable name)."""
        for (n,) in self.con.execute("SELECT name FROM entities WHERE is_cvt=0"):
            yield n, n

    def _id(self, name) -> Optional[int]:
        r = self.con.execute("SELECT id FROM entities WHERE name=?", (name,)).fetchone()
        return None if r is None else r[0]

    def neighbors(self, eid):
        if self.qidx is None:
            raise RuntimeError("call set_question(qid) first")
        i = self._id(eid)
        if i is None:
            return []
        return self.con.execute(_NB, (self.qidx, i, self.qidx, i)).fetchall()

    def degree(self, eid):
        if self.qidx is None:
            raise RuntimeError("call set_question(qid) first")
        i = self._id(eid)
        if i is None:
            return 0
        return int(self.con.execute(_DEG, (self.qidx, i, self.qidx, i)).fetchone()[0])

    def entity_info(self, eid):
        nbs = self.neighbors(eid)
        rels = sorted({r for _, r, _ in nbs})[:10]
        types = set()
        for h, r, t in nbs:
            if h == eid and r in ("common.topic.notable_types", "type.object.type", "rdf:type"):
                types.add(t)
            if "." in r:
                types.add(r.split(".", 1)[0])
        return EntityInfo(id=eid, name=eid, types=sorted(types)[:10], relations=rels)
