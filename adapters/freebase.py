
import json, sqlite3
from .base import KGAdapter, EntityInfo

_NB = """
SELECT eh.name, rr.name, et.name FROM (
    SELECT h, r, t FROM edges WHERE qidx=? AND h=?
    UNION
    SELECT h, r, t FROM edges WHERE qidx=? AND t=?) x
JOIN entities eh ON eh.id = x.h
JOIN relations rr ON rr.id = x.r
JOIN entities et ON et.id = x.t
"""

class FreebaseAdapter(KGAdapter):
    """WebQSP. Entity id = entity name. Graphs are per-question: call set_question(qid)."""
    name = "webqsp"

    def __init__(self, db_path, qid=None):
        self.con = sqlite3.connect(db_path)
        self.qidx = None
        if qid is not None:
            self.set_question(qid)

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
        r = self.con.execute("SELECT question, answers, q_entities, split FROM questions WHERE qid=?",
                             (qid,)).fetchone()
        return {"question": r[0], "answer": json.loads(r[1]),
                "q_entity": json.loads(r[2]), "split": r[3]}

    # ---- KGAdapter interface ----
    def aliases(self):
        """GLOBAL pool over all questions/splits; CVT nodes excluded (no readable name)."""
        for (n,) in self.con.execute("SELECT name FROM entities WHERE is_cvt=0"):
            yield n, n

    def _id(self, name):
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
        return len(self.neighbors(eid))

    def entity_info(self, eid):
        rels = sorted({r for _, r, _ in self.neighbors(eid)})[:10]
        return EntityInfo(id=eid, name=eid, relations=rels)
