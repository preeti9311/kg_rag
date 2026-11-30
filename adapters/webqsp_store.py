
import os, re, json, sqlite3
from tqdm import tqdm

CVT = re.compile(r"^[mg]\.[0-9a-z_]+$")      # Freebase CVT / unnamed nodes

SCHEMA = """
CREATE TABLE entities(id INTEGER PRIMARY KEY, name TEXT UNIQUE, is_cvt INTEGER);
CREATE TABLE relations(id INTEGER PRIMARY KEY, name TEXT UNIQUE);
CREATE TABLE questions(qidx INTEGER PRIMARY KEY, qid TEXT UNIQUE, split TEXT, question TEXT,
                       answers TEXT, q_entities TEXT, n_triples INTEGER, covered INTEGER);
CREATE TABLE edges(qidx INTEGER, h INTEGER, r INTEGER, t INTEGER);
"""

def build_edge_store(rows, db_path):
    """rows: iterable of dicts {qid, split, question, answer, q_entity, graph}"""
    if os.path.exists(db_path):
        os.remove(db_path)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    ent, rel = {}, {}
    new_e, new_r = [], []

    def eid(n):
        i = ent.get(n)
        if i is None:
            i = ent[n] = len(ent)
            new_e.append((i, n, int(bool(CVT.match(n)))))
        return i

    def rid(n):
        i = rel.get(n)
        if i is None:
            i = rel[n] = len(rel)
            new_r.append((i, n))
        return i

    seen = set()
    for qidx, row in enumerate(tqdm(rows, desc="building")):
        assert row["qid"] not in seen, f"duplicate id {row['qid']}"
        seen.add(row["qid"])
        triples = {tuple(t) for t in row["graph"]}
        names = {t[0] for t in triples} | {t[2] for t in triples}
        covered = int(any(a in names for a in row["answer"]))
        con.executemany("INSERT INTO edges VALUES (?,?,?,?)",
                        ((qidx, eid(h), rid(r), eid(t)) for h, r, t in triples))
        con.execute("INSERT INTO questions VALUES (?,?,?,?,?,?,?,?)",
                    (qidx, row["qid"], row["split"], row["question"],
                     json.dumps(row["answer"]), json.dumps(row["q_entity"]),
                     len(triples), covered))
        con.executemany("INSERT INTO entities VALUES (?,?,?)", new_e); new_e.clear()
        con.executemany("INSERT INTO relations VALUES (?,?)", new_r); new_r.clear()
        if qidx % 200 == 0:
            con.commit()
    con.execute("CREATE INDEX ix_h ON edges(qidx, h)")
    con.execute("CREATE INDEX ix_t ON edges(qidx, t)")
    con.commit()
    con.close()

def hf_rows(ds):
    """Stream rows from the HF DatasetDict one at a time (low memory)."""
    for split in ds:
        sp = "val" if split == "validation" else split
        for e in ds[split]:
            yield {"qid": e["id"], "split": sp, "question": e["question"],
                   "answer": e["answer"], "q_entity": e["q_entity"], "graph": e["graph"]}
