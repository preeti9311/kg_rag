
from adapters.webqsp_store import build_edge_store
from adapters.freebase import FreebaseAdapter

ROWS = [
  {"qid": "q1", "split": "train", "question": "who directed titanic", "answer": ["James Cameron"],
   "q_entity": ["Titanic"],
   "graph": [["Titanic", "film.director", "James Cameron"], ["Titanic", "film.actor", "m.0abc"],
             ["m.0abc", "cast.person", "Leonardo DiCaprio"]]},
  {"qid": "q2", "split": "test", "question": "q", "answer": ["Nope"], "q_entity": ["X"],
   "graph": [["X", "r", "Y"]]},
]

def make(tmp_path):
    db = str(tmp_path / "t.db"); build_edge_store(ROWS, db); return FreebaseAdapter(db, "q1")

def test_neighbors_shape_and_degree(tmp_path):
    kg = make(tmp_path)
    nb = kg.neighbors("Titanic")
    assert len(nb) == 2 and all(len(t) == 3 for t in nb)
    assert kg.degree("Titanic") == len(nb)

def test_question_scoping(tmp_path):
    kg = make(tmp_path)
    assert kg.neighbors("Y") == []          # Y only exists in q2

def test_aliases_global_and_no_cvt(tmp_path):
    kg = make(tmp_path)
    names = [a for _, a in kg.aliases()]
    assert "Y" in names and "m.0abc" not in names

def test_coverage_flag(tmp_path):
    kg = make(tmp_path)
    import sqlite3
    c = sqlite3.connect(str(tmp_path / "t.db"))
    assert dict(c.execute("SELECT qid, covered FROM questions")) == {"q1": 1, "q2": 0}
