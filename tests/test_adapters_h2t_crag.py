"""Unit tests for FreebaseAdapter enhancements, DBpediaAdapter (Head2Tail), and CRAGAdapter."""

import json
import tempfile
import unittest
from pathlib import Path

from adapters.crag import CRAGAdapter, load_crag_questions
from adapters.dbpedia import DBpediaAdapter, load_head2tail_questions
from adapters.freebase import FreebaseAdapter
from adapters.webqsp_store import build_edge_store
from splits.make_splits import check_split, three_way


class TestAdapters(unittest.TestCase):
    def test_freebase_enhanced_methods(self):
        rows = [
            {
                "qid": "q1",
                "split": "val",
                "question": "who directed titanic",
                "answer": ["James Cameron"],
                "q_entity": ["Titanic"],
                "graph": [
                    ["Titanic", "film.film.directed_by", "James Cameron"],
                    ["Titanic", "common.topic.notable_types", "Film"],
                    ["Titanic", "film.film.starring", "m.0abc"],
                    ["m.0abc", "film.performance.actor", "Leonardo DiCaprio"],
                ],
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "webqsp.db")
            build_edge_store(rows, db)
            ad = FreebaseAdapter(db, "q1")
            try:
                self.assertEqual(ad.degree("Titanic"), 3)
                ents = ad.subgraph_entities()
                self.assertIn("Titanic", ents)
                self.assertNotIn("m.0abc", ents)
                info = ad.entity_info("Titanic")
                self.assertIn("Film", info.types)
                self.assertIn("film", info.types)
            finally:
                ad.close()

    def test_dbpedia_head2tail_adapter_and_splits(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "h2t.json"
            sample = [
                {
                    "qid": f"h{i}",
                    "question": f"Who founded Org{i}?",
                    "answer": [f"Founder{i}"],
                    "q_entity": [f"Org{i}"],
                    "popularity": ["head", "torso", "tail"][i % 3],
                    "triples": [[f"Org{i}", "founder", f"Founder{i}"], [f"Org{i}", "type", "Organization"]],
                }
                for i in range(30)
            ]
            p.write_text(json.dumps(sample), encoding="utf-8")
            items = load_head2tail_questions(p)
            self.assertEqual(len(items), 30)

            sp = three_way([x["qid"] for x in items], [x["stratum"] for x in items], seed=42)
            check_split(sp, [x["qid"] for x in items])

            ad = DBpediaAdapter(seed_triples=items[0]["triples"], offline_only=True)
            self.assertEqual(ad.degree("Org0"), 2)
            self.assertIn("Organization", ad.entity_info("Org0").types)

    def test_crag_adapter_mock_api_extraction(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "crag.jsonl"
            lines = [
                json.dumps({
                    "interaction_id": "c1",
                    "domain": "movie",
                    "question_type": "multi-hop",
                    "answer_source": "kg",
                    "query": "Which films did the director of Titanic direct?",
                    "answer": ["Avatar", "Aliens"],
                    "q_entity": ["Titanic"],
                    "search_results": [
                        {"entity": "Titanic", "director": "James Cameron", "type": "Film"},
                        {"entity": "James Cameron", "directed": ["Avatar", "Aliens"]},
                    ],
                }),
                json.dumps({
                    "interaction_id": "c2",
                    "domain": "finance",
                    "question_type": "simple",
                    "answer_source": "web_only",
                    "query": "Live stock ticker?",
                    "answer": ["100"],
                }),
            ]
            p.write_text("\n".join(lines), encoding="utf-8")
            items = load_crag_questions(p, kg_only=True)
            self.assertEqual(len(items), 1)
            ad = CRAGAdapter(triples=items[0]["triples"], domain=items[0]["domain"])
            self.assertGreaterEqual(ad.degree("Titanic"), 2)
            self.assertIn("movie", ad.entity_info("Titanic").types)


if __name__ == "__main__":
    unittest.main()
