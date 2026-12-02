"""Architecture-exact end-to-end real-time tests (Proposal & Architecture PDF walkthrough)."""

import json
import tempfile
import unittest
from pathlib import Path

from adapters.crag import CRAGAdapter
from adapters.dataset_loaders import prepare_head2tail_from_file
from adapters.dbpedia import DBpediaAdapter
from baselines.ranked_rag import lexical_relation_scorer
from experiments.realtime import answer_realtime_question
from utils.llm import GenerationOutput, estimate_tokens_whitespace


class ArchitectureMockLLM:
    """Mock LLM implementing the exact behavior shown in the KG-RAG Architecture Diagram."""

    def count_tokens(self, text: str) -> int:
        return estimate_tokens_whitespace(text)

    def truncate_to_tokens(self, text: str, max_tokens: int) -> tuple[str, int]:
        words = text.split()[:max_tokens]
        return " ".join(words), len(words)

    def score_digit_relevance(self, system_prompt: str, user_prompt: str) -> float:
        p = user_prompt.lower()
        for target in ("james cameron", "avatar", "aliens", "the terminator"):
            if target in p:
                return 0.95
        if "l. dicaprio" in p or "canada" in p:
            return 0.10
        return 0.40

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 64, do_sample: bool = False) -> GenerationOutput:
        s = system_prompt.lower()
        u = user_prompt.lower()
        if "extract the main topic entity mentions" in s:
            txt = '{"mentions": ["Titanic"], "entity_types": ["film"], "expected_answer_type": "film"}'
        elif "final answer:" in s:
            if "james cameron" in u and "avatar" in u:
                txt = (
                    "Reasoning:\n"
                    "1. Titanic -> director -> James Cameron\n"
                    "2. James Cameron -> directed -> Avatar, Aliens, The Terminator\n"
                    "3. Evidence sufficient -> answer\n"
                    "Final Answer: Avatar; Aliens; The Terminator"
                )
            else:
                txt = "Reasoning:\n1. Evidence insufficient -> abstain\nFinal Answer: I don't know"
        else:
            txt = "I don't know"
        return GenerationOutput(text=txt, input_tokens=self.count_tokens(s + u), latency_seconds=0.01)


class TestArchitectureRealtime(unittest.TestCase):
    def test_architecture_diagram_worked_example(self):
        # Exact KG triples from the Architecture Diagram PDF
        triples = [
            ("Titanic (1997 film)", "type", "Film"),
            ("Titanic (1997 film)", "director", "James Cameron"),
            ("Titanic (1997 film)", "director", "James Cameron"),  # duplicate edge to test merging
            ("Titanic (1997 film)", "actor", "L. DiCaprio"),
            ("RMS Titanic", "type", "Ship"),
            ("RMS Titanic", "built_in", "Belfast"),
            ("Titanic (band)", "type", "MusicBand"),
            ("Titanic (band)", "origin", "Norway"),
            ("James Cameron", "directed", "Avatar"),
            ("James Cameron", "directed", "Aliens"),
            ("James Cameron", "directed", "The Terminator"),
            ("James Cameron", "nationality", "Canada"),
        ]
        adapter = DBpediaAdapter(
            seed_triples=triples,
            entity_pool=["Titanic (1997 film)", "RMS Titanic", "Titanic (band)", "James Cameron", "Avatar"],
            offline_only=True,
        )
        llm = ArchitectureMockLLM()

        trace = answer_realtime_question(
            question="Which other films did the director of Titanic direct?",
            adapter=adapter,
            llm=llm,
            rel_scorer=lexical_relation_scorer,
            candidate_pool=["Titanic (1997 film)", "RMS Titanic", "Titanic (band)"],
            el_threshold=0.50,
            alpha=0.4,
            beta=0.3,
            gamma=0.3,
            tau=0.55,
            k_max=10,
        )

        # Module 1 verification: selected Titanic (1997 film), rejected RMS Titanic & Titanic (band)
        self.assertEqual(trace.linked_entities, ["Titanic (1997 film)"])

        # Module 2 verification: kept 4 core triples and pruned noisy L. DiCaprio / Canada edges
        kept_str = " | ".join(str(e["triple"]) for e in trace.kept_edges)
        pruned_str = " | ".join(str(e["triple"]) for e in trace.pruned_edges)
        self.assertIn("James Cameron", kept_str)
        self.assertIn("Avatar", kept_str)
        self.assertIn("Aliens", kept_str)
        self.assertIn("The Terminator", kept_str)
        self.assertTrue("Canada" in pruned_str or "L. DiCaprio" in pruned_str)

        # Module 3 verification: CoT output + exact grounded answer
        self.assertEqual(trace.final_answer, "Avatar; Aliens; The Terminator")

    def test_realtime_abstention_on_insufficient_evidence(self):
        adapter = CRAGAdapter(triples=[("UnknownMovie", "year", "2020")], domain="movie")
        llm = ArchitectureMockLLM()
        trace = answer_realtime_question(
            question="Which other films did the director of Titanic direct?",
            adapter=adapter,
            llm=llm,
            rel_scorer=lexical_relation_scorer,
            candidate_pool=["UnknownMovie"],
            el_threshold=0.50,
            tau=0.55,
        )
        self.assertEqual(trace.final_answer, "I don't know")

    def test_head2tail_stratified_loader_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "h2t_raw.json"
            items = [
                {
                    "qid": f"H2T-{i}",
                    "question": f"Who directed Movie{i}?",
                    "answer": [f"Director{i}"],
                    "q_entity": [f"Movie{i}"],
                    "popularity": ["head", "torso", "tail"][i % 3],
                    "triples": [[f"Movie{i}", "director", f"Director{i}"]],
                }
                for i in range(30)
            ]
            raw.write_text(json.dumps(items), encoding="utf-8")
            paths = prepare_head2tail_from_file(raw, out_dir=Path(td) / "out", seed=42)
            self.assertTrue(paths["train"].exists())
            self.assertTrue(paths["val"].exists())
            self.assertTrue(paths["test"].exists())
            self.assertEqual(len(json.loads(paths["train"].read_text())), 21)
            self.assertEqual(len(json.loads(paths["val"].read_text())), 3)
            self.assertEqual(len(json.loads(paths["test"].read_text())), 6)


if __name__ == "__main__":
    unittest.main()
