"""End-to-end unit tests for Module 1, Module 2, Module 3, baselines, and experiment runner."""

import json
import tempfile
import unittest
from pathlib import Path

from adapters.freebase import FreebaseAdapter
from adapters.webqsp_store import build_edge_store
from baselines.ranked_rag import lexical_relation_scorer
from experiments.registry import ExperimentRegistry, get_preset_config
from experiments.runner import run_experiment
from expand.confidence_scoring import merge_duplicate_relations
from expand.expander import ConfidenceAwareExpander
from expand.tuner import tune_module2_hyperparams
from linker.hybrid_linker import HybridEntityLinker
from sft.data_builder import build_cot_sft_examples
from sft.summarizer import extract_final_answer
from sft.verbalizer import verbalize_subgraph
from utils.llm import GenerationOutput, estimate_tokens_whitespace


class MockLLM:
    """Deterministic CPU mock implementing LLMClient protocol."""

    def count_tokens(self, text: str) -> int:
        return estimate_tokens_whitespace(text)

    def truncate_to_tokens(self, text: str, max_tokens: int) -> tuple[str, int]:
        words = text.split()[:max_tokens]
        return " ".join(words), len(words)

    def score_digit_relevance(self, system_prompt: str, user_prompt: str) -> float:
        text = user_prompt.lower()
        if "james cameron" in text or "avatar" in text or "eastern time zone" in text:
            return 0.92
        if "canada" in text or "dicaprio" in text:
            return 0.25
        return 0.45

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 64, do_sample: bool = False) -> GenerationOutput:
        sys_l = system_prompt.lower()
        usr_l = user_prompt.lower()
        if "extract the main topic entity mentions" in sys_l:
            if "titanic" in usr_l:
                txt = '{"mentions": ["Titanic"], "entity_types": ["film"], "expected_answer_type": "film"}'
            else:
                txt = '{"mentions": ["Cleveland"], "entity_types": ["location"], "expected_answer_type": "location"}'
        elif "relations from the list" in sys_l or "filtering knowledge graph relations" in sys_l:
            txt = "film.film.directed_by\nfilm.director.film"
        elif "sufficient to answer" in sys_l:
            txt = "Yes"
        elif "available actions" in sys_l:
            txt = '{"action": "finish", "answer": "Avatar"}'
        elif "final answer:" in sys_l:
            if "avatar" in usr_l:
                txt = "Reasoning:\n1. Titanic -> director -> James Cameron -> Avatar\n2. Evidence sufficient -> answer\nFinal Answer: Avatar; Aliens"
            else:
                txt = "Reasoning:\n1. Evidence insufficient -> abstain\nFinal Answer: I don't know"
        else:
            txt = "Avatar; Aliens" if "avatar" in usr_l else "Eastern Time Zone" if "eastern time zone" in usr_l else "I don't know"

        return GenerationOutput(
            text=txt,
            input_tokens=self.count_tokens(system_prompt + user_prompt),
            latency_seconds=0.01,
            peak_gpu_memory_gb=0.0,
        )


def _sample_rows():
    return [
        {
            "qid": "q_train",
            "split": "train",
            "question": "Which other films did the director of Titanic direct?",
            "answer": ["Avatar", "Aliens"],
            "q_entity": ["Titanic (1997 film)"],
            "graph": [
                ["Titanic (1997 film)", "film.film.directed_by", "James Cameron"],
                ["Titanic (1997 film)", "common.topic.notable_types", "Film"],
                ["RMS Titanic", "ship.class", "Olympic-class"],
                ["James Cameron", "film.director.film", "Avatar"],
                ["James Cameron", "film.director.film", "Aliens"],
                ["James Cameron", "people.person.nationality", "Canada"],
                ["Titanic (1997 film)", "film.film.starring", "m.0cvt1"],
                ["m.0cvt1", "film.performance.actor", "Leonardo DiCaprio"],
            ],
        },
        {
            "qid": "q_val",
            "split": "val",
            "question": "Which other films did the director of Titanic direct?",
            "answer": ["Avatar", "Aliens"],
            "q_entity": ["Titanic (1997 film)"],
            "graph": [
                ["Titanic (1997 film)", "film.film.directed_by", "James Cameron"],
                ["Titanic (1997 film)", "common.topic.notable_types", "Film"],
                ["RMS Titanic", "ship.class", "Olympic-class"],
                ["James Cameron", "film.director.film", "Avatar"],
                ["James Cameron", "film.director.film", "Aliens"],
                ["James Cameron", "people.person.nationality", "Canada"],
            ],
        },
    ]


class TestModulesAndPipeline(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.td.name) / "test.db")
        build_edge_store(_sample_rows(), self.db_path)
        self.llm = MockLLM()

    def tearDown(self):
        self.td.cleanup()

    def test_module1_ontology_disambiguates_titanic(self):
        ad = FreebaseAdapter(self.db_path, "q_val")
        try:
            linker = HybridEntityLinker(llm=self.llm, threshold=0.5)
            res = linker.link("Which other films did the director of Titanic direct?", ad)
            self.assertEqual(res.selected_entities[0], "Titanic (1997 film)")
        finally:
            ad.close()

    def test_module2_merge_score_prune_and_tune(self):
        merged = merge_duplicate_relations([
            ("A", "r1", "B"),
            ("A", "r2", "B"),
            ("A", "r1", "B"),
        ])
        self.assertEqual(len(merged), 1)
        self.assertIn("r1 / r2", merged[0][1])

        ad = FreebaseAdapter(self.db_path, "q_val")
        try:
            exp = ConfidenceAwareExpander(
                rel_scorer=lexical_relation_scorer,
                llm=self.llm,
                threshold=0.4,
                k_max=10,
            )
            res = exp.expand("Which other films did the director of Titanic direct?", ["Titanic (1997 film)"], ad)
            triples_str = " ".join(str(t) for t in res.clean_triples)
            self.assertIn("James Cameron", triples_str)
            self.assertIn("Avatar", triples_str)
        finally:
            ad.close()

        tuned = tune_module2_hyperparams(
            val_items=[{
                "qid": "q_val",
                "question": "Which other films did the director of Titanic direct?",
                "q_entity": ["Titanic (1997 film)"],
                "answer": ["Avatar", "Aliens"],
            }],
            adapter_factory=lambda qid: FreebaseAdapter(self.db_path, qid=qid),
            rel_scorer=lexical_relation_scorer,
            weight_grid=((0.4, 0.3, 0.3),),
            tau_grid=(0.4, 0.5),
            llm=self.llm,
        )
        self.assertIn("best", tuned)
        self.assertGreater(tuned["best"]["context_recall"], 0.0)

    def test_module3_verbalize_sft_builder_and_cot_parse(self):
        lines = verbalize_subgraph([
            ("Titanic (1997 film)", "film.film.starring", "m.0cvt1"),
            ("m.0cvt1", "film.performance.actor", "Leonardo DiCaprio"),
        ])
        self.assertTrue(any("Leonardo DiCaprio" in l and "m.0cvt1" not in l for l in lines))
        self.assertEqual(extract_final_answer("Reasoning:\n1. x\nFinal Answer: Avatar; Aliens"), "Avatar; Aliens")

        # Leakage guard test: passing non-train split must raise
        with self.assertRaises(ValueError):
            build_cot_sft_examples(
                train_items=[{"qid": "q_val", "split": "val", "question": "q", "answer": ["a"], "q_entity": ["e"]}],
                adapter_factory=lambda qid: FreebaseAdapter(self.db_path, qid=qid),
                retriever_fn=lambda q, s, ad: [],
            )

        sft_ex = build_cot_sft_examples(
            train_items=[{
                "qid": "q_train",
                "split": "train",
                "question": "Which other films did the director of Titanic direct?",
                "answer": ["Avatar", "Aliens"],
                "q_entity": ["Titanic (1997 film)"],
            }],
            adapter_factory=lambda qid: FreebaseAdapter(self.db_path, qid=qid),
            retriever_fn=lambda q, s, ad: ad.neighbors(s[0]) + ad.neighbors("James Cameron"),
            seed=42,
        )
        self.assertEqual(len(sft_ex), 1)
        self.assertEqual(len(sft_ex[0]["messages"]), 3)

    def test_experiment_runner_and_registry_presets(self):
        items = [{
            "qid": "q_val",
            "question": "Which other films did the director of Titanic direct?",
            "answer": ["Avatar", "Aliens"],
            "q_entity": ["Titanic (1997 film)"],
            "split": "val",
        }]
        reg = ExperimentRegistry(Path(self.td.name) / "registry.json")
        for preset in ("naive_2hop", "ranked_v3", "tool_calling", "kerag", "tog", "full_kgrag"):
            cfg = get_preset_config(preset, dataset="webqsp", split="val", exp_id=f"test_{preset}")
            out = run_experiment(
                cfg=cfg,
                llm=self.llm,
                items=items,
                adapter_factory=lambda it: FreebaseAdapter(self.db_path, qid=it["qid"]),
                rel_scorer=lexical_relation_scorer,
                out_dir=Path(self.td.name) / preset,
                registry=reg,
                resume=False,
            )
            self.assertEqual(out["summary"]["N"], 1)
        entries = reg.load()
        self.assertEqual(len(entries), 6)
        self.assertTrue((Path(self.td.name) / "master_comparison.csv").exists())

        from experiments.report_generator import generate_professor_report
        rep = generate_professor_report(
            registry_path=Path(self.td.name) / "registry.json",
            out_dir=Path(self.td.name),
        )
        self.assertTrue(rep["report_md"].exists())
        self.assertIn("full_kgrag", rep["report_md"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
