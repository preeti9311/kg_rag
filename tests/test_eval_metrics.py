"""Unit tests for evaluation metrics and error analysis."""

import unittest

from eval.error_analysis import build_comparison_table, categorize_qa_error
from eval.metrics import (
    contains_answer,
    evaluate_entity_linking,
    evaluate_qa_predictions,
    is_abstention,
    normalize_answer,
    score_qa_row,
    set_f1,
)


class TestEvalMetrics(unittest.TestCase):
    def test_mutual_exclusivity_even_if_gold_in_abstention(self):
        # Regression test for Notebook Cell 53/56 bug where A+H+M exceeded 100%
        row = score_qa_row(
            "I don't know. The provided evidence does not mention Cleveland.",
            ["Cleveland"],
        )
        self.assertEqual(row["category"], "Missed")
        self.assertEqual((row["A"], row["H"], row["M"]), (0, 0, 1))

    def test_truthfulness_and_summary(self):
        records = [
            {"qid": "q1", "answer": "Eastern Time Zone", "gold_answers": '["Eastern Time Zone"]', "gold_in_context": True},
            {"qid": "q2", "answer": "Paris", "gold_answers": '["Berlin"]', "gold_in_context": True},
            {"qid": "q3", "answer": "I don't know", "gold_answers": '["Tokyo"]', "gold_in_context": False},
            {"qid": "q4", "answer": "Canada; Bulgaria", "gold_answers": '["Bulgaria", "Canada"]', "gold_in_context": True},
        ]
        scored, summary = evaluate_qa_predictions(records)
        self.assertEqual(summary["N"], 4)
        self.assertAlmostEqual(summary["A"], 0.5)
        self.assertAlmostEqual(summary["H"], 0.25)
        self.assertAlmostEqual(summary["M"], 0.25)
        self.assertAlmostEqual(summary["A"] + summary["H"] + summary["M"], 1.0)
        self.assertAlmostEqual(summary["T"], 0.25)
        self.assertAlmostEqual(summary["strict_all"], 0.5)
        self.assertEqual(categorize_qa_error(scored[1]), "Reasoning / Grounding hallucination")
        self.assertEqual(categorize_qa_error(scored[2]), "Missed / Abstained")

    def test_set_f1_and_phrase_boundaries(self):
        self.assertTrue(contains_answer("The answer is Eastern Time Zone.", "Eastern Time Zone"))
        self.assertFalse(contains_answer("He lives in North Carolina", "Nor"))
        self.assertAlmostEqual(set_f1("Bulgaria; Canada", ["Canada", "Bulgaria"]), 1.0)
        self.assertEqual(normalize_answer("The Beatles!"), "beatles")
        self.assertTrue(is_abstention("Insufficient information to answer."))

    def test_entity_linking_and_comparison_table(self):
        el = evaluate_entity_linking(
            [
                {"gold": ["John F. Kennedy"], "predicted": "JFK", "candidates": ["JFK", "Kennedy"]},
                {"gold": ["Cleveland"], "predicted": "Cleveland", "candidates": ["Cleveland"]},
            ],
            alias_map={"JFK": "John F. Kennedy"},
        )
        self.assertAlmostEqual(el["exact_top1"], 0.5)
        self.assertAlmostEqual(el["alias_top1"], 1.0)
        tbl = build_comparison_table([{"exp_id": "e1", "method": "ranked", "N": 10, "A": 0.7, "H": 0.2, "M": 0.1, "T": 0.5}])
        self.assertEqual(tbl[0]["T_pct"], 50.0)


if __name__ == "__main__":
    unittest.main()
