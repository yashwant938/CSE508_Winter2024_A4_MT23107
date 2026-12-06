"""Unit tests for unified metrics, statistical tests, and length-controlled baselines."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import rouge_scores as legacy_rouge
from review_summarizer.baselines import (
    CorpusIdfModel,
    extract_candidate_spans,
    lead_k_summary,
    mmr_semantic_span_summary,
    tfidf_salient_span_summary,
)
from review_summarizer.data import ShingleNearDuplicateIndex, assert_holdout_disjoint
from review_summarizer.metrics import (
    bootstrap_mean_ci,
    lexical_grounding_stats,
    paired_bootstrap_delta,
    rouge_1_2_l,
)


class MetricsAndBaselinesTests(unittest.TestCase):
    def test_rouge_matches_legacy_evaluate_exactly(self) -> None:
        pairs = [
            ("Great syrup", "SYRUP PUMP"),
            ("torani syrup pump dispenses coffee", "SYRUP PUMP"),
            ("one two three", "one three two"),
            ("", "nonempty"),
            ("Good Quality Dog Food", "Good Quality Dog Food"),
        ]
        for pred, ref in pairs:
            new = rouge_1_2_l(pred, ref)
            old = legacy_rouge(pred, ref)
            self.assertAlmostEqual(new["rouge1"], old["rouge1"], places=12)
            self.assertAlmostEqual(new["rougeL"], old["rougeL"], places=12)
        self.assertAlmostEqual(rouge_1_2_l("torani syrup pump", "torani syrup pump")["rouge2"], 1.0)
        self.assertAlmostEqual(rouge_1_2_l("pump syrup torani", "torani syrup pump")["rouge2"], 0.0)

    def test_lexical_grounding_and_generic_cliche_detection(self) -> None:
        src = "torani syrup pump dispenses the right amount for a coffee cup"
        cliche = lexical_grounding_stats("Great product!", src)
        self.assertEqual(cliche["is_generic_cliche"], 1.0)
        self.assertEqual(cliche["content_grounding_precision"], 0.0)

        specific = lexical_grounding_stats("Torani syrup pump", src)
        self.assertEqual(specific["is_generic_cliche"], 0.0)
        self.assertAlmostEqual(specific["content_grounding_precision"], 1.0)
        self.assertAlmostEqual(specific["novel_unigram_rate"], 0.0)

    def test_bootstrap_and_paired_permutation_are_deterministic(self) -> None:
        a = [0.6, 0.7, 0.8, 0.9, 0.75, 0.85, 0.65, 0.95]
        b = [0.2, 0.25, 0.3, 0.15, 0.2, 0.3, 0.1, 0.25]
        ci1 = bootstrap_mean_ci(a, resamples=500, seed=42)
        ci2 = bootstrap_mean_ci(a, resamples=500, seed=42)
        self.assertEqual(ci1, ci2)
        self.assertLessEqual(ci1["ci_95"][0], ci1["mean"])
        self.assertGreaterEqual(ci1["ci_95"][1], ci1["mean"])

        delta = paired_bootstrap_delta(a, b, resamples=500, seed=42)
        self.assertGreater(delta["delta"], 0.4)
        self.assertGreater(delta["ci_95"][0], 0.0)
        self.assertLess(delta["p_value"], 0.05)
        self.assertEqual(delta["wins_a"], len(a))
        self.assertEqual(delta["wins_b"], 0)

    def test_lead_k_and_tfidf_salient_span_prefer_product_terms(self) -> None:
        self.assertEqual(lead_k_summary("one two three four five", k=3), "one two three")
        with self.assertRaises(ValueError):
            lead_k_summary("text", k=0)

        corpus = [
            "great product love this coffee everyday",
            "great product good taste coffee morning",
            "good quality tea bags love them",
            "great dog treats healthy snack",
            "torani syrup pump fits bottle dispenses exact amount",
        ]
        idf = CorpusIdfModel.fit(corpus, min_df=1)
        review = "great product really love it . torani syrup pump fits bottle cleanly ."
        span = tfidf_salient_span_summary(review, idf, min_words=4, max_words=6)
        self.assertIn("pump", span.lower())
        self.assertIn("torani", span.lower())

    def test_mmr_semantic_span_uses_encoder_and_salience(self) -> None:
        corpus = ["great product", "torani syrup pump bottle", "dog treats ill"]
        idf = CorpusIdfModel.fit(corpus, min_df=1)
        review = "bought this yesterday . torani syrup pump works neatly on bottles ."

        def fake_encoder(texts: list[str]) -> np.ndarray:
            # Make spans containing "pump" align strongly with the review vector
            vecs = []
            for idx, t in enumerate(texts):
                if idx == 0 or "pump" in t.lower():
                    vecs.append([1.0, 0.0, 0.0])
                else:
                    vecs.append([0.0, 1.0, 0.0])
            return np.array(vecs, dtype=np.float32)

        out = mmr_semantic_span_summary(review, idf, fake_encoder, min_words=4, max_words=6)
        self.assertIn("pump", out.lower())
        self.assertGreaterEqual(len(extract_candidate_spans(review)), 1)

    def test_holdout_disjointness_and_shingle_near_duplicates(self) -> None:
        idx = ShingleNearDuplicateIndex(threshold=0.8, shingle_size=5)
        text = "the torani syrup pump dispenses exact coffee flavor every morning without dripping"
        idx.add(text)
        self.assertTrue(idx.matches(text.upper()))
        self.assertFalse(idx.matches("organic banana gelato arrived completely frozen packed with dry ice"))

        manifest = {
            "excluded_records": [{"row": 1, "review_sha256": "r1", "visible_sha256": "v1"}],
            "splits": {"holdout_v2": [{"row": 2, "review_sha256": "r2", "visible_sha256": "v2"}]},
        }
        assert_holdout_disjoint(manifest)

        manifest["splits"]["holdout_v2"].append({"row": 3, "review_sha256": "r1", "visible_sha256": "v3"})
        with self.assertRaises(ValueError):
            assert_holdout_disjoint(manifest)


if __name__ == "__main__":
    unittest.main()
