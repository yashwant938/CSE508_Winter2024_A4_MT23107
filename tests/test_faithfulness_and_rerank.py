"""Unit tests for FaithAudit faithfulness signals, calibration, Entity-T5 prompt, and FaithRerank."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_summarizer.baselines import CorpusIdfModel
from review_summarizer.faithfulness import (
    FaithAuditEvaluator,
    calibrate_against_detail_audit,
    entity_salience_retention,
    polarity_conflict_score,
    polarity_score,
    stemmed_content_grounding,
)
from review_summarizer.reranker import (
    FaithReranker,
    RerankWeights,
    build_entity_guided_prompt,
)


class DummyNliVerifier:
    """Deterministic stub NLI verifier for fast offline unit testing."""

    def score_pairs(self, premises: list[str], hypotheses: list[str], batch_size: int = 32) -> list[dict[str, float]]:
        out = []
        for p, h in zip(premises, hypotheses):
            hl = h.lower()
            pl = p.lower()
            if "loves" in hl and "ill" in pl:
                out.append({"nli_entailment": 0.02, "nli_neutral": 0.05, "nli_contradiction": 0.93})
            elif "pump" in hl and "pump" in pl:
                out.append({"nli_entailment": 0.91, "nli_neutral": 0.07, "nli_contradiction": 0.02})
            elif "ill" in hl and "ill" in pl:
                out.append({"nli_entailment": 0.89, "nli_neutral": 0.08, "nli_contradiction": 0.03})
            else:
                out.append({"nli_entailment": 0.25, "nli_neutral": 0.65, "nli_contradiction": 0.10})
        return out


class FaithfulnessAndRerankTests(unittest.TestCase):
    def setUp(self) -> None:
        self.idf = CorpusIdfModel.fit(
            [
                "great coffee product everyday morning taste",
                "good tea flavor delicious snack",
                "torani syrup pump dispenses exact coffee cup amount",
                "happy hips treats made dog extremely ill stopped feeding",
            ],
            min_df=1,
        )

    def test_polarity_negation_and_conflict_catches_dog_treats_hallucination(self) -> None:
        self.assertLess(polarity_score("not good taste terrible stale"), 0.0)
        self.assertGreater(polarity_score("delicious fresh coffee love it"), 0.5)

        review = "many others noted treats made dog extremely ill stopped feeding happy hips"
        src_p, sum_p, conflict = polarity_conflict_score(review, "My dog loves them!")
        self.assertLess(src_p, -0.15)
        self.assertGreater(sum_p, 0.25)
        self.assertGreater(conflict, 0.5)

        _, _, ok_conflict = polarity_conflict_score(review, "Treats made dog ill")
        self.assertEqual(ok_conflict, 0.0)

    def test_entity_salience_and_stemmed_grounding_distinguish_syrup_pump(self) -> None:
        review = "torani syrup pump dispenses the right amount for a coffee cup"
        generic = entity_salience_retention(review, "Great syrup", self.idf, top_k=5)
        specific = entity_salience_retention(review, "Torani syrup pump", self.idf, top_k=5)
        self.assertGreater(specific["entity_salience_recall"], generic["entity_salience_recall"])
        self.assertIn("pump", specific["matched_terms"])
        self.assertAlmostEqual(stemmed_content_grounding(review, "torani pumps"), 1.0)

    def test_entity_guided_prompt_includes_high_idf_terms(self) -> None:
        review = "torani syrup pump dispenses exact amount for coffee cup"
        prompt = build_entity_guided_prompt(review, self.idf, top_k=4)
        self.assertTrue(prompt.startswith("summarize review | key terms:"))
        self.assertIn("pump", prompt)
        self.assertIn("| text: " + review, prompt)

    def test_faith_reranker_overrides_generic_and_contradicted_candidates(self) -> None:
        reranker = FaithReranker(self.idf, nli_verifier=DummyNliVerifier(), entity_top_k=5)
        weights = RerankWeights(
            name="balanced",
            alpha_entail=0.30,
            beta_salience=0.35,
            gamma_contra=0.65,
        )
        reviews = [
            "torani syrup pump dispenses exact amount for coffee cup",
            "happy hips treats made dog extremely ill stopped feeding",
        ]
        # Notice generic/contradicted candidates intentionally have higher MLE logprob (-0.20 vs -0.55)
        candidates = [
            [("Great syrup", -0.20), ("Torani syrup pump", -0.55)],
            [("My dog loves them", -0.15), ("Treats made dog ill", -0.60)],
        ]
        chosen = reranker.select_best_batch(reviews, candidates, weights)
        self.assertEqual(chosen[0], "Torani syrup pump")
        self.assertEqual(chosen[1], "Treats made dog ill")

        # When weights are all zero, pure MLE logprob wins
        mle_only = RerankWeights(name="mle", alpha_entail=0.0, beta_salience=0.0, gamma_contra=0.0)
        chosen_mle = reranker.select_best_batch(reviews, candidates, mle_only)
        self.assertEqual(chosen_mle[0], "Great syrup")
        self.assertEqual(chosen_mle[1], "My dog loves them")

    def test_evaluator_and_calibration_against_audit_schema(self) -> None:
        evaluator = FaithAuditEvaluator(self.idf, encoder=None, nli_verifier=DummyNliVerifier())
        sources = [
            "torani syrup pump dispenses exact amount",
            "happy hips treats made dog extremely ill",
        ]
        preds = ["Torani syrup pump", "My dog loves them"]
        refs = ["SYRUP PUMP", "dangerous product"]
        scored = evaluator.evaluate_batch(sources, preds, references=refs)
        self.assertGreater(scored[0]["faith_audit_score"], scored[1]["faith_audit_score"])
        self.assertGreater(scored[1]["hallucination_risk"], scored[0]["hallucination_risk"])

        fake_audit = {
            "reviews": [
                {
                    "source_row": 1,
                    "system": "m1",
                    "facts_preserved": [True, True],
                    "claims": [{"verdict": "supported"}],
                },
                {
                    "source_row": 2,
                    "system": "m1",
                    "facts_preserved": [False, False],
                    "claims": [{"verdict": "contradicted"}],
                },
            ]
        }
        lookup = {("m1", 1): scored[0], ("m1", 2): scored[1]}
        cal = calibrate_against_detail_audit(fake_audit, lookup)
        self.assertAlmostEqual(cal["error_detection_all_72"]["hallucination_risk"]["roc_auc"], 1.0)
        self.assertAlmostEqual(cal["error_detection_all_72"]["nli_contradiction"]["roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
