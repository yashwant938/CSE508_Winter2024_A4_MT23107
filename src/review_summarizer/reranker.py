"""Entity-guided prompt conditioning and FaithRerank N-best candidate reranking.

Addresses the two core failure mechanisms exposed by the GPT-2 vs. T5-small audit:
1. Generic cliché collapse ("Great product", "Great syrup"): countered at training
   time via Corpus-IDF salient term conditioning (`Entity-T5-small`) and at decoding
   time via explicit product-entity salience rewards.
2. Unsupported / polarity-contradicted claims ("My dog loves them" on an illness
   review): countered at inference time by generating N-best beam hypotheses and
   reranking them with NLI entailment/contradiction, lexical grounding, and polarity
   consistency checks (`FaithRerank`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from review_summarizer.baselines import CorpusIdfModel
from review_summarizer.faithfulness import (
    NliFaithfulnessVerifier,
    entity_salience_retention,
    polarity_conflict_score,
    stemmed_content_grounding,
)
from review_summarizer.metrics import lexical_grounding_stats


def build_vanilla_t5_prompt(visible_review: str) -> str:
    """Standard T5 summarization prompt matching PR #2."""
    return "summarize: " + str(visible_review)


def build_entity_guided_prompt(
    visible_review: str,
    idf_model: CorpusIdfModel,
    top_k: int = 5,
) -> str:
    """Prepend training-fitted corpus-IDF product/attribute terms before the review text."""
    terms = [term for term, _ in idf_model.extract_salient_terms(visible_review, top_k=top_k)]
    term_str = ", ".join(terms) if terms else "none"
    return f"summarize review | key terms: {term_str} | text: {visible_review}"


@dataclass(frozen=True)
class RerankWeights:
    """Hyperparameters governing the FaithRerank scoring objective."""

    name: str = "rerank_balanced"
    alpha_entail: float = 0.30
    beta_salience: float = 0.35
    gamma_contra: float = 0.65
    delta_grounding: float = 0.15
    polarity_penalty: float = 0.30
    cliche_penalty: float = 0.12


@dataclass(frozen=True)
class CandidateScore:
    """Detailed per-candidate breakdown returned by FaithReranker."""

    text: str
    seq_logprob: float
    norm_logprob: float
    nli_entailment: float
    nli_contradiction: float
    entity_salience_recall: float
    stemmed_grounding: float
    polarity_conflict: float
    is_generic_cliche: float
    final_score: float


def _min_max_normalize(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-9:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


class FaithReranker:
    """Reranks N-best beam hypotheses using NLI faithfulness, salience, and grounding."""

    def __init__(
        self,
        idf_model: CorpusIdfModel,
        nli_verifier: NliFaithfulnessVerifier | None = None,
        entity_top_k: int = 5,
    ) -> None:
        self.idf_model = idf_model
        self.nli_verifier = nli_verifier
        self.entity_top_k = entity_top_k

    def score_candidates_batch(
        self,
        visible_reviews: Sequence[str],
        candidate_lists: Sequence[Sequence[tuple[str, float]]],
        weights: RerankWeights,
        nli_batch_size: int = 64,
    ) -> list[list[CandidateScore]]:
        """Score and rank N-best `(candidate_text, sequence_logprob)` lists for a batch."""
        if len(visible_reviews) != len(candidate_lists):
            raise ValueError("visible_reviews and candidate_lists must have equal length")
        if not visible_reviews:
            return []

        # Deduplicate empty/identical candidates per review while preserving best logprob
        cleaned_lists: list[list[tuple[str, float]]] = []
        flat_premises: list[str] = []
        flat_hypotheses: list[str] = []
        slices: list[tuple[int, int]] = []

        for rev, cands in zip(visible_reviews, candidate_lists):
            best_by_key: dict[str, tuple[str, float]] = {}
            for text, lp in cands:
                cleaned = str(text).strip()
                key = cleaned.casefold()
                if key not in best_by_key or lp > best_by_key[key][1]:
                    best_by_key[key] = (cleaned, float(lp))
            unique = list(best_by_key.values())
            if not unique:
                unique = [("", -10.0)]
            start = len(flat_premises)
            for cand_text, _ in unique:
                flat_premises.append(rev)
                flat_hypotheses.append(cand_text)
            slices.append((start, len(flat_premises)))
            cleaned_lists.append(unique)

        if self.nli_verifier is not None and (weights.alpha_entail > 0 or weights.gamma_contra > 0):
            nli_scores = self.nli_verifier.score_pairs(
                flat_premises, flat_hypotheses, batch_size=nli_batch_size
            )
        else:
            nli_scores = [
                {"nli_entailment": 0.0, "nli_neutral": 1.0, "nli_contradiction": 0.0}
                for _ in flat_premises
            ]

        mle_weight = max(0.05, 1.0 - weights.alpha_entail - weights.beta_salience)
        ranked_batch: list[list[CandidateScore]] = []

        for rev, unique, (start, end) in zip(visible_reviews, cleaned_lists, slices):
            norm_lps = _min_max_normalize([lp for _, lp in unique])
            scored_items: list[CandidateScore] = []
            for local_idx, ((cand_text, lp), norm_lp) in enumerate(zip(unique, norm_lps)):
                nli = nli_scores[start + local_idx]
                sal = entity_salience_retention(
                    rev, cand_text, self.idf_model, top_k=self.entity_top_k
                )["entity_salience_recall"]
                ground = stemmed_content_grounding(rev, cand_text)
                _, _, pol_conf = polarity_conflict_score(rev, cand_text)
                cliche = lexical_grounding_stats(cand_text, rev)["is_generic_cliche"]

                if (
                    weights.alpha_entail == 0.0
                    and weights.beta_salience == 0.0
                    and weights.gamma_contra == 0.0
                ):
                    final = float(lp)
                else:
                    final = (
                        mle_weight * norm_lp
                        + weights.alpha_entail * nli["nli_entailment"]
                        + weights.beta_salience * sal
                        + weights.delta_grounding * ground
                        - weights.gamma_contra * nli["nli_contradiction"]
                        - weights.polarity_penalty * pol_conf
                        - weights.cliche_penalty * cliche
                    )
                    if not cand_text:
                        final -= 5.0

                scored_items.append(
                    CandidateScore(
                        text=cand_text,
                        seq_logprob=float(lp),
                        norm_logprob=float(norm_lp),
                        nli_entailment=float(nli["nli_entailment"]),
                        nli_contradiction=float(nli["nli_contradiction"]),
                        entity_salience_recall=float(sal),
                        stemmed_grounding=float(ground),
                        polarity_conflict=float(pol_conf),
                        is_generic_cliche=float(cliche),
                        final_score=float(final),
                    )
                )
            scored_items.sort(key=lambda item: (-item.final_score, -item.seq_logprob))
            ranked_batch.append(scored_items)

        return ranked_batch

    def select_best_batch(
        self,
        visible_reviews: Sequence[str],
        candidate_lists: Sequence[Sequence[tuple[str, float]]],
        weights: RerankWeights,
        nli_batch_size: int = 64,
    ) -> list[str]:
        ranked = self.score_candidates_batch(
            visible_reviews, candidate_lists, weights, nli_batch_size=nli_batch_size
        )
        return [items[0].text for items in ranked]
