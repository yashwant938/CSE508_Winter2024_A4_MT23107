"""FaithAudit: Multi-signal automated faithfulness, entity-retention, and calibration engine.

Measures five complementary dimensions that unstemmed ROUGE misses:
1. Salient Product/Attribute Retention (corpus-IDF weighted recall against visible review)
2. Source Content Grounding Precision (lexical + morphological alignment to visible source)
3. Negation-Aware Sentiment Polarity Consistency (catches polarity-flip hallucinations)
4. Dense Semantic Alignment (all-MiniLM-L6-v2 cosine similarity to source and reference)
5. Natural Language Inference Verification (cross-encoder entailment & contradiction probabilities)

Also provides direct empirical calibration against the 72 claim-audited system outputs
in `results/t5-comparison/detail_audit.json` (ROC-AUC and Spearman rank correlation).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from review_summarizer.baselines import CorpusIdfModel, MiniLmBiEncoder
from review_summarizer.data import tokenize_words
from review_summarizer.metrics import (
    STOPWORDS,
    lexical_grounding_stats,
    rouge_1_2_l,
)

POSITIVE_LEXICON: frozenset[str] = frozenset({
    "great", "good", "best", "love", "loved", "loves", "loving", "awesome",
    "excellent", "delicious", "yummy", "yum", "tasty", "wonderful", "amazing",
    "fantastic", "perfect", "favorite", "favourite", "happy", "glad", "enjoy",
    "enjoyed", "enjoys", "nice", "fresh", "rich", "smooth", "recommend",
    "recommended", "heavenly", "pleased", "satisfied", "worth", "works", "worked",
    "super", "terrific", "outstanding", "marvelous", "quality", "convenient",
    "affordable", "healthy", "sweet", "flavorful", "moist", "chewy", "crispy",
})

NEGATIVE_LEXICON: frozenset[str] = frozenset({
    "bad", "worst", "terrible", "horrible", "awful", "disappointed",
    "disappointing", "disappointment", "hate", "hated", "hates", "sick", "ill",
    "dangerous", "poison", "toxic", "broken", "crushed", "stale", "expired",
    "rancid", "mold", "moldy", "rotten", "gross", "disgusting", "nasty",
    "bitter", "acidic", "burns", "bland", "dry", "grainy", "hard", "weak",
    "watery", "synthetic", "chemical", "overpriced", "expensive", "waste",
    "refund", "return", "returned", "poor", "unnecessary", "unecessary",
    "avoid", "beware", "never", "stopped", "refused", "wouldnt", "doesnt",
    "dont", "cant", "warning", "fail", "failed", "ruined", "wrong", "problem",
    "issues", "complaint", "higher", "less", "lacks", "missing", "trash", "yuck",
})

NEGATION_CUES: frozenset[str] = frozenset({
    "not", "no", "never", "neither", "nor", "without", "cannot", "cant",
    "dont", "doesnt", "didnt", "wont", "wouldnt", "couldnt", "shouldnt",
    "isnt", "arent", "wasnt", "werent", "hardly", "barely", "n",
})


def _light_stem(token: str) -> str:
    """Minimal conservative inflection normalizer (plurals / -ed / -ing) for recall matching."""
    t = token.lower()
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("es") and len(t) > 4 and t[-3] in ("s", "x", "z", "h"):
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    if t.endswith("ed") and len(t) > 5:
        return t[:-2]
    if t.endswith("ing") and len(t) > 6:
        return t[:-3]
    return t


def polarity_score(text: str) -> float:
    """Compute a negation-aware lexicon polarity score in [-1.0, +1.0]."""
    tokens = tokenize_words(text)
    if not tokens:
        return 0.0
    pos = 0.0
    neg = 0.0
    for idx, tok in enumerate(tokens):
        window_start = max(0, idx - 2)
        negated = any(t in NEGATION_CUES for t in tokens[window_start:idx])
        if tok in POSITIVE_LEXICON:
            if negated:
                neg += 1.0
            else:
                pos += 1.0
        elif tok in NEGATIVE_LEXICON:
            if negated:
                pos += 0.5
            else:
                neg += 1.0
    total = pos + neg
    if total == 0.0:
        return 0.0
    return float((pos - neg) / total)


def polarity_conflict_score(source_text: str, summary_text: str) -> tuple[float, float, float]:
    """Return (review_polarity, summary_polarity, conflict_score in [0, 1]).

    Flags high conflict when the summary expresses clear positive sentiment while
    the visible review is clearly negative (or vice versa).
    """
    src_pol = polarity_score(source_text)
    sum_pol = polarity_score(summary_text)
    if (src_pol <= -0.15 and sum_pol >= 0.25) or (src_pol >= 0.25 and sum_pol <= -0.15):
        conflict = min(1.0, abs(src_pol - sum_pol) / 1.5)
    else:
        conflict = 0.0
    return src_pol, sum_pol, float(conflict)


def entity_salience_retention(
    source_text: str,
    summary_text: str,
    idf_model: CorpusIdfModel,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute IDF-weighted recall of the review's top-k salient product/attribute terms."""
    salient = idf_model.extract_salient_terms(source_text, top_k=top_k, prefer_early=True)
    if not salient:
        return {
            "entity_salience_recall": 0.0,
            "salient_terms_matched": 0,
            "salient_terms_total": 0,
            "salient_terms": [],
            "matched_terms": [],
        }

    sum_toks = tokenize_words(summary_text)
    sum_exact = set(sum_toks)
    sum_stems = {_light_stem(t) for t in sum_toks}

    total_w = sum(w for _, w in salient)
    matched_w = 0.0
    matched_terms: list[str] = []
    for term, weight in salient:
        if term in sum_exact or _light_stem(term) in sum_stems:
            matched_w += weight
            matched_terms.append(term)

    recall = (matched_w / total_w) if total_w > 0.0 else 0.0
    return {
        "entity_salience_recall": float(recall),
        "salient_terms_matched": len(matched_terms),
        "salient_terms_total": len(salient),
        "salient_terms": [t for t, _ in salient],
        "matched_terms": matched_terms,
    }


def stemmed_content_grounding(source_text: str, summary_text: str) -> float:
    """Fraction of summary content tokens supported in source_text (exact or light stem)."""
    sum_content = [t for t in tokenize_words(summary_text) if t not in STOPWORDS and len(t) > 1]
    if not sum_content:
        return 0.0
    src_toks = tokenize_words(source_text)
    src_exact = set(src_toks)
    src_stems = {_light_stem(t) for t in src_toks}
    hits = sum(1 for t in sum_content if t in src_exact or _light_stem(t) in src_stems)
    return float(hits / len(sum_content))


class NliFaithfulnessVerifier:
    """Cross-encoder NLI verifier estimating P(entailment, neutral, contradiction | source, summary)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model.to(self.device)
        self.model.eval()

        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.idx_contradiction = self._find_label_index(id2label, "contradict")
        self.idx_entailment = self._find_label_index(id2label, "entail")
        self.idx_neutral = self._find_label_index(id2label, "neutral")

    @staticmethod
    def _find_label_index(id2label: Mapping[int, str], substring: str) -> int:
        for idx, name in id2label.items():
            if substring in name:
                return idx
        raise ValueError(f"Could not locate '{substring}' in model id2label={id2label}")

    def score_pairs(
        self,
        premises: Sequence[str],
        hypotheses: Sequence[str],
        batch_size: int = 32,
        max_length: int = 384,
    ) -> list[dict[str, float]]:
        import torch

        if len(premises) != len(hypotheses):
            raise ValueError("premises and hypotheses must have identical length")
        if not premises:
            return []

        outputs: list[dict[str, float]] = []
        with torch.no_grad():
            for start in range(0, len(premises), batch_size):
                p_batch = [str(p) if str(p).strip() else "." for p in premises[start : start + batch_size]]
                h_batch = [str(h) if str(h).strip() else "." for h in hypotheses[start : start + batch_size]]
                encoded = self.tokenizer(
                    p_batch,
                    h_batch,
                    padding=True,
                    truncation="only_first",
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for row in probs:
                    outputs.append(
                        {
                            "nli_entailment": float(row[self.idx_entailment]),
                            "nli_neutral": float(row[self.idx_neutral]),
                            "nli_contradiction": float(row[self.idx_contradiction]),
                        }
                    )
        return outputs


@dataclass
class FaithAuditEvaluator:
    """Unified multi-signal evaluator combining lexical, salience, polarity, semantic, and NLI signals."""

    idf_model: CorpusIdfModel
    encoder: MiniLmBiEncoder | None = None
    nli_verifier: NliFaithfulnessVerifier | None = None
    entity_top_k: int = 5

    def evaluate_batch(
        self,
        sources: Sequence[str],
        predictions: Sequence[str],
        references: Sequence[str] | None = None,
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        """Evaluate a batch of (source, prediction[, reference]) triples."""
        n = len(sources)
        if len(predictions) != n:
            raise ValueError("sources and predictions must have identical length")
        if references is not None and len(references) != n:
            raise ValueError("references must match sources length when provided")
        if n == 0:
            return []

        # Optional neural semantic embeddings (batched for speed)
        sem_src: list[float] | None = None
        sem_ref: list[float] | None = None
        if self.encoder is not None:
            src_vecs = self.encoder.encode(sources, batch_size=batch_size * 2)
            pred_vecs = self.encoder.encode(predictions, batch_size=batch_size * 2)
            sem_src = np.sum(src_vecs * pred_vecs, axis=1).tolist()
            if references is not None:
                ref_vecs = self.encoder.encode(references, batch_size=batch_size * 2)
                sem_ref = np.sum(ref_vecs * pred_vecs, axis=1).tolist()

        # Optional neural NLI faithfulness verification
        nli_rows: list[dict[str, float]] | None = None
        if self.nli_verifier is not None:
            nli_rows = self.nli_verifier.score_pairs(sources, predictions, batch_size=batch_size)

        results: list[dict[str, Any]] = []
        for idx in range(n):
            src = str(sources[idx])
            pred = str(predictions[idx])
            lex = lexical_grounding_stats(pred, src)
            stem_ground = stemmed_content_grounding(src, pred)
            sal = entity_salience_retention(src, pred, self.idf_model, top_k=self.entity_top_k)
            src_pol, pred_pol, pol_conflict = polarity_conflict_score(src, pred)

            row: dict[str, Any] = {
                **lex,
                "stemmed_content_grounding": stem_ground,
                "entity_salience_recall": sal["entity_salience_recall"],
                "salient_terms_matched": sal["salient_terms_matched"],
                "salient_terms_total": sal["salient_terms_total"],
                "salient_terms": sal["salient_terms"],
                "matched_terms": sal["matched_terms"],
                "polarity_review": src_pol,
                "polarity_summary": pred_pol,
                "polarity_conflict": pol_conflict,
                "polarity_consistent": 1.0 - pol_conflict,
            }

            if references is not None:
                ref = str(references[idx])
                row.update(rouge_1_2_l(pred, ref))

            if sem_src is not None:
                row["semantic_source_sim"] = float(max(-1.0, min(1.0, sem_src[idx])))
            if sem_ref is not None:
                row["semantic_ref_sim"] = float(max(-1.0, min(1.0, sem_ref[idx])))

            if nli_rows is not None:
                ent = nli_rows[idx]["nli_entailment"]
                neu = nli_rows[idx]["nli_neutral"]
                con = nli_rows[idx]["nli_contradiction"]
                row["nli_entailment"] = ent
                row["nli_neutral"] = neu
                row["nli_contradiction"] = con
                row["nli_supported_flag"] = 1.0 if (ent >= 0.50 and con < 0.30) else 0.0
                row["nli_contradicted_flag"] = 1.0 if con >= 0.50 else 0.0

                # Interpretable composite FaithAudit score in [0, 1]
                # Balances factual support (entailment & non-contradiction) with product detail coverage.
                support_part = max(0.0, ent - 0.75 * con)
                sal_part = sal["entity_salience_recall"]
                sem_part = max(0.0, row.get("semantic_source_sim", stem_ground))
                row["faith_audit_score"] = float(
                    max(
                        0.0,
                        min(
                            1.0,
                            0.40 * support_part
                            + 0.25 * sal_part
                            + 0.20 * stem_ground
                            + 0.15 * sem_part
                            - 0.25 * pol_conflict,
                        ),
                    )
                )
                row["hallucination_risk"] = float(
                    max(
                        0.0,
                        min(
                            1.0,
                            0.55 * con
                            + 0.25 * (1.0 - stem_ground)
                            + 0.20 * pol_conflict,
                        ),
                    )
                )
            else:
                row["faith_audit_score"] = float(
                    max(
                        0.0,
                        min(
                            1.0,
                            0.45 * stem_ground
                            + 0.40 * sal["entity_salience_recall"]
                            + 0.15 * (1.0 - lex["is_generic_cliche"])
                            - 0.30 * pol_conflict,
                        ),
                    )
                )
                row["hallucination_risk"] = float(
                    max(0.0, min(1.0, 0.65 * (1.0 - stem_ground) + 0.35 * pol_conflict))
                )

            results.append(row)
        return results


def calibrate_against_detail_audit(
    audit_payload: Mapping[str, Any],
    scored_by_system_and_row: Mapping[tuple[str, int], Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate automated FaithAudit metrics against the 72 annotated review summaries.

    Computes:
    - Binary detection ROC-AUC & PR-AUC for identifying summaries with >= 1 unsupported
      or contradicted claim (the failure mode ROUGE fails to detect).
    - Spearman rank correlation (rho, p-value) with preserved preselected product facts
      (0, 1, or 2 facts preserved).
    """
    records: list[dict[str, Any]] = []
    for item in audit_payload["reviews"]:
        key = (str(item["system"]), int(item["source_row"]))
        if key not in scored_by_system_and_row:
            raise KeyError(f"Missing automated FaithAudit metrics for {key}")
        metrics = scored_by_system_and_row[key]
        claims = item["claims"]
        has_error = int(any(c["verdict"] in ("unsupported", "contradicted") for c in claims))
        facts_preserved = int(sum(1 for flag in item["facts_preserved"] if flag))
        records.append(
            {
                "system": item["system"],
                "source_row": int(item["source_row"]),
                "has_error": has_error,
                "facts_preserved": facts_preserved,
                "metrics": metrics,
            }
        )

    y_error = np.array([r["has_error"] for r in records], dtype=np.int32)
    y_facts = np.array([r["facts_preserved"] for r in records], dtype=np.float64)

    # Candidate risk predictors (higher -> more likely unsupported/contradicted)
    error_signals: dict[str, list[float]] = {
        "rougeL_inverted": [1.0 - float(r["metrics"].get("rougeL", 0.0)) for r in records],
        "content_ungrounded_rate": [1.0 - float(r["metrics"]["stemmed_content_grounding"]) for r in records],
        "polarity_conflict": [float(r["metrics"]["polarity_conflict"]) for r in records],
        "hallucination_risk": [float(r["metrics"]["hallucination_risk"]) for r in records],
    }
    if "nli_contradiction" in records[0]["metrics"]:
        error_signals["nli_contradiction"] = [float(r["metrics"]["nli_contradiction"]) for r in records]
        error_signals["nli_non_entailment"] = [1.0 - float(r["metrics"]["nli_entailment"]) for r in records]
    if "semantic_source_sim" in records[0]["metrics"]:
        error_signals["semantic_source_dissim"] = [1.0 - float(r["metrics"]["semantic_source_sim"]) for r in records]

    error_detection: dict[str, dict[str, float]] = {}
    for name, scores in error_signals.items():
        arr = np.array(scores, dtype=np.float64)
        roc = float(roc_auc_score(y_error, arr))
        pr = float(average_precision_score(y_error, arr))
        error_detection[name] = {"roc_auc": roc, "pr_auc": pr}

    # Candidate detail-preservation predictors (higher -> more preselected facts preserved)
    fact_signals = [
        "rouge1",
        "rougeL",
        "word_count",
        "entity_salience_recall",
        "stemmed_content_grounding",
        "faith_audit_score",
    ]
    if "semantic_source_sim" in records[0]["metrics"]:
        fact_signals.extend(["semantic_source_sim", "semantic_ref_sim"])
    if "nli_entailment" in records[0]["metrics"]:
        fact_signals.append("nli_entailment")

    fact_correlation: dict[str, dict[str, float]] = {}
    for name in fact_signals:
        vals = np.array([float(r["metrics"].get(name, 0.0)) for r in records], dtype=np.float64)
        if np.std(vals) < 1e-12:
            rho, pval = 0.0, 1.0
        else:
            res = spearmanr(vals, y_facts)
            rho = float(res.statistic) if not np.isnan(res.statistic) else 0.0
            pval = float(res.pvalue) if not np.isnan(res.pvalue) else 1.0
        fact_correlation[name] = {"spearman_rho": rho, "p_value": pval}

    # Also compute error detection restricted to the 48 generative outputs (GPT-2 + T5),
    # isolating model hallucination detection without Lead-16 trivially having 0 errors.
    gen_records = [r for r in records if r["system"] != "lead_16_words"]
    gen_y = np.array([r["has_error"] for r in gen_records], dtype=np.int32)
    generative_only_detection: dict[str, dict[str, float]] = {}
    if len(set(gen_y.tolist())) == 2:
        for name in error_signals:
            gen_vals = np.array(
                [
                    error_signals[name][i]
                    for i, r in enumerate(records)
                    if r["system"] != "lead_16_words"
                ],
                dtype=np.float64,
            )
            generative_only_detection[name] = {
                "roc_auc": float(roc_auc_score(gen_y, gen_vals)),
                "pr_auc": float(average_precision_score(gen_y, gen_vals)),
            }

    return {
        "total_audited_outputs": len(records),
        "positive_error_outputs": int(y_error.sum()),
        "generative_audited_outputs": len(gen_records),
        "generative_error_outputs": int(gen_y.sum()),
        "error_detection_all_72": error_detection,
        "error_detection_generative_48": generative_only_detection,
        "fact_preservation_spearman": fact_correlation,
    }
