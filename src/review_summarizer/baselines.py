"""Length-controlled extractive and semantic baselines for product review summarization.

Resolves the output-length confound identified in the T5 vs. GPT-2 comparison
(where Lead-16 averaged 13.55 words vs. ~2.85 words for fine-tuned models) by
adding:
1. Lead-K (K=4, 8, 16) deterministic prefix extractors
2. Corpus TF-IDF Salient Span Extractor (fitted strictly on training reviews)
3. MMR-MiniLM Semantic Phrase Extractor (using local bi-encoder cosine relevance)
"""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Callable, Sequence

import numpy as np

from review_summarizer.data import tokenize_words
from review_summarizer.metrics import GENERIC_PRAISE_TOKENS, STOPWORDS


def lead_k_summary(review_text: str, k: int = 16) -> str:
    """Return the first k whitespace-delimited words of the review."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    tokens = str(review_text).split()
    return " ".join(tokens[:k])


def _clean_span_tokens(raw_tokens: Sequence[str]) -> list[str]:
    """Strip isolated punctuation tokens from preprocessed review spans."""
    cleaned: list[str] = []
    for tok in raw_tokens:
        stripped = tok.strip(".,!?;:\"'()[]{}")
        if stripped and re.search(r"[a-zA-Z0-9]", stripped):
            cleaned.append(stripped)
    return cleaned


class CorpusIdfModel:
    """Lightweight smoothed IDF vocabulary fitted strictly on training reviews."""

    def __init__(self, idf: dict[str, float], default_idf: float, doc_count: int) -> None:
        self.idf = idf
        self.default_idf = default_idf
        self.doc_count = doc_count

    @classmethod
    def fit(cls, train_texts: Sequence[str], min_df: int = 2) -> "CorpusIdfModel":
        if not train_texts:
            raise ValueError("train_texts must be non-empty")
        df: Counter[str] = Counter()
        for text in train_texts:
            unique_terms = {
                t for t in tokenize_words(text)
                if len(t) > 1 and t not in STOPWORDS and not t.isdigit()
            }
            df.update(unique_terms)
        n_docs = len(train_texts)
        idf = {
            term: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0
            for term, count in df.items()
            if count >= min_df
        }
        default_idf = math.log((n_docs + 1.0) / 1.0) + 1.0
        return cls(idf=idf, default_idf=default_idf, doc_count=n_docs)

    def weight(self, token: str) -> float:
        tok = token.lower()
        if len(tok) <= 1 or tok in STOPWORDS or tok.isdigit():
            return 0.0
        base = self.idf.get(tok, self.default_idf)
        if tok in GENERIC_PRAISE_TOKENS:
            return base * 0.35
        return base

    def extract_salient_terms(
        self,
        review_text: str,
        top_k: int = 5,
        prefer_early: bool = True,
    ) -> list[tuple[str, float]]:
        """Extract top-k salient product/attribute tokens from a single review."""
        toks = tokenize_words(review_text)
        if not toks:
            return []
        tf = Counter(toks)
        first_pos: dict[str, int] = {}
        for idx, t in enumerate(toks):
            if t not in first_pos:
                first_pos[t] = idx

        scored: list[tuple[str, float]] = []
        n_toks = max(len(toks), 1)
        for term, count in tf.items():
            w = self.weight(term)
            if w <= 0.0:
                continue
            tf_factor = 1.0 + math.log(count)
            pos_bonus = (1.18 - 0.18 * (first_pos[term] / n_toks)) if prefer_early else 1.0
            scored.append((term, w * tf_factor * pos_bonus))

        scored.sort(key=lambda pair: (-pair[1], first_pos.get(pair[0], 0), pair[0]))
        return scored[:top_k]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_count": self.doc_count,
            "default_idf": self.default_idf,
            "vocab_size": len(self.idf),
        }


def extract_candidate_spans(
    review_text: str,
    min_words: int = 4,
    max_words: int = 7,
    stride: int = 1,
    max_candidates: int = 48,
) -> list[str]:
    """Generate clean contiguous word spans bounded by sentence/clause breaks."""
    clauses = re.split(r"[.!?\n;]+", str(review_text))
    spans: list[str] = []
    seen: set[str] = set()

    for clause in clauses:
        toks = _clean_span_tokens(clause.split())
        if not toks:
            continue
        if len(toks) <= max_words:
            cand = " ".join(toks)
            key = cand.lower()
            if key not in seen:
                seen.add(key)
                spans.append(cand)
            continue
        for window in (min_words, min(max_words, min_words + 2), max_words):
            if window > len(toks):
                continue
            for start in range(0, len(toks) - window + 1, stride):
                cand = " ".join(toks[start : start + window])
                key = cand.lower()
                if key not in seen:
                    seen.add(key)
                    spans.append(cand)
                if len(spans) >= max_candidates:
                    return spans

    if not spans:
        fallback = _clean_span_tokens(str(review_text).split())[:max_words]
        if fallback:
            spans.append(" ".join(fallback))
    return spans[:max_candidates]


def tfidf_salient_span_summary(
    review_text: str,
    idf_model: CorpusIdfModel,
    min_words: int = 4,
    max_words: int = 6,
) -> str:
    """Select the highest-IDF contiguous short span directly from the review."""
    candidates = extract_candidate_spans(
        review_text, min_words=min_words, max_words=max_words, stride=1, max_candidates=60
    )
    if not candidates:
        return lead_k_summary(review_text, k=max_words)

    review_toks = tokenize_words(review_text)
    review_len = max(len(review_toks), 1)
    best_span = candidates[0]
    best_score = -1.0

    for rank, span in enumerate(candidates):
        toks = tokenize_words(span)
        if not toks:
            continue
        unique_toks = list(dict.fromkeys(toks))
        idf_sum = sum(idf_model.weight(t) for t in unique_toks)
        # Normalize slightly sub-linearly so 5-6 word information-rich spans beat 1-word fragments
        length_norm = math.sqrt(len(toks))
        early_bonus = 1.0 + 0.12 * max(0.0, 1.0 - (rank / max(len(candidates), 1)))
        # Penalize spans that contain zero non-generic content words
        specific_count = sum(
            1 for t in unique_toks
            if len(t) > 1 and t not in STOPWORDS and t not in GENERIC_PRAISE_TOKENS
        )
        specificity_mult = 1.0 if specific_count > 0 else 0.4
        score = (idf_sum / length_norm) * early_bonus * specificity_mult
        if score > best_score:
            best_score = score
            best_span = span

    return best_span


class MiniLmBiEncoder:
    """Pure-Transformers L2-normalized mean-pooling wrapper for all-MiniLM-L6-v2."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        self.model.to(self.device)
        self.model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 64, max_length: int = 256) -> np.ndarray:
        import torch

        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        all_vecs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = [str(t) if str(t).strip() else "." for t in texts[start : start + batch_size]]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**encoded)
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_vecs.append(normed.cpu().numpy().astype(np.float32))
        return np.vstack(all_vecs)


def mmr_semantic_span_summary(
    review_text: str,
    idf_model: CorpusIdfModel,
    encoder: MiniLmBiEncoder | Callable[[Sequence[str]], np.ndarray],
    min_words: int = 4,
    max_words: int = 7,
    idf_blend: float = 0.30,
) -> str:
    """Select the review span maximizing dense semantic relevance + IDF salience."""
    candidates = extract_candidate_spans(
        review_text, min_words=min_words, max_words=max_words, stride=1, max_candidates=32
    )
    if not candidates:
        return lead_k_summary(review_text, k=max_words)

    encode_fn = encoder.encode if hasattr(encoder, "encode") else encoder
    vecs = encode_fn([review_text, *candidates])
    doc_vec = vecs[0]
    cand_vecs = vecs[1:]
    sims = cand_vecs @ doc_vec

    # Compute normalized IDF salience per candidate
    raw_salience: list[float] = []
    for span in candidates:
        toks = list(dict.fromkeys(tokenize_words(span)))
        sal = sum(idf_model.weight(t) for t in toks) / max(math.sqrt(len(toks)), 1.0)
        raw_salience.append(sal)
    max_sal = max(raw_salience) if raw_salience else 1.0
    norm_sal = [s / max_sal if max_sal > 0 else 0.0 for s in raw_salience]

    best_idx = 0
    best_score = -1e9
    for idx, (sim, sal) in enumerate(zip(sims.tolist(), norm_sal)):
        combined = (1.0 - idf_blend) * float(sim) + idf_blend * sal
        if combined > best_score:
            best_score = combined
            best_idx = idx
    return candidates[best_idx]
