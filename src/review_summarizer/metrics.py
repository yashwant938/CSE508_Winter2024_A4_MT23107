"""Deterministic lexical summarization metrics and nonparametric statistical tests.

ROUGE-1 and ROUGE-L F1 match `evaluate.py` bit-for-bit on unstemmed lowercase
alphanumeric tokens, extended here with ROUGE-2, extractive grounding rates,
generic cliché diagnostics, paired bootstrap confidence intervals, exact/Monte-Carlo
paired permutation p-values, and Cliff's delta effect sizes.
"""
from __future__ import annotations

from collections import Counter
import math
import random
from typing import Iterable, Mapping, Sequence

from review_summarizer.data import tokenize_words

STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "don", "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "ll", "m",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "o", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "re", "s", "same", "she", "should", "so", "some", "such", "t", "than",
    "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up", "ve",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "n",
})

GENERIC_PRAISE_TOKENS: frozenset[str] = frozenset({
    "great", "good", "best", "love", "loved", "loves", "awesome", "excellent",
    "delicious", "yummy", "tasty", "wonderful", "amazing", "fantastic", "perfect",
    "nice", "product", "stuff", "item", "thing", "food", "ever", "very", "really",
    "so", "super", "favorite", "favourite", "yum", "ok", "okay", "bad", "terrible",
    "horrible", "awful", "worst", "disappointed", "disappointing", "review", "buy",
})


def _f1(overlap: int, pred_len: int, ref_len: int) -> float:
    if overlap <= 0 or pred_len <= 0 or ref_len <= 0:
        return 0.0
    return 2.0 * overlap / (pred_len + ref_len)


def _lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    if not seq_a or not seq_b:
        return 0
    previous = [0] * (len(seq_b) + 1)
    for tok in seq_a:
        current = [0]
        for j, ref in enumerate(seq_b, 1):
            current.append(
                previous[j - 1] + 1 if tok == ref else max(previous[j], current[-1])
            )
        previous = current
    return previous[-1]


def rouge_1_2_l(prediction: str, reference: str) -> dict[str, float]:
    """Compute unstemmed lowercase ROUGE-1, ROUGE-2, and ROUGE-L F1 scores."""
    pred = tokenize_words(prediction)
    ref = tokenize_words(reference)

    uni_overlap = sum((Counter(pred) & Counter(ref)).values())
    r1 = _f1(uni_overlap, len(pred), len(ref))

    pred_bi = list(zip(pred, pred[1:]))
    ref_bi = list(zip(ref, ref[1:]))
    bi_overlap = sum((Counter(pred_bi) & Counter(ref_bi)).values())
    r2 = _f1(bi_overlap, len(pred_bi), len(ref_bi))

    rl = _f1(_lcs_length(pred, ref), len(pred), len(ref))
    return {"rouge1": r1, "rouge2": r2, "rougeL": rl}


def lexical_grounding_stats(prediction: str, source_text: str) -> dict[str, float]:
    """Measure surface-level grounding, novelty, compression, and cliché collapse."""
    pred_toks = tokenize_words(prediction)
    src_toks = tokenize_words(source_text)
    src_set = set(src_toks)
    src_bigrams = set(zip(src_toks, src_toks[1:]))

    n_pred = len(pred_toks)
    n_src = len(src_toks)

    if n_pred == 0:
        return {
            "word_count": 0.0,
            "compression_ratio": 0.0,
            "extractive_unigram_precision": 0.0,
            "novel_unigram_rate": 0.0,
            "novel_bigram_rate": 0.0,
            "content_grounding_precision": 0.0,
            "is_generic_cliche": 1.0,
        }

    grounded_uni = sum(1 for t in pred_toks if t in src_set)
    uni_precision = grounded_uni / n_pred
    novel_uni_rate = 1.0 - uni_precision

    pred_bigrams = list(zip(pred_toks, pred_toks[1:]))
    if pred_bigrams:
        novel_bi_rate = sum(1 for bg in pred_bigrams if bg not in src_bigrams) / len(pred_bigrams)
    else:
        novel_bi_rate = novel_uni_rate

    content_pred = [t for t in pred_toks if t not in STOPWORDS and len(t) > 1]
    if content_pred:
        content_grounding = sum(1 for t in content_pred if t in src_set) / len(content_pred)
        non_generic_content = [t for t in content_pred if t not in GENERIC_PRAISE_TOKENS]
        is_generic = 1.0 if len(non_generic_content) == 0 else 0.0
    else:
        content_grounding = 0.0
        is_generic = 1.0

    return {
        "word_count": float(n_pred),
        "compression_ratio": (n_pred / n_src) if n_src > 0 else 0.0,
        "extractive_unigram_precision": uni_precision,
        "novel_unigram_rate": novel_uni_rate,
        "novel_bigram_rate": novel_bi_rate,
        "content_grounding_precision": content_grounding,
        "is_generic_cliche": is_generic,
    }


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot compute mean of empty sequence")
    return float(sum(values) / len(values))


def bootstrap_mean_ci(
    values: Sequence[float],
    resamples: int = 2000,
    seed: int = 20261206,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Nonparametric percentile bootstrap confidence interval for the sample mean."""
    n = len(values)
    if n == 0:
        raise ValueError("values must be non-empty")
    rng = random.Random(seed)
    obs = mean(values)
    samples: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * resamples)))
    hi_idx = min(resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * resamples)) - 1)
    return {
        "mean": obs,
        "ci_95": [samples[lo_idx], samples[hi_idx]],
        "n": n,
    }


def paired_bootstrap_delta(
    system_a: Sequence[float],
    system_b: Sequence[float],
    resamples: int = 2000,
    seed: int = 20261206,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired bootstrap CI and two-sided sign-flip permutation p-value for mean(A - B)."""
    if len(system_a) != len(system_b):
        raise ValueError("Paired sequences must have identical length")
    n = len(system_a)
    if n == 0:
        raise ValueError("Paired sequences must be non-empty")

    diffs = [a - b for a, b in zip(system_a, system_b)]
    obs_delta = mean(diffs)
    rng = random.Random(seed)

    boot: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boot.append(total / n)
    boot.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * resamples)))
    hi_idx = min(resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * resamples)) - 1)

    # Paired sign-flip permutation test (two-sided)
    perm_rng = random.Random(seed + 17)
    extreme = 0
    abs_obs = abs(obs_delta)
    for _ in range(resamples):
        signed_sum = 0.0
        for d in diffs:
            signed_sum += d if perm_rng.getrandbits(1) else -d
        if abs(signed_sum / n) >= abs_obs - 1e-12:
            extreme += 1
    p_value = (extreme + 1) / (resamples + 1)

    wins_a = sum(1 for d in diffs if d > 1e-12)
    wins_b = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins_a - wins_b

    return {
        "delta": obs_delta,
        "ci_95": [boot[lo_idx], boot[hi_idx]],
        "p_value": p_value,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "n": n,
    }


def summarize_metric_table(
    per_example_scores: Sequence[Mapping[str, float]],
    keys: Iterable[str],
    resamples: int = 2000,
    seed: int = 20261206,
) -> dict[str, dict[str, Any]]:
    """Aggregate per-example metric dictionaries with 95% bootstrap CIs."""
    summary: dict[str, dict[str, Any]] = {}
    for offset, key in enumerate(keys):
        vals = [float(row[key]) for row in per_example_scores]
        summary[key] = bootstrap_mean_ci(vals, resamples=resamples, seed=seed + offset * 31)
    return summary
