"""Faithfulness-aware product review summarization and automated audit toolkit.

This package extends the verified reproducible GPT-2 vs. T5-small comparison with:
- Unified multi-metric evaluation (ROUGE-1/2/L, lexical grounding, bootstrap CIs, permutation tests)
- Length-controlled extractive and semantic baselines (Lead-K, TF-IDF Salient Span, MMR-MiniLM)
- FaithAudit: automated multi-signal faithfulness, entity-retention, polarity, semantic, and NLI diagnostics
- Entity-Guided T5-small conditioning and FaithRerank N-best decoding
- Visual diagnostics, offline FaithAudit Explorer 2.0, CLI, and lightweight REST server
"""
from __future__ import annotations

__version__ = "2.0.0"

__all__ = ["__version__"]
