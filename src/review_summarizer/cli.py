"""Unified command-line interface for review-summarizer v2.0."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-summarizer",
        description="Faithfulness-aware product review summarization, FaithAudit evaluation, and interactive lab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit-fresh", help="Run Phase A FaithAudit, baselines, and 72-summary calibration on fresh_test.")
    p_audit.add_argument("--root", default=".", help="Repository root directory.")

    p_exp = sub.add_parser("run-research-v2", help="Run Phase B: Holdout v2 split, Entity-T5 training, FaithRerank ablation, and latency benchmark.")
    p_exp.add_argument("--root", default=".", help="Repository root directory.")

    p_score = sub.add_parser("score", help="Score a single (review, summary[, reference]) tuple with FaithAudit.")
    p_score.add_argument("--review", required=True, help="Visible product review text.")
    p_score.add_argument("--summary", required=True, help="Candidate summary title.")
    p_score.add_argument("--reference", default=None, help="Optional reference title for ROUGE/semantic comparison.")
    p_score.add_argument("--neural", action="store_true", help="Enable MiniLM + DeBERTa-v3-small NLI neural scorers.")

    p_plot = sub.add_parser("plot", help="Generate publication-grade PNG figures under docs/figures/.")
    p_plot.add_argument("--root", default=".", help="Repository root directory.")

    p_dash = sub.add_parser("build-dashboard", help="Build offline-portable FaithAudit Explorer 2.0 HTML.")
    p_dash.add_argument("--root", default=".", help="Repository root directory.")

    p_serve = sub.add_parser("serve", help="Start the local FaithAudit REST API and interactive dashboard server.")
    p_serve.add_argument("--root", default=".", help="Repository root directory.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host.")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port.")
    p_serve.add_argument("--neural", action="store_true", help="Preload MiniLM + DeBERTa NLI models for live /api/analyze requests.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit-fresh":
        from review_summarizer.experiments import run_phase_a_fresh_test_audit

        run_phase_a_fresh_test_audit(Path(args.root))
        return 0

    if args.command == "run-research-v2":
        from review_summarizer.experiments import run_phase_b_train_ablate_holdout

        run_phase_b_train_ablate_holdout(Path(args.root))
        return 0

    if args.command == "score":
        from review_summarizer.baselines import CorpusIdfModel
        from review_summarizer.faithfulness import (
            FaithAuditEvaluator,
            NliFaithfulnessVerifier,
        )
        from review_summarizer.baselines import MiniLmBiEncoder

        idf = CorpusIdfModel.fit([args.review], min_df=1)
        encoder = MiniLmBiEncoder() if args.neural else None
        nli = NliFaithfulnessVerifier() if args.neural else None
        evaluator = FaithAuditEvaluator(idf_model=idf, encoder=encoder, nli_verifier=nli)
        refs = [args.reference] if args.reference is not None else None
        result = evaluator.evaluate_batch([args.review], [args.summary], references=refs)[0]
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.command == "plot":
        from review_summarizer.viz import generate_all_figures

        generated = generate_all_figures(Path(args.root))
        for p in generated:
            print(f"Generated figure: {p}")
        return 0

    if args.command == "build-dashboard":
        from review_summarizer.dashboard import build_faith_audit_dashboard

        out_path = build_faith_audit_dashboard(Path(args.root))
        print(f"Built FaithAudit Explorer 2.0: {out_path}")
        return 0

    if args.command == "serve":
        from review_summarizer.server import run_server

        run_server(repo_root=Path(args.root), host=args.host, port=args.port, enable_neural=args.neural)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
