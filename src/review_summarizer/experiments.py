"""Reproducible end-to-end research pipeline (Phase A: FaithAudit & Baselines, Phase B: Entity-T5 + FaithRerank + Holdout v2)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import platform
import time
from typing import Any, Sequence

import torch
from transformers import AutoTokenizer

from review_summarizer.baselines import (
    CorpusIdfModel,
    MiniLmBiEncoder,
    lead_k_summary,
    mmr_semantic_span_summary,
    tfidf_salient_span_summary,
)
from review_summarizer.data import (
    ReviewRecord,
    assert_holdout_disjoint,
    build_holdout_v2_manifest,
    iter_fresh_test_examples,
    load_split_records,
    load_verified_dataset,
    read_json,
    sha256_file,
    write_json,
)
from review_summarizer.faithfulness import (
    FaithAuditEvaluator,
    NliFaithfulnessVerifier,
    calibrate_against_detail_audit,
)
from review_summarizer.metrics import paired_bootstrap_delta, summarize_metric_table
from review_summarizer.modeling import (
    TrainingConfig,
    benchmark_inference_latency,
    generate_nbest_candidates,
    train_seq2seq_model,
)
from review_summarizer.reranker import (
    FaithReranker,
    RerankWeights,
    build_entity_guided_prompt,
    build_vanilla_t5_prompt,
)

PRIMARY_METRIC_KEYS: tuple[str, ...] = (
    "rouge1",
    "rouge2",
    "rougeL",
    "word_count",
    "compression_ratio",
    "extractive_unigram_precision",
    "stemmed_content_grounding",
    "novel_unigram_rate",
    "is_generic_cliche",
    "entity_salience_recall",
    "polarity_conflict",
    "semantic_source_sim",
    "semantic_ref_sim",
    "nli_entailment",
    "nli_contradiction",
    "nli_supported_flag",
    "nli_contradicted_flag",
    "faith_audit_score",
    "hallucination_risk",
)


def _env_metadata() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def _fit_training_idf(repo_root: Path) -> tuple[Any, CorpusIdfModel, list[ReviewRecord], list[ReviewRecord]]:
    frame = load_verified_dataset(repo_root / "preprocessed_data.pkl")
    prior_manifest = repo_root / "results/t5-comparison/protocol/manifest.json"
    cfg = read_json(repo_root / "configs/research_v2.json")
    gpt_tok = AutoTokenizer.from_pretrained(cfg["gpt2_tokenizer"], revision=cfg["gpt2_revision"])
    train_records = load_split_records(
        frame, prior_manifest, "train", tokenizer=gpt_tok, gpt2_input_tokens=cfg["gpt2_input_tokens"]
    )
    val_records = load_split_records(
        frame, prior_manifest, "validation", tokenizer=gpt_tok, gpt2_input_tokens=cfg["gpt2_input_tokens"]
    )
    idf_model = CorpusIdfModel.fit([r.visible_review for r in train_records], min_df=2)
    return frame, idf_model, train_records, val_records


def _compute_baseline_predictions(
    visible_reviews: Sequence[str],
    idf_model: CorpusIdfModel,
    encoder: MiniLmBiEncoder,
) -> dict[str, list[str]]:
    return {
        "lead_4_words": [lead_k_summary(r, k=4) for r in visible_reviews],
        "lead_8_words": [lead_k_summary(r, k=8) for r in visible_reviews],
        "lead_16_words": [lead_k_summary(r, k=16) for r in visible_reviews],
        "tfidf_salient_span": [tfidf_salient_span_summary(r, idf_model, min_words=4, max_words=6) for r in visible_reviews],
        "mmr_minilm_span": [mmr_semantic_span_summary(r, idf_model, encoder, min_words=4, max_words=7) for r in visible_reviews],
    }


def run_phase_a_fresh_test_audit(repo_root: str | Path) -> dict[str, Any]:
    """Run FaithAudit + length-controlled baselines + 72-summary calibration on fresh_test."""
    root = Path(repo_root).resolve()
    cfg = read_json(root / "configs/research_v2.json")
    out_dir = root / "results/research-v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase A] Loading verified dataset & fitting Corpus IDF on 6,000 training reviews...")
    _, idf_model, _, _ = _fit_training_idf(root)

    print("[Phase A] Loading MiniLM bi-encoder and DeBERTa-v3-small NLI cross-encoder...")
    encoder = MiniLmBiEncoder(model_name=cfg["embedding_model"])
    nli = NliFaithfulnessVerifier(model_name=cfg["nli_model"])
    evaluator = FaithAuditEvaluator(
        idf_model=idf_model,
        encoder=encoder,
        nli_verifier=nli,
        entity_top_k=cfg["entity_top_k"],
    )

    fresh_path = root / "results/t5-comparison/fresh_test.json"
    examples = iter_fresh_test_examples(fresh_path)
    sources = [ex["visible_review"] for ex in examples]
    refs = [ex["reference"] for ex in examples]
    row_ids = [int(ex["source_row"]) for ex in examples]

    print("[Phase A] Computing length-controlled extractive & semantic baselines on 512 fresh_test rows...")
    baselines = _compute_baseline_predictions(sources, idf_model, encoder)

    system_preds: dict[str, list[str]] = {
        "gpt2": [ex["predictions"]["gpt2"] for ex in examples],
        "t5_beam1": [ex["predictions"]["t5_beam1"] for ex in examples],
        "lead_16_words": [ex["predictions"]["lead_16_words"] for ex in examples],
        "lead_4_words": baselines["lead_4_words"],
        "lead_8_words": baselines["lead_8_words"],
        "tfidf_salient_span": baselines["tfidf_salient_span"],
        "mmr_minilm_span": baselines["mmr_minilm_span"],
    }

    per_system_rows: dict[str, list[dict[str, Any]]] = {}
    system_summaries: dict[str, dict[str, Any]] = {}
    scored_lookup: dict[tuple[str, int], dict[str, Any]] = {}

    for sys_name, preds in system_preds.items():
        print(f"[Phase A] Scoring {sys_name} ({len(preds)} reviews) with FaithAudit...")
        rows = evaluator.evaluate_batch(sources, preds, references=refs, batch_size=32)
        per_system_rows[sys_name] = rows
        system_summaries[sys_name] = summarize_metric_table(
            rows, PRIMARY_METRIC_KEYS, resamples=cfg["bootstrap_samples"], seed=cfg["seed"]
        )
        for r_id, metrics_row in zip(row_ids, rows):
            scored_lookup[(sys_name, r_id)] = metrics_row

    print("[Phase A] Running empirical calibration against 72 claim-audited outputs...")
    audit_payload = read_json(root / "results/t5-comparison/detail_audit.json")
    calibration = calibrate_against_detail_audit(audit_payload, scored_lookup)

    # Key paired comparisons on fresh_test
    paired_comparisons: dict[str, dict[str, Any]] = {}
    pairs = [
        ("t5_beam1", "gpt2"),
        ("tfidf_salient_span", "t5_beam1"),
        ("mmr_minilm_span", "t5_beam1"),
        ("lead_4_words", "t5_beam1"),
        ("lead_8_words", "lead_16_words"),
    ]
    for a, b in pairs:
        paired_comparisons[f"{a}_minus_{b}"] = {
            metric: paired_bootstrap_delta(
                [r[metric] for r in per_system_rows[a]],
                [r[metric] for r in per_system_rows[b]],
                resamples=cfg["bootstrap_samples"],
                seed=cfg["seed"],
            )
            for metric in (
                "rougeL",
                "semantic_ref_sim",
                "entity_salience_recall",
                "nli_entailment",
                "nli_contradiction",
                "faith_audit_score",
            )
        }

    # Compact per-example export for plots & interactive FaithAudit Explorer 2.0
    compact_examples: list[dict[str, Any]] = []
    for idx, ex in enumerate(examples):
        sys_entry: dict[str, Any] = {}
        for sys_name in system_preds:
            m = per_system_rows[sys_name][idx]
            sys_entry[sys_name] = {
                "prediction": system_preds[sys_name][idx],
                "rouge1": round(m["rouge1"], 4),
                "rouge2": round(m["rouge2"], 4),
                "rougeL": round(m["rougeL"], 4),
                "word_count": int(m["word_count"]),
                "entity_salience_recall": round(m["entity_salience_recall"], 4),
                "matched_terms": m["matched_terms"],
                "stemmed_content_grounding": round(m["stemmed_content_grounding"], 4),
                "polarity_conflict": round(m["polarity_conflict"], 4),
                "is_generic_cliche": int(m["is_generic_cliche"]),
                "semantic_source_sim": round(m["semantic_source_sim"], 4),
                "semantic_ref_sim": round(m["semantic_ref_sim"], 4),
                "nli_entailment": round(m["nli_entailment"], 4),
                "nli_contradiction": round(m["nli_contradiction"], 4),
                "faith_audit_score": round(m["faith_audit_score"], 4),
                "hallucination_risk": round(m["hallucination_risk"], 4),
            }
        compact_examples.append(
            {
                "source_row": int(ex["source_row"]),
                "visible_review": ex["visible_review"],
                "reference": ex["reference"],
                "salient_terms": per_system_rows["t5_beam1"][idx]["salient_terms"],
                "systems": sys_entry,
            }
        )

    payload = {
        "schema_version": "2.0",
        "phase": "phase_a_fresh_test_faith_audit",
        "environment": _env_metadata(),
        "input_provenance": {
            "fresh_test_sha256": sha256_file(fresh_path),
            "detail_audit_sha256": sha256_file(root / "results/t5-comparison/detail_audit.json"),
            "idf_summary": idf_model.to_dict(),
            "embedding_model": cfg["embedding_model"],
            "nli_model": cfg["nli_model"],
        },
        "sample_size": len(examples),
        "systems": system_summaries,
        "paired_comparisons": paired_comparisons,
        "audit_calibration_72": calibration,
        "examples": compact_examples,
    }
    write_json(out_dir / "fresh_test_faith_audit.json", payload)
    print(f"[Phase A] Saved {out_dir / 'fresh_test_faith_audit.json'}")
    return payload


def run_phase_b_train_ablate_holdout(repo_root: str | Path) -> dict[str, Any]:
    """Build Holdout v2, train Vanilla-T5 & Entity-T5, ablate FaithRerank on val, and lock Holdout v2."""
    root = Path(repo_root).resolve()
    cfg = read_json(root / "configs/research_v2.json")
    out_dir = root / "results/research-v2"
    runs_dir = root / "runs/research-v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase B] Loading dataset, splits, and Corpus IDF (train-only)...")
    frame, idf_model, train_records, val_records = _fit_training_idf(root)
    gpt_tok = AutoTokenizer.from_pretrained(cfg["gpt2_tokenizer"], revision=cfg["gpt2_revision"])

    # 1. Freeze brand-new Holdout v2 split (excluding ALL 7,453 + 512 prior rows)
    manifest_path = out_dir / "holdout_v2_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        assert_holdout_disjoint(manifest)
        print(f"[Phase B] Loaded existing verified Holdout v2 manifest ({len(manifest['splits']['holdout_v2'])} rows).")
    else:
        print("[Phase B] Constructing strictly disjoint 512-row Holdout v2 manifest...")
        manifest = build_holdout_v2_manifest(
            frame=frame,
            prior_manifest_path=root / "results/t5-comparison/protocol/manifest.json",
            tokenizer=gpt_tok,
            seed=cfg["seed"],
            sample_size=cfg["holdout_v2_examples"],
            gpt2_input_tokens=cfg["gpt2_input_tokens"],
            near_duplicate_jaccard=cfg["near_duplicate_jaccard"],
        )
        write_json(manifest_path, manifest)
        print(f"[Phase B] Froze Holdout v2 manifest: excluded={manifest['excluded_count']}, skipped={manifest['skipped']}.")

    holdout_records = load_split_records(
        frame, manifest_path, "holdout_v2", tokenizer=gpt_tok, gpt2_input_tokens=cfg["gpt2_input_tokens"]
    )

    train_cfg = TrainingConfig(
        base_model=cfg["base_model"],
        base_revision=cfg["base_revision"],
        seed=cfg["seed"],
        t5_input_tokens=cfg["t5_input_tokens"],
        target_tokens=cfg["target_tokens"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        gradient_accumulation=cfg["gradient_accumulation"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        warmup_fraction=cfg["warmup_fraction"],
        max_grad_norm=cfg["max_grad_norm"],
        evaluation_batch_size=cfg["evaluation_batch_size"],
    )

    vanilla_prompt_fn = build_vanilla_t5_prompt
    entity_prompt_fn = lambda rev: build_entity_guided_prompt(rev, idf_model, top_k=cfg["entity_top_k"])

    # 2. Train Vanilla T5-small (independent CUDA reproduction) & Entity-Guided T5-small
    vanilla_run = runs_dir / "vanilla_t5_small"
    if (vanilla_run / "training_summary.json").exists() and (vanilla_run / "checkpoint").exists():
        vanilla_meta = read_json(vanilla_run / "training_summary.json")
        print("[Phase B] Reusing existing vanilla_t5_small checkpoint.")
    else:
        print("[Phase B] Training Vanilla T5-small on 6,000 train / 512 val reviews...")
        vanilla_meta = train_seq2seq_model(
            run_dir=vanilla_run,
            train_records=train_records,
            val_records=val_records,
            prompt_fn=vanilla_prompt_fn,
            config=train_cfg,
            mode_label="vanilla_t5_small",
        )
        print(f"[Phase B] Vanilla T5-small finished: best_epoch={vanilla_meta['best_epoch']}, val_nll={vanilla_meta['best_val_nll']:.4f}, sec={vanilla_meta['total_seconds']}")

    entity_run = runs_dir / "entity_t5_small"
    if (entity_run / "training_summary.json").exists() and (entity_run / "checkpoint").exists():
        entity_meta = read_json(entity_run / "training_summary.json")
        print("[Phase B] Reusing existing entity_t5_small checkpoint.")
    else:
        print("[Phase B] Training Entity-Guided T5-small on 6,000 train / 512 val reviews...")
        entity_meta = train_seq2seq_model(
            run_dir=entity_run,
            train_records=train_records,
            val_records=val_records,
            prompt_fn=entity_prompt_fn,
            config=train_cfg,
            mode_label="entity_t5_small",
        )
        print(f"[Phase B] Entity-T5-small finished: best_epoch={entity_meta['best_epoch']}, val_nll={entity_meta['best_val_nll']:.4f}, sec={entity_meta['total_seconds']}")

    # 3. Validation-only FaithRerank ablation (strictly ZERO Holdout v2 tuning!)
    print("[Phase B] Loading MiniLM encoder & DeBERTa NLI verifier for validation ablation...")
    encoder = MiniLmBiEncoder(model_name=cfg["embedding_model"])
    nli = NliFaithfulnessVerifier(model_name=cfg["nli_model"])
    evaluator = FaithAuditEvaluator(
        idf_model=idf_model,
        encoder=encoder,
        nli_verifier=nli,
        entity_top_k=cfg["entity_top_k"],
    )
    reranker = FaithReranker(idf_model=idf_model, nli_verifier=nli, entity_top_k=cfg["entity_top_k"])

    val_sources = [r.visible_review for r in val_records]
    val_refs = [r.reference for r in val_records]

    print("[Phase B] Generating validation candidates for Vanilla-T5 and Entity-T5...")
    v_val_greedy, _ = generate_nbest_candidates(
        vanilla_run / "checkpoint", val_sources, vanilla_prompt_fn, num_beams=1, num_return_sequences=1, batch_size=16
    )
    v_val_beam4, _ = generate_nbest_candidates(
        vanilla_run / "checkpoint", val_sources, vanilla_prompt_fn, num_beams=4, num_return_sequences=1, batch_size=16
    )
    v_val_nbest, _ = generate_nbest_candidates(
        vanilla_run / "checkpoint",
        val_sources,
        vanilla_prompt_fn,
        num_beams=cfg["rerank_num_beams"],
        num_return_sequences=cfg["rerank_num_return"],
        batch_size=12,
    )

    e_val_greedy, _ = generate_nbest_candidates(
        entity_run / "checkpoint", val_sources, entity_prompt_fn, num_beams=1, num_return_sequences=1, batch_size=16
    )
    e_val_beam4, _ = generate_nbest_candidates(
        entity_run / "checkpoint", val_sources, entity_prompt_fn, num_beams=4, num_return_sequences=1, batch_size=16
    )
    e_val_nbest, _ = generate_nbest_candidates(
        entity_run / "checkpoint",
        val_sources,
        entity_prompt_fn,
        num_beams=cfg["rerank_num_beams"],
        num_return_sequences=cfg["rerank_num_return"],
        batch_size=12,
    )

    ablation_table: list[dict[str, Any]] = []
    rerank_configs = [
        RerankWeights(
            name=g["name"],
            alpha_entail=g["alpha_entail"],
            beta_salience=g["beta_salience"],
            gamma_contra=g["gamma_contra"],
        )
        for g in cfg["rerank_grid"]
        if g["name"].startswith("rerank_")
    ]

    val_candidates_map = {
        "vanilla_t5_small": (v_val_greedy, v_val_beam4, v_val_nbest),
        "entity_t5_small": (e_val_greedy, e_val_beam4, e_val_nbest),
    }

    best_rerank_by_model: dict[str, RerankWeights] = {}
    for model_key, (g_cands, b4_cands, nb_cands) in val_candidates_map.items():
        variants: list[tuple[str, list[str], RerankWeights | None]] = [
            ("greedy", [c[0][0] for c in g_cands], None),
            ("beam4_mle", [c[0][0] for c in b4_cands], None),
        ]
        for w in rerank_configs:
            preds = reranker.select_best_batch(val_sources, nb_cands, w)
            variants.append((w.name, preds, w))

        best_score = -1e9
        best_w = rerank_configs[0]
        for var_name, preds, w_obj in variants:
            rows = evaluator.evaluate_batch(val_sources, preds, references=val_refs, batch_size=32)
            summary = summarize_metric_table(
                rows,
                (
                    "rouge1",
                    "rouge2",
                    "rougeL",
                    "word_count",
                    "entity_salience_recall",
                    "stemmed_content_grounding",
                    "is_generic_cliche",
                    "semantic_ref_sim",
                    "nli_entailment",
                    "nli_contradiction",
                    "nli_contradicted_flag",
                    "faith_audit_score",
                ),
                resamples=500,
                seed=cfg["seed"],
            )
            # Prespecified validation selection criterion: 0.60 * faith_audit_score + 0.40 * rougeL
            val_obj = 0.60 * summary["faith_audit_score"]["mean"] + 0.40 * summary["rougeL"]["mean"]
            entry = {
                "model": model_key,
                "decoding": var_name,
                "selection_objective": round(val_obj, 5),
                "metrics": {k: round(v["mean"], 5) for k, v in summary.items()},
            }
            ablation_table.append(entry)
            if w_obj is not None and val_obj > best_score:
                best_score = val_obj
                best_w = w_obj
        best_rerank_by_model[model_key] = best_w

    val_ablation_payload = {
        "schema_version": "2.0",
        "split": "validation",
        "sample_size": len(val_records),
        "selection_rule": "Maximize 0.60 * faith_audit_score + 0.40 * rougeL strictly on validation split.",
        "selected_rerank": {
            k: {
                "name": w.name,
                "alpha_entail": w.alpha_entail,
                "beta_salience": w.beta_salience,
                "gamma_contra": w.gamma_contra,
            }
            for k, w in best_rerank_by_model.items()
        },
        "training_runs": {
            "vanilla_t5_small": vanilla_meta,
            "entity_t5_small": entity_meta,
        },
        "ablation_results": ablation_table,
    }
    write_json(out_dir / "validation_ablation.json", val_ablation_payload)
    print(f"[Phase B] Selected validation FaithRerank weights: {val_ablation_payload['selected_rerank']}")

    # 4. ONE locked evaluation on brand-new untouched Holdout v2 (512 reviews)
    print("[Phase B] Running LOCKED evaluation on untouched 512-review Holdout v2...")
    h_sources = [r.visible_review for r in holdout_records]
    h_refs = [r.reference for r in holdout_records]
    h_baselines = _compute_baseline_predictions(h_sources, idf_model, encoder)

    v_h_greedy, v_h_g_stats = generate_nbest_candidates(
        vanilla_run / "checkpoint", h_sources, vanilla_prompt_fn, num_beams=1, num_return_sequences=1, batch_size=16
    )
    v_h_beam4, v_h_b4_stats = generate_nbest_candidates(
        vanilla_run / "checkpoint", h_sources, vanilla_prompt_fn, num_beams=4, num_return_sequences=1, batch_size=16
    )
    v_h_nbest, v_h_nb_stats = generate_nbest_candidates(
        vanilla_run / "checkpoint",
        h_sources,
        vanilla_prompt_fn,
        num_beams=cfg["rerank_num_beams"],
        num_return_sequences=cfg["rerank_num_return"],
        batch_size=12,
    )

    e_h_greedy, e_h_g_stats = generate_nbest_candidates(
        entity_run / "checkpoint", h_sources, entity_prompt_fn, num_beams=1, num_return_sequences=1, batch_size=16
    )
    e_h_nbest, e_h_nb_stats = generate_nbest_candidates(
        entity_run / "checkpoint",
        h_sources,
        entity_prompt_fn,
        num_beams=cfg["rerank_num_beams"],
        num_return_sequences=cfg["rerank_num_return"],
        batch_size=12,
    )

    t_rr0 = time.perf_counter()
    v_h_reranked = reranker.select_best_batch(h_sources, v_h_nbest, best_rerank_by_model["vanilla_t5_small"])
    e_h_reranked = reranker.select_best_batch(h_sources, e_h_nbest, best_rerank_by_model["entity_t5_small"])
    rerank_overhead_sec = (time.perf_counter() - t_rr0) / 2.0

    holdout_preds: dict[str, list[str]] = {
        "lead_4_words": h_baselines["lead_4_words"],
        "lead_8_words": h_baselines["lead_8_words"],
        "lead_16_words": h_baselines["lead_16_words"],
        "tfidf_salient_span": h_baselines["tfidf_salient_span"],
        "mmr_minilm_span": h_baselines["mmr_minilm_span"],
        "vanilla_t5_greedy": [c[0][0] for c in v_h_greedy],
        "vanilla_t5_beam4": [c[0][0] for c in v_h_beam4],
        "vanilla_t5_faith_rerank": v_h_reranked,
        "entity_t5_greedy": [c[0][0] for c in e_h_greedy],
        "entity_t5_faith_rerank": e_h_reranked,
    }

    holdout_rows: dict[str, list[dict[str, Any]]] = {}
    holdout_summaries: dict[str, dict[str, Any]] = {}
    for sys_name, preds in holdout_preds.items():
        print(f"[Phase B] Scoring Holdout v2 -> {sys_name}...")
        rows = evaluator.evaluate_batch(h_sources, preds, references=h_refs, batch_size=32)
        holdout_rows[sys_name] = rows
        holdout_summaries[sys_name] = summarize_metric_table(
            rows, PRIMARY_METRIC_KEYS, resamples=cfg["bootstrap_samples"], seed=cfg["seed"]
        )

    holdout_paired: dict[str, dict[str, Any]] = {}
    for a, b in [
        ("entity_t5_faith_rerank", "vanilla_t5_greedy"),
        ("entity_t5_faith_rerank", "entity_t5_greedy"),
        ("vanilla_t5_faith_rerank", "vanilla_t5_greedy"),
        ("entity_t5_greedy", "vanilla_t5_greedy"),
        ("entity_t5_faith_rerank", "tfidf_salient_span"),
        ("entity_t5_faith_rerank", "mmr_minilm_span"),
    ]:
        holdout_paired[f"{a}_minus_{b}"] = {
            m: paired_bootstrap_delta(
                [r[m] for r in holdout_rows[a]],
                [r[m] for r in holdout_rows[b]],
                resamples=cfg["bootstrap_samples"],
                seed=cfg["seed"],
            )
            for m in (
                "rouge1",
                "rougeL",
                "semantic_ref_sim",
                "entity_salience_recall",
                "is_generic_cliche",
                "nli_entailment",
                "nli_contradiction",
                "nli_contradicted_flag",
                "faith_audit_score",
            )
        }

    holdout_examples: list[dict[str, Any]] = []
    for idx, rec in enumerate(holdout_records):
        entry_sys: dict[str, Any] = {}
        for sys_name in holdout_preds:
            m = holdout_rows[sys_name][idx]
            entry_sys[sys_name] = {
                "prediction": holdout_preds[sys_name][idx],
                "rouge1": round(m["rouge1"], 4),
                "rouge2": round(m["rouge2"], 4),
                "rougeL": round(m["rougeL"], 4),
                "word_count": int(m["word_count"]),
                "entity_salience_recall": round(m["entity_salience_recall"], 4),
                "matched_terms": m["matched_terms"],
                "stemmed_content_grounding": round(m["stemmed_content_grounding"], 4),
                "polarity_conflict": round(m["polarity_conflict"], 4),
                "is_generic_cliche": int(m["is_generic_cliche"]),
                "semantic_source_sim": round(m["semantic_source_sim"], 4),
                "semantic_ref_sim": round(m["semantic_ref_sim"], 4),
                "nli_entailment": round(m["nli_entailment"], 4),
                "nli_contradiction": round(m["nli_contradiction"], 4),
                "faith_audit_score": round(m["faith_audit_score"], 4),
                "hallucination_risk": round(m["hallucination_risk"], 4),
            }
        holdout_examples.append(
            {
                "source_row": rec.source_row,
                "visible_review": rec.visible_review,
                "reference": rec.reference,
                "salient_terms": holdout_rows["entity_t5_faith_rerank"][idx]["salient_terms"],
                "systems": entry_sys,
            }
        )

    holdout_payload = {
        "schema_version": "2.0",
        "phase": "phase_b_holdout_v2_locked",
        "environment": _env_metadata(),
        "manifest_sha256": sha256_file(manifest_path),
        "validation_ablation_sha256": sha256_file(out_dir / "validation_ablation.json"),
        "sample_size": len(holdout_records),
        "generation_timing": {
            "vanilla_t5_greedy": v_h_g_stats,
            "vanilla_t5_beam4": v_h_b4_stats,
            "vanilla_t5_nbest_6": v_h_nb_stats,
            "entity_t5_greedy": e_h_g_stats,
            "entity_t5_nbest_6": e_h_nb_stats,
            "rerank_nli_salience_seconds_per_512": round(rerank_overhead_sec, 3),
        },
        "systems": holdout_summaries,
        "paired_comparisons": holdout_paired,
        "examples": holdout_examples,
    }
    write_json(out_dir / "holdout_v2_evaluation.json", holdout_payload)
    print(f"[Phase B] Saved {out_dir / 'holdout_v2_evaluation.json'}")

    # 5. Post-hoc diagnostic comparison on existing 512 fresh_test rows (strictly never used for tuning)
    print("[Phase B] Running post-hoc diagnostic comparison of Entity-T5 + FaithRerank on fresh_test...")
    fresh_examples = iter_fresh_test_examples(root / "results/t5-comparison/fresh_test.json")
    f_sources = [ex["visible_review"] for ex in fresh_examples]
    f_refs = [ex["reference"] for ex in fresh_examples]

    e_f_greedy, _ = generate_nbest_candidates(
        entity_run / "checkpoint", f_sources, entity_prompt_fn, num_beams=1, num_return_sequences=1, batch_size=16
    )
    e_f_nbest, _ = generate_nbest_candidates(
        entity_run / "checkpoint",
        f_sources,
        entity_prompt_fn,
        num_beams=cfg["rerank_num_beams"],
        num_return_sequences=cfg["rerank_num_return"],
        batch_size=12,
    )
    e_f_reranked = reranker.select_best_batch(f_sources, e_f_nbest, best_rerank_by_model["entity_t5_small"])

    posthoc_preds = {
        "entity_t5_greedy": [c[0][0] for c in e_f_greedy],
        "entity_t5_faith_rerank": e_f_reranked,
    }
    posthoc_rows: dict[str, list[dict[str, Any]]] = {}
    posthoc_summaries: dict[str, dict[str, Any]] = {}
    for name, preds in posthoc_preds.items():
        rows = evaluator.evaluate_batch(f_sources, preds, references=f_refs, batch_size=32)
        posthoc_rows[name] = rows
        posthoc_summaries[name] = summarize_metric_table(
            rows, PRIMARY_METRIC_KEYS, resamples=cfg["bootstrap_samples"], seed=cfg["seed"]
        )

    # Extract qualitative spotlight on the 24 previously audited rows
    audit_row_ids = [
        int(item["source_row"])
        for item in read_json(root / "results/t5-comparison/detail_facts.json")["examples"]
    ]
    row_to_idx = {int(ex["source_row"]): i for i, ex in enumerate(fresh_examples)}
    spotlight_24: list[dict[str, Any]] = []
    for rid in audit_row_ids:
        i = row_to_idx[rid]
        spotlight_24.append(
            {
                "source_row": rid,
                "reference": fresh_examples[i]["reference"],
                "gpt2": fresh_examples[i]["predictions"]["gpt2"],
                "t5_beam1_pr2": fresh_examples[i]["predictions"]["t5_beam1"],
                "entity_t5_greedy": posthoc_preds["entity_t5_greedy"][i],
                "entity_t5_faith_rerank": posthoc_preds["entity_t5_faith_rerank"][i],
                "entity_t5_faith_rerank_metrics": {
                    "rougeL": round(posthoc_rows["entity_t5_faith_rerank"][i]["rougeL"], 4),
                    "entity_salience_recall": round(posthoc_rows["entity_t5_faith_rerank"][i]["entity_salience_recall"], 4),
                    "nli_entailment": round(posthoc_rows["entity_t5_faith_rerank"][i]["nli_entailment"], 4),
                    "nli_contradiction": round(posthoc_rows["entity_t5_faith_rerank"][i]["nli_contradiction"], 4),
                    "faith_audit_score": round(posthoc_rows["entity_t5_faith_rerank"][i]["faith_audit_score"], 4),
                },
            }
        )

    posthoc_payload = {
        "schema_version": "2.0",
        "note": "Post-hoc diagnostic comparison on existing fresh_test split (never used for training or rerank tuning; Holdout v2 is the primary untouched test set).",
        "sample_size": len(fresh_examples),
        "systems": posthoc_summaries,
        "spotlight_24_audited_rows": spotlight_24,
        "per_example": [
            {
                "source_row": int(fresh_examples[i]["source_row"]),
                "entity_t5_greedy": {
                    "prediction": posthoc_preds["entity_t5_greedy"][i],
                    **{k: round(float(posthoc_rows["entity_t5_greedy"][i][k]), 4) for k in ("rouge1", "rouge2", "rougeL", "entity_salience_recall", "stemmed_content_grounding", "polarity_conflict", "semantic_source_sim", "semantic_ref_sim", "nli_entailment", "nli_contradiction", "faith_audit_score", "hallucination_risk")},
                    "word_count": int(posthoc_rows["entity_t5_greedy"][i]["word_count"]),
                    "is_generic_cliche": int(posthoc_rows["entity_t5_greedy"][i]["is_generic_cliche"]),
                    "matched_terms": posthoc_rows["entity_t5_greedy"][i]["matched_terms"],
                },
                "entity_t5_faith_rerank": {
                    "prediction": posthoc_preds["entity_t5_faith_rerank"][i],
                    **{k: round(float(posthoc_rows["entity_t5_faith_rerank"][i][k]), 4) for k in ("rouge1", "rouge2", "rougeL", "entity_salience_recall", "stemmed_content_grounding", "polarity_conflict", "semantic_source_sim", "semantic_ref_sim", "nli_entailment", "nli_contradiction", "faith_audit_score", "hallucination_risk")},
                    "word_count": int(posthoc_rows["entity_t5_faith_rerank"][i]["word_count"]),
                    "is_generic_cliche": int(posthoc_rows["entity_t5_faith_rerank"][i]["is_generic_cliche"]),
                    "matched_terms": posthoc_rows["entity_t5_faith_rerank"][i]["matched_terms"],
                },
            }
            for i in range(len(fresh_examples))
        ],
    }
    write_json(out_dir / "fresh_test_posthoc_entity_t5.json", posthoc_payload)
    print(f"[Phase B] Saved {out_dir / 'fresh_test_posthoc_entity_t5.json'}")

    # 6. Hardware latency, throughput, and peak VRAM benchmark (RTX 4050 CUDA vs CPU)
    print("[Phase B] Benchmarking inference latency, throughput, and VRAM on 64 Holdout v2 reviews...")
    bench_rows = benchmark_inference_latency(
        checkpoint_dir=entity_run / "checkpoint",
        sample_reviews=h_sources[:64],
        prompt_fn=entity_prompt_fn,
        devices=("cuda", "cpu"),
        batch_sizes=(1, 4, 16),
        num_beams_options=(1, 4),
    )
    bench_payload = {
        "schema_version": "2.0",
        "environment": _env_metadata(),
        "model": "entity_t5_small (60.5M params)",
        "sample_size": 64,
        "benchmarks": bench_rows,
    }
    write_json(out_dir / "latency_benchmark.json", bench_payload)
    print(f"[Phase B] Saved {out_dir / 'latency_benchmark.json'}")
    return holdout_payload
