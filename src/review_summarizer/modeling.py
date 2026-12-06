"""Reproducible T5-small & Entity-Guided T5-small fine-tuning, N-best generation, and benchmarking.

Trains cleanly on RTX 4050 CUDA (or CPU fallback) using the exact 6,000 train / 512
validation examples from `results/t5-comparison/protocol/manifest.json`, selects the
checkpoint strictly by validation target-token NLL, supports batched N-best candidate
generation with sequence log-probabilities for `FaithRerank`, and benchmarks latency,
throughput, and peak VRAM/RAM.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from review_summarizer.data import ReviewRecord, sha256_file, write_json


@dataclass(frozen=True)
class TrainingConfig:
    base_model: str = "google-t5/t5-small"
    base_revision: str = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
    seed: int = 20261206
    t5_input_tokens: int = 512
    target_tokens: int = 32
    epochs: int = 2
    batch_size: int = 8
    gradient_accumulation: int = 2
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    max_grad_norm: float = 1.0
    evaluation_batch_size: int = 16


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode_seq2seq_examples(
    tokenizer: Any,
    records: Sequence[ReviewRecord],
    prompt_fn: Callable[[str], str],
    input_limit: int,
    target_limit: int,
) -> list[dict[str, list[int]]]:
    rows: list[dict[str, list[int]]] = []
    for rec in records:
        prompt = prompt_fn(rec.visible_review)
        input_ids = tokenizer.encode(prompt, add_special_tokens=True, truncation=True, max_length=input_limit)
        labels = tokenizer.encode(rec.reference.strip(), add_special_tokens=False)[: target_limit - 1]
        labels.append(tokenizer.eos_token_id)
        rows.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )
    return rows


def _collate_seq2seq(batch: Sequence[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    src_len = max(len(x["input_ids"]) for x in batch)
    tgt_len = max(len(x["labels"]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for row in batch:
        s_pad = src_len - len(row["input_ids"])
        t_pad = tgt_len - len(row["labels"])
        input_ids.append(row["input_ids"] + [pad_token_id] * s_pad)
        attn_mask.append(row["attention_mask"] + [0] * s_pad)
        labels.append(row["labels"] + [-100] * t_pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _evaluate_token_nll(
    model: Any,
    encoded_rows: Sequence[dict[str, list[int]]],
    pad_token_id: int,
    batch_size: int,
    device: str,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(encoded_rows), batch_size):
            batch = _collate_seq2seq(encoded_rows[start : start + batch_size], pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = float(model(**batch).loss.item())
            tokens = int((batch["labels"] != -100).sum().item())
            total_loss += loss * tokens
            total_tokens += tokens
    return total_loss / max(total_tokens, 1)


def train_seq2seq_model(
    run_dir: str | Path,
    train_records: Sequence[ReviewRecord],
    val_records: Sequence[ReviewRecord],
    prompt_fn: Callable[[str], str],
    config: TrainingConfig,
    mode_label: str,
    device: str | None = None,
) -> dict[str, Any]:
    """Fine-tune a T5-small checkpoint with exact validation-NLL checkpoint selection."""
    out_dir = Path(run_dir)
    ckpt_dir = out_dir / "checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)
    device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, revision=config.base_revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.base_model, revision=config.base_revision)
    model.to(device_name)

    if device_name == "cuda":
        torch.cuda.reset_peak_memory_stats()

    train_encoded = _encode_seq2seq_examples(
        tokenizer, train_records, prompt_fn, config.t5_input_tokens, config.target_tokens
    )
    val_encoded = _encode_seq2seq_examples(
        tokenizer, val_records, prompt_fn, config.t5_input_tokens, config.target_tokens
    )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grouped = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped, lr=config.learning_rate)
    batches_per_epoch = math.ceil(len(train_encoded) / config.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / config.gradient_accumulation)
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = max(1, int(round(total_steps * config.warmup_fraction)))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history: list[dict[str, Any]] = []
    best_val_nll = float("inf")
    best_epoch = 0
    t0 = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        order = list(range(len(train_encoded)))
        random.Random(config.seed + epoch).shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_tok_sum = 0

        for b_idx, start in enumerate(range(0, len(order), config.batch_size), 1):
            slice_rows = [train_encoded[i] for i in order[start : start + config.batch_size]]
            batch = _collate_seq2seq(slice_rows, tokenizer.pad_token_id)
            batch = {k: v.to(device_name) for k, v in batch.items()}
            loss = model(**batch).loss
            tokens = int((batch["labels"] != -100).sum().item())
            train_loss_sum += float(loss.item()) * tokens
            train_tok_sum += tokens

            (loss / config.gradient_accumulation).backward()
            if b_idx % config.gradient_accumulation == 0 or b_idx == batches_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_nll = train_loss_sum / max(train_tok_sum, 1)
        val_nll = _evaluate_token_nll(
            model, val_encoded, tokenizer.pad_token_id, config.evaluation_batch_size, device_name
        )
        ep_sec = time.perf_counter() - ep_t0
        improved = val_nll < best_val_nll
        if improved:
            best_val_nll = val_nll
            best_epoch = epoch
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)

        history.append(
            {
                "epoch": epoch,
                "train_nll": train_nll,
                "val_nll": val_nll,
                "val_ppl": math.exp(min(val_nll, 20.0)),
                "seconds": round(ep_sec, 2),
                "selected": improved,
            }
        )

    total_sec = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if device_name == "cuda"
        else 0.0
    )

    ckpt_hashes = {
        p.name: sha256_file(p)
        for p in sorted(ckpt_dir.iterdir())
        if p.is_file()
    }
    metadata = {
        "mode": mode_label,
        "device": device_name,
        "gpu_name": torch.cuda.get_device_name(0) if device_name == "cuda" else "cpu",
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "best_epoch": best_epoch,
        "best_val_nll": best_val_nll,
        "total_seconds": round(total_sec, 2),
        "peak_vram_mb": peak_vram_mb,
        "config": asdict(config),
        "history": history,
        "checkpoint_sha256": ckpt_hashes,
    }
    write_json(out_dir / "training_summary.json", metadata)

    # Free GPU memory cleanly
    del model
    gc.collect()
    if device_name == "cuda":
        torch.cuda.empty_cache()
    return metadata


def generate_nbest_candidates(
    checkpoint_dir: str | Path,
    visible_reviews: Sequence[str],
    prompt_fn: Callable[[str], str],
    num_beams: int = 6,
    num_return_sequences: int = 6,
    max_new_tokens: int = 32,
    input_limit: int = 512,
    batch_size: int = 16,
    device: str | None = None,
) -> tuple[list[list[tuple[str, float]]], dict[str, Any]]:
    """Generate N-best beam hypotheses and sequence log-probabilities from a saved checkpoint."""
    device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(checkpoint_dir)).to(device_name).eval()

    if device_name == "cuda":
        torch.cuda.reset_peak_memory_stats()

    prompts = [prompt_fn(rev) for rev in visible_reviews]
    all_candidates: list[list[tuple[str, float]]] = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                padding=True,
                truncation=True,
                max_length=input_limit,
                return_tensors="pt",
            ).to(device_name)

            if num_beams == 1:
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                decoded = tokenizer.batch_decode(gen.sequences, skip_special_tokens=True)
                # Compute mean token logprob for greedy sequence
                transition_scores = model.compute_transition_scores(
                    gen.sequences, gen.scores, normalize_logits=True
                )
                for text, t_scores in zip(decoded, transition_scores):
                    valid = t_scores[torch.isfinite(t_scores)]
                    lp = float(valid.mean().item()) if valid.numel() > 0 else 0.0
                    all_candidates.append([(text.strip(), lp)])
            else:
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    num_return_sequences=num_return_sequences,
                    do_sample=False,
                    early_stopping=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                decoded = tokenizer.batch_decode(gen.sequences, skip_special_tokens=True)
                seq_scores = (
                    gen.sequences_scores.cpu().tolist()
                    if hasattr(gen, "sequences_scores") and gen.sequences_scores is not None
                    else [0.0] * len(decoded)
                )
                for idx in range(len(batch_prompts)):
                    lo = idx * num_return_sequences
                    hi = lo + num_return_sequences
                    cands = [
                        (decoded[j].strip(), float(seq_scores[j]))
                        for j in range(lo, hi)
                    ]
                    all_candidates.append(cands)

    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if device_name == "cuda"
        else 0.0
    )
    stats = {
        "device": device_name,
        "num_examples": len(visible_reviews),
        "num_beams": num_beams,
        "num_return_sequences": num_return_sequences,
        "batch_size": batch_size,
        "total_seconds": round(elapsed, 3),
        "examples_per_second": round(len(visible_reviews) / max(elapsed, 1e-6), 2),
        "ms_per_example": round(1000.0 * elapsed / max(len(visible_reviews), 1), 2),
        "peak_vram_mb": peak_vram_mb,
    }

    del model
    gc.collect()
    if device_name == "cuda":
        torch.cuda.empty_cache()
    return all_candidates, stats


def benchmark_inference_latency(
    checkpoint_dir: str | Path,
    sample_reviews: Sequence[str],
    prompt_fn: Callable[[str], str],
    devices: Sequence[str] = ("cuda", "cpu"),
    batch_sizes: Sequence[int] = (1, 4, 16),
    num_beams_options: Sequence[int] = (1, 4),
    max_new_tokens: int = 32,
) -> list[dict[str, Any]]:
    """Measure real p50/p95 latency, throughput, and peak VRAM across hardware & decoding configs."""
    prompts = [prompt_fn(r) for r in sample_reviews]
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    rows: list[dict[str, Any]] = []

    for dev in devices:
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        model = AutoModelForSeq2SeqLM.from_pretrained(str(checkpoint_dir)).to(dev).eval()
        for num_beams in num_beams_options:
            for bs in batch_sizes:
                if dev == "cpu" and bs > 4 and num_beams > 1:
                    continue
                # Warmup pass
                warm_enc = tokenizer(
                    prompts[: min(bs, len(prompts))],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(dev)
                with torch.no_grad():
                    model.generate(**warm_enc, max_new_tokens=max_new_tokens, num_beams=num_beams, do_sample=False)
                if dev == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()

                batch_latencies_ms: list[float] = []
                total_examples = 0
                t_start = time.perf_counter()
                with torch.no_grad():
                    for start in range(0, len(prompts), bs):
                        chunk = prompts[start : start + bs]
                        enc = tokenizer(
                            chunk,
                            padding=True,
                            truncation=True,
                            max_length=512,
                            return_tensors="pt",
                        ).to(dev)
                        t0 = time.perf_counter()
                        model.generate(
                            **enc,
                            max_new_tokens=max_new_tokens,
                            num_beams=num_beams,
                            do_sample=False,
                        )
                        if dev == "cuda":
                            torch.cuda.synchronize()
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        batch_latencies_ms.append(dt_ms / len(chunk))
                        total_examples += len(chunk)
                total_sec = time.perf_counter() - t_start
                peak_vram = (
                    round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                    if dev == "cuda"
                    else 0.0
                )
                rows.append(
                    {
                        "device": dev,
                        "num_beams": num_beams,
                        "batch_size": bs,
                        "num_examples": total_examples,
                        "throughput_ex_per_sec": round(total_examples / max(total_sec, 1e-6), 2),
                        "p50_ms_per_example": round(float(np.percentile(batch_latencies_ms, 50)), 2),
                        "p95_ms_per_example": round(float(np.percentile(batch_latencies_ms, 95)), 2),
                        "peak_vram_mb": peak_vram,
                    }
                )
        del model
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()

    return rows
