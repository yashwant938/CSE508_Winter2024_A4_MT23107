"""Publication-grade Matplotlib visualizations for FaithAudit, ablations, Holdout v2, and latency."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from review_summarizer.data import read_json

BG = "#0f141d"
PANEL = "#171f2c"
GRID = "#2b3648"
TEXT = "#eef2f9"
MUTED = "#9fb0c8"
CORAL = "#ff7f72"
TEAL = "#4cd3c2"
AMBER = "#f5b85c"
BLUE = "#6da8ff"
VIOLET = "#b98eff"
ROSE = "#ff5e84"
GREEN = "#65d68a"

SYSTEM_LABELS: dict[str, str] = {
    "gpt2": "GPT-2 (PR#1/2)",
    "t5_beam1": "T5-small Greedy (PR#2)",
    "lead_16_words": "Lead-16 (Extractive)",
    "lead_8_words": "Lead-8 (Extractive)",
    "lead_4_words": "Lead-4 (Length-Matched)",
    "tfidf_salient_span": "TF-IDF Salient Span",
    "mmr_minilm_span": "MMR-MiniLM Span",
    "vanilla_t5_greedy": "Vanilla T5-small (Greedy)",
    "vanilla_t5_beam4": "Vanilla T5-small (Beam-4)",
    "vanilla_t5_faith_rerank": "Vanilla T5 + FaithRerank",
    "entity_t5_greedy": "Entity-T5-small (Greedy)",
    "entity_t5_faith_rerank": "Entity-T5 + FaithRerank",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID,
            "legend.fontsize": 9,
        }
    )


def _plot_calibration(repo_root: Path, out_dir: Path) -> Path:
    phase_a = read_json(repo_root / "results/research-v2/fresh_test_faith_audit.json")
    audit = read_json(repo_root / "results/t5-comparison/detail_audit.json")
    cal = phase_a["audit_calibration_72"]

    lookup = {
        (sys_name, int(ex["source_row"])): ex["systems"][sys_name]
        for ex in phase_a["examples"]
        for sys_name in ("gpt2", "t5_beam1", "lead_16_words")
    }
    y_true = np.array(
        [
            int(any(c["verdict"] in ("unsupported", "contradicted") for c in item["claims"]))
            for item in audit["reviews"]
        ]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)
    curves = [
        ("FaithAudit Hallucination Risk", "hallucination_risk", False, TEAL, 2.6),
        ("DeBERTa NLI Contradiction", "nli_contradiction", False, AMBER, 2.2),
        ("Ungrounded Content Rate", "stemmed_content_grounding", True, BLUE, 2.0),
        ("ROUGE-L (Inverted)", "rougeL", True, CORAL, 2.0),
    ]
    for label, key, invert, color, lw in curves:
        vals = np.array(
            [
                (1.0 - float(lookup[(it["system"], int(it["source_row"]))][key]))
                if invert
                else float(lookup[(it["system"], int(it["source_row"]))][key])
                for it in audit["reviews"]
            ]
        )
        fpr, tpr, _ = roc_curve(y_true, vals)
        auc_key = (
            "rougeL_inverted"
            if key == "rougeL"
            else "content_ungrounded_rate"
            if key == "stemmed_content_grounding"
            else key
        )
        auc = cal["error_detection_all_72"][auc_key]["roc_auc"]
        ax1.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})", color=color, linewidth=lw)

    ax1.plot([0, 1], [0, 1], linestyle=":", color=MUTED, linewidth=1.2, label="Random (AUC=0.500)")
    ax1.set_title("Unsupported / Contradicted Claim Detection (72 Audited Outputs)")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True)

    # Right panel: Spearman correlation with preserved preselected product facts
    fc = cal["fact_preservation_spearman"]
    ordered = [
        ("FaithAudit Score", "faith_audit_score", TEAL),
        ("Entity Salience Recall", "entity_salience_recall", GREEN),
        ("Word Count", "word_count", MUTED),
        ("Semantic Source Sim", "semantic_source_sim", BLUE),
        ("NLI Entailment", "nli_entailment", AMBER),
        ("Content Grounding", "stemmed_content_grounding", VIOLET),
        ("ROUGE-1 F1", "rouge1", CORAL),
        ("ROUGE-L F1", "rougeL", ROSE),
    ]
    labels = [x[0] for x in ordered]
    rhos = [fc[x[1]]["spearman_rho"] for x in ordered]
    colors = [x[2] for x in ordered]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, rhos, color=colors, height=0.62, edgecolor="#0b0f17")
    ax2.axvline(0.0, color=TEXT, linewidth=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(min(-0.35, min(rhos) - 0.12), max(0.85, max(rhos) + 0.14))
    ax2.set_xlabel("Spearman Rank Correlation (ρ) with Preserved Facts")
    ax2.set_title("Fact-Preservation Correlation (n=72)")
    ax2.grid(True, axis="x")
    for bar, rho in zip(bars, rhos):
        offset = 0.02 if rho >= 0 else -0.02
        ha = "left" if rho >= 0 else "right"
        ax2.text(rho + offset, bar.get_y() + bar.get_height() / 2, f"{rho:+.3f}", va="center", ha=ha, fontsize=9, fontweight="bold")

    fig.suptitle("FaithAudit Empirical Calibration vs. 24-Review (72-Output) Fact Audit", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_dir / "01_audit_calibration_roc.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_decoupling(repo_root: Path, out_dir: Path) -> Path:
    phase_a = read_json(repo_root / "results/research-v2/fresh_test_faith_audit.json")
    posthoc_path = repo_root / "results/research-v2/fresh_test_posthoc_entity_t5.json"
    posthoc = read_json(posthoc_path) if posthoc_path.exists() else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)

    # Panel 1: Recorded T5-small & GPT-2 ROUGE-L vs FaithAudit Score on 512 fresh_test reviews
    t5_rl = [ex["systems"]["t5_beam1"]["rougeL"] for ex in phase_a["examples"]]
    t5_fa = [ex["systems"]["t5_beam1"]["faith_audit_score"] for ex in phase_a["examples"]]
    t5_con = [ex["systems"]["t5_beam1"]["nli_contradiction"] for ex in phase_a["examples"]]
    sc = ax1.scatter(t5_rl, t5_fa, c=t5_con, cmap="plasma", alpha=0.72, s=26, edgecolors="none", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("NLI Contradiction Prob", color=TEXT)
    cbar.ax.yaxis.set_tick_params(color=MUTED)

    # Highlight real documented failure cases from recorded GPT-2 / T5-small outputs
    by_row = {int(ex["source_row"]): ex for ex in phase_a["examples"]}
    if 38556 in by_row:
        m = by_row[38556]["systems"]["t5_beam1"]
        ax1.scatter([m["rougeL"]], [m["faith_audit_score"]], s=105, facecolors="none", edgecolors=CORAL, linewidths=2.2, zorder=5)
        ax1.annotate(
            f"Row 38556 (T5-PR#2): '{m['prediction']}'\nRef: SYRUP PUMP | ROUGE-L={m['rougeL']:.2f}",
            xy=(m["rougeL"], m["faith_audit_score"]),
            xytext=(0.14, 0.84),
            fontsize=8.3,
            color=TEXT,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#1f2937", edgecolor=CORAL, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4),
        )
    if 12239 in by_row:
        mg = by_row[12239]["systems"]["gpt2"]
        ax1.scatter([mg["rougeL"]], [mg["faith_audit_score"]], s=105, facecolors="none", edgecolors=AMBER, linewidths=2.2, zorder=5)
        ax1.annotate(
            f"Row 12239 (GPT-2): '{mg['prediction']}'\nDog got sick! | NLI Contra={mg['nli_contradiction']:.2f}",
            xy=(mg["rougeL"], mg["faith_audit_score"]),
            xytext=(0.16, 0.36),
            fontsize=8.3,
            color=TEXT,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#1f2937", edgecolor=AMBER, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
        )

    ax1.set_title("Why ROUGE-L Fails: Recorded T5-small on Fresh Test (n=512)")
    ax1.set_xlabel("ROUGE-L F1 vs. Reference Title")
    ax1.set_ylabel("FaithAudit Score (Support + Entity Salience)")
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(-0.03, 1.00)
    ax1.grid(True)

    # Panel 2: Distribution shift from Recorded T5-small -> Entity-T5 + FaithRerank on Fresh Test
    if posthoc is not None:
        et5_fa = [row["entity_t5_faith_rerank"]["faith_audit_score"] for row in posthoc["per_example"]]
        gpt_fa = [ex["systems"]["gpt2"]["faith_audit_score"] for ex in phase_a["examples"]]
        bins = np.linspace(0.0, 0.95, 24)
        ax2.hist(gpt_fa, bins=bins, alpha=0.45, color=CORAL, label=f"GPT-2 PR#2 (mean={np.mean(gpt_fa):.3f})", edgecolor=BG)
        ax2.hist(t5_fa, bins=bins, alpha=0.50, color=AMBER, label=f"T5-small PR#2 (mean={np.mean(t5_fa):.3f})", edgecolor=BG)
        ax2.hist(et5_fa, bins=bins, alpha=0.62, color=TEAL, label=f"Entity-T5 + FaithRerank (mean={np.mean(et5_fa):.3f})", edgecolor=BG)
        ax2.axvline(np.mean(t5_fa), color=AMBER, linestyle="--", linewidth=1.8)
        ax2.axvline(np.mean(et5_fa), color=TEAL, linestyle="--", linewidth=2.0)
        ax2.set_title("FaithAudit Score Shift on Fresh Test (n=512)")
        ax2.set_xlabel("FaithAudit Score (Higher = Better Grounded & Specific)")
        ax2.set_ylabel("Number of Reviews")
        ax2.legend(loc="upper right")
        ax2.grid(True)
    else:
        ax2.axis("off")

    fig.suptitle("ROUGE-Faithfulness Decoupling & Grounding Distribution Shift", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_dir / "02_rouge_vs_faithfulness_decoupling.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_length_frontier(repo_root: Path, out_dir: Path) -> Path:
    holdout = read_json(repo_root / "results/research-v2/holdout_v2_evaluation.json")
    systems = holdout["systems"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3), dpi=200)
    order = [
        ("vanilla_t5_greedy", CORAL, "o"),
        ("vanilla_t5_beam4", ROSE, "s"),
        ("entity_t5_greedy", AMBER, "^"),
        ("vanilla_t5_faith_rerank", VIOLET, "D"),
        ("entity_t5_faith_rerank", TEAL, "*"),
        ("lead_4_words", MUTED, "P"),
        ("tfidf_salient_span", GREEN, "X"),
        ("mmr_minilm_span", BLUE, "v"),
        ("lead_8_words", "#7e95b5", "p"),
        ("lead_16_words", "#5c708f", "h"),
    ]

    for key, color, marker in order:
        if key not in systems:
            continue
        w = systems[key]["word_count"]["mean"]
        rl = systems[key]["rougeL"]["mean"]
        fa = systems[key]["faith_audit_score"]["mean"]
        sal = systems[key]["entity_salience_recall"]["mean"]
        sz = 200 if marker == "*" else 95
        ax1.scatter([w], [rl], color=color, marker=marker, s=sz, label=SYSTEM_LABELS.get(key, key), zorder=4, edgecolors="#0b0f17", linewidths=0.8)
        ax2.scatter([w], [fa], color=color, marker=marker, s=sz, label=SYSTEM_LABELS.get(key, key), zorder=4, edgecolors="#0b0f17", linewidths=0.8)

    ax1.set_title("Output Length vs. Title Overlap (ROUGE-L) — Holdout v2")
    ax1.set_xlabel("Mean Summary Length (Words)")
    ax1.set_ylabel("ROUGE-L F1")
    ax1.grid(True)

    ax2.set_title("Output Length vs. FaithAudit Score — Holdout v2")
    ax2.set_xlabel("Mean Summary Length (Words)")
    ax2.set_ylabel("FaithAudit Composite Score")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=8.3, ncol=1, frameon=True)

    fig.suptitle("Isolating Model Architecture from Output Length (Holdout v2, n=512)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_dir / "03_length_vs_quality_frontier.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_ablation(repo_root: Path, out_dir: Path) -> Path:
    abl = read_json(repo_root / "results/research-v2/validation_ablation.json")
    rows = abl["ablation_results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    decoding_order = ["greedy", "beam4_mle", "rerank_light", "rerank_balanced", "rerank_strict"]
    x = np.arange(len(decoding_order))
    short_labels = ["Greedy", "Beam-4\nMLE", "FaithRerank\nLight", "FaithRerank\nBalanced", "FaithRerank\nStrict"]

    for model_key, color, marker, label in [
        ("vanilla_t5_small", AMBER, "o", "Vanilla T5-small"),
        ("entity_t5_small", TEAL, "s", "Entity-T5-small (Ours)"),
    ]:
        by_dec = {r["decoding"]: r["metrics"] for r in rows if r["model"] == model_key}
        fa_vals = [by_dec[d]["faith_audit_score"] for d in decoding_order]
        sal_vals = [by_dec[d]["entity_salience_recall"] for d in decoding_order]
        rl_vals = [by_dec[d]["rougeL"] for d in decoding_order]
        con_vals = [by_dec[d]["nli_contradicted_flag"] * 100.0 for d in decoding_order]

        ax1.plot(x, fa_vals, marker=marker, linewidth=2.3, color=color, label=f"{label} — FaithAudit")
        ax1.plot(x, sal_vals, marker=marker, linewidth=1.8, linestyle="--", color=color, alpha=0.8, label=f"{label} — Entity Salience")
        ax2.plot(x, con_vals, marker=marker, linewidth=2.3, color=color, label=f"{label} — NLI Contradictions (%)")
        ax2_twin = None
        for xi, rv in zip(x, rl_vals):
            ax2.annotate(f"R-L {rv:.3f}", (xi, con_vals[xi]), textcoords="offset points", xytext=(0, 8 if model_key == "vanilla_t5_small" else -15), ha="center", fontsize=8, color=color)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels)
    ax1.set_ylabel("Score (0 to 1, Higher is Better)")
    ax1.set_title("Validation Faithfulness & Entity Salience Ablation (n=512)")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels)
    ax2.set_ylabel("NLI Contradicted Summaries (%, Lower is Better)")
    ax2.set_title("Validation Contradiction Reduction vs. ROUGE-L (n=512)")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Validation-Only Decoding & Prompt Conditioning Ablation (Zero Holdout Leakage)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_dir / "04_validation_ablation_pareto.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_holdout_benchmark(repo_root: Path, out_dir: Path) -> Path:
    holdout = read_json(repo_root / "results/research-v2/holdout_v2_evaluation.json")
    systems = holdout["systems"]

    selected = [
        "vanilla_t5_greedy",
        "vanilla_t5_beam4",
        "entity_t5_greedy",
        "vanilla_t5_faith_rerank",
        "entity_t5_faith_rerank",
        "lead_4_words",
        "tfidf_salient_span",
        "mmr_minilm_span",
        "lead_16_words",
    ]
    selected = [k for k in selected if k in systems]
    labels = [SYSTEM_LABELS.get(k, k) for k in selected]
    y = np.arange(len(selected))

    panels = [
        ("rougeL", "ROUGE-L F1 ↑", BLUE, 1.0),
        ("entity_salience_recall", "Entity Salience ↑", GREEN, 1.0),
        ("faith_audit_score", "FaithAudit Score ↑", TEAL, 1.0),
        ("nli_contradicted_flag", "NLI Contradictions (%) ↓", CORAL, 100.0),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 5.8), dpi=200, sharey=True)
    for ax, (metric, title, color, scale) in zip(axes, panels):
        means = [systems[k][metric]["mean"] * scale for k in selected]
        lo_err = [max(0.0, (systems[k][metric]["mean"] - systems[k][metric]["ci_95"][0]) * scale) for k in selected]
        hi_err = [max(0.0, (systems[k][metric]["ci_95"][1] - systems[k][metric]["mean"]) * scale) for k in selected]

        bar_colors = [
            "#ffd166" if k == "entity_t5_faith_rerank" else color
            for k in selected
        ]
        ax.barh(y, means, xerr=[lo_err, hi_err], color=bar_colors, height=0.62, ecolor=TEXT, capsize=3, edgecolor="#0b0f17")
        ax.set_title(title)
        ax.grid(True, axis="x")
        max_right = max(m + he for m, he in zip(means, hi_err))
        pad = max_right * 0.03 + (0.3 if scale == 100.0 else 0.004)
        for yi, m, he in zip(y, means, hi_err):
            fmt = f"{m:.1f}%" if scale == 100.0 else f"{m:.3f}"
            ax.text(m + he + pad, yi, fmt, va="center", ha="left", fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, max_right * 1.28 + (1.4 if scale == 100.0 else 0.03))

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    axes[0].invert_yaxis()

    fig.suptitle("Locked Untouched Holdout v2 Benchmark (n=512, 95% Bootstrap CIs · Gold = Entity-T5 + FaithRerank)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = out_dir / "05_holdout_v2_benchmark.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_latency(repo_root: Path, out_dir: Path) -> Path:
    bench = read_json(repo_root / "results/research-v2/latency_benchmark.json")
    rows = bench["benchmarks"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=200)
    labels = [f"{r['device'].upper()}\nb{r['num_beams']}\nbs{r['batch_size']}" for r in rows]
    tput = [r["throughput_ex_per_sec"] for r in rows]
    p50 = [r["p50_ms_per_example"] for r in rows]
    p95 = [r["p95_ms_per_example"] for r in rows]
    colors = [TEAL if r["device"] == "cuda" else CORAL for r in rows]

    x = np.arange(len(rows))
    ax1.bar(x, tput, color=colors, width=0.62, edgecolor="#0b0f17")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Throughput (examples / sec, Higher is Better)")
    ax1.set_title("Inference Throughput: RTX 4050 CUDA vs. CPU")
    ax1.grid(True, axis="y")
    for xi, val in zip(x, tput):
        ax1.text(xi, val + max(tput) * 0.02, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    w = 0.36
    ax2.bar(x - w / 2, p50, width=w, color=BLUE, label="p50 Latency (ms/ex)", edgecolor="#0b0f17")
    ax2.bar(x + w / 2, p95, width=w, color=AMBER, label="p95 Latency (ms/ex)", edgecolor="#0b0f17")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Latency per Review (ms, Lower is Better)")
    ax2.set_title("Per-Review Inference Latency (p50 vs. p95)")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left")

    fig.suptitle(f"Measured Hardware Performance — {bench['model']} (n={bench['sample_size']} Holdout Reviews)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = out_dir / "06_latency_memory_benchmark.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def generate_all_figures(repo_root: str | Path) -> list[Path]:
    """Generate all diagnostic and benchmark figures under docs/figures/."""
    _apply_style()
    root = Path(repo_root).resolve()
    out_dir = root / "docs/figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    if (root / "results/research-v2/fresh_test_faith_audit.json").exists():
        generated.append(_plot_calibration(root, out_dir))
        generated.append(_plot_decoupling(root, out_dir))
    if (root / "results/research-v2/validation_ablation.json").exists():
        generated.append(_plot_ablation(root, out_dir))
    if (root / "results/research-v2/holdout_v2_evaluation.json").exists():
        generated.append(_plot_length_frontier(root, out_dir))
        generated.append(_plot_holdout_benchmark(root, out_dir))
    if (root / "results/research-v2/latency_benchmark.json").exists():
        generated.append(_plot_latency(root, out_dir))
    return generated
