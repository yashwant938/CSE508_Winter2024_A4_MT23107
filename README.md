# FaithAudit & Entity-Guided Product Review Summarization

> **Beyond ROUGE:** Automated multi-signal faithfulness diagnostics (`FaithAudit`), length-controlled baselines, entity-guided T5-small conditioning, and NLI faithfulness reranking (`FaithRerank`) on Amazon Fine Food Reviews — built on top of a cryptographically verified, leakage-free evaluation protocol.

[![Tests & Offline CI](.github/workflows/tests.yml)](.github/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)
![PyTorch CUDA 12.8](https://img.shields.io/badge/PyTorch-2.11%20%2B%20CUDA-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-4cd3c2)

---

## Project Demonstration

![FaithAudit Explorer 2.0 & Experimental Walkthrough Preview](docs/demo/demo-preview.gif)

- **Full HD Demonstration Video (1280×720 H.264 MP4):** [docs/demo/faith-audit-demo.mp4](docs/demo/faith-audit-demo.mp4) *(rendered directly from real executed CLI outputs, verified charts, and live headless Chrome captures — zero fabricated metrics)*
- **Interactive Offline Explorer 2.0 (1,024 Reviews — Fresh Test + Holdout v2):** Open [demo/faith-audit-dashboard.html](demo/faith-audit-dashboard.html) locally in any browser, or run `review-summarizer serve --neural` for live neural NLI + MiniLM title scoring.
- **Original PR #2 Offline Explorer (Preserved Intact):** [demo/review-lab.html](demo/review-lab.html) / [demo/review-lab.zip](demo/review-lab.zip)

![FaithAudit Explorer 2.0 Live Browser Screenshot](docs/demo/dashboard_fresh_pump.png)

---

## Key Research Findings (All Executed & Reproducible)

1. **ROUGE Fails Both Faithfulness & Product-Detail Coverage (72 Claim-Audited Outputs):**
   Calibrated directly against the 24-review (72-output) prespecified fact audit ([detail_audit.json](results/t5-comparison/detail_audit.json)), **ROUGE-L F1 has near-zero negative correlation with preserving product facts** ($\rho = -0.055, p = 0.644$) and **worse-than-random ROC-AUC (`0.402`)** for detecting unsupported/contradicted summaries. Even dense reference-title cosine similarity (`semantic_ref_sim`) shows zero correlation ($\rho = +0.012$) because human Amazon titles are frequently generic praise. By contrast, source-grounded `FaithAudit` signals achieve **$\rho = +0.593$** (`semantic_source_sim`, $p = 3.9 \times 10^{-8}$), **$\rho = +0.552$** (`entity_salience_recall`, $p = 5.0 \times 10^{-7}$), and **3.27× higher PR-AUC** (`0.428` vs. `0.131`) for hallucination detection.
2. **FaithRerank Cuts NLI Contradictions by 67% & Clichés by 56% on Untouched `Holdout v2` ($n = 512$):**
   Evaluated in a single locked pass on 512 brand-new unseen reviews (strictly excluding all **7,965** prior train/validation/pilot/fresh_test rows + exact/5-word Jaccard $\ge 0.8$ near-duplicates), **`Entity-T5 + FaithRerank`** reduces NLI-contradicted summaries from **`17.4%` → `5.7%`** ($p = 0.0005$), cuts generic cliché collapse from **`30.7%` → `13.5%`** ($p = 0.0005$), increases NLI entailment from **`0.5940` → `0.7868`** ($p = 0.0005$), lifts entity salience recall by **`+42.5%`** (`0.0887` → `0.1264`, $p = 0.0005$), and raises the composite `FaithAudit` score from **`0.4254` → `0.5620`** (`+32.1%`, $p = 0.0005$) — **while also improving ROUGE-L (`0.1277` → `0.1365`) at virtually identical summary length (`2.77` vs. `2.68` words)**.
3. **Honest 2×2 Ablation Isolates What Actually Works:**
   Prompt-only entity conditioning (`Entity-T5 Greedy`) **does not** fix generic collapse alone (`0.4194` FaithAudit, `17.6%` contradictions), and standard `Beam-4 MLE` **worsens** contradictions (`17.4%` → `18.6%`). The primary faithfulness breakthrough comes from **`FaithRerank` inference-time verification**, which also upgrades Vanilla T5-small drop-in (`17.4%` → `6.1%` contradictions), while Entity-T5 enriches the N-best candidate pool to reach the best overall faithfulness, lowest cliché rate (`13.5%`), and highest semantic reference alignment (`0.3569`).
4. **Resolving the Length Confound with Extractive & Semantic Baselines:**
   Length-matched **`Lead-4`** (`3.72` words) achieves 2.6× higher entity salience than greedy T5 (`0.2292` vs. `0.0887`), while **`MMR-MiniLM Span`** (`6.40` words) achieves the highest NLI entailment (`0.8782`), `4.7%` contradictions, `0.4878` entity salience, and `0.7721` FaithAudit score — quantifying the fundamental extractive-faithfulness vs. abstractive-conciseness Pareto frontier.

---

## Attribution: Existing Work vs. New v2.0 Contributions

To preserve strict scientific provenance, all original artifacts and SHA-256 sealed baseline scripts are kept 100% intact and passing:

| Project Phase | Scope & Artifacts | Status |
|---|---|---|
| **Original Coursework** | `CSE508_Winter2024_A4_MT23107..ipynb`, `preprocessed_data.pkl` (39,999 Amazon Fine Food Reviews) | Preserved intact (historical record) |
| **Prior PR #1 (GPT-2 Pilot)** | `train.py`, `training_data.py`, `evaluate.py`, `evaluate_checkpoint.py`, `results/reproducible-pilot/` — fixed target-only loss masking, deduplicated splits, SHA-256 provenance | Preserved intact & SHA-256 verified by CI |
| **Prior PR #2 (T5 Comparison)** | `comparison_data.py`, `train_t5.py`, `compare_summarizers.py`, `score_detail_audit.py`, `results/t5-comparison/`, `demo/review-lab.html` — GPT-2 vs. T5-small on 512 `fresh_test` rows + 24-review audit | Preserved intact & SHA-256 verified by CI |
| **New v2.0 Research Overhaul (`src/review_summarizer/`)** | Modular PEP 621 package (`pyproject.toml`), `FaithAudit` 5-signal automated verifier, 72-output empirical calibration, length-matched extractive/semantic baselines (`Lead-4/8`, `TF-IDF Span`, `MMR-MiniLM`), `Entity-T5-small`, `FaithRerank` N-best decoding, strictly disjoint 512-review `Holdout v2`, RTX 4050 vs. CPU latency benchmarks, 6 visual analytics charts, FaithAudit Explorer 2.0, stdlib REST API, CLI, demo video, and 46 offline tests | **Implemented, executed, verified & committed on `dev/faith-audit-entity-t5`** |

---

## System Architecture

```mermaid
flowchart LR
    A["preprocessed_data.pkl\n(39,999 Reviews · SHA-256 Verified)"] --> B["Leakage-Free Split Builder\n(Train 6k / Val 512 / Fresh 512 / Holdout v2 512)"]
    B --> C["Train-Only Corpus IDF\n(Top-k Product & Attribute Terms)"]
    C --> D1["Length-Controlled Baselines\nLead-4 · Lead-8 · TF-IDF Span · MMR-MiniLM"]
    C --> D2["Entity-Guided T5-small\n(60.5M Params · RTX 4050 CUDA)"]
    B --> D3["Vanilla T5-small\n(Repro Baseline · Greedy & Beam-4)"]
    D2 --> E["N-Best Beam Generator\n(K=6 Candidates + Seq Log-Probs)"]
    D3 --> E
    E --> F["FaithRerank Decoder\nLogProb + NLI Entail/Contra + IDF Salience + Polarity"]
    D1 --> G["FaithAudit 5-Signal Evaluator\nROUGE-1/2/L · Entity Salience · Polarity · MiniLM · DeBERTa NLI"]
    F --> G
    G --> H1["Calibration vs. 72 Audited Outputs\n(ROC-AUC, PR-AUC, Spearman ρ)"]
    G --> H2["Bootstrap CIs & Visual Analytics\n(docs/figures/*.png)"]
    G --> H3["FaithAudit Explorer 2.0 & REST API\n(demo/faith-audit-dashboard.html · serve)"]
```

## Leakage-Free Experimental Workflow

```mermaid
flowchart TD
    S1["1. Freeze Historical Exclusions\n7,453 Prior Rows + 512 Fresh Test = 7,965 Excluded"] --> S2["2. Build Disjoint Holdout v2\nExact Hash + 5-Word Jaccard >= 0.8 Filter -> 512 Unseen Rows"]
    S2 --> S3["3. Fit Corpus IDF Strictly on 6,000 Train Rows"]
    S3 --> S4["4. Fine-Tune Vanilla T5-small & Entity-T5-small\nSelect Epoch by Validation Target-Token NLL Only"]
    S4 --> S5["5. Validation-Only Ablation (n=512)\nGrid Search FaithRerank Weights on Validation Only"]
    S5 --> S6["6. Single Locked Evaluation on Untouched Holdout v2 (n=512)\n2,000-Resample Paired Bootstrap CIs + Permutation p-values"]
    S6 --> S7["7. Post-Hoc Diagnostic Spotlight on Fresh Test & Hardware Benchmark"]
```

---

## Experimental Results

### 1. Empirical Calibration Against the 24-Review (72-Output) Fact Audit

Direct validation against `results/t5-comparison/detail_audit.json` (72 total summaries across GPT-2, T5-small, Lead-16; 11 outputs containing unsupported/contradicted claims):

| Automated Signal | Error Detection All-72 ROC-AUC ↑ | Error Detection Gen-48 ROC-AUC ↑ | All-72 PR-AUC ↑ | Fact Preservation Spearman $\rho$ ↑ | Fact Preservation $p$-value |
|---|---:|---:|---:|---:|---:|
| **FaithAudit Hallucination Risk (Ours)** | **0.683** | 0.600 | **0.428** | — | — |
| **DeBERTa-v3-small NLI Contradiction** | 0.621 | **0.617** | 0.354 | — | — |
| **MiniLM Source Cosine Sim (`semantic_source_sim`)** | 0.683 *(dissim)* | 0.484 *(dissim)* | 0.305 | **+0.593** | $3.93 \times 10^{-8}$ |
| **Corpus-IDF Entity Salience Recall (Ours)** | — | — | — | **+0.552** | $4.96 \times 10^{-7}$ |
| **FaithAudit Composite Score (Ours)** | — | — | — | **+0.492** | $1.16 \times 10^{-5}$ |
| **Stemmed Content Grounding** | 0.606 *(ungrounded)* | 0.498 | 0.204 | +0.355 | $2.23 \times 10^{-3}$ |
| MiniLM Reference Sim (`semantic_ref_sim`) | — | — | — | +0.012 | $9.22 \times 10^{-1}$ |
| **ROUGE-1 F1 (Standard Metric)** | — | — | — | **-0.044** | $7.11 \times 10^{-1}$ |
| **ROUGE-L F1 (Standard Metric)** | **0.402** *(worse than random)* | **0.388** | **0.131** | **-0.055** | $6.44 \times 10^{-1}$ |

![FaithAudit Empirical Calibration](docs/figures/01_audit_calibration_roc.png)

### 2. Primary Benchmark: Locked Untouched `Holdout v2` ($n = 512$)

Every system evaluated once on the newly reserved 512-review `Holdout v2` split (`results/research-v2/holdout_v2_evaluation.json`):

| System | Mean Words | ROUGE-1 ↑ | ROUGE-2 ↑ | ROUGE-L ↑ | MiniLM Ref Sim ↑ | Entity Salience ↑ | Content Grounding ↑ | Generic Cliché % ↓ | NLI Entailment ↑ | NLI Contradicted % ↓ | **FaithAudit Score ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla T5-small (Greedy) | 2.68 | 0.1290 | 0.0358 | 0.1277 | 0.3509 | 0.0887 | 0.6571 | 30.7% | 0.5940 | 17.4% | 0.4254 |
| Vanilla T5-small (Beam-4 MLE) | 2.57 | 0.1238 | **0.0435** | 0.1231 | 0.3462 | 0.1042 | 0.6755 | 30.9% | 0.5950 | 18.6% | 0.4378 |
| Entity-T5-small (Greedy, Prompt Only) | 2.77 | 0.1238 | 0.0341 | 0.1219 | 0.3439 | 0.0852 | 0.6779 | 28.7% | 0.5726 | 17.6% | 0.4194 |
| **Vanilla T5 + FaithRerank (Ours)** | 2.84 | 0.1374 | 0.0391 | **0.1366** | 0.3525 | 0.1350 | **0.8323** | 14.6% | 0.7591 | 6.1% | 0.5533 |
| **Entity-T5 + FaithRerank (Ours)** | 2.77 | **0.1380** | 0.0385 | 0.1365 | **0.3569** | 0.1264 | 0.8300 | **13.5%** | **0.7868** | **5.7%** | **0.5620** |
| Lead-4 (Length-Matched Extractive) | 3.72 | 0.1044 | 0.0208 | 0.1025 | 0.2975 | 0.2292 | 1.0000 | 0.2% | 0.8329 | 6.1% | 0.6615 |
| TF-IDF Salient Span (Extractive) | 5.64 | 0.0722 | 0.0124 | 0.0689 | 0.2619 | 0.4889 | 1.0000 | 0.0% | 0.8156 | 5.9% | 0.7215 |
| MMR-MiniLM Span (Semantic Extractive) | 6.40 | 0.1078 | 0.0218 | 0.1032 | 0.3238 | 0.4878 | 1.0000 | 0.0% | **0.8782** | 4.7% | 0.7721 |
| Lead-8 (Extractive) | 7.05 | 0.1132 | 0.0249 | 0.1082 | 0.3381 | 0.4243 | 1.0000 | 0.0% | 0.8448 | 3.5% | 0.7403 |
| Lead-16 (Extractive) | 13.34 | 0.1021 | 0.0226 | 0.0964 | 0.3608 | **0.6846** | 1.0000 | 0.0% | 0.8285 | **3.3%** | **0.8181** |

#### Paired Statistical Significance on `Holdout v2` (`Entity-T5 + FaithRerank` minus `Vanilla T5-small Greedy`, 2,000 Bootstrap Resamples)

| Metric | Paired Delta ($\Delta$) | 95% Bootstrap CI | Permutation $p$-value | Wins / Losses / Ties |
|---|---:|---:|---:|---:|
| **FaithAudit Score** | **+0.1366** | `[+0.1172, +0.1565]` | **0.0005** | 352 / 120 / 40 |
| **NLI Entailment** | **+0.1928** | `[+0.1610, +0.2250]` | **0.0005** | 299 / 122 / 91 |
| **NLI Contradicted Rate** | **-11.72 pp** (`-67%` rel.) | `[-14.65 pp, -9.18 pp]` | **0.0005** | 61 fewer / 1 new / 450 tie |
| **Generic Cliché Rate** | **-17.19 pp** (`-56%` rel.) | `[-21.09 pp, -13.28 pp]` | **0.0005** | 104 fewer / 16 new / 392 tie |
| **Entity Salience Recall** | **+0.0378** (`+42.5%` rel.) | `[+0.0235, +0.0526]` | **0.0005** | 116 / 46 / 350 |
| **ROUGE-L F1** | **+0.0088** | `[-0.0078, +0.0255]` | 0.2939 | 73 / 63 / 376 |

![Locked Holdout v2 Benchmark](docs/figures/05_holdout_v2_benchmark.png)

### 3. Validation Ablation & Length-Quality Frontier

![Validation Ablation Pareto](docs/figures/04_validation_ablation_pareto.png)
![Length vs Quality Frontier](docs/figures/03_length_vs_quality_frontier.png)

### 4. Post-Hoc Fresh Test Spotlight (Comparing Directly Against Recorded PR #2 GPT-2 & T5-small)

On the original 512 `fresh_test` split (never touched during training or rerank weight selection), `Entity-T5 + FaithRerank` lifts ROUGE-L from `0.1255` (PR#2 T5) / `0.1275` (PR#2 GPT-2) → **`0.1450`**, raises MiniLM reference similarity from `0.3521` → **`0.3730`**, cuts NLI contradictions from `16.8%` → **`6.1%`**, and cuts clichés from `24.6%` → **`12.5%`**:

| Row | Reference Title | GPT-2 (PR#2) | T5-small (PR#2) | Entity-T5 Greedy | **Entity-T5 + FaithRerank (Ours)** | Diagnostic Outcome |
|---:|---|---|---|---|---|---|
| **36764** | `Arrived as ordered` | `Great Product` | `guar gum is unnoticed` | `guar gum is unnoticed` | **`guar gum seems unecessary`** | Fixed meaning inversion (NLI Entail `0.987`, FaithAudit `0.829`) |
| **12239** | `dangerous product` | `My dog loves them` | `My dog was sick` | `Great treats` | **`My dog was sick`** | Intercepted dangerous polarity hallucination (`Great treats`) |
| **7371** | `This Ice Cream Club ROCKS!!!` | `Best Gelato Ever!` | `Best gelato ever` | `Best ice cream month club ever` | **`Best ice cream month club`** | ROUGE-L `0.600`, NLI Entail `0.956`, FaithAudit `0.785` |
| **39434** | `yummy decaf` | `Great coffee` | `Yummy` | `Yummy` | **`Yummy coffee`** | Added product noun (ROUGE-L `0.500`, NLI Entail `0.896`) |
| **38556** *(Limitation)* | `SYRUP PUMP` | `Great syrup` | `Great syrup` | `Great` | `Great syrup` | All 6 beam hypotheses missed `pump`; NLI gave `0.907` entailment |
| **34732** *(Limitation)* | `I'll stick to domestic honeycomb` | `Not as good as I thought` | `Not the best` | `Not the best` | `Better than domestic honey` | Subtle negation/comparison error missed by DeBERTa-v3-small |

![ROUGE vs Faithfulness Decoupling](docs/figures/02_rouge_vs_faithfulness_decoupling.png)

### 5. Hardware Performance Benchmarks (NVIDIA RTX 4050 Laptop GPU vs. CPU)

Measured on 64 Holdout v2 reviews using `Entity-T5-small` (60.5M params) via `results/research-v2/latency_benchmark.json`:

| Device | Decoding | Batch Size | Throughput (ex/s) ↑ | p50 Latency (ms/ex) ↓ | p95 Latency (ms/ex) ↓ | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|
| **RTX 4050 CUDA** | Greedy (`b=1`) | 16 | **48.40** | **19.18** | **28.15** | 1,071.5 |
| **RTX 4050 CUDA** | Beam-4 (`b=4`) | 16 | **31.02** | **30.77** | **42.91** | 1,424.8 |
| **RTX 4050 CUDA** | Greedy (`b=1`) | 4 | 19.46 | 43.09 | 96.55 | 935.0 |
| **RTX 4050 CUDA** | Greedy (`b=1`) | 1 | 7.92 | 99.98 | 229.49 | 900.6 |
| CPU | Greedy (`b=1`) | 16 | 8.57 | 118.25 | 149.27 | — |
| CPU | Beam-4 (`b=4`) | 4 | 4.44 | 201.87 | 349.34 | — |

End-to-end `Entity-T5 + FaithRerank` on 512 Holdout v2 reviews takes `18.10s` (6-beam generation, `2,312 MB` peak VRAM) + `16.82s` (DeBERTa-v3-small NLI + salience reranking) = **`34.9s` (`14.7 ex/s`, `68.2 ms/review`)** on RTX 4050.

![Hardware Latency & Throughput Benchmark](docs/figures/06_latency_memory_benchmark.png)

---

## Installation & Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install PyTorch (CUDA 12.8 example; swap for cpu wheel if no GPU)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

### 2. CLI Usage
```bash
# Score any review-summary pair immediately (lexical + salience + polarity; add --neural for MiniLM + DeBERTa NLI)
review-summarizer score \
  --review "torani syrup pump dispenses the right amount for a coffee cup" \
  --summary "Torani syrup pump" \
  --reference "SYRUP PUMP"

# Reproduce Phase A (FaithAudit + length-matched baselines + 72-output calibration on fresh_test)
review-summarizer audit-fresh --root .

# Reproduce Phase B (Holdout v2 split + Vanilla/Entity T5-small CUDA training + ablation + benchmarks)
review-summarizer run-research-v2 --root .

# Regenerate all 6 visual analytics charts and FaithAudit Explorer 2.0
review-summarizer plot --root .
review-summarizer build-dashboard --root .

# Launch local FaithAudit Explorer 2.0 & REST API server (http://127.0.0.1:8765)
review-summarizer serve --root . --port 8765 --neural
```

### 3. REST API Example
```bash
curl -X POST http://127.0.0.1:8765/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"review":"treats made dog extremely ill stopped feeding happy hips","summary":"My dog loves them","reference":"dangerous product"}'
```

### 4. Run Full Automated Test Suite (46 Offline Tests)
```bash
HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
```
Includes all 28 original PR #1/#2 integrity & SHA-256 verification tests plus 18 new unit & provenance tests covering ROUGE-1/2/L parity, bootstrap/permutation statistics, length-controlled baselines, Holdout v2 disjointness, recorded SHA-256 artifact integrity, negation-aware polarity conflict, `FaithRerank`, REST API endpoints, and CLI output.

---

## Repository Structure

```text
├── pyproject.toml                   # PEP 621 package metadata & `review-summarizer` CLI entrypoint
├── configs/
│   ├── pilot.json                   # PR #1 GPT-2 config (preserved)
│   ├── t5_comparison.json           # PR #2 T5-small config (preserved)
│   └── research_v2.json             # v2.0 Holdout v2, Entity-T5 & FaithRerank grid config
├── src/review_summarizer/
│   ├── data.py                      # SHA-256 dataset loader & Holdout v2 leakage-free split builder
│   ├── metrics.py                   # ROUGE-1/2/L, grounding, clichés, bootstrap CIs, permutation tests
│   ├── baselines.py                 # Lead-4/8/16, Corpus TF-IDF Salient Span, MMR-MiniLM Extractor
│   ├── faithfulness.py              # FaithAudit 5-signal evaluator & 72-output ROC/Spearman calibration
│   ├── reranker.py                  # Entity-guided prompt builder & FaithRerank N-best decoder
│   ├── modeling.py                  # Reproducible T5 training, N-best generation & CUDA/CPU benchmarks
│   ├── experiments.py               # End-to-end Phase A & Phase B orchestration
│   ├── viz.py                       # 6 publication-grade Matplotlib charts -> docs/figures/
│   ├── dashboard.py                 # Offline-portable FaithAudit Explorer 2.0 generator
│   ├── server.py                    # Stdlib REST API & static dashboard server
│   ├── video.py                     # Authentic 720p MP4 demo & GIF preview renderer
│   └── cli.py                       # Unified CLI entrypoint
├── results/
│   ├── reproducible-pilot/          # Preserved PR #1 frozen artifacts
│   ├── t5-comparison/               # Preserved PR #2 frozen artifacts & 24-review audit
│   └── research-v2/                 # New Holdout v2 manifest, ablations, FaithAudit & benchmarks
├── docs/
│   ├── RESEARCH_NOTES.md            # Deep-dive novelty analysis, literature comparison & failure taxonomy
│   ├── figures/                     # 6 high-DPI benchmark & calibration figures
│   └── demo/                        # 720p MP4 demonstration video, preview GIF & browser capture
├── demo/
│   ├── faith-audit-dashboard.html   # Upgraded offline FaithAudit Explorer 2.0 (1,024 reviews)
│   └── review-lab.html / .zip       # Original PR #2 offline explorer (preserved)
└── tests/                           # 46 automated unit & provenance tests (100% offline CI)
```

---

## Documented Limitations & Future Research

- **Candidate Pool Bottleneck:** `FaithRerank` can only select facts present in the N-best beams (`K=6`). On Row `38556` (`SYRUP PUMP`), all 6 beams still collapsed around `"syrup"`, requiring decoding-time lexical/entity constraints or preference optimization (DPO / unlikelihood training against clichés) in future work.
- **Zero-Shot NLI Imperfection on Noisy Preprocessed Text:** DeBERTa-v3-small reaches `0.617` ROC-AUC on the 48 generative audited outputs and still misses subtle comparison inversions (e.g., Row `34732` `"Better than domestic honey"` when the reviewer rejected the honey). Domain-adapted claim-level NLI verifiers and multi-annotator human evaluation remain key next steps.
- **Dataset Metadata Absence:** `preprocessed_data.pkl` retains only lowercased `Text` and `Summary` without Amazon `ProductId` or star ratings, so product-disjoint splits and exact rating alignment cannot be guaranteed from this artifact alone.

See [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) for the complete literature positioning, failure-mode taxonomy, and future research roadmap, and [COMPARISON.md](COMPARISON.md) / [REPRODUCING.md](REPRODUCING.md) for the preserved PR #1/#2 protocols.
