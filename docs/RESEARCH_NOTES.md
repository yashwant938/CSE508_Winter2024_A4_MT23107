# Research Notes: Novelty Positioning, Literature Context, and Failure Taxonomy

## 1. Problem Formulation & Motivation

Short-title generation for product reviews (Amazon Fine Food Reviews; median review length 36 words, median title length 4 words) exhibits a severe **ROUGE–Faithfulness Decoupling** that standard academic summarization benchmarks overlook:

1. **Noisy Reference Prior:** Human-written Amazon review titles are heavily skewed toward 2–3 word sentiment clichés (`"Great product"`, `"Yummy"`, `"Love it"`). Maximum likelihood estimation (MLE) fine-tuning of both causal (GPT-2, 124M) and encoder-decoder (T5-small, 60.5M) transformers therefore concentrates posterior mass on generic praise (`21.5%–30.9%` cliché collapse).
2. **Metric Blindness:** Unstemmed ROUGE-1/ROUGE-L F1 rewards generic partial word overlap (`"Great syrup"` scores `0.50` ROUGE-L against `"SYRUP PUMP"`) while failing to penalize missing product identity or catastrophic sentiment reversals (`"My dog loves them"` on an illness review).
3. **Output-Length Confound:** Prior comparisons contrasted 2.8-word neural outputs against 13.5-word `Lead-16` prefixes, confounding model architecture with verbosity.

## 2. Positioning Relative to Literature & Industry Practice

| Area | Established Literature / Industry Practice | What This Repository Contributes (Evidence-Backed) |
|---|---|---|
| **Faithfulness Metrics** | SummaC (Laban et al., 2022), QAFactEval (Fabbri et al., 2022), FactCC (Kryściński et al., 2020), AlignScore (Zha et al., 2023) evaluate long-form news summaries (CNN/DM, XSum). | **`FaithAudit`** adapts multi-signal verification specifically to *ultra-short noisy product review titles* (2–6 words), combining Corpus-IDF entity salience, negation-scoped polarity conflict, MiniLM semantic source alignment, and DeBERTa-v3-small NLI, **empirically calibrated** directly against 72 claim-audited outputs ($\rho = +0.593 / +0.552$ vs. ROUGE-L $\rho = -0.055$; `3.27×` higher error PR-AUC). |
| **Inference-Time Reranking** | Minimum Bayes Risk (MBR) decoding (Bertsch et al., 2023), NLI-guided reranking (Falke et al., 2019; Wan et al., 2023). | **`FaithRerank`** combines normalized sequence log-prob, NLI entailment/contradiction, Corpus-IDF entity salience, polarity conflict penalty, and cliché suppression. Controlled 2×2 validation + untouched `Holdout v2` ablation proves reranking—not beam search or prompt conditioning alone—drives the `-67%` contradiction reduction ($p = 0.0005$). |
| **Entity Conditioning** | CTRLsum (He et al., 2022) and keyword-guided seq2seq summarization. | **Honest negative/nuanced finding:** Prepending unsupervised train-fitted TF-IDF key terms (`Entity-T5`) *without* reranking does not overcome MLE cliché collapse under greedy decoding (`0.4194` vs. `0.4254` FaithAudit), but enriches the N-best candidate pool so `Entity-T5 + FaithRerank` achieves the strongest overall faithfulness (`0.5620`), lowest contradictions (`5.7%`), and lowest clichés (`13.5%`). |
| **Reproducible ML Engineering** | Sealed data splits, cryptographic artifact checks, nonparametric paired testing (Dror et al., 2018). | Strict 4-way split isolation (`7,965` historical rows + exact/5-word Jaccard $\ge 0.8$ near-duplicates excluded from `Holdout v2`), SHA-256 manifest verification, 2,000-resample paired bootstrap CIs, two-sided permutation tests, and 46 offline CI tests. |

## 3. Architectural Trade-Offs

1. **Extractive (`MMR-MiniLM` / `Lead-K`) vs. Abstractive (`Entity-T5 + FaithRerank`):**
   - Extractive spans (`6.4` words) guarantee `1.000` lexical grounding and `0.488` entity salience with low contradictions (`4.7%`), but read as clipped review fragments rather than natural headlines and score lower on ROUGE-L (`0.1032` vs. `0.1365`) and reference similarity (`0.3238` vs. `0.3569`).
   - `Entity-T5 + FaithRerank` preserves natural 2.8-word headline fluency and achieves the highest ROUGE-L (`0.1365`) while cutting contradictions by 67% (`17.4% → 5.7%`).
2. **Latency vs. Faithfulness:**
   - Greedy `Vanilla T5-small` achieves `72.97 ex/s` (`13.7 ms/ex`, `1,177 MB` VRAM) on RTX 4050 (`bs=16`).
   - `Entity-T5 + FaithRerank` runs at `14.66 ex/s` (`68.2 ms/ex`, `2,312 MB` VRAM) due to 6-beam generation + DeBERTa-v3-small NLI scoring across candidates—a ~5× latency cost that is practical for offline catalog pipelines or async review indexing, and can be reduced via distilled NLI or ONNX/INT8 quantization.
3. **Zero-Dependency Serving vs. Heavy Web Stacks:**
   - The local REST API (`server.py`) uses Python's stdlib `ThreadingHTTPServer`, avoiding FastAPI/Uvicorn dependency bloat while serving both `/api/analyze` and the offline-portable `demo/faith-audit-dashboard.html`.

## 4. Documented Failure-Mode Taxonomy (Remaining Open Problems)

1. **Candidate-Pool Exhaustion (Row 38556 — Torani Syrup Pump):** When all $K=6$ beam hypotheses omit the core product noun (`pump`) and repeat `"Great syrup"`, post-hoc reranking cannot synthesize a missing entity. *Fix path:* Lexically constrained beam search or DPO training against cliché-heavy negatives.
2. **Zero-Shot NLI Blindness on Noisy Stopword-Stripped Text (Row 34732 — Bitter Honey):** Because `preprocessed_data.pkl` strips stopwords and punctuation (`"honey actually smells quite bitter acidic ... stick domestic"`), DeBERTa-v3-small assigns `0.839` entailment to `"Better than domestic honey"` (inverting the comparison). *Fix path:* Fine-tune an NLI verifier on claim-decomposed e-commerce reviews or evaluate on raw unstripped Amazon text.
3. **Short-Text Polarity Ambiguity:** Sarcastic or mixed reviews (`"Arrived on time, tastes bland"`) challenge both lexicon polarity rules and single-sentence NLI verifiers, underscoring why human-in-the-loop claim audits remain essential for high-stakes deployments.

## 5. Future Research Roadmap

1. **Preference Optimization (DPO / SimPO) Using `FaithAudit` Rewards:** Replace inference-time 6-beam NLI reranking with training-time alignment so single-pass greedy decoding achieves `< 6%` contradictions at `70+ ex/s` (zero reranking latency overhead!).
2. **Product-Disjoint Raw-Text Benchmark:** Move from preprocessed `Text`/`Summary` pickles to full Amazon Reviews metadata (`asin`, `star_rating`, `verified_purchase`) with strict product-ID disjoint splits and rating-calibrated sentiment verification.
3. **Multi-Annotator Human Factuality Study:** Expand the 24-review single-agent audit to a 200-review dual-blind human annotation benchmark with inter-annotator agreement (Krippendorff's $\alpha$) across GPT-2, T5, `Entity-T5 + FaithRerank`, and zero-shot instruction-tuned LLMs (e.g., Qwen2.5-3B / Llama-3.2-3B).
4. **ONNX Runtime / INT8 Quantization:** Export `Entity-T5-small` + distilled NLI verifier to ONNX INT8 for `< 20 ms` CPU serving.
