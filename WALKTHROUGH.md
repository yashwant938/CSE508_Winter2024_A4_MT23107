# A three-minute walkthrough

## 1. Open with the engineering question

“I compared a decoder-only model and an encoder-decoder model on short review titles. Both improved average title overlap over copying the first 16 words. Then I checked what shoppers would actually learn from those titles. That changed how I would evaluate the next version.”

[Download Review Lab](https://github.com/yashwant938/CSE508_Winter2024_A4_MT23107/raw/refs/heads/main/demo/review-lab.html) and open the saved HTML file in a browser. If the browser displays source, save the file as `review-lab.html`. It works offline and uses recorded predictions. No model installation is needed.

## 2. Demonstrate one failure

1. Start on row **38556**. The reference is “SYRUP PUMP.” Both models wrote “Great syrup.” Each gets **0.50** ROUGE-L F1. The longer baseline gets **0.25** and keeps both selected facts.
2. Open **Inspect claims** and the two selected facts. Point out how one matching word can reward a title that changes the product.
3. Type **Syrup pump dispenses the right amount** in the title box. Then shorten it to **Syrup pump**. The shorter version gets a perfect overlap score while losing the dispensing detail.
4. Filter to **Audited reviews**. Export the 24 cases as JSON, or search for **12239** to discuss a different failure. Reset before quoting whole-test results.

## 3. Explain the decision

Across 512 reviews, GPT-2 won 87 pairwise ROUGE-L comparisons, T5 won 88, and 337 tied. A tie means equal scores and can include two different titles with zero overlap. The paired 95% interval for T5 minus GPT-2 crossed zero. One training seed per model leaves training variability unresolved.

I would keep both as experimental baselines. Before choosing a model for shoppers, I would collect detail-bearing targets, compare outputs at similar lengths, and get independent blinded ratings for product identity, unsupported claims, and usefulness. I would tune on validation data and reserve a new test set.

## Run a new review through both models

Use the environment in [REPRODUCING.md](REPRODUCING.md) and the two completed training directories described in [COMPARISON.md](COMPARISON.md). Each needs its checkpoint folder and checkpoint_sha256.json. Weights are excluded from Git. Substitute your actual run directories.

```bash
python predict.py --gpt2-run runs/pilot-2026-11-13 --t5-run runs/t5-2026-11-14 --review "The coffee stayed hot for three hours, but the lid leaked in my bag." --reference "Hot coffee, leaky lid"
```

CPU is the default. Add `--device cuda` for a compatible GPU. Omit `--reference` to generate without scoring. The command checks the saved file hashes, loads local weights, applies the shared input budget, and prints JSON including the visible text and truncation flag. The reference is used only for scoring. Free-form input may differ from the preprocessed training distribution.

In a CPU demonstration with the original checkpoints, GPT-2 produced “My bag was leaking” and T5-small produced “The coffee was hot for three hours.” Ask which detail a shopper would need. This is one illustrative input outside the benchmark.

## Questions worth preparing for

**Why did you mask the GPT-2 prompt?** The prompt conditions the generated title. Ignoring prompt and padding labels directs the loss toward title tokens and the real end token. T5 receives the review through its encoder and predicts targets through its decoder.

**How did you prevent leakage?** I excluded previously used rows, checked normalized reviews and the text visible after truncation, and screened similar prefixes using five-word shingles. Only text and titles survived preprocessing, so I cannot guarantee product-disjoint splits.

**Why greedy decoding?** On validation, T5 greedy scored 0.1347 versus 0.1311 for four beams. I selected greedy before opening the fresh test. The comparison covers those two settings.

**What would break at scale?** The CLI loads weights on each invocation. For repeated traffic I would load once per worker, bound input and queue sizes, batch compatible requests, and measure cold starts, p95 latency, memory, and quality under load. The reported warm batch throughput excludes startup.

**What can another engineer verify?** The [report](results/t5-comparison/REPORT.md) links the frozen split, paired intervals, and single-agent audit. The browser rebuild checks audit totals. The Python tests recompute saved scores and check the generated demo for drift.

## Verify locally

```bash
python build_demo.py
python -m unittest discover -s tests -v
```

For the optional browser checks, install Playwright for Node and Chromium, then run `node tests/browser.cjs`. Set `BROWSER_CHANNEL=chrome` to use installed Chrome. The checks exercise offline filtering, export, scoring parity and four viewport widths.
