"""Compare local fine-tuned checkpoints on a new review without network access."""
import argparse
import json
from pathlib import Path

from compare_summarizers import generate_t5
from comparison_data import assert_hashes, read_json, visible_review
from evaluate import baseline, generate_batch, rouge_scores

ROOT = Path(__file__).resolve().parent


def checkpoint(run):
    folder = run / "checkpoint"
    hashes = read_json(run / "checkpoint_sha256.json")
    required = {"model.safetensors", "config.json", "tokenizer.json"}
    if not required.issubset(hashes):
        raise ValueError("Incomplete checkpoint manifest")
    assert_hashes(folder, hashes)
    return str(folder)


def compare(review, reference, gpt_run, t5_run, device):
    if not review.strip() or (reference is not None and not reference.strip()):
        raise ValueError("Review and optional reference must contain text")
    gpath, tpath = checkpoint(gpt_run), checkpoint(t5_run)
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    config = read_json(ROOT / "configs/t5_comparison.json")
    budget = config["gpt2_input_tokens"]
    gtok = AutoTokenizer.from_pretrained(gpath, local_files_only=True, padding_side="left")
    gtok.pad_token = gtok.eos_token
    visible = visible_review(gtok, review, budget)
    options = dict(local_files_only=True, use_safetensors=True)
    gpt = AutoModelForCausalLM.from_pretrained(gpath, attn_implementation="eager", **options).to(device).eval()
    gpt.config.use_cache = True
    title = generate_batch(gpt, gtok, [review], budget, config["target_tokens"])[0]
    del gpt
    ttok = AutoTokenizer.from_pretrained(tpath, local_files_only=True)
    t5 = AutoModelForSeq2SeqLM.from_pretrained(tpath, **options).to(device).eval()
    t5.config.use_cache = True
    predictions = {
        "gpt2": title,
        "t5_small": generate_t5(t5, ttok, [visible], config, 1)[0].strip(),
        "lead_16_words": baseline(visible),
    }
    result = {"visible_review": visible, "truncated": visible != review, "predictions": predictions}
    if reference is not None:
        result["reference"] = reference
        result["scores"] = {k: rouge_scores(v, reference) for k, v in predictions.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpt2-run", type=Path, required=True)
    parser.add_argument("--t5-run", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--review", required=True)
    parser.add_argument("--reference", help="Optional title used only after generation")
    args = parser.parse_args()
    try:
        result = compare(args.review, args.reference, args.gpt2_run, args.t5_run, args.device)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
