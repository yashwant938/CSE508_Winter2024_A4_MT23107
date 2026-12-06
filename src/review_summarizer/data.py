"""Verified dataset loading, typed review records, and Holdout v2 split construction.

All historical splits from the reproducible GPT-2 pilot and T5 comparison are
preserved intact. Holdout v2 explicitly excludes every previously observed row
(train, validation, pilot test, legacy pilot, and fresh_test) plus exact and
5-word shingle Jaccard >= 0.8 near-duplicates.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import pickle
import re
from typing import Any, Iterable, Sequence

DATA_SHA256 = "7221e36e72c6d817dc8bc9ea30e8f274998dbb702fc82d8cc0fc6514ee76235c"

ALLOWED_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset({
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.numeric", "_frombuffer"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"),
    ("builtins", "slice"),
})


@dataclass(frozen=True)
class ReviewRecord:
    """Single review summarization example with visible prefix and reference title."""

    source_row: int
    review_text: str
    visible_review: str
    reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SafeDatasetUnpickler(pickle.Unpickler):
    """Restricted unpickler allowing only the expected pandas/numpy globals."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"Unexpected pickle global: {module}.{name}")
        return super().find_class(module, name)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def normalize_text(text: str) -> str:
    """Lowercase alphanumeric whitespace-normalized key for exact deduplication."""
    return " ".join(re.findall(r"\w+", str(text).casefold()))


def tokenize_words(text: str) -> list[str]:
    """Deterministic lowercase alphanumeric word tokenizer matching evaluate.py."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def load_verified_dataset(path: str | Path = "preprocessed_data.pkl") -> Any:
    """Load preprocessed_data.pkl after strict SHA-256 verification."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset artifact not found: {dataset_path}")
    payload = dataset_path.read_bytes()
    actual_hash = sha256_bytes(payload)
    if actual_hash != DATA_SHA256:
        raise ValueError(
            f"Dataset SHA-256 mismatch: expected {DATA_SHA256}, got {actual_hash}"
        )
    frame = SafeDatasetUnpickler(io.BytesIO(payload)).load()
    if list(frame.columns) != ["Summary", "Text"]:
        raise ValueError(f"Unexpected dataset columns: {list(frame.columns)}")
    return frame


def truncate_visible_review(tokenizer: Any, text: str, gpt2_input_tokens: int = 192) -> str:
    """Reproduce the exact GPT-2 192-token visible review prefix used in prior studies."""
    suffix_ids = tokenizer.encode(" TL;DR", add_special_tokens=False)
    ids = tokenizer.encode(str(text), add_special_tokens=False)[: gpt2_input_tokens - len(suffix_ids)]
    return str(tokenizer.decode(ids, clean_up_tokenization_spaces=False))


class ShingleNearDuplicateIndex:
    """Inverted index for exact 5-word shingle Jaccard near-duplicate detection."""

    def __init__(self, threshold: float = 0.8, shingle_size: int = 5) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        if shingle_size < 1:
            raise ValueError(f"shingle_size must be >= 1, got {shingle_size}")
        self.threshold = threshold
        self.shingle_size = shingle_size
        self._sets: list[set[tuple[str, ...]]] = []
        self._index: dict[tuple[str, ...], set[int]] = defaultdict(set)

    def shingles(self, text: str) -> set[tuple[str, ...]]:
        tokens = tokenize_words(text)
        k = self.shingle_size
        if len(tokens) < k:
            return set()
        return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}

    def add(self, text: str) -> None:
        s = self.shingles(text)
        doc_id = len(self._sets)
        self._sets.append(s)
        for sh in s:
            self._index[sh].add(doc_id)

    def matches(self, text: str) -> bool:
        s = self.shingles(text)
        if not s:
            return False
        overlaps: Counter[int] = Counter()
        for sh in s:
            for doc_id in self._index.get(sh, ()):
                overlaps[doc_id] += 1
        n_query = len(s)
        for doc_id, inter in overlaps.items():
            union = n_query + len(self._sets[doc_id]) - inter
            if union > 0 and (inter / union) >= self.threshold:
                return True
        return False


def load_split_records(
    frame: Any,
    manifest_path: str | Path,
    split_name: str,
    tokenizer: Any | None = None,
    gpt2_input_tokens: int = 192,
) -> list[ReviewRecord]:
    """Load ReviewRecord instances for a named split from a protocol manifest."""
    manifest = read_json(manifest_path)
    if split_name not in manifest.get("splits", {}):
        raise KeyError(f"Split '{split_name}' not found in {manifest_path}")
    records: list[ReviewRecord] = []
    for entry in manifest["splits"][split_name]:
        idx = int(entry["row"])
        text = str(frame.iloc[idx]["Text"])
        summary = str(frame.iloc[idx]["Summary"])
        visible = (
            truncate_visible_review(tokenizer, text, gpt2_input_tokens)
            if tokenizer is not None
            else text
        )
        records.append(
            ReviewRecord(
                source_row=idx,
                review_text=text,
                visible_review=visible,
                reference=summary,
            )
        )
    return records


def assert_holdout_disjoint(manifest: dict[str, Any]) -> None:
    """Validate that holdout_v2 has zero overlap with all historical/fresh splits or itself."""
    excluded_rows = {int(r["row"]) for r in manifest["excluded_records"]}
    excluded_review = {r["review_sha256"] for r in manifest["excluded_records"]}
    excluded_visible = {r["visible_sha256"] for r in manifest["excluded_records"]}

    holdout = manifest["splits"]["holdout_v2"]
    seen_rows: set[int] = set()
    seen_review: set[str] = set()
    seen_visible: set[str] = set()

    for entry in holdout:
        row = int(entry["row"])
        rev_h = entry["review_sha256"]
        vis_h = entry["visible_sha256"]
        if row in excluded_rows or row in seen_rows:
            raise ValueError(f"Holdout v2 row collision detected: row={row}")
        if rev_h in excluded_review or rev_h in seen_review:
            raise ValueError(f"Holdout v2 review hash collision detected: row={row}")
        if vis_h in excluded_visible or vis_h in seen_visible:
            raise ValueError(f"Holdout v2 visible text hash collision detected: row={row}")
        seen_rows.add(row)
        seen_review.add(rev_h)
        seen_visible.add(vis_h)


def build_holdout_v2_manifest(
    frame: Any,
    prior_manifest_path: str | Path,
    tokenizer: Any,
    seed: int = 20261206,
    sample_size: int = 512,
    gpt2_input_tokens: int = 192,
    near_duplicate_jaccard: float = 0.8,
) -> dict[str, Any]:
    """Construct a brand-new untouched 512-review Holdout v2 split with strict deduplication.

    Excludes ALL historical rows from prior_manifest_path (`historical_exclusions` +
    `splits.train` + `splits.validation` + `splits.fresh_test`) and applies both exact
    and 5-word Jaccard >= near_duplicate_jaccard filtering on the GPT-2 visible prefix.
    """
    prior = read_json(prior_manifest_path)
    excluded_row_ids: set[int] = set()
    for item in prior.get("historical_exclusions", []):
        excluded_row_ids.add(int(item["row"]))
    for split_rows in prior.get("splits", {}).values():
        for item in split_rows:
            excluded_row_ids.add(int(item["row"]))

    excluded_records: list[dict[str, Any]] = []
    seen_review: set[str] = set()
    seen_visible: set[str] = set()
    near_index = ShingleNearDuplicateIndex(threshold=near_duplicate_jaccard, shingle_size=5)

    for idx in sorted(excluded_row_ids):
        text = str(frame.iloc[idx]["Text"])
        visible = truncate_visible_review(tokenizer, text, gpt2_input_tokens)
        rec = {
            "row": idx,
            "review_sha256": sha256_text(normalize_text(text)),
            "visible_sha256": sha256_text(normalize_text(visible)),
        }
        excluded_records.append(rec)
        seen_review.add(rec["review_sha256"])
        seen_visible.add(rec["visible_sha256"])
        near_index.add(visible)

    remaining = [i for i in range(len(frame)) if i not in excluded_row_ids]
    remaining.sort(key=lambda i: sha256_text(f"holdout_v2:{seed}:{i}"))

    selected: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()

    for idx in remaining:
        summary = frame.iloc[idx]["Summary"]
        text = frame.iloc[idx]["Text"]
        if not isinstance(text, str) or not isinstance(summary, str) or not text.strip() or not summary.strip():
            skipped["empty"] += 1
            continue
        visible = truncate_visible_review(tokenizer, text, gpt2_input_tokens)
        rev_h = sha256_text(normalize_text(text))
        vis_h = sha256_text(normalize_text(visible))
        if rev_h in seen_review or vis_h in seen_visible:
            skipped["exact_duplicate"] += 1
            continue
        if near_index.matches(visible):
            skipped["near_duplicate"] += 1
            continue
        selected.append(
            {
                "row": idx,
                "review_sha256": rev_h,
                "visible_sha256": vis_h,
                "summary_words": len(tokenize_words(summary)),
                "visible_words": len(tokenize_words(visible)),
            }
        )
        seen_review.add(rev_h)
        seen_visible.add(vis_h)
        near_index.add(visible)
        if len(selected) == sample_size:
            break

    if len(selected) < sample_size:
        raise RuntimeError(
            f"Only found {len(selected)} eligible unseen rows; required {sample_size}."
        )

    manifest = {
        "schema_version": "2.0",
        "data_sha256": DATA_SHA256,
        "prior_manifest_sha256": sha256_file(prior_manifest_path),
        "seed": seed,
        "gpt2_input_tokens": gpt2_input_tokens,
        "near_duplicate_jaccard": near_duplicate_jaccard,
        "excluded_count": len(excluded_records),
        "skipped": dict(skipped),
        "excluded_records": excluded_records,
        "splits": {
            "train": prior["splits"]["train"],
            "validation": prior["splits"]["validation"],
            "fresh_test": prior["splits"]["fresh_test"],
            "holdout_v2": selected,
        },
    }
    assert_holdout_disjoint(manifest)
    return manifest


def iter_fresh_test_examples(fresh_test_path: str | Path) -> list[dict[str, Any]]:
    """Return the 512 recorded fresh_test examples from results/t5-comparison/fresh_test.json."""
    payload = read_json(fresh_test_path)
    examples = payload.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"Invalid or empty examples list in {fresh_test_path}")
    return examples
