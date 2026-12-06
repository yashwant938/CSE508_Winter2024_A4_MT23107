"""Offline integrity tests for recorded research-v2 artifacts, Holdout v2 disjointness, and assets."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_summarizer.data import assert_holdout_disjoint, read_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "results/research-v2"


class ResearchV2IntegrityTests(unittest.TestCase):
    def test_holdout_v2_manifest_is_strictly_disjoint_and_512_rows(self) -> None:
        manifest = read_json(V2_DIR / "holdout_v2_manifest.json")
        assert_holdout_disjoint(manifest)
        self.assertEqual(len(manifest["splits"]["holdout_v2"]), 512)
        self.assertGreaterEqual(manifest["excluded_count"], 7965)

    def test_holdout_v2_evaluation_matches_manifest_and_ablation_hashes(self) -> None:
        ev = read_json(V2_DIR / "holdout_v2_evaluation.json")
        manifest = read_json(V2_DIR / "holdout_v2_manifest.json")
        self.assertEqual(ev["sample_size"], 512)
        self.assertEqual(ev["manifest_sha256"], sha256_file(V2_DIR / "holdout_v2_manifest.json"))
        self.assertEqual(ev["validation_ablation_sha256"], sha256_file(V2_DIR / "validation_ablation.json"))
        self.assertEqual(
            [ex["source_row"] for ex in ev["examples"]],
            [r["row"] for r in manifest["splits"]["holdout_v2"]],
        )

    def test_phase_a_calibration_provenance_matches_sealed_pr2_artifacts(self) -> None:
        phase_a = read_json(V2_DIR / "fresh_test_faith_audit.json")
        self.assertEqual(phase_a["sample_size"], 512)
        self.assertEqual(
            phase_a["input_provenance"]["fresh_test_sha256"],
            sha256_file(ROOT / "results/t5-comparison/fresh_test.json"),
        )
        self.assertEqual(
            phase_a["input_provenance"]["detail_audit_sha256"],
            sha256_file(ROOT / "results/t5-comparison/detail_audit.json"),
        )
        cal = phase_a["audit_calibration_72"]
        self.assertEqual(cal["total_audited_outputs"], 72)
        self.assertGreater(
            cal["error_detection_all_72"]["hallucination_risk"]["roc_auc"],
            cal["error_detection_all_72"]["rougeL_inverted"]["roc_auc"],
        )

    def test_figures_dashboard_and_demo_media_exist(self) -> None:
        expected = [
            ROOT / "docs/figures/01_audit_calibration_roc.png",
            ROOT / "docs/figures/02_rouge_vs_faithfulness_decoupling.png",
            ROOT / "docs/figures/03_length_vs_quality_frontier.png",
            ROOT / "docs/figures/04_validation_ablation_pareto.png",
            ROOT / "docs/figures/05_holdout_v2_benchmark.png",
            ROOT / "docs/figures/06_latency_memory_benchmark.png",
            ROOT / "docs/demo/faith-audit-demo.mp4",
            ROOT / "docs/demo/demo-preview.gif",
            ROOT / "docs/demo/dashboard_fresh_pump.png",
            ROOT / "demo/faith-audit-dashboard.html",
        ]
        for path in expected:
            self.assertTrue(path.exists(), f"Missing expected artifact: {path}")
            self.assertGreater(path.stat().st_size, 1024, f"Artifact unexpectedly small: {path}")


if __name__ == "__main__":
    unittest.main()
