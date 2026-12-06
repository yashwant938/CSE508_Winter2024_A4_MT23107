"""Zero-external-framework HTTP REST API & static UI server for FaithAudit Explorer 2.0."""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from review_summarizer.baselines import CorpusIdfModel, MiniLmBiEncoder
from review_summarizer.data import read_json
from review_summarizer.faithfulness import FaithAuditEvaluator, NliFaithfulnessVerifier

MAX_BODY_BYTES = 64 * 1024


class FaithAuditService:
    """Thread-safe container for evaluation state and precomputed results."""

    def __init__(self, repo_root: Path, enable_neural: bool = False) -> None:
        self.repo_root = repo_root.resolve()
        self.enable_neural = enable_neural
        self.dashboard_path = self.repo_root / "demo/faith-audit-dashboard.html"

        fresh_path = self.repo_root / "results/research-v2/fresh_test_faith_audit.json"
        holdout_path = self.repo_root / "results/research-v2/holdout_v2_evaluation.json"
        self.fresh_data = read_json(fresh_path) if fresh_path.exists() else None
        self.holdout_data = read_json(holdout_path) if holdout_path.exists() else None

        # Fit IDF from Phase A fresh_test or fallback to committed results/t5-comparison/fresh_test.json
        legacy_fresh = self.repo_root / "results/t5-comparison/fresh_test.json"
        if self.fresh_data:
            seed_texts = [ex["visible_review"] for ex in self.fresh_data["examples"]]
        elif legacy_fresh.exists():
            seed_texts = [ex["visible_review"] for ex in read_json(legacy_fresh)["examples"]]
        else:
            seed_texts = [
                "great coffee everyday morning taste flavor",
                "good dog treats healthy food snack",
                "organic tea bags delicious aroma",
            ]
        self.idf_model = CorpusIdfModel.fit(seed_texts, min_df=2 if len(seed_texts) >= 20 else 1)
        encoder = MiniLmBiEncoder() if enable_neural else None
        nli = NliFaithfulnessVerifier() if enable_neural else None
        self.evaluator = FaithAuditEvaluator(idf_model=self.idf_model, encoder=encoder, nli_verifier=nli)

    def analyze(self, review: str, summary: str, reference: str | None = None) -> dict[str, Any]:
        if not str(review).strip() or not str(summary).strip():
            raise ValueError("Both 'review' and 'summary' must be non-empty strings.")
        refs = [reference] if reference is not None and str(reference).strip() else None
        return self.evaluator.evaluate_batch([review], [summary], references=refs)[0]


def make_handler(service: FaithAuditService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "neural_enabled": service.enable_neural,
                        "fresh_loaded": service.fresh_data is not None,
                        "holdout_loaded": service.holdout_data is not None,
                    },
                )
                return

            if parsed.path in ("/", "/index.html"):
                if service.dashboard_path.exists():
                    self._send_html(service.dashboard_path.read_bytes())
                else:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "Dashboard not built yet. Run: review-summarizer build-dashboard"},
                    )
                return

            if parsed.path == "/api/summary":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "fresh_test": service.fresh_data["systems"] if service.fresh_data else None,
                        "holdout_v2": service.holdout_data["systems"] if service.holdout_data else None,
                        "calibration_72": service.fresh_data["audit_calibration_72"] if service.fresh_data else None,
                    },
                )
                return

            if parsed.path == "/api/examples":
                qs = parse_qs(parsed.query)
                split = qs.get("split", ["fresh"])[0]
                limit = min(100, max(1, int(qs.get("limit", ["10"])[0])))
                source = service.holdout_data if split == "holdout" else service.fresh_data
                examples = source["examples"][:limit] if source else []
                self._send_json(HTTPStatus.OK, {"split": split, "count": len(examples), "examples": examples})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/analyze":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY_BYTES:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid or oversized request body."})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                result = service.analyze(
                    review=body.get("review", ""),
                    summary=body.get("summary", ""),
                    reference=body.get("reference"),
                )
                self._send_json(HTTPStatus.OK, result)
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return Handler


def create_server(
    repo_root: str | Path = ".",
    host: str = "127.0.0.1",
    port: int = 8765,
    enable_neural: bool = False,
) -> ThreadingHTTPServer:
    service = FaithAuditService(Path(repo_root), enable_neural=enable_neural)
    return ThreadingHTTPServer((host, port), make_handler(service))


def run_server(
    repo_root: str | Path = ".",
    host: str = "127.0.0.1",
    port: int = 8765,
    enable_neural: bool = False,
) -> None:
    server = create_server(repo_root=repo_root, host=host, port=port, enable_neural=enable_neural)
    print(f"FaithAudit Explorer 2.0 listening on http://{host}:{port} (neural={enable_neural})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
