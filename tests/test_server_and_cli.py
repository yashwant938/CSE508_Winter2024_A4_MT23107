"""Unit tests for the local REST API server and CLI scoring commands."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_summarizer.cli import main as cli_main
from review_summarizer.server import create_server


class ServerAndCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parents[1]
        self.server = create_server(repo_root=self.repo_root, host="127.0.0.1", port=0, enable_neural=False)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_health_and_analyze_endpoints(self) -> None:
        with urlopen(f"http://127.0.0.1:{self.port}/health") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["status"], "ok")

        payload = json.dumps(
            {
                "review": "torani syrup pump dispenses the right amount for a coffee cup",
                "summary": "Torani syrup pump",
                "reference": "SYRUP PUMP",
            }
        ).encode("utf-8")
        req = Request(
            f"http://127.0.0.1:{self.port}/api/analyze",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            out = json.loads(resp.read().decode("utf-8"))
            self.assertGreater(out["entity_salience_recall"], 0.4)
            self.assertAlmostEqual(out["rougeL"], 0.8, places=4)

    def test_analyze_rejects_empty_input(self) -> None:
        payload = json.dumps({"review": " ", "summary": "Great"}).encode("utf-8")
        req = Request(
            f"http://127.0.0.1:{self.port}/api/analyze",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req)
        self.assertEqual(ctx.exception.code, 400)

    def test_cli_score_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            rc = cli_main(
                [
                    "score",
                    "--review",
                    "treats made dog extremely ill stopped feeding happy hips",
                    "--summary",
                    "My dog loves them",
                    "--reference",
                    "dangerous product",
                ]
            )
        finally:
            sys.stdout = old_stdout
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertGreater(parsed["polarity_conflict"], 0.5)


if __name__ == "__main__":
    unittest.main()
