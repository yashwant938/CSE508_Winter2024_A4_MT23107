import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from build_demo import DEMO, records, render
from predict import checkpoint, compare


class DemoTests(unittest.TestCase):
    def test_portable_file_is_current(self):
        expected = render(records())
        self.assertEqual((DEMO / "review-lab.html").read_text(encoding="utf8"), expected)
        with ZipFile(DEMO / "review-lab.zip") as archive:
            self.assertEqual(archive.namelist(), ["review-lab.html"])
            self.assertEqual(archive.read("review-lab.html"), expected.encode("utf8"))

    def test_audits_join_by_row_and_system(self):
        rows = records()
        self.assertEqual(len(rows), 512)
        audited = [row for row in rows if "audit" in row]
        self.assertEqual(len(audited), 24)
        for row in audited:
            self.assertEqual(set(row["audit"]), set(row["predictions"]))
            for entry in row["audit"].values():
                self.assertEqual(entry["source_row"], row["source_row"])

    def test_review_text_survives_html_embedding(self):
        rows = [{"text": "</script> & café"}]
        data = render(rows).split('id="data" type="application/json">')[1].split("</script>")[0]
        self.assertNotIn("<", data)
        self.assertEqual(json.loads(data), rows)

    def test_blank_input_rejected_before_loading_models(self):
        for review, reference in [(" ", None), ("hello", "")]:
            with self.assertRaisesRegex(ValueError, "contain text"):
                compare(review, reference, None, None, "cpu")

    def test_manifest_must_cover_weights_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoint_sha256.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                checkpoint(root)

    def test_changed_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "checkpoint"
            folder.mkdir()
            hashes = {}
            for name in ["config.json", "tokenizer.json", "model.safetensors"]:
                (folder / name).write_bytes(b"example")
                hashes[name] = hashlib.sha256(b"example").hexdigest()
            (root / "checkpoint_sha256.json").write_text(json.dumps(hashes))
            self.assertEqual(checkpoint(root), str(folder))
            (folder / "model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Artifact changed"):
                checkpoint(root)
