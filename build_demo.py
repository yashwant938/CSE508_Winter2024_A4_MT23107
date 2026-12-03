"""Build the portable review explorer from the frozen comparison artifacts."""
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from pathlib import Path

from score_detail_audit import score_audit

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/t5-comparison"
DEMO = ROOT / "demo"


def records():
    def load(name):
        return json.loads((DATA / (name + ".json")).read_text(encoding="utf8"))

    result, facts, audit = map(load, ("fresh_test", "detail_facts", "detail_audit"))
    if score_audit(result, facts, audit) != load("detail_scores")["scores"]:
        raise ValueError("Audit totals differ from the report")
    rows = {r["source_row"]: r for r in result["examples"]}
    if len(rows) != result["sample_size"] or len(rows) != len(result["examples"]):
        raise ValueError("Missing or duplicate reviews")
    for item in facts["examples"]:
        row = rows[item["source_row"]]
        row.update(facts=item["facts"], audit={})
    for item in audit["reviews"]:
        rows[item["source_row"]]["audit"][item["system"]] = item
    return list(rows.values())


def render(rows):
    payload = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = (DEMO / "template.html").read_text(encoding="utf8")
    return template.replace("/*APP*/", (DEMO / "app.js").read_text(encoding="utf8")).replace("<!--DATA-->", payload)


if __name__ == "__main__":
    page = render(records()).encode("utf8")
    (DEMO / "review-lab.html").write_bytes(page)
    with ZipFile(DEMO / "review-lab.zip", "w") as archive:
        archive.writestr(ZipInfo("review-lab.html"), page, compress_type=ZIP_DEFLATED)
