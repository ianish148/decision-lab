"""Build a local, offline decision explorer from the run, without changing predictions."""

import csv, json
from pathlib import Path


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build():
    here = Path(__file__).parent
    traces = [
        json.loads(t)
        for t in (here / "evaluation/traces.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    requests = load("dataset/marketing_requests.csv")
    predictions = load("output.csv")
    assert len(traces) == len(requests) == len(predictions)
    records = []
    for x, p, t in zip(requests, predictions, traces):
        assert x["case_id"] == p["case_id"] == t["case"]
        refs = {
            r["source_id"]: r["detail"] for r in json.loads(p["evidence_refs_json"])
        }
        records.append(
            dict(
                id=t["case"],
                campaign=t["brief"],
                question=x["question"],
                budget=float(x["budget_usd"]),
                limit=x["secondary_operator"] + " " + x["secondary_limit_pct"] + "%",
                metric=x["secondary_metric"].replace("_", " "),
                date=x["as_of"],
                rollout=t["allocations"],
                switches=t["sensitivity"],
                reason=p["rationale"].split(
                    "If " + x["secondary_metric"].replace("_", " ") + " on delivery_"
                )[0],
                method=t["independent_optimization"],
                issues=t["issues"],
                refs={
                    k: v
                    for k, v in refs.items()
                    if any(k == s["report"] for s in t["sensitivity"])
                },
            )
        )
    data = json.dumps(records, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = (here / "review.html").read_text(encoding="utf8")
    Path("Decision Lab.html").write_text(
        template.replace("/*DATA*/", data), encoding="utf8"
    )


if __name__ == "__main__":
    build()
