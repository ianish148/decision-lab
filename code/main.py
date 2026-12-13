import csv, json
from pathlib import Path
from agent import D, read, plan, vision
from evaluation.main import verify, key

E = Path(__file__).resolve().parent / "evaluation"


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def run():
    samples = {
        x["case_id"]: json.loads(x["allocations_json"])
        for x in read("sample_output.csv")
    }
    misses = []
    for x in read("sample_marketing_requests.csv"):
        y, _ = plan(x)
        if key(y[1]) != key(samples[x["case_id"]]):
            misses.append(x["case_id"])
    print("Sample exact allocation misses", misses, flush=True)
    for tool in [vision.language, vision.visual, vision.lettering]:
        tool.cache_clear()
    vision.usage.clear()
    requests = read("marketing_requests.csv")
    header = (D / "output.csv").read_text(encoding="utf-8-sig").strip().split(",")
    report = [
        "# Campaign evaluation",
        "",
        f"Worked examples matched exactly on allocation for {len(samples) - len(misses)}/{len(samples)} cases. Differences: "
        + (", ".join(misses) or "none."),
        "",
        "PASS means the automated checks on source joins, report dates, arithmetic, approval flags, spend, test structure and references succeeded. It does not certify the interpretation of artwork, attribution or unrestricted prose. REVIEW names failed checks. See traces.jsonl for tool results.",
        "",
        "| Case | Verdict | Evidence and decision |",
        "|---|---|---|",
    ]
    from stress import oracle, replay
    from collections import Counter

    checks = Counter()
    failed = 0
    with (
        open("output.csv", "w", encoding="utf8", newline="") as f,
        (E / "traces.jsonl").open("w", encoding="utf8") as traces,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for i, x in enumerate(requests):
            out, rows = plan(x)
            issues = verify(x, out, rows)
            opt = oracle(x, rows, out[1])
            robustness = replay(x, rows, out[1])
            changes = rows[0]["sensitivity"]
            checks[opt["method"]] += 1
            checks["thresholds"] += len(changes)
            checks["cases with switches"] += bool(changes)
            checks["one-count switches"] += any(t["delta"] == 1 for t in changes)
            if abs(opt.get("gap", 0)) > 1e-6:
                issues.append("objective gap")
            for label, passed in robustness.items():
                checks[label] += passed
                if not passed:
                    issues.append(label)
            failed += bool(issues)
            writer.writerow([encode(z) if isinstance(z, list) else z for z in out])
            detail = [
                dict(
                    delivery=r["j"],
                    scope=r["s"]["scope_id"],
                    outcome=r["o"].get("report_id"),
                    secondary=r["h"].get("report_id"),
                    limit=r["lim"].get("limit_id"),
                    comparison=r["b"].get("comparison_id"),
                    window_ms=r["window"],
                    similarity=r.get("similarity"),
                    cue=r.get("cue"),
                    ocr=r.get("ocr"),
                    veto=r["reasons"],
                    score=r["score"],
                )
                for r in rows
            ]
            traces.write(
                encode(
                    dict(
                        case=x["case_id"],
                        brief=x["campaign_id"],
                        cutoff=x["as_of"],
                        tools=detail,
                        sensitivity=changes,
                        independent_optimization=opt,
                        perturbations=robustness,
                        allocations=out[1],
                        unallocated=out[2],
                        issues=issues,
                    )
                )
                + "\n"
            )
            verdict = "REVIEW " + ", ".join(issues) if issues else "PASS"
            report.append(
                f"| {x['case_id']} | {verdict} | {len(rows)} deliveries through {x['as_of']}, {len(out[5])} comparisons. "
                + out[-1].replace("|", "/").replace("\n", " ")
                + " |"
            )
            if i % 100 == 0:
                print(i, flush=True)
    report[2:2] = [
        "## Decision stress tests",
        "",
        *["- " + k + " = " + str(v) for k, v in checks.items()],
        "",
        "The LP verifies the best continuous objective conditional on the agent’s eligibility flags and caps. Fixed projections use the original bundle enumeration. A switch is a hypothetical change to one numerator with denominator held fixed. Both the switch and the adjacent non-switch are replayed. This is sensitivity analysis, not a confidence interval. Each request also replays an impossible future result and inflated click counts.",
        "",
    ]
    print(checks)
    (E / "evaluation.md").write_text("\n".join(report) + "\n", encoding="utf8")
    n = len(requests)
    u = vision.usage
    t = u["tokens"]
    (E / "usage_report.md").write_text(
        f"""# Inference usage for {n} scored requests

| Local model | Calls | Input text tokens | Generated tokens | Estimated API cost |
|---|---:|---:|---:|---:|
| Xenova CLIP ViT-B/32 quantized text encoder | {u["text"]} | {t} | 0 | $0 |
| Xenova CLIP ViT-B/32 quantized vision encoder | {u["vision"]} | 0 | 0 | $0 |
| RapidOCR ONNX default pipeline | {u["ocr"]} | 0 | 0 | $0 |
| Total | {u["text"] + u["vision"] + u["ocr"]} | {t} | 0 | $0 |

Total {t} tokens, {t / n:.3f} tokens per request. Estimated API spend $0 per request and $0 overall. Inference runs locally. Excludes development, sample validation, downloads, hardware and electricity. Token counts include CLIP special tokens on cache misses. Vision processed {u["frames"]} frames. OCR counts pipeline invocations, not internal detection and recognition stages. Images, OCR characters and embedding vectors are not billed language tokens.
""",
        encoding="utf8",
    )
    with open("output.csv", encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == header
        parsed = list(reader)
    assert [z["case_id"] for z in parsed] == [x["case_id"] for x in requests] and len(
        set(z["case_id"] for z in parsed)
    ) == n
    for z in parsed:
        for k, v in z.items():
            if k.endswith("_json"):
                array = json.loads(v)
                assert isinstance(array, list) and all(
                    isinstance(a, dict) for a in array
                )
    print(n, "requests;", failed, "review;", u)


if __name__ == "__main__":
    run()
