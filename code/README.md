# Campaign planner

Run from the starter checkout with Python 3.12. Unpack this archive into code/ alongside the original dataset/ directory. Use a clean environment.

    python -m pip install -r code/requirements.txt
    python code/main.py

The CLI runs the sample comparison first, clears inference caches and counters, then generates output.csv, code/evaluation/traces.jsonl, evaluation.md and usage_report.md. Both Markdown reports live in code/evaluation/. The Python entry point agent.plan(request) returns an eight-field record and its retrieved context. It takes one dictionary from marketing_requests.csv. Only the CLI evaluation step reads the worked plans.

## Local inference

The first run fetches the Xenova/clip-vit-base-patch32 tokenizer.json and quantized text and vision ONNX encoders from Hugging Face, around 156 MB. For offline inference set CLIP_DIR to a directory containing tokenizer.json, text_model_quantized.onnx and vision_model_quantized.onnx. vision.py verifies SHA-256 hashes. RapidOCR uses its packaged models. No campaign data is sent to a model endpoint. CPU execution uses no sampling. Small differences in frame decoding, OCR, or floating point inference are possible across platforms.

## How decisions are made

1. Retrieve the campaign brief, case scopes, explicitly requested reference extracts and relevant comparison arms. Join deliveries to catalog entries and reports by ID. Keep snapshots available by the cutoff, filter effective limits, and separate confirmed events from upstream activity. Signed reconciliations supersede operational dashboard totals.
2. Apply eligibility, audit, minimum sample and capacity constraints. Compute rates from counts before rounding. Keep incomplete evidence distinct from measured zero. For fixed cohorts use explicit worst-case bounds when provided.
3. For placement reviews, contrast visual descriptions using CLIP on local stills or frames from the delivered time range. Supplement that score with OCR, caption, catalog, CTA, language and format checks. For address restrictions, inspect the location of the postal code relative to the allowed crop. Prompt pairs are domain vocabulary. No case IDs or answer lookups drive allocation.
4. Rank divisible spend by outcomes per dollar or contribution per dollar after costs, subject to scope, variant and shared ceilings. This assumes constant marginal productivity within each approved cap. Compare indivisible quotes on floored projections. Enumerate mutually exclusive bundles and feasible standalone combinations when the client supplies fixed projections.
5. Read both arms of published experiments. Sum counts before dividing when assignment is reconcilable. Avoid claiming a single cause for a package change. Separate proposed tests from booked spend. Use the remaining balance for feasibility, including setup fees, assignment capacity and review delays.

## Evaluation and limits

The evaluator compares exact allocation tuples against worked examples and checks each scored trace for record joins, latest reports, cutoff, arithmetic, funding vetoes, spend conservation, alternative placements, arm coverage, test design and stated feasibility. The exchange check applies to divisible spend. Sample matches and internal checks do not estimate hidden judge accuracy. Some checks share agent retrieval and eligibility flags. Visual ranking is relative, so a close match can still be wrong. Sparse frames can miss transient text. Test language and quote parsing follow the supplied forms and need review on new contract formats. No free-form text generator is required.

To run negative controls after setup, use python code/test_checks.py.
## Decision Lab and independent tests

Run python code/review.py after the main run and open Decision Lab.html locally. Filter by one-count switches or cases that reserve the whole budget. Each alternative changes a single secondary numerator while holding its denominator and other inputs fixed. The planner computes the exact integer boundary for either inequality, replays the allocation there and verifies that a one-count move back restores the original plan. A small margin flags a decision worth monitoring. It cannot predict how likely a revision is. Pooled arms, partial reports and fixed bundles are excluded from this analysis.

The evaluation trace also records two perturbations per scored case. A fabricated future outcome must stay out of retrieval. Inflating clicks to impressions must leave qualified-outcome decisions unchanged. These tests operate in memory. The original dataset stays intact. HiGHS solves a continuous linear program using independently recomputed objective coefficients on the same approved placements. Separate enumeration checks indivisible alternatives. Bundle projections use their original dedicated solver. Neither method independently verifies the creative clearance or business interpretation.

For the regression suite, run python code/test_checks.py. It includes pricing shorthand, reversed ordering for unequal returns, both directions of a percentage constraint, and an intentionally suboptimal booking.
