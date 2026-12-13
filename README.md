# Decision Lab

A campaign budget planner built for HackerRank Orchestrate, December 2026. The planner checks which ads qualify, allocates spend within client limits and shows how a change in evidence could move the budget.

## Run locally

Use Python 3.12. Place the original dataset/ directory from the [HackerRank starter repository](https://github.com/interviewstreet/hackerrank-orchestrate-december26) next to code/. The dataset and generated submission files are excluded from this repository.

```sh
python -m pip install -r code/requirements.txt
python code/test_checks.py
python code/main.py
python code/review.py
```

Open **Decision Lab.html** to explore budget switches. The first run downloads the CLIP encoders and tokenizer. See the [implementation guide](code/README.md) for offline setup and limitations.

## Local evaluation

The submitted run matched the allocation tuples for 37 of 37 worked examples. Across 500 scored requests, the agent identified 635 hypothetical switches. In 36 requests, a one-count change could alter the allocation. These are internal checks and sensitivity measurements. HackerRank determines the competition score.

The pipeline uses SQLite, CLIP, RapidOCR, PyAV and SciPy HiGHS. Developed with OpenAI Codex.
