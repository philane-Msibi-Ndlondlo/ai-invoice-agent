# AI Invoice Agent

From the project root, use the project's virtual environment. The evaluation guide covers ground truth, scoring, security probes, budgets and interpretation.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m app.evaluation.evaluator --deterministic-only --report
.venv/bin/python -m app.evaluation.evaluator --security
.venv/bin/python -m app.evaluation.evaluator --compare BASELINE.json CURRENT.json
.venv/bin/python -m app.main
```

Live commands use the existing OpenAI configuration. These examples select a single agent case or enable semantic review of an existing run.

```bash
.venv/bin/python -m app.evaluation.evaluation_runner --test-id EVAL-002 --limit 1 --max-requests 4 --results evaluations/targeted.json
.venv/bin/python -m app.evaluation.evaluator --results evaluations/targeted.json --enable-judge --max-judge-requests 1 --threshold 4
```

Use `--judge-model MODEL` for an independent judge. Both live commands support `--prices FILE --max-usd AMOUNT`. Each scoring run writes dated JSON and Markdown beside its source. For metric definitions and a walkthrough, read [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md).

Replay archived semantic reviews offline from the matching raw evidence and scored JSON.

```bash
.venv/bin/python -m app.evaluation.evaluator --results evaluations/results.json --replay-judge evaluations/scores-20261206T103214Z-l6qjd3hf.json
```

Use the original timestamped raw archive if a later run has replaced results.json. Replaying a review validates its evidence, rubric and schema before scoring.
