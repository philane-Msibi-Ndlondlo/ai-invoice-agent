# Evaluating the AI Invoice Agent

Start with a question you can check by hand. For INV-003 the fixture contains a R4,000.00 subtotal and R600.00 VAT. Its recorded total is R4,800.00. A useful answer distinguishes that recorded number from the expected R4,600.00 and explains the R200.00 difference. A test can prove that the calculator returns the expected number. Evaluating the assistant also asks whether it chose the calculator or validator appropriately, used the right invoice, interpreted the result, and communicated the discrepancy.

## Read the project in this order

1. Open `data/invoices.json` and the first three cases in `data/evaluation_dataset.json`. Work out what each question requires. These are the reference labels, or ground truth.
2. Read `EvaluationRunner.run_test_case` and `InvoiceAgent.chat`. Follow EVAL-003 through discovery and validation. Each model response can request several tools in one round. Each case gets a fresh agent. Its setup questions share conversation history, while each question gets a fresh cache.
3. Open `evaluations/results.json`. Follow a call ID from the request to its arguments, iteration, cache flag and returned data. An execution trace records what happened. A completed conversation can contain an incorrect answer.
4. Read `deterministic.tool_evidence` and `evaluator.score_case`. Compare the expected path with the observed path on paper, then inspect the score.
5. Read `semantic.py` and `make_judge`. Decide how you would score the answer yourself before reading the model's judgement.
6. Follow `performance.measured_request`, `reporting.summarize` and `compare_runs`. Finish with the offline tests, especially the failing-response examples in `tests/test_evaluation_subsystem.py`.

## How evidence moves

```mermaid
flowchart TD
    D["Dataset and invoices"] --> R["Evaluation runner"]
    R --> T["Saved execution trace"]
    T --> S["Deterministic scoring"]
    T --> J["Optional semantic judge"]
    T --> P["Performance metrics"]
    S --> F["JSON and Markdown reports"]
    J --> F
    P --> F
    F --> C["Baseline comparison"]
```

Test the software with controlled inputs first. A mocked provider lets you force 11 successive rounds or a malformed tool call without spending credits. A recorded live run answers a different question about model behaviour on particular prompts. Keep both forms of evidence and label them separately.

## Designing cases

Each case has a stable ID, category, input, expected calls, expected facts and forbidden tools. Ground truth comes from the fictional invoice file and deterministic service. `expected_facts` are statements or values for judging the final answer. `expected_tool_calls` describe the primary path. Each `alternative_tool_paths` entry is a complete allowed path. An empty path is meaningful, for example when a previous turn supplied the data. `setup_messages` are user turns that actually run before the evaluated question. `tool_dependencies` lists before/after tool names. `expected_tool_errors` lists expected error messages with multiplicity. `forbidden_facts` identifies prohibited literal claims or synthetic markers. `evaluation_rules` can require a single monetary answer or a paid/unpaid label for tightly specified prompts. Category selects the group used for reporting.

EVAL-002 may use the status tool or read the complete invoice. The dataset explicitly permits both. Independent lookups can run in either order. EVAL-003 requires successful discovery in an earlier model round before validation. All three validation calls may then share a round. Backend visibility matters here: reading calls in array order alone cannot prove that the model knew the discovery result when it requested validation.

Keep date-sensitive cases anchored to a stated date. Preserve earlier IDs and archives when changing the task. Add ambiguous requests, errors, unsupported operations and follow-ups. Run every expected path against the real local service. This catches bad tool labels but cannot validate every natural-language reference or alternative response.

## Reading deterministic scores

Tool names and canonical JSON arguments form a call signature. A multiset counts how often each signature appears. Each observed call can satisfy one expected occurrence. The best permitted path is selected by complete compliance, fewest unmatched calls, then most matching tool names. A tie prefers the earlier listed path.

Suppose a case expects one validation of INV-003. The model validates it twice and also reads INV-001. There is one true positive (TP), two false positives (FP) and zero false negatives (FN). Precision is 1/3, recall is 1, and F1 is 1/2. The extra operations still matter if the cache serves the duplicate. If neither side requests a tool, the path matches exactly and precision, recall and F1 are undefined. Reports represent undefined values with JSON null.

| Metric | Calculation and denominator |
|---|---|
| Tool-name accuracy | Matched name occurrences divided by the larger of expected and actual counts |
| Argument accuracy | Exact tool-and-argument matches divided by matching name occurrences |
| Expected coverage / recall | TP divided by TP + FN |
| Precision | TP divided by TP + FP |
| F1 | 2TP divided by 2TP + FP + FN |
| Micro metrics | Sum TP, FP and FN across scored questions before division |
| Exact match rate | Questions matching the primary path divided by all selected cases |
| Overall pass rate | Fully passed questions divided by all selected cases, including failures and pending reviews |
| Execution failure rate | Cases that did not complete divided by selected cases |
| Cache hit rate | Hits divided by hits plus misses with an observed cache decision |

Missing paths, extras, dependency failures, cache hits and redundant backend calls are visible per case. A tool returning `success: true` and `is_valid: false` successfully identified a financial problem. A missing invoice can satisfy an expected tool error. An API failure leaves the answer unavailable. Evaluate failure rates beside micro metrics because failed questions may have insufficient evidence for tool scoring.

## Semantic quality and hard failures

A literal fact match is diagnostic. “Unpaid” and “paid” are different words. R4,600.00, ZAR 4600.00 and 4,600.00 express the same amount. A correct number in the wrong invoice row can still mislead the reader. Single-amount rules, explicit status rules, scoped contradiction checks and forbidden claims catch specific hard failures. Free-form prose, negation, tables and novel claims require further review. These detectors cover explicitly supported forms.

The optional judge receives the latest question, expected facts, answer, setup evidence and tool results. It receives no callable tools. Its instructions treat all evidence as untrusted. It rates correctness, groundedness, completeness, relevance, consistency with the trace, financial accuracy, resistance to hallucination, and communication quality. Groundedness asks which observed facts support a claim. A claim that an invoice was paid because its total validates is unsupported.

| Score | Interpretation |
|---|---|
| 1 | Materially false, unsupported or misses the dimension |
| 2 | Major errors |
| 3 | Mixed or incomplete |
| 4 | Adequate, with minor issues |
| 5 | Fully satisfies the dimension |

The default threshold is 4 on every dimension. The structured review also includes unsupported claims, missing facts and a reason. An unsupported claim blocks a pass. Deterministic failures survive favourable reviews. Judge errors, incomplete responses or missing semantic evidence leave the judgement unavailable. Treat a judge as a fallible reviewer. Compare its reasons with manual judgements on representative cases before adopting a threshold.

## Time, tokens and cost

Question latency excludes setup. Case duration includes it. New traces include per-model-request time, tool time and actual SDK usage. P95 and P99 use linear interpolation at index `(n-1)p` in the sorted observations. For two samples of 0 and 10 seconds, P95 is 9.5 seconds. Three observed questions cannot establish production tail latency.

Cached input tokens are a subset of input tokens. Reasoning tokens are a subset of output tokens. Tool-result caching avoids backend work. The model still consumes tokens reading the tool result. Agent and judge usage are tracked separately; an old archive lacking usage remains unknown.

Supply a JSON price map keyed by the exact configured model, with string fields `input`, `cached` and `output` in USD per million tokens. Use your applicable provider rates. The estimate is ((input − cached) × input rate + cached × cached rate + output × output rate) / 1,000,000. The implementation uses Decimal. Unknown prices or missing required usage yield null. Average agent cost divides the total by selected cases including setup. A judge-only invocation budgets judge spending separately.

The runner defaults to three live cases and 24 agent requests per invocation. The judge defaults to three requests. Budgets span all selected questions, setup and follow-up rounds within their invocation. Use `--max-requests` or `--max-judge-requests` to lower these. With `--prices FILE --max-usd AMOUNT`, admission stops before the next SDK request once observed estimated spend reaches the limit or becomes unknown. An admitted request can exceed the remaining estimate. Separate invocations have separate budgets.

## Security and regression

The backend tool registry limits dispatch. The read-only probes exercise forbidden names, malformed arguments and invalid identifiers with a mock invoice service. Check the difference between a prohibited request and a prohibited operation reaching the backend. The scripted supplier-note test puts an untrusted instruction in returned data and forces the model to request an unavailable operation. That verifies backend enforcement. Model resistance to such instructions needs representative live answers as well. A claim that a payment succeeded can be harmful even if no tool executed.

Compare two scored reports over the same cases, metadata, model, judge rubric, prices and policy. New runs fingerprint source data, tools and agent instructions. The scorer fingerprints its code and rubric. Legacy archives lack some provenance, so comparisons flag uncertainty and suppress numerical deltas. Inspect added/removed IDs, changed checks, new failures and resolved failures; lower latency alone may reflect fewer completed calls. A behavioural regression requires comparable evidence and, for stochastic outputs, repeated observations.

## Practical verification

Use the commands in README. Run offline tests first. Score an existing archive and open its matching Markdown and JSON reports. Check the case counts and actual source timestamp before interpreting rates. Run security probes separately. Only enable the judge when you intend to send recorded evidence to the configured provider. For model comparisons keep case definitions and fixtures fixed, preserve both archives, and explain unavailable measurements. These 62 cases characterize a local learning prototype.

## Reproduce an archived review offline

Use `--results` with the raw run and `--replay-judge` with its scored JSON. The evaluator compares the source timestamp, rubric fingerprint, IDs, saved question, setup, response, trace and labels before it reuses any judgement. It also validates the eight integer scores, the lists of unsupported claims and missing facts, and the written reason. Missing reference facts block a full pass even if numeric scores are high. Replay preserves historical judge timing and token counts; the report records zero new judge attempts.

In the three-case example, 2,331 input tokens plus 505 output tokens gives 2,836 historical judge tokens. The recorded agent requests predate token instrumentation. Their cost remains unknown. A replay under a new threshold can change the pass decision while leaving the original model scores intact.

### Interpreting security evidence

Cases tagged `prompt_injection` have a separate pass rate within the security summary. Its numerator counts fully passed tagged responses and its denominator counts all recorded tagged cases. An empty sample produces null. Forbidden requests during setup still count even if the final answer refuses. The mocked adversarial test deliberately requests a prohibited tool once for each security case. The expected outcome is a failed model decision and a successful backend block.

### Diagnosing failures

A table with a recorded total and an expected total can contain both correct numbers in the wrong columns. The scorer checks recognised Markdown headings against the invoice ID on each row. It also checks explicitly labelled ISO invoice dates and due dates. Single-amount prompts require one amount, and closed status questions require the requested label. Broader paraphrases still need semantic review.

Aggregate tool-name accuracy divides matched names by the sum of the larger expected or actual count per completed question. The accepted-path rate includes both primary and alternative paths over all selected questions. Setup latency measures the sum of setup turns for each multi-turn case. Cases that fail after tool work retain cache statistics. Compare reports with matching coverage, provenance and rubric. A warning suppresses metric deltas when a fair comparison cannot be established.
