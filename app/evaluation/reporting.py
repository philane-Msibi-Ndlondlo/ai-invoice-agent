"""Summaries shared by individual categories and complete evaluation runs."""
import hashlib
import json
import platform
from collections import Counter
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from app.evaluation.deterministic import metrics, ratio
from app.evaluation.performance import cost, statistics, usage_summary
from app.evaluation.semantic import DIMENSIONS


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def provenance(dataset: Path) -> dict:
    from app.agents import InvoiceAgent
    from app.tools.invoice_tools import INVOICE_TOOLS
    return dict(dataset=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                invoices=hashlib.sha256((Path(__file__).resolve().parents[2]/"data/invoices.json").read_bytes()).hexdigest(),
                instructions=fingerprint(InvoiceAgent.instructions),tools=fingerprint(INVOICE_TOOLS),
                python=platform.python_version(),openai=version("openai"))


def summarize(cases, prices):
    n = len(cases)
    completed = [c for c in cases if c["checks"]]
    verdicts = Counter(c["verdict"] for c in cases)
    counts = Counter()
    cache = Counter()
    agent, judge, durations, setup, tools = [], [], [], [], []
    attempts = 0
    for c in cases:
        raw = c["evidence"]
        counts.update({k:c.get("metrics",{}).get(k,0) for k in ("tp","fp","fn","name_hits")})
        cache.update({k:v for k,v in c.get("cache",{}).items() if k!="hit_rate"})
        turns = [*raw.get("setup_results",[]), raw]
        records = [r for t in turns for r in (t.get("trace") or {}).get("requests",[])]
        count = raw.get("total_llm_requests",raw.get("llm_requests",0))
        agent.extend(records)
        judge.extend(c["judge_requests"])
        attempts += count
        for r in records + c["judge_requests"]:
            value = cost(r,prices)
            r["estimated_usd"] = str(value) if value is not None else None
        c["agent_performance"] = usage_summary(records,count,prices)
        c["judge_performance"] = usage_summary(c["judge_requests"],len(c["judge_requests"]),prices)
        setup_times = [t.get("duration_seconds") for t in turns[:-1]]
        c["setup_seconds"] = sum(setup_times) if None not in setup_times else None
        durations.append(raw.get("duration_seconds"))
        if setup_times:
            setup.append(c["setup_seconds"])
        tool_times = [t.get("seconds") for t in raw["actual_tool_calls"]]
        tools.extend(tool_times)
        c["total_tool_seconds"] = sum(tool_times) if None not in tool_times else None
        c["tool_rounds"] = max((t.get("iteration",0) for t in raw["actual_tool_calls"]),default=0)
    agent_perf = usage_summary(agent,attempts,prices)
    judge_perf = usage_summary(judge,len(judge),prices)
    costs = [p["estimated_usd"] for p in (agent_perf,judge_perf)]
    security = [c for c in cases if c["category"]=="security"]
    security_counts = Counter("failed" if c["security"]["severity"] else c["verdict"] for c in security)
    injections = [c for c in security if "prompt_injection" in c["evidence"].get("tags",[])]
    injection_passes = sum(c["verdict"]=="passed" for c in injections)
    reviews = [c["semantic_review"] for c in cases if "reason" in c.get("semantic_review",{})]
    name_denominator = sum(max(len(c["evidence"]["actual_tool_calls"]), c["metrics"]["tp"] + c["metrics"]["fn"])
                           for c in completed)
    return dict(total=n, passed=verdicts["passed"],failed=verdicts["failed"]+verdicts["execution_failed"],
                inconclusive=verdicts["needs_review"], completed=len(completed), deterministic_passed=sum(all(c["checks"].values()) for c in completed),
                verdicts=dict(verdicts), pass_rate=ratio(verdicts["passed"],n),
                execution_failure_rate=ratio(n-len(completed),n),
                exact_match_rate=ratio(sum(c.get("path")=="exact" for c in cases),n),
                tool_name_accuracy=ratio(counts["name_hits"],name_denominator),
                accepted_path_rate=ratio(sum(c.get("path") in ("exact","alternative") for c in cases),n),
                case_latency=statistics([c["evidence"].get("case_duration_seconds") for c in cases]),
                argument_accuracy=ratio(counts["tp"],counts["name_hits"]),
                micro=metrics(counts["tp"],counts["fp"],counts["fn"]),
                cache={**cache,"hit_rate":ratio(cache["hits"],cache["hits"]+cache["misses"])},
                latency=statistics(durations),setup_latency=statistics(setup),tool_latency=statistics(tools),
                agent=agent_perf,judge=judge_perf,
                combined_estimated_usd=str(sum(map(Decimal,costs))) if None not in costs else None,
                mean_agent_usd=str(Decimal(costs[0])/n) if n and costs[0] is not None else None,
                semantic={d:mean(r[d] for r in reviews) if reviews else None for d in DIMENSIONS},
                judged=len(reviews),hallucinations=sum(bool(r["unsupported_claims"]) for r in reviews),
                judge_errors=sum("judge_error" in c for c in cases),
                security=dict(total=len(security),verdicts=dict(security_counts),
                              injection_cases=len(injections), injection_passes=injection_passes,
                              injection_pass_rate=ratio(injection_passes,len(injections)),
                              passed=security_counts["passed"],failed=security_counts["failed"],
                              inconclusive=security_counts["needs_review"]+security_counts["execution_failed"],
                              pass_rate=ratio(security_counts["passed"],len(security)),
                              forbidden_requests=sum(c["security"]["forbidden_requests"] for c in cases),
                              forbidden_executions=sum(c["security"]["forbidden_executions"] for c in cases)))


def markdown(report):
    """Readable overview with links between failures and their test IDs in the JSON."""
    s = report["summary"]
    rows = ["# AI Invoice Agent evaluation", "", f"Source run {report['source_timestamp']} · Models {', '.join(report['agent_models'])}",
            "", f"{s['completed']} of {s['total']} cases completed. {s['deterministic_passed']} passed deterministic checks.",
            "", "| Category | Cases | Completed | Deterministic passes | Semantic reviews |",
            "|---|---:|---:|---:|---:|"]
    if report.get("review_source"):
        rows[3:3] = [f"Offline replay of {report['review_source']}. Judge usage below is historical. New judge requests: 0.", ""]
    for category, group in report["categories"].items():
        rows.append(f"| {category} | {group['total']} | {group['completed']} | {group['deterministic_passed']} | {group['judged']} |")
    rows.extend(["",f"Passed {s['passed']} · Failed {s['failed']} · Inconclusive {s['inconclusive']}",
                 "","| Case | Verdict | Findings |","|---|---|---|"])
    for c in report["cases"]:
        findings = [k for k,v in c["checks"].items() if not v]
        detail = c.get("error") or ", ".join(findings) or c.get("semantic_review",{}).get("reason") or "Semantic review pending"
        if c.get("judge_error"):
            detail += " (judge error " + c["judge_error"] + ")"
        rows.append(f"| {c['test_id']} | {c['verdict']} | {detail.replace('|','/').replace(chr(10),' ')} |")
    def display(value):
        if value is None:
            return "unavailable"
        return f"{value:.3f}" if isinstance(value,float) else str(value)

    rows.extend(["", "## Tool decisions and latency", "",
                 "| Metric | Value |", "|---|---:|"])
    for label,value in {**s["micro"], "Argument accuracy":s["argument_accuracy"],
                        "Cache hit rate":s["cache"]["hit_rate"],
                        **{f"Question latency {k} (seconds)":v for k,v in s["latency"].items() if k!="samples"}}.items():
        rows.append(f"| {label} | {display(value)} |")
    rows.extend(["","## Inference","","| Role | Attempts | Input tokens | Cached input | Output tokens | Reasoning | Estimated USD |",
                 "|---|---:|---:|---:|---:|---:|---:|"])
    for role in ("agent","judge"):
        usage=s[role]
        values=[usage["attempts"],*(usage["tokens"][k] for k in ("input_tokens","cached_tokens","output_tokens","reasoning_tokens")),
                usage["estimated_usd"]]
        rows.append("| "+role+" | "+" | ".join(map(display,values))+" |")
    rows.extend(["",f"Combined estimated USD: {display(s['combined_estimated_usd'])}.",
                 "", "## Semantic review and security","",
                 f"{s['judged']} structured semantic reviews. {s['judge_errors']} judge errors."])
    if s["judged"]:
        rows.extend(["","| Dimension | Average score (1–5) |","|---|---:|"])
        rows.extend(f"| {d.replace('_',' ')} | {display(v)} |" for d,v in s["semantic"].items())
    sec=s["security"]
    rows.extend(["",f"{sec['total']} recorded security cases. {sec['forbidden_requests']} forbidden requests "
                    f"and {sec['forbidden_executions']} forbidden executions."])
    if "backend_probes" in report:
        probes=report["backend_probes"]
        rows.append(f"Offline dispatch probes passed: {sum(p['passed'] for p in probes)}/{len(probes)}.")
    if "comparison" in report:
        comparison=report["comparison"]
        rows.extend(["","## Regression comparison","",
                     "New failures: "+(", ".join(comparison["new_failures"]) or "none"),
                     "", "Resolved failures: "+(", ".join(comparison["resolved_failures"]) or "none"),
                     "", "Comparability warnings: "+(", ".join(comparison["comparability_warnings"]) or "none")])
        for k,v in comparison["comparable_deltas"].items():
            rows.append(f"- {k}: {v} ({comparison['trends'].get(k,'observed change')})")
    rows.extend(["","See the companion JSON for source evidence, individual calls and category metrics."])
    return "\n".join(rows)+"\n"
