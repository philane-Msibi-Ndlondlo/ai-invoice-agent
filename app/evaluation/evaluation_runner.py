"""Run invoice-agent cases and persist their observed behaviour."""
import argparse
import json
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from graphlib import TopologicalSorter, CycleError
from pathlib import Path
from typing import Any

from app.evaluation.performance import Budget, load_prices
from app.evaluation.reporting import provenance
from dotenv import load_dotenv
from openai import OpenAIError

from app.agents import InvoiceAgent

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Record = dict[str, Any]


def _live_agent() -> InvoiceAgent:
    # One SDK call means one attempt, including when the provider is unreachable.
    return InvoiceAgent(max_retries=0)


def _decimal_string(value: object) -> str:
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"Unsupported result value: {type(value).__name__}")


class EvaluationRunner:
    """Execute independent conversations and collect evidence for later scoring."""

    def __init__(self, dataset_path: str | Path = "data/evaluation_dataset.json",
                 results_path: str | Path = "evaluations/results.json",
                 agent_factory: Callable[[], InvoiceAgent] = _live_agent) -> None:
        self.dataset_path = PROJECT_ROOT / dataset_path
        self.results_path = PROJECT_ROOT / results_path
        self.agent_factory = agent_factory

    def load_dataset(self) -> list[Record]:
        """Check the complete dataset before spending any API credits."""
        try:
            cases = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing evaluation dataset: {self.dataset_path}") from error
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {self.dataset_path}: {error}") from error
        if not isinstance(cases, list):
            raise ValueError("Dataset must be an array")

        seen = set()
        for index, case in enumerate(cases, 1):
            if not isinstance(case, dict):
                raise ValueError(f"Case {index} must be an object")
            for key in ("test_id", "category", "input"):
                if not isinstance(case.get(key), str) or not case[key].strip():
                    raise ValueError(f"Case {index}: missing or invalid {key}")
            test_id = case["test_id"]
            if test_id in seen:
                raise ValueError(f"Duplicate test ID: {test_id}")
            seen.add(test_id)
            for key in ("expected_facts", "forbidden_tools", "setup_messages"):
                values = case.get(key, [] if key == "setup_messages" else None)
                if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
                    raise ValueError(f"{test_id}: invalid {key}")
            calls = case.get("expected_tool_calls")
            if not isinstance(calls, list) or not all(
                isinstance(call, dict) and isinstance(call.get("name"), str)
                and call["name"].strip() and isinstance(call.get("arguments"), dict)
                for call in calls
            ):
                raise ValueError(f"{test_id}: invalid expected_tool_calls")
            for key in ("forbidden_facts", "expected_tool_errors", "tags"):
                values = case.get(key, [])
                if not isinstance(values, list) or not all(isinstance(v,str) and v.strip() for v in values):
                    raise ValueError(f"{test_id}: invalid {key}")
            alternatives = case.get("alternative_tool_paths", [])
            if not isinstance(alternatives,list):
                raise ValueError(f"{test_id}: invalid alternatives")
            for path in alternatives:
                if not isinstance(path,list) or not all(isinstance(c,dict) and isinstance(c.get("name"),str)
                    and c["name"].strip() and isinstance(c.get("arguments"),dict) for c in path):
                    raise ValueError(f"{test_id}: invalid alternative path")
            names = {c["name"] for path in [calls, *alternatives] for c in path}
            if names.intersection(case["forbidden_tools"]):
                raise ValueError(f"{test_id}: expected tool is forbidden")
            deps = case.get("tool_dependencies", [])
            if not isinstance(deps,list) or not all(isinstance(d,dict) and set(d)=={"before","after"}
                    and isinstance(d["before"],str) and isinstance(d["after"],str)
                    and d["before"] in names and d["after"] in names and d["before"]!=d["after"] for d in deps):
                raise ValueError(f"{test_id}: invalid tool_dependencies")
            for path in [calls, *alternatives]:
                path_names = {call["name"] for call in path}
                order = TopologicalSorter()
                for edge in deps:
                    if edge["after"] in path_names:
                        if edge["before"] not in path_names:
                            raise ValueError(f"{test_id}: path lacks prerequisite")
                        order.add(edge["after"], edge["before"])
                try:
                    order.prepare()
                except CycleError as exc:
                    raise ValueError(f"{test_id}: circular tool dependency") from exc
            rules = case.get("evaluation_rules", {})
            if not isinstance(rules,dict) or set(rules)-{"single_amount","required_status","memory_invoices"}:
                raise ValueError(f"{test_id}: invalid evaluation_rules")
            if "memory_invoices" in rules and (not isinstance(rules["memory_invoices"],list) or not all(isinstance(v,str) for v in rules["memory_invoices"])):
                raise ValueError(f"{test_id}: invalid memory_invoices")
            if "required_status" in rules and rules["required_status"] not in ("paid","unpaid"):
                raise ValueError(f"{test_id}: invalid required_status")
            if "single_amount" in rules:
                try:
                    valid_amount = Decimal(rules["single_amount"]).is_finite()
                except (InvalidOperation, TypeError):
                    valid_amount = False
                if not valid_amount:
                    raise ValueError(f"{test_id}: invalid single_amount")
        return cases

    @staticmethod
    def _run_turn(agent: InvoiceAgent, message: str) -> Record:
        """Time chat alone and freeze its mutable trace before the next turn."""
        response = None
        error = None
        start = time.perf_counter()
        try:
            response = agent.chat(message)
        except OpenAIError as exc:
            status, error = "api_error", type(exc).__name__
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
        finally:
            duration = time.perf_counter() - start

        trace = deepcopy(agent.last_trace)
        if error is None:
            status = trace["execution_status"]
            error = trace.get("error")
        calls = deepcopy(trace["tool_calls"])
        for call in calls:
            if isinstance(call["arguments"], str):
                try:
                    call["arguments"] = json.loads(call["arguments"])
                except json.JSONDecodeError:
                    # Keep malformed provider arguments verbatim as failure evidence.
                    continue
        return dict(input=message, actual_response=response, trace=trace,
                    actual_tool_calls=calls, cache_hits=sum(c["cache_hit"] is True for c in calls),
                    cache_misses=sum(c["cache_hit"] is False for c in calls),
                    llm_requests=trace["llm_requests"], duration_seconds=duration,
                    execution_status=status, error=error)

    def run_test_case(self, case: Record) -> Record:
        """Use one agent per case and keep setup observations separate from the question."""
        start = time.perf_counter()
        result = dict(deepcopy(case), setup_results=[], trace=None, actual_response=None,
                      actual_tool_calls=[], cache_hits=0, cache_misses=0, llm_requests=0,
                      duration_seconds=None, execution_status="error", error=None, model=None)
        stage = "initialization"
        try:
            agent = self.agent_factory()
            result["model"] = agent.openai_model
            stage = "setup"
            for message in case.get("setup_messages", []):
                turn = self._run_turn(agent, message)
                result["setup_results"].append(turn)
                if turn["execution_status"] != "completed":
                    result.update(execution_status=turn["execution_status"], error=turn["error"])
                    break
            else:
                stage = "question"
                result.update(self._run_turn(agent, case["input"]))
        except OpenAIError as exc:
            result.update(execution_status="api_error", error=type(exc).__name__)
        except Exception as exc:
            result.update(execution_status="error", error=f"{type(exc).__name__}: {exc}")
        result["failure_stage"] = None if result["execution_status"] == "completed" else stage
        result["case_duration_seconds"] = time.perf_counter() - start
        result["total_llm_requests"] = result["llm_requests"] + sum(
            turn["llm_requests"] for turn in result["setup_results"])
        return result

    def run_all(self, limit: int | None = None, test_ids: Sequence[str] | None = None) -> list[Record]:
        """Select in dataset order, then apply the limit and report each outcome."""
        cases = self.load_dataset()
        if limit is not None and limit < 0:
            raise ValueError("Limit must be non-negative")
        if test_ids is not None:
            selected = set(test_ids)
            unknown = selected.difference(case["test_id"] for case in cases)
            if unknown:
                raise ValueError(f"Unknown test IDs: {', '.join(sorted(unknown))}")
            cases = [case for case in cases if case["test_id"] in selected]
        cases = cases[:limit]
        results = []
        for index, case in enumerate(cases, 1):
            print(f"[{index}/{len(cases)}] {case['test_id']}", flush=True)
            result = self.run_test_case(case)
            results.append(result)
            print(f"  {result['execution_status']} | {result['total_llm_requests']} requests"
                  + (f" | {result['error']}" if result["error"] else ""), flush=True)
        return results

    def save_results(self, results: list[Record]) -> Path:
        """Save an immutable dated run and atomically replace the latest report."""
        now = datetime.now(timezone.utc)
        report = dict(run_timestamp=now.isoformat(), models=sorted({r["model"] for r in results if r["model"]}),
                      total_llm_requests=sum(r["total_llm_requests"] for r in results), results=results)
        if self.dataset_path.exists():
            report["provenance"] = provenance(self.dataset_path)
        payload = json.dumps(report, indent=2, ensure_ascii=False, default=_decimal_string) + "\n"
        path = self.results_path
        path.parent.mkdir(parents=True, exist_ok=True)
        prefix = f"{path.stem}-{now:%Y%m%dT%H%M%S%fZ}-"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=prefix, suffix=".json", delete=False) as archive:
            archive.write(payload)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as latest:
            latest.write(payload)
        os.replace(latest.name, path)
        return Path(archive.name)


def main() -> int:
    """Run evaluations independently from the interactive chat loop."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--test-id", action="append", dest="test_ids")
    parser.add_argument("--results", type=Path, default=Path("evaluations/results.json"))
    parser.add_argument("--max-cases", type=int, default=3)
    parser.add_argument("--max-requests", type=int, default=24)
    parser.add_argument("--max-usd", type=Decimal)
    parser.add_argument("--prices", type=Path)
    args = parser.parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    runner = EvaluationRunner(results_path=args.results)
    try:
        prices = load_prices(args.prices)
        if args.max_usd is not None and os.getenv("OPENAI_MODEL") not in prices:
            raise ValueError("Cost budget requires configured model prices")
        budget = Budget(args.max_requests,prices,args.max_usd)
        runner.agent_factory = lambda: InvoiceAgent(max_retries=0,budget=budget)
        if args.max_cases < 0:
            raise ValueError("Negative case budget")
        limit = args.max_cases if args.limit is None else min(args.limit,args.max_cases)
        results = runner.run_all(limit, args.test_ids)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    archive = runner.save_results(results)
    print(f"Saved {runner.results_path} and {archive}")
    return int(any(r["execution_status"] != "completed" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
