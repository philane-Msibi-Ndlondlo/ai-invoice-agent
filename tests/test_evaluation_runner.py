"""Offline evaluation tests. Each provider response is replaced by a local mock."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import OpenAIError

from app.agents import InvoiceAgent
from app.evaluation.evaluation_runner import EvaluationRunner, PROJECT_ROOT


def case(test_id: str = "example", **changes: object) -> dict:
    return dict({"test_id": test_id, "input": "Validate INV-003", "category": "validation",
                 "expected_tool_calls": [], "expected_facts": [], "forbidden_tools": []}, **changes)


def response(text: str = "", calls: tuple = ()) -> SimpleNamespace:
    return SimpleNamespace(status="completed", output_text=text, output=calls, id="resp_fake")


def tool_call(call_id: str) -> SimpleNamespace:
    return SimpleNamespace(type="function_call", name="validate_invoice", call_id=call_id,
                           arguments='{"invoice_number":"INV-003"}')


class TestEvaluationRunner(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "dataset.json"
        self.client = Mock()
        provider = patch("app.agents.invoice_agent.OpenAI", return_value=self.client)
        provider.start()
        self.addCleanup(provider.stop)
        env = patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline-model")
        env.start()
        self.addCleanup(env.stop)
        self.runner = EvaluationRunner(self.path, self.root / "out/results.json")

    def dataset(self, *cases: dict) -> None:
        self.path.write_text(json.dumps(cases))

    def test_valid_dataset_and_project_relative_paths(self) -> None:
        sample = case(setup_messages=["Look up INV-003"])
        self.dataset(sample)
        self.assertEqual(self.runner.load_dataset(), [sample])
        self.assertEqual(EvaluationRunner().dataset_path, PROJECT_ROOT / "data/evaluation_dataset.json")

    def test_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.runner.load_dataset()

    def test_invalid_json(self) -> None:
        self.path.write_text("[")
        with self.assertRaisesRegex(ValueError, "Invalid JSON"):
            self.runner.load_dataset()

    def test_missing_fields(self) -> None:
        for field in case():
            with self.subTest(field=field):
                record = case()
                del record[field]
                self.dataset(record)
                with self.assertRaisesRegex(ValueError, field):
                    self.runner.load_dataset()

    def test_malformed_setup_and_tool_calls(self) -> None:
        for key, value in [("setup_messages", "hello"), ("expected_tool_calls", [{}])]:
            self.dataset(case(**{key: value}))
            with self.assertRaisesRegex(ValueError, key):
                self.runner.load_dataset()

    def test_duplicate_ids(self) -> None:
        self.dataset(case(), case())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.runner.load_dataset()

    def test_tool_evidence_and_request_scoped_cache(self) -> None:
        calls = (tool_call("a"), tool_call("b"))
        self.client.responses.create.side_effect = [
            response(calls=calls), response("Invalid"), response(calls=calls), response("Still invalid")]
        result = self.runner.run_test_case(case(setup_messages=["Validate first"]))
        self.assertEqual(result["execution_status"], "completed")
        self.assertEqual(result["actual_response"], "Still invalid")
        self.assertEqual(result["llm_requests"], 2)
        self.assertEqual(result["total_llm_requests"], 4)
        self.assertEqual((result["cache_hits"], result["cache_misses"]), (1, 1))
        first, second = result["actual_tool_calls"]
        self.assertEqual(first["arguments"], {"invoice_number": "INV-003"})
        self.assertFalse(first["result"]["data"]["is_valid"])
        self.assertTrue(second["cache_hit"])
        self.assertEqual(first["iteration"], 1)

    def test_sequential_calls_preserve_order_and_iterations(self) -> None:
        lookup = SimpleNamespace(type="function_call", name="list_unpaid_invoices",
                                 call_id="list", arguments="{}")
        self.client.responses.create.side_effect = [
            response(calls=(lookup,)), response(calls=(tool_call("validate"),)), response("Done")]
        result = self.runner.run_test_case(case())
        self.assertEqual(result["execution_status"], "completed")
        self.assertEqual(result["llm_requests"], 3)
        self.assertEqual([(c["call_id"], c["iteration"]) for c in result["actual_tool_calls"]],
                         [("list", 1), ("validate", 2)])

    def test_malformed_arguments_preserve_partial_trace(self) -> None:
        call = tool_call("broken")
        call.arguments = "{"
        self.client.responses.create.return_value = response(calls=(call,))
        result = self.runner.run_test_case(case())
        self.assertEqual(result["execution_status"], "error")
        self.assertEqual(result["actual_tool_calls"][0]["arguments"], "{")
        self.assertEqual(result["llm_requests"], 1)
        self.assertEqual(result["cache_misses"], 0)

    def test_memory_isolation(self) -> None:
        inputs = []
        def answer(**kwargs):
            inputs.append([item["content"] for item in kwargs["input"]])
            return response("Answer")
        self.client.responses.create.side_effect = answer
        self.dataset(case("first", setup_messages=["Remember INV-003"]), case("second"))
        results = self.runner.run_all()
        self.assertEqual(len(results), 2)
        self.assertEqual(inputs, [["Remember INV-003"], ["Remember INV-003", "Answer", "Validate INV-003"],
                                  ["Validate INV-003"]])

    def test_snapshot_and_question_latency(self) -> None:
        agent = Mock(openai_model="mock", last_trace={})
        def chat(message):
            agent.last_trace.update(execution_status="completed", tool_calls=[], llm_requests=1, marker=[message])
            return message
        agent.chat.side_effect = chat
        self.runner.agent_factory = Mock(return_value=agent)
        with patch("app.evaluation.evaluation_runner.time.perf_counter", side_effect=[0, 1, 7, 8, 10, 12]):
            result = self.runner.run_test_case(case(setup_messages=["First"]))
        agent.last_trace["marker"].clear()
        self.assertEqual(result["setup_results"][0]["trace"]["marker"], ["First"])
        self.assertEqual(result["trace"]["marker"], ["Validate INV-003"])
        self.assertEqual(result["duration_seconds"], 2)
        self.assertEqual(result["case_duration_seconds"], 12)

    def test_api_failure_and_continuation(self) -> None:
        self.dataset(case("one"), case("two"))
        self.client.responses.create.side_effect = [OpenAIError("private detail"), response("ok")]
        first, second = self.runner.run_all()
        self.assertEqual(first["execution_status"], "api_error")
        self.assertEqual(first["llm_requests"], 1)
        self.assertNotIn("private detail", str(first))
        self.assertEqual(second["execution_status"], "completed")

    def test_setup_failure_skips_question(self) -> None:
        self.client.responses.create.side_effect = RuntimeError("offline failure")
        result = self.runner.run_test_case(case(setup_messages=["First"]))
        self.assertEqual(result["failure_stage"], "setup")
        self.assertEqual(result["execution_status"], "error")
        self.assertEqual(result["total_llm_requests"], 1)
        self.assertIsNone(result["duration_seconds"])
        self.assertIn("offline failure", result["error"])

    def test_limit_status(self) -> None:
        self.client.responses.create.return_value = response(calls=(tool_call("c"),) * 21)
        result = self.runner.run_test_case(case())
        self.assertEqual(result["execution_status"], "execution_limit")
        self.assertEqual(result["actual_tool_calls"], [])

    def test_limits_selection_and_progress(self) -> None:
        self.dataset(case("one"), case("two"), case("three"))
        self.client.responses.create.return_value = response("ok")
        with redirect_stdout(io.StringIO()) as output:
            results = self.runner.run_all(1, ["three", "two"])
        self.assertIn("two", output.getvalue())
        self.assertEqual([r["test_id"] for r in results], ["two"])
        self.assertEqual(self.runner.run_all(0), [])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.runner.run_all(test_ids=["missing"])
        with self.assertRaises(ValueError):
            self.runner.run_all(-1)

    def test_saving_precision_and_history(self) -> None:
        self.client.responses.create.return_value = response("ok")
        result = self.runner.run_test_case(case())
        result["trace"]["amount"] = Decimal("9876543210987654321.00")
        archive = self.runner.save_results([result])
        report = json.loads(self.runner.results_path.read_text())
        self.assertEqual(json.loads(archive.read_text()), report)
        self.assertEqual(report["results"][0]["trace"]["amount"], "9876543210987654321.00")
        self.assertEqual(report["models"], ["offline-model"])
        self.assertIn("run_timestamp", report)
        other = self.runner.save_results([])
        self.assertNotEqual(archive, other)
        self.assertEqual(json.loads(archive.read_text()), report)
