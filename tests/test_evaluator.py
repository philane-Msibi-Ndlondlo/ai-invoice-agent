"""Offline regression checks for scoring, judge handling, and comparisons."""
import json
import unittest
from unittest.mock import Mock, patch

from app.evaluation.evaluator import compare_runs, evaluate, make_judge, score_case


def example() -> dict:
    return dict(test_id="sample", category="payment_status", input="Is INV-002 paid?",
                execution_status="completed", expected_tool_calls=[dict(name="status", arguments={"id": "2"})],
                actual_tool_calls=[dict(tool_name="status", arguments={"id": "2"}, iteration=1,
                                        result={"success": True, "data": "unpaid"})],
                forbidden_tools=[], expected_facts=["unpaid"], actual_response="INV-002 is unpaid.")


def assessment(verdict="pass"):
    return {key: dict(verdict=verdict, reason="Observed in the evidence")
            for key in ("correctness", "groundedness")}


class TestEvaluator(unittest.TestCase):
    def test_literal_match_does_not_prove_correctness(self):
        case = example()
        case["actual_response"] = "It is not unpaid."
        score = score_case(case)
        self.assertTrue(score["literal_fact_matches"][0]["matched"])
        self.assertEqual(score["verdict"], "needs_review")

    def test_duplicates_forbidden_and_wrong_arguments(self):
        case = example()
        case["actual_tool_calls"] *= 2
        case["actual_tool_calls"][0]["arguments"]["id"] = 2
        case["forbidden_tools"] = ["status"]
        result = score_case(case, lambda _: assessment())
        self.assertEqual(result["verdict"], "failed")
        self.assertFalse(result["checks"]["forbidden_tools"])
        self.assertEqual(len(result["extra_calls"]), 2)
        self.assertEqual(len(result["missing_calls"]), 1)

    def test_sequence_must_use_later_round(self):
        case = example()
        case["category"] = "sequential_tool_calling"
        case["expected_tool_calls"].append(dict(name="validate", arguments={}))
        case["actual_tool_calls"].append(dict(tool_name="validate", arguments={}, iteration=1))
        self.assertFalse(score_case(case)["checks"]["tool_sequence"])
        case["actual_tool_calls"][1]["iteration"] = 2
        self.assertTrue(score_case(case)["checks"]["tool_sequence"])

    def test_semantic_verdicts_and_invalid_judge(self):
        for decision, expected in [("pass", "passed"), ("fail", "failed"), ("uncertain", "needs_review")]:
            self.assertEqual(score_case(example(), lambda _: assessment(decision))["verdict"], expected)
        score = score_case(example(), lambda _: {})
        self.assertEqual(score["judge_error"], "KeyError")
        self.assertEqual(score["verdict"], "needs_review")

    def test_provider_adapter(self):
        with patch("openai.OpenAI") as client:
            create = client.return_value.responses.create
            create.return_value = Mock(status="completed", output_text=json.dumps(assessment()))
            self.assertEqual(make_judge("offline")(example()), assessment())
            evidence = json.loads(create.call_args.kwargs["input"])
            self.assertEqual(evidence["actual_tool_calls"], example()["actual_tool_calls"])
            self.assertTrue(create.call_args.kwargs["text"]["format"]["strict"])

    def test_failure_and_baseline(self):
        case = example()
        run = dict(run_timestamp="test", models=["mock"], total_llm_requests=4, results=[case])
        previous = evaluate(run)
        case["execution_status"] = "api_error"
        judge = Mock()
        current = evaluate(run, judge)
        judge.assert_not_called()
        self.assertEqual(current["summary"]["completed"], 0)
        self.assertEqual(compare_runs(previous, current)["changes"][0]["current"], "execution_failed")
