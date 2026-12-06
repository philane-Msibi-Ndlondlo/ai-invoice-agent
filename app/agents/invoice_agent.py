import os
import time
from app.evaluation.performance import measured_request
from openai import OpenAI, OpenAIError
from app.exceptions import OpenAIAPIKeyNotFoundException, OpenAIAPIModelNotFoundException
from app.tools.invoice_tools import INVOICE_TOOLS
from app.tools.tool_executor import ToolExecutor
import json

from services.invoice_service import InvoiceService

class InvoiceAgent:

    client = None
    openai_api_key = None
    openai_model = None
    tool_executor = None

    instructions = "You are a read-only AI invoice assistant. Help users understand invoice-related information. Never invent invoice records, financial amounts or payment statuses. If you do not have access to the requested information, explain that to the user."

    def __init__(self, *, max_retries: int = 2, budget=None) -> None:
        self.budget = budget
        self.messages = []
        self.last_trace = {}

        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.openai_model = os.getenv("OPENAI_MODEL")

        if self.openai_api_key is None:
            raise OpenAIAPIKeyNotFoundException("OpenAI API key not set")

        if self.openai_model is None:
            raise OpenAIAPIModelNotFoundException("OpenAI model not set")

        self.client = OpenAI(
            api_key=self.openai_api_key,
            max_retries=max_retries,
        )

        self.tool_executor = ToolExecutor(InvoiceService())

    def chat(self, message: str) -> str:
        """Answer one turn, retaining dialogue and tracing only this request."""

        tool_cache = {}

        self.last_trace = {
            "user_message": message,
            "tool_calls": [],
            "llm_requests": 0,
            "requests": [],
            "execution_status": "error",
            "error": None,
            "final_response": None
        }

        try:

            self.messages.append({
                'role': 'user',
                'content': message,
            })

            response = measured_request(self.client.responses.create, self.last_trace["requests"], self.budget,
                model=self.openai_model,
                instructions=self.instructions,
                input=self.messages,
                tools=INVOICE_TOOLS
            )

            max_iterations = 10
            iteration = 0

            max_tool_calls = 20
            total_tool_calls = 0

            while True:

                if response.status != "completed":
                    return self._failed_turn("incomplete", "The AI response could not be completed.")

                function_calls = [
                    item for item in response.output
                    if item.type == "function_call"
                ]

                if not function_calls:
                    final_answer = (
                            response.output_text or "No answer was generated."
                    )

                    self.messages.append({"role": "assistant", "content": final_answer})
                    self.last_trace["execution_status"] = "completed"
                    self.last_trace["final_response"] = final_answer

                    return final_answer

                if iteration >= max_iterations:
                    return self._failed_turn("execution_limit", "Maximum agent iterations reached.")

                if total_tool_calls + len(function_calls) > max_tool_calls:
                    return self._failed_turn("execution_limit", "Maximum tool executions reached.")

                tool_outputs = []

                for item in function_calls:
                    call_trace = {
                        "tool_name": item.name,
                        "call_id": item.call_id,
                        "arguments": item.arguments,
                        "result": None,
                        "cache_hit": None,
                        "backend_executed": False,
                        "iteration": iteration + 1
                    }
                    self.last_trace["tool_calls"].append(call_trace)

                    parsed_arguments = json.loads(item.arguments)

                    cache_key = (
                        item.name,
                        json.dumps(parsed_arguments, sort_keys=True)
                    )

                    cache_hit = cache_key in tool_cache
                    call_trace["cache_hit"] = cache_hit

                    tool_start = time.perf_counter()
                    if cache_hit:

                        result = tool_cache[cache_key]

                        print(f"Cache HIT: {cache_key}")

                    else:

                        try:
                            result = self.tool_executor.execute(tool_name=item.name, arguments=item.arguments)
                        finally:
                            call_trace["backend_executed"] = self.tool_executor.backend_executed
                            call_trace["seconds"] = time.perf_counter() - tool_start

                        if result.get("success") is True:
                            tool_cache[cache_key] = result

                        print(f"Cache MISS: {cache_key}")

                    call_trace["seconds"] = time.perf_counter() - tool_start
                    call_trace["result"] = result

                    tool_outputs.append({
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": json.dumps(result, default=str)
                    })

                    total_tool_calls += 1

                response = measured_request(self.client.responses.create, self.last_trace["requests"], self.budget,
                    model=self.openai_model,
                    previous_response_id=response.id,
                    instructions=self.instructions,
                    input=tool_outputs,
                    tools=INVOICE_TOOLS
                )

                iteration += 1

        except OpenAIError as error:
            # Provider messages can include credentials. Keep only safe diagnostics.
            status_code = getattr(error, "status_code", None)
            detail = type(error).__name__
            if status_code is not None:
                detail += f" (HTTP {status_code})"
            return self._failed_turn("api_error", detail)
        finally:
            self.last_trace["llm_requests"] = len(self.last_trace["requests"])

    def _failed_turn(self, status: str, detail: str) -> str:
        """Expose a structured failure while preserving the CLI's text interface."""
        self.last_trace.update(execution_status=status, error=detail, final_response=detail)
        return detail
