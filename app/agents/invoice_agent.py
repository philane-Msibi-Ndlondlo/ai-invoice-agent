import os
from openai import OpenAI, RateLimitError, AuthenticationError, BadRequestError, APIConnectionError, APIStatusError, OpenAIError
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

    messages = []

    instructions = "You are a read-only AI invoice assistant. Help users understand invoice-related information. Never invent invoice records, financial amounts or payment statuses. If you do not have access to the requested information, explain that to the user."

    def __init__(self) -> None:

        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.openai_model = os.getenv("OPENAI_MODEL")

        if self.openai_api_key is None:
            raise OpenAIAPIKeyNotFoundException("OpenAI API key not set")

        if self.openai_model is None:
            raise OpenAIAPIModelNotFoundException("OpenAI model not set")

        self.client = OpenAI(
            api_key= self.openai_api_key,
        )

        self.tool_executor = ToolExecutor(InvoiceService())

    def chat(self, message: str) -> str:
        """Get an invoice by invoice number.

        Args:
            message: A message to the LLM.

        Returns:
            The A structured response to the user.

        Raises:
            InvoiceNotFoundException: If the invoice is not found.
        """

        tool_cache = {}

        try:

            self.messages.append({
                'role': 'user',
                'content': message,
            })

            response = self.client.responses.create(
                model=self.openai_model,
                instructions=self.instructions,
                input=self.messages,
                tools=INVOICE_TOOLS
            )

            self.messages.append({
                'role': 'assistant',
                'content': response.output_text,
            })

            max_iterations = 10
            iteration = 0

            max_tool_calls = 20
            total_tool_calls = 0

            while True:

                if response.status != "completed":
                    return "The AI response could not be completed."

                function_calls = [
                    item for item in response.output
                    if item.type == "function_call"
                ]

                if not function_calls:
                    return response.output_text or "No answer was generated."

                if iteration >= max_iterations:
                    return "Maximum agent iterations reached."

                if total_tool_calls + len(function_calls) > max_tool_calls:
                    return "Maximum tool executions reached."

                tool_outputs = []

                for item in function_calls:
                    parsed_arguments = json.loads(item.arguments)

                    cache_key = (
                        item.name,
                        json.dumps(parsed_arguments, sort_keys=True)
                    )

                    if cache_key in tool_cache:

                        result = tool_cache[cache_key]

                        print(f"Cache HIT: {cache_key}")

                    else:

                        result = self.tool_executor.execute(
                            tool_name=item.name,
                            arguments=item.arguments
                        )

                        if result.get("success") is True:
                            tool_cache[cache_key] = result

                        print(f"Cache MISS: {cache_key}")

                    tool_outputs.append({
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": json.dumps(result, default=str)
                    })

                    total_tool_calls += 1

                response = self.client.responses.create(
                    model=os.getenv("OPENAI_MODEL"),
                    previous_response_id=response.id,
                    instructions=self.instructions,
                    input=tool_outputs,
                    tools=INVOICE_TOOLS
                )

                iteration += 1

        except RateLimitError as e:
            # Handle rate limits or quota issues (429)
            return f"Rate limit exceeded: {e.message}"

        except AuthenticationError as e:
            # Handle invalid API keys (401)
            return f"Authentication failed: {e.message}"

        except BadRequestError as e:
            # Handle invalid parameters or token limits (400)
            return f"Invalid request: {e.message}"

        except APIConnectionError as e:
            # Handle network issues or timeouts
            return f"Connection error: {e.__cause__}"

        except APIStatusError as e:
            # Catch-all for other HTTP status errors (4xx or 5xx)
            return f"API returned status {e.status_code}: {e.message}"

        except OpenAIError as e:
            # Catch-all for any remaining OpenAI SDK error
            return f"Unexpected OpenAI error: {e}"