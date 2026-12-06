from time import perf_counter

from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage

from app.exceptions import InvoiceNotFoundException


@wrap_tool_call
def monitor_tool_execution(request, handler):

    tool_name = request.tool_call["name"]

    start = perf_counter()

    try:
        return handler(request)

    finally:
        duration = perf_counter() - start

        print(f"Tool: {tool_name}")
        print(f"Duration: {duration:.4f}s")

@wrap_tool_call
def handle_invoice_errors(request, handler):

    try:
        return handler(request)

    except InvoiceNotFoundException:
        return ToolMessage(
            content="The requested invoice was not found.",
            tool_call_id=request.tool_call["id"],
            status="error"
        )