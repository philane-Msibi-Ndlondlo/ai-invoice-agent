import json

from services.invoice_service import InvoiceService
from app.exceptions import InvoiceNotFoundException


class ToolExecutor:

    def __init__(self, invoice_service: InvoiceService) -> None:
        self.invoice_service = invoice_service

        self.tools = {
            "check_payment_status": self.invoice_service.check_payment_status,
            "get_invoice": self.invoice_service.get_invoice,
            "list_unpaid_invoices": self.invoice_service.list_unpaid_invoices,
            "calculate_invoice_total": self.invoice_service.calculate_invoice_total,
            "validate_invoice": self.invoice_service.validate_invoice
        }

    def execute(self, tool_name: str, arguments: str) -> dict:
        """Execute a registered tool using JSON arguments."""

        if tool_name not in self.tools:
            return {
                "success": False,
                "error": "Unknown tool."
            }

        try:
            parsed_arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return {
                "success": False,
                "error": "Invalid JSON arguments."
            }

        if (
            (not isinstance(parsed_arguments, dict)
            or set(parsed_arguments) != {"invoice_number"}
            or not isinstance(
                parsed_arguments["invoice_number"], str
            )) and tool_name != 'list_unpaid_invoices'
        ):
            return {
                "success": False,
                "error": "Invalid tool arguments."
            }

        function = self.tools[tool_name]

        try:
            result = function(**parsed_arguments)

            return {
                "success": True,
                "data": result
            }

        except InvoiceNotFoundException as error:
            return {
                "success": False,
                "error": str(error)
            }