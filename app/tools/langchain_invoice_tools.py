from langchain_core.tools import tool

from services.invoice_service import InvoiceService

invoice_service = InvoiceService()


@tool
def check_payment_status(invoice_number: str):
    """Retrieve the recorded payment status of an invoice
    using its unique invoice number."""

    return invoice_service.check_payment_status(
        invoice_number
    )

@tool
def get_invoice(invoice_number: str):
    """Retrieve an invoice
    using its unique invoice number."""

    return invoice_service.get_invoice(
        invoice_number
    )

@tool
def list_unpaid_invoices():
    """List all unpaid invoices."""

    return invoice_service.list_unpaid_invoices()

@tool
def calculate_invoice_total(invoice_number: str):
    """Calculate the total invoice amount."""

    return invoice_service.calculate_invoice_total(
        invoice_number
    )

@tool
def validate_invoice(invoice_number: str):
    """Validate an invoice using its unique invoice number."""

    return invoice_service.validate_invoice(
        invoice_number
    )

LANGCHAIN_INVOICE_TOOLS = [
    get_invoice,
    calculate_invoice_total,
    validate_invoice,
    check_payment_status,
    list_unpaid_invoices
]