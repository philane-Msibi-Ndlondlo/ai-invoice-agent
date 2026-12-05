import json
from decimal import Decimal , ROUND_HALF_UP
from pathlib import Path
from typing import Any

from app.exceptions import InvoiceNotFoundException


class InvoiceService:

    def __init__(self):
        self.load_invoices()

    def load_invoices(self) -> None:
        """Load invoices from json file.

            Raises:
                FileNotFoundError: If invoices json file is not found.
            """

        try:
            file_path = Path(__file__).parent.parent / 'data' / 'invoices.json'
            with open(file_path, "r", encoding="utf-8") as json_file:
                self.json_data = json.load(json_file)
        except FileNotFoundError:
            raise FileNotFoundError("Invoices were not foud.")

    def get_invoice(self, invoice_number: str) -> Any | None:
        """Get an invoice by invoice number.

            Args:
                invoice_number: An invoice number.

            Returns:
                The invoice.

            Raises:
                InvoiceNotFoundException: If the invoice is not found.
            """

        invoice =  None

        for invoice_item in self.json_data:
            if invoice_item['invoice_number'] == invoice_number:
                invoice = invoice_item

        if invoice:
            return invoice

        raise InvoiceNotFoundException(f'Invoice {invoice_number} not found.')

    def check_payment_status(self, invoice_number: str) -> str:
        """Check a payment status for invoice number.

                    Args:
                        invoice_number: The invoice number.

                    Returns:
                        The invoice's payment status.

                    """

        invoice = self.get_invoice(invoice_number)

        return invoice['payment_status']

    def list_unpaid_invoices(self) -> list[Any]:
        """Lists all unpaid invoices.

            Returns:
                All unpaid invoices.
            """
        unpaid_invoices = []
        for invoice_item in self.json_data:
            if invoice_item['payment_status'] == 'unpaid':
                unpaid_invoices.append(invoice_item)

        return unpaid_invoices

    def calculate_invoice_total(self, invoice_number: str) -> float:
        """Calculate invoice total.

            Args:
                invoice_number: The invoice number.

            Returns:
                The calculated invoice total.

            """

        invoice = self.get_invoice(invoice_number)

        invoice_total = Decimal(invoice['subtotal']) * Decimal(invoice['vat_rate'])
        invoice_total += Decimal(invoice['subtotal'])

        invoice_total = invoice_total.quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )

        return float(invoice_total)

    def validate_invoice(self, invoice_number: str) -> list[Any]:
        """Validate the invoice using recorded and expected vat and total.

            Args:
                invoice_number: The invoice number.

            Returns:
                The validated invoice.

            """

        validation = {
            "invoice_number": invoice_number,
            "is_valid": False,
            "expected_vat": 0,
            "recorded_vat": 0,
            "expected_total": 0,
            "recorded_total": 0,
            "errors": []
        }

        invoice = self.get_invoice(invoice_number)

        recorded_vat = Decimal(invoice['vat_amount'])

        expected_vat = Decimal(invoice['vat_rate']) * Decimal(invoice['subtotal'])

        expected_vat = expected_vat.quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )

        expected_total = self.calculate_invoice_total(invoice_number)

        recorded_total = Decimal(invoice['total'])

        validation['expected_vat'] = f'{expected_vat:.2f}'
        validation['expected_total'] = f'{expected_total:.2f}'
        validation['recorded_vat'] = f'{recorded_vat:.2f}'
        validation['recorded_total'] = f'{recorded_total:.2f}'

        if recorded_vat > expected_vat:
            validation['errors'].append("Recorded VAT is greater than expected vat.")
        elif expected_vat > recorded_vat:
            validation['errors'].append("Expected vat is greater than recorded vat.")

        if recorded_total > expected_total:
            validation['errors'].append("Recorded Total is greater than expected total.")
        elif expected_total > recorded_total:
            validation['errors'].append("Expected Total is greater than recorded total.")

        validation['is_valid'] = len(validation['errors']) == 0

        return validation






