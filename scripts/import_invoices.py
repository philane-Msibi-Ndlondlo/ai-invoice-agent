import json

from pathlib import Path
from datetime import date
from decimal import Decimal

from app.database.connection import SessionLocal
from app.database.models import Invoice


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INVOICE_FILE = PROJECT_ROOT / "data" / "invoices.json"


def import_invoices():

    with INVOICE_FILE.open(encoding="utf-8") as file:
        data = json.load(file, parse_float=Decimal)

    invoices = data if isinstance(data, list) else data["invoices"]

    inserted = 0
    skipped = 0

    with SessionLocal.begin() as session:

        for item in invoices:

            existing = session.get(
                Invoice,
                item["invoice_number"]
            )

            if existing:
                skipped += 1
                continue

            invoice = Invoice(
                invoice_number=item["invoice_number"],
                supplier_name=item["supplier_name"],
                invoice_date=date.fromisoformat(item["invoice_date"]),
                due_date=date.fromisoformat(item["due_date"]),
                currency=item["currency"],
                subtotal=Decimal(str(item["subtotal"])),
                vat_rate=Decimal(str(item["vat_rate"])),
                vat_amount=Decimal(str(item["vat_amount"])),
                total=Decimal(str(item["total"])),
                payment_status=item["payment_status"]
            )

            session.add(invoice)
            inserted += 1

    print(f"Imported: {inserted}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    import_invoices()