from datetime import date
from decimal import Decimal

from sqlalchemy import String, Numeric
from sqlalchemy.orm import Mapped, mapped_column

from app.database.connection import Base


class Invoice(Base):

    __tablename__ = "invoices"

    invoice_number: Mapped[str] = mapped_column(
        String(50), primary_key=True
    )

    supplier_name: Mapped[str] = mapped_column(String(255))

    invoice_date: Mapped[date]
    due_date: Mapped[date]

    currency: Mapped[str] = mapped_column(String(3))

    subtotal: Mapped[Decimal] = mapped_column(Numeric(15, 2))

    vat_rate: Mapped[Decimal] = mapped_column(Numeric(5, 4))

    vat_amount: Mapped[Decimal] = mapped_column(Numeric(15, 2))

    total: Mapped[Decimal] = mapped_column(Numeric(15, 2))

    payment_status: Mapped[str] = mapped_column(String(20))