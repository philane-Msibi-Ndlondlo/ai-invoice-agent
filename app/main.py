from services import invoice_service
# Press the green button in the gutter to run the script.
if __name__ == '__main__':

    invoiceService = invoice_service.InvoiceService()
    invoiceService.load_invoices()
    result = invoiceService.validate_invoice('INV-003')
    print(result)