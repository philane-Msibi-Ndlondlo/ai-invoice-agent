INVOICE_TOOLS = [
    {
        "type": "function",
        "name": "check_payment_status",
        "description": "Check whether a specific invoice has been paid.",
        "parameters": {
            "type": "object",
            "properties": {
                "invoice_number": {
                    "type": "string",
                    "description": "The invoice number, e.g. INV-001"
                }
            },
            "required": ["invoice_number"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "get_invoice",
        "description": "Get an invoice by invoice number.",
        "parameters": {
            "type": "object",
            "properties": {
                "invoice_number": {
                    "type": "string",
                    "description": "The invoice number, e.g. INV-001"
                }
            },
            "required": ["invoice_number"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "list_unpaid_invoices",
        "description": "Lists all unpaid invoices.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "calculate_invoice_total",
        "description": "Calculate invoice total.",
        "parameters": {
            "type": "object",
            "properties": {
                "invoice_number": {
                    "type": "string",
                    "description": "The invoice number, e.g. INV-001"
                }
            },
            "required": ["invoice_number"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "validate_invoice",
        "description": "Validate the invoice using recorded and expected vat and total.",
        "parameters": {
            "type": "object",
            "properties": {
                "invoice_number": {
                    "type": "string",
                    "description": "The invoice number, e.g. INV-001"
                }
            },
            "required": ["invoice_number"],
            "additionalProperties": False
        },
        "strict": True
    },
]