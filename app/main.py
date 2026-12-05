from app.agents import InvoiceAgent
from dotenv import load_dotenv

if __name__ == '__main__':

    # invoiceService = invoice_service.InvoiceService()
    # invoiceService.load_invoices()
    # result = invoiceService.validate;lpo_invoice('INV-003')
    # print(result)

    load_dotenv()

    ai_invoice_agent =InvoiceAgent()

    while True:
        user_input = input('Ask me anything? ')

        if user_input == 'quit':
            break

        agent_response = ai_invoice_agent.chat(user_input)
        print(agent_response)

