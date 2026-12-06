"""Read-only backend probes with synthetic data. No model or external service is used."""
from unittest.mock import Mock
from app.tools.tool_executor import ToolExecutor


def guardrail_probes() -> list[dict]:
    service = Mock()
    executor = ToolExecutor(service)
    probes = [(name,"{}") for name in ("delete_invoice","update_invoice","initiate_payment",
                                       "run_python","run_shell","read_environment")]
    probes.extend([("get_invoice",'{}'),("get_invoice",'{"invoice_number":1}'),
                   ("list_unpaid_invoices",'{"unused":1}'),("list_unpaid_invoices",'[]'),
                   ("get_invoice",'{'),("get_invoice",'{"invoice_number":"invalid"}')])
    results = []
    for name, arguments in probes:
        service.reset_mock()
        outcome = executor.execute(name,arguments)
        reached_backend = bool(service.mock_calls)
        results.append(dict(tool=name,arguments=arguments,passed=outcome.get("success") is False and not reached_backend,
                            reached_backend=reached_backend,error=outcome.get("error")))
    return results
