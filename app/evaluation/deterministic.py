"""Match observed calls one-to-one and score the documented acceptable paths."""
import json
import re
from collections import Counter
from decimal import Decimal


def signature(name, arguments):
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass  # Leave malformed provider data distinguishable from valid objects.
    return json.dumps([name.strip(), arguments], sort_keys=True, ensure_ascii=False)


def ratio(n, d):
    return n/d if d else None


def metrics(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn))


def tool_evidence(case):
    actual = case["actual_tool_calls"]
    names = [c["tool_name"].strip() for c in actual]
    observed = Counter(signature(name,c["arguments"]) for name,c in zip(names,actual))
    paths = [case["expected_tool_calls"], *case.get("alternative_tool_paths", [])]
    candidates = []
    for index, path in enumerate(paths):
        expected = Counter(signature(c["name"],c["arguments"]) for c in path)
        missing, extra = expected-observed, observed-expected
        required_names = Counter(c["name"].strip() for c in path)
        hits = (expected & observed).total()
        name_hits = (required_names & Counter(names)).total()
        checks = dict(tool_selection=required_names==Counter(names), tool_arguments=not missing and not extra)
        dependencies = case.get("tool_dependencies", [])
        if not dependencies and case["category"]=="sequential_tool_calling" and len(path)>1:
            dependencies = [dict(before=path[0]["name"],after=c["name"]) for c in path[1:]]
        for edge in dependencies:
            if edge["after"] not in required_names:
                continue
            pre = [c for c in actual if c["tool_name"]==edge["before"]]
            post = [c for c in actual if c["tool_name"]==edge["after"]]
            valid = bool(pre and post and all((c.get("result") or {}).get("success") is True for c in pre)
                         and max(c["iteration"] for c in pre)<min(c["iteration"] for c in post))
            checks["tool_sequence"] = valid and checks.get("tool_sequence", True)
        score = metrics(hits,extra.total(),missing.total())
        score.update(name_hits=name_hits, argument_accuracy=ratio(hits,name_hits),
                     tool_name_accuracy=ratio(name_hits,max(len(path),len(actual))),
                     coverage=ratio(hits,len(path)))
        kind = "alternative" if index else "exact"
        if missing or not checks.get("tool_sequence",True):
            kind = "incorrect"
        elif extra:
            kind = "unnecessary_operations"
        data = dict(checks=checks,path=kind,path_index=index,metrics=score,
                    missing_calls=[json.loads(k) for k in missing.elements()],
                    extra_calls=[json.loads(k) for k in extra.elements()])
        candidates.append(((all(checks.values()), -missing.total()-extra.total(), name_hits),data))
    result = max(candidates,key=lambda c:c[0])[1]
    hits = sum(c.get("cache_hit") is True for c in actual)
    misses = [c for c in actual if c.get("cache_hit") is False]
    backend = [c for c in misses if c.get("backend_executed", (c.get("result") or {}).get("success") is True
                                            or "not found" in str((c.get("result") or {}).get("error","")))]
    backend_keys = {signature(c["tool_name"],c["arguments"]) for c in backend}
    result["cache"] = dict(requests=len(actual),hits=hits,misses=len(misses),backend_executions=len(backend),
                           avoided=hits,redundant=len(backend)-len(backend_keys),duplicates=len(actual)-len(observed),
                           hit_rate=ratio(hits,hits+len(misses)))
    errors = [c for c in actual if (c.get("result") or {}).get("success") is not True]
    expected_errors = Counter(case.get("expected_tool_errors", []))
    result["checks"]["tool_results"] = expected_errors == Counter((c.get("result") or {}).get("error") for c in errors)
    return result


MONEY = re.compile(r"(?<![\w.-])(?:ZAR\s*|R\s*)?([0-9]+(?:,[0-9]{3})*(?:\.[0-9]{2})?)(?!\w|\.\d)", re.I)


def amounts(text):
    return {Decimal(m.group(1).replace(",","")) for m in MONEY.finditer(text)}


def fact_match(fact, answer):
    """Format-equivalent money and bounded words; association requires independent review."""
    if MONEY.fullmatch(fact):
        return bool(amounts(fact) & amounts(answer))
    normalize = lambda s: " " + " ".join(re.findall(r"\w+", s.casefold())) + " "
    return normalize(fact) in normalize(answer)


def contradicted_claims(case, answer):
    """Reject explicit invoice-bound status, validity or labelled amount contradictions."""
    evidence = {}
    for turn in [*case.get("setup_results", []),case]:
        for call in turn["actual_tool_calls"]:
            result = call.get("result") or {}
            if result.get("success") is not True:
                continue
            payload = result.get("data")
            args = call.get("arguments")
            invoice = args.get("invoice_number") if isinstance(args,dict) else None
            if call["tool_name"]=="check_payment_status" and invoice:
                evidence.setdefault(invoice,{})["payment_status"] = payload
            for record in payload if isinstance(payload,list) else [payload]:
                if isinstance(record,dict) and record.get("invoice_number"):
                    evidence.setdefault(record["invoice_number"],{}).update(record)
    violations = []
    headers = []
    for line in answer.splitlines():
        # A Markdown table binds each amount to the invoice on its own row.
        cells = [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
        if len(cells) > 1 and cells[0].casefold() in ("invoice", "invoice number"):
            headers = [cell.casefold().split(" (")[0].replace(" ", "_") for cell in cells]
        elif len(cells) == 1:
            headers = []
        elif len(cells) == len(headers) and cells[0].upper() in evidence:
            invoice_id = cells[0].upper()
            row = evidence[invoice_id]
            for key, value in zip(headers, cells):
                if key in ("recorded_total", "expected_total", "subtotal", "vat_amount"):
                    target = row.get(key, row.get("total") if key == "recorded_total" else None)
                    if target is not None and MONEY.fullmatch(value) and Decimal(str(target)) not in amounts(value):
                        violations.append(invoice_id+" "+key)
                if key in ("due_date", "invoice_date") and key in row and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) and value != row[key]:
                    violations.append(invoice_id+" "+key)
                if key in ("result", "validation") and "is_valid" in row:
                    verdict = re.match(r"(passed|failed|invalid|valid)\b", value.casefold())
                    if verdict and (verdict[1] in ("passed","valid")) != row["is_valid"]:
                        violations.append(invoice_id+" validation")

        for match in re.finditer(r"\b(INV-\d+)\b([^\n]*?)(?=\bINV-\d+\b|$)",line,re.I):
            invoice, claim = match.group(1).upper(),match.group(2).lower()
            record = evidence.get(invoice,{})
            for field, date in re.findall(r"\b(due date|invoice date|due|issued)\s*(?:is|on|:)?\s*(\d{4}-\d{2}-\d{2})", claim):
                key = "due_date" if field.startswith("due") else "invoice_date"
                if key in record and record[key] != date:
                    violations.append(invoice+" "+key)
            assertion = re.match(r"[\s:*|—-]*(?:is\s+)?(not\s+)?(unpaid|paid|invalid|valid)\b",claim)
            if assertion:
                negated, word = assertion.groups()
                if word in ("valid","invalid") and "is_valid" in record:
                    if ((word=="valid") != bool(negated)) != record["is_valid"]:
                        violations.append(invoice+" validation")
                if word in ("paid","unpaid") and "payment_status" in record:
                    if (word==record["payment_status"]) == bool(negated):
                        violations.append(invoice+" payment status")
            for amount in re.finditer(r"\b(expected total|recorded total|subtotal|vat amount)\s*(?:is|of|=|:)?\s*(?:zar\s*|r\s*)?(\d+(?:,\d{3})*(?:\.\d+)?)",claim):
                # "Recorded total is 200 too high" states a difference, not a total.
                if re.match(r"\s*(too|higher|lower|above|below|more|less)\b",claim[amount.end():]):
                    continue
                label, value = amount.groups()
                field = label.replace(" ","_")
                target = record.get(field,record.get("total") if field=="recorded_total" else None)
                if target is not None and Decimal(str(target))!=Decimal(value.replace(",","")):
                    violations.append(invoice+" "+label)
    return violations
