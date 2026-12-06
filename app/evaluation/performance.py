"""Provider telemetry, USD estimates and sequential run budgets."""
import json
import math
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean, median

FIELDS = ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens")


def measured_request(create, records: list, budget=None, **kwargs):
    """Record every admitted SDK attempt, including failures and missing provider usage."""
    if budget:
        budget.admit()
    record = {"model": kwargs["model"], "success": False, "usage": None}
    records.append(record)
    start = time.perf_counter()
    try:
        response = create(**kwargs)
        record["success"] = True
        usage = getattr(response, "usage", None)
        if usage is not None:
            sources = [usage, usage, usage, getattr(usage, "input_tokens_details", None),
                       getattr(usage, "output_tokens_details", None)]
            values = [getattr(obj, key, None) for obj, key in zip(sources, FIELDS)]
            record["usage"] = {key: n if type(n) is int and n >= 0 else None for key, n in zip(FIELDS, values)}
        return response
    finally:
        record["seconds"] = time.perf_counter() - start
        if budget:
            budget.observe(record)


def load_prices(path: Path | None) -> dict:
    """Load caller-supplied USD per million token rates, with explicit cached rate."""
    rates = json.loads(path.read_text(), parse_float=Decimal) if path else {}
    if not isinstance(rates, dict):
        raise ValueError("Expected a price map keyed by model")
    for model, entry in rates.items():
        if not isinstance(entry, dict) or set(entry) != {"input", "cached", "output"}:
            raise ValueError(f"Invalid rates for {model}")
        for key, value in entry.items():
            try:
                rate = Decimal(str(value))
            except InvalidOperation as exc:
                raise ValueError(f"Invalid {key} rate for {model}") from exc
            if not rate.is_finite() or rate < 0:
                raise ValueError(f"Invalid {key} rate for {model}")
            entry[key] = rate
    return rates


def cost(record: dict, prices: dict) -> Decimal | None:
    u, rates = record.get("usage"), prices.get(record["model"])
    if not u or rates is None or any(u.get(k) is None for k in ("input_tokens", "output_tokens")):
        return None
    cached = u.get("cached_tokens")
    if cached is None:
        if rates["input"] != rates["cached"]:
            return None
        cached = 0
    if cached > u["input_tokens"]:
        return None
    return ((u["input_tokens"] - cached) * rates["input"] + cached * rates["cached"]
            + u["output_tokens"] * rates["output"]) / Decimal(1_000_000)


class Budget:
    """Stop before the next call when the count or observed spend reaches its limit."""
    def __init__(self, requests: int, prices: dict, maximum_usd: Decimal | None = None):
        if requests < 0 or maximum_usd is not None and (not maximum_usd.is_finite() or maximum_usd < 0):
            raise ValueError("Budgets must be finite and nonnegative")
        self.remaining = requests
        self.prices = prices
        self.maximum_usd = maximum_usd
        self.spent = Decimal(0)
        self.unknown = False

    def admit(self):
        if self.remaining <= 0 or self.maximum_usd is not None and (self.unknown or self.spent >= self.maximum_usd):
            raise RuntimeError("Evaluation budget exhausted or cost unavailable")
        self.remaining -= 1

    def observe(self, record):
        amount = cost(record, self.prices)
        record["budget_estimated_usd"] = str(amount) if amount is not None else None
        if amount is None:
            self.unknown = True
        else:
            self.spent += amount


def statistics(values: list) -> dict:
    """Linear interpolation at (n-1)p; every available observation has equal weight."""
    values = sorted(x for x in values if x is not None)
    def percentile(p):
        pos = (len(values)-1)*p
        lo, hi = math.floor(pos), math.ceil(pos)
        return values[lo] + (values[hi]-values[lo])*(pos-lo)
    names = ["min", "mean", "median", "p95", "p99", "max"]
    numbers = [values[0], mean(values), median(values), percentile(.95), percentile(.99), values[-1]] if values else [None]*6
    return {"samples": len(values), **dict(zip(names, numbers))}


def usage_summary(records: list, attempts: int, prices: dict) -> dict:
    """Null totals mean incomplete coverage. Observed zero requires evidence."""
    totals = {}
    for field in FIELDS:
        values = [(r.get("usage") or {}).get(field) for r in records]
        totals[field] = sum(values) if len(values) == attempts and None not in values else None
    costs = [cost(r, prices) for r in records]
    total = sum(costs, Decimal(0)) if len(records) == attempts and None not in costs else None
    return dict(attempts=attempts, observed=len(records), successful=sum(r.get("success") is True for r in records) if len(records)==attempts else None, tokens=totals,
                estimated_usd=str(total) if total is not None else None,
                latency=statistics([r.get("seconds") for r in records]))
