
from dataclasses import asdict, dataclass

from .stats import paired_bootstrap
from ..util import mean, percentile


@dataclass
class MetricRule:
    name: str
    floor: float | None = None
    max_drop: float = 0.02
    hard_drop: float = 0.10
    min_pairs: int = 10


DEFAULT_RULES = [
    MetricRule("recall_at_k", floor=0.80),
    MetricRule("mrr"),
    MetricRule("faithfulness", floor=0.80),
    MetricRule("answer_keyword_rate"),
    MetricRule("refusal_accuracy", floor=0.85),
    MetricRule("citation_validity"),
]


@dataclass
class OpsRule:
    """Latency / cost: LOWER is better. Fails only if the increase is both relatively and absolutely large."""
    name: str                      # "latency_p95_ms" or "cost_per_item_usd"
    max_rel_increase: float = 0.25
    min_abs_increase: float = 50.0


DEFAULT_OPS = [OpsRule("latency_p95_ms", 0.25, 50.0), OpsRule("cost_per_item_usd", 0.30, 0.0005)]


def rules_from_dicts(items):
    return [MetricRule(**d) for d in items]


def _series(results, metric):
    return {r["item_key"]: (r.get("metrics") or {}).get(metric) for r in results}


def summarize(results) -> dict:
    """One number per metric (mean over the items where it applies) plus latency / cost / error statistics."""
    names = sorted({k for r in results for k in (r.get("metrics") or {})})
    out = {m: mean([(r.get("metrics") or {}).get(m) for r in results]) for m in names}
    lat = [r.get("latency_ms") for r in results if r.get("latency_ms") is not None]
    costs = [r.get("cost_usd") for r in results if r.get("cost_usd") is not None]
    out["latency_p50_ms"] = percentile(lat, 50)
    out["latency_p95_ms"] = percentile(lat, 95)
    out["cost_per_item_usd"] = mean(costs)
    out["error_rate"] = (sum(1 for r in results if r.get("error")) / len(results)) if results else None
    out["n_items"] = len(results)
    return {k: v for k, v in out.items() if v is not None}


def compare(candidate, baseline, rules=None, ops_rules=None, candidate_fp=None, baseline_fp=None) -> dict:
    rules = DEFAULT_RULES if rules is None else rules
    ops_rules = DEFAULT_OPS if ops_rules is None else ops_rules
    rows, failures, warnings = [], [], []

    if candidate_fp and baseline_fp and candidate_fp != baseline_fp:
        failures.append(f"dataset changed (baseline {baseline_fp}, candidate {candidate_fp}): runs are not comparable. "
                        "Re-run the baseline on the new dataset version first.")
        return {"passed": False, "rows": rows, "failures": failures, "warnings": warnings}

    cand_sum, base_sum = summarize(candidate), summarize(baseline)
    base_keys = {r["item_key"] for r in baseline}
    cand_keys = {r["item_key"] for r in candidate}
    if base_keys != cand_keys:
        warnings.append(f"item sets differ ({len(base_keys ^ cand_keys)} items only in one run); comparing the common items")

    for rule in rules:
        c_series, b_series = _series(candidate, rule.name), _series(baseline, rule.name)
        keys = sorted(set(c_series) & set(b_series))
        c_vals, b_vals = [c_series[k] for k in keys], [b_series[k] for k in keys]
        cand_mean, base_mean = cand_sum.get(rule.name), base_sum.get(rule.name)
        row = {"metric": rule.name, "baseline": base_mean, "candidate": cand_mean, "delta": None, "ci": None,
               "status": "n/a", "note": ""}
        if cand_mean is None or base_mean is None:
            row["note"] = "metric missing in one of the runs"
            warnings.append(f"{rule.name}: not measured in both runs")
            rows.append(row)
            continue
        boot = paired_bootstrap(c_vals, b_vals)
        if boot is None or boot["n"] < rule.min_pairs:
            row.update(status="inconclusive", note=f"only {boot['n'] if boot else 0} comparable items")
            warnings.append(f"{rule.name}: too few comparable items to judge a change")
        else:
            delta = boot["delta"]
            row.update(delta=delta, ci=(boot["lo"], boot["hi"]))
            if delta <= -rule.hard_drop:
                row.update(status="REGRESSION", note=f"dropped {abs(delta):.3f} (hard limit {rule.hard_drop})")
            elif delta <= -rule.max_drop and boot["hi"] < 0:
                row.update(status="REGRESSION", note=f"dropped {abs(delta):.3f}, confidence interval entirely below 0")
            elif delta <= -rule.max_drop:
                row.update(status="noisy drop", note="dropped but within noise; watch it")
                warnings.append(f"{rule.name}: dropped {abs(delta):.3f} but the interval includes 0")
            elif delta >= rule.max_drop and boot["lo"] > 0:
                row.update(status="improved")
            else:
                row.update(status="ok")
        if rule.floor is not None and cand_mean < rule.floor:
            row.update(status="BELOW FLOOR", note=f"{cand_mean:.3f} < required {rule.floor}")
        if row["status"] in ("REGRESSION", "BELOW FLOOR"):
            failures.append(f"{rule.name}: {row['note']}")
        rows.append(row)

    for rule in ops_rules:
        c, b = cand_sum.get(rule.name), base_sum.get(rule.name)
        row = {"metric": rule.name, "baseline": b, "candidate": c, "delta": None, "ci": None, "status": "n/a", "note": ""}
        if c is not None and b is not None:
            row["delta"] = c - b
            too_big = b > 0 and (c - b) / b > rule.max_rel_increase and (c - b) > rule.min_abs_increase
            row["status"] = "REGRESSION" if too_big else "ok"
            if too_big:
                row["note"] = f"up {100 * (c - b) / b:.0f}% (limit {100 * rule.max_rel_increase:.0f}%)"
                failures.append(f"{rule.name}: {row['note']}")
        rows.append(row)

    if cand_sum.get("error_rate", 0) > max(0.05, base_sum.get("error_rate", 0) + 0.05):
        failures.append(f"error_rate {cand_sum['error_rate']:.2f} is too high")
    return {"passed": not failures, "rows": rows, "failures": failures, "warnings": warnings,
            "candidate": cand_sum, "baseline": base_sum}


def rule_to_dict(rule) -> dict:
    return asdict(rule)
