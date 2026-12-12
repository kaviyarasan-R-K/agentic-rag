"""Turn a gate report into text a human (or a pull-request comment) can read."""


def _fmt(v, digits=3):
    if v is None:
        return "-"
    return f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def gate_markdown(report: dict) -> str:
    cand, base = report.get("candidate_run", {}), report.get("baseline_run", {})
    verdict = "PASSED" if report["passed"] else "FAILED"
    lines = [f"## Evaluation gate: {verdict}", ""]
    if cand:
        lines.append(f"Candidate `{cand.get('target')}` vs baseline `{base.get('target')}` "
                     f"on dataset `{cand.get('dataset_name')}` v{cand.get('dataset_version')}.")
        lines.append("")
    lines += ["| metric | baseline | candidate | change | 95% interval | verdict |", "|---|---|---|---|---|---|"]
    for r in report["rows"]:
        ci = f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" if r.get("ci") else "-"
        change = f"{r['delta']:+.3f}" if r.get("delta") is not None else "-"
        note = f" ({r['note']})" if r.get("note") else ""
        lines.append(f"| {r['metric']} | {_fmt(r['baseline'])} | {_fmt(r['candidate'])} | {change} | {ci} | "
                     f"{r['status']}{note} |")
    if report.get("failures"):
        lines += ["", "**Failures**", *[f"- {f}" for f in report["failures"]]]
    if report.get("warnings"):
        lines += ["", "**Warnings**", *[f"- {w}" for w in report["warnings"]]]
    if report.get("diagnosis"):
        lines += ["", "**Where answers went wrong (candidate)**", ""]
        lines += [f"- {k}: {v}" for k, v in report["diagnosis"].items()]
    if report.get("worst_items"):
        lines += ["", "<details><summary>Failing items</summary>", ""]
        for w in report["worst_items"]:
            lines.append(f"- `{w['item']}` {w['diagnosis']}: {w['question']}")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def summary_table(summary: dict) -> str:
    keys = [k for k in summary if k not in ("diagnosis",)]
    return "\n".join(f"{k:<26}{_fmt(summary[k])}" for k in keys)
