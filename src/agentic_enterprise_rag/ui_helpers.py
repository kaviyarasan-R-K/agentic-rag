"""Small pure functions used by the Streamlit app, kept here so they can be unit-tested (Streamlit itself cannot run in tests)."""
import html
import json

BADGES = {
    "cached": ("#0E7C66", "cached"),
    "refused": ("#B45309", "not in the documents"),
    "degraded": ("#B91C1C", "degraded mode"),
    "fallback_extractive": ("#7C3AED", "quoted passages"),
    "pii_redacted": ("#1D4ED8", "personal data removed"),
    "context_sanitized": ("#9A3412", "suspicious text removed from a document"),
    "injection_blocked": ("#B91C1C", "blocked"),
}


def badge(color: str, text: str) -> str:
    """Escaped HTML chip. Only OUR static strings reach unsafe HTML; model output is always rendered as plain markdown."""
    return (f'<span style="background:{color}1A;color:{color};border:1px solid {color}55;border-radius:999px;'
            f'padding:2px 10px;font-size:0.75rem;margin-right:6px;font-weight:600">{html.escape(text)}</span>')


def answer_badges(resp: dict) -> str:
    chips = []
    if resp.get("cached"):
        chips.append(badge(BADGES["cached"][0], f"cached ({resp['cached']})"))
    if resp.get("refused"):
        chips.append(badge(*BADGES["refused"]))
    for flag in ("degraded", "fallback_extractive", "pii_redacted", "context_sanitized", "injection_blocked"):
        if (resp.get("flags") or {}).get(flag):
            chips.append(badge(*BADGES[flag]))
    return "".join(chips)


def parse_sse(lines):
    """Server-Sent Events -> [(event, data)]. `lines` is an iterable of decoded text lines."""
    event, out = "message", []
    for line in lines:
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            payload = line[5:].strip()
            try:
                out.append((event, json.loads(payload)))
            except ValueError:
                out.append((event, payload))
            event = "message"
    return out


def citation_label(c: dict) -> str:
    head = f" > {c['heading']}" if c.get("heading") else ""
    return f"[{c['n']}] {c['doc_id']}{head}"


def money(value: float) -> str:
    return f"${value:.4f}" if value else "$0"
