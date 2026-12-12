import re

from .util import jdump

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w])")
_SECRETS = [
    (re.compile(r"AIza[0-9A-Za-z_\-]{30,}"), "[API_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"), "[API_KEY]"),
    (re.compile(r"\b(?:ek|pk|sk|rk)_[A-Za-z0-9_\-]{24,}"), "[API_KEY]"),       # rk_ = this platform's own keys
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[API_KEY]"),                          # AWS access key id
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"), "[API_KEY]"),                  # GitHub tokens
    (re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"), "[JWT]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [TOKEN]"),
]


def _luhn_ok(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if flip:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
        flip = not flip
    return total % 10 == 0

def redact_text(text: str) -> str:
    def card(m):
        digits = re.sub(r"\D", "", m.group(0))
        return "[CARD]" if 13 <= len(digits) <= 19 and _luhn_ok(digits) else m.group(0)

    for pattern, label in _SECRETS:       # secrets first: a key must not be half-eaten by the phone pattern
        text = pattern.sub(label, text)
    text = _CARD.sub(card, text)
    text = _EMAIL.sub("[EMAIL]", text)
    return _PHONE.sub("[PHONE]", text)


def redact_obj(obj):
    """Redact every string inside nested dicts and lists."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v) for v in obj]
    return obj


def to_stored(value, max_chars: int, redact: bool = True) -> str | None:
    """Value -> JSON text, redacted, and cut down if it is too big. None stays None."""
    if value is None:
        return None
    if redact:
        value = redact_obj(value)
    text = jdump(value)
    if len(text) > max_chars:
        return jdump({"_truncated": True, "original_chars": len(text), "preview": text[:max_chars]})
    return text
