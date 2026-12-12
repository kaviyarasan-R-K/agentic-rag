"""Small helpers used everywhere: ids, time, JSON, hashing, percentiles."""
import hashlib
import json
import re
import time
import uuid

_ID_OK = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def new_id() -> str:
    """Client-generated primary keys: no database sequences, so SQLite and Postgres behave identically."""
    return uuid.uuid4().hex


def valid_id(value) -> bool:
    return isinstance(value, str) and bool(_ID_OK.match(value))


def now() -> float:
    return time.time()


def jdump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":"), sort_keys=True)


def jload(text, default=None):
    if text is None or text == "":
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(obj) -> str:
    """12-hex-char fingerprint of any JSON-able object. Same content -> same fingerprint."""
    return sha256_hex(jdump(obj))[:12]


def percentile(values, q: float):
    """q in 0..100, linear interpolation. Returns None for an empty list."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def mean(values):
    xs = [v for v in values if v is not None]
    return (sum(xs) / len(xs)) if xs else None
