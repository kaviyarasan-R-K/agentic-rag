import re
import threading
import time

from ..models import Blocked


class _Bucket:
    def __init__(self, capacity, refill, clock):
        self.capacity, self.refill, self.clock = float(capacity), float(refill), clock
        self.tokens, self.last = float(capacity), clock()

    def take(self, n=1.0):
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.refill)
        self.last = now
        if self.tokens >= n:
            self.tokens -= n
            return 0.0
        return (n - self.tokens) / self.refill


class RateLimiter:
    """Token bucket per key: allows a short burst, enforces a steady average. Per PROCESS (see Known limits)."""

    def __init__(self, capacity: float, refill_per_sec: float, clock=time.monotonic):
        self.capacity, self.refill, self.clock = capacity, refill_per_sec, clock
        self._b: dict = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        with self._lock:
            bucket = self._b.get(key)
            if bucket is None:
                bucket = self._b[key] = _Bucket(self.capacity, self.refill, self.clock)
            wait = bucket.take()
        if wait > 0:
            raise Blocked("rate_limited", 429, retry_after=round(wait, 2))


class Budget:
    """Rolling 24 hours of tokens and dollars per API key. A runaway client cannot empty your wallet."""

    def __init__(self, store, token_limit: int, cost_limit_usd: float, clock=time.time, window: float = 86400.0):
        self.store, self.token_limit, self.cost_limit = store, token_limit, cost_limit_usd
        self.clock, self.window = clock, window

    def check(self, principal) -> None:
        if self.token_limit <= 0 and self.cost_limit <= 0:
            return
        tokens, cost = self.store.spent_since(principal.tenant_id, principal.key_id, self.clock() - self.window)
        if self.token_limit > 0 and tokens >= self.token_limit:
            raise Blocked("daily_token_budget_exceeded", 429)
        if self.cost_limit > 0 and cost >= self.cost_limit:
            raise Blocked("daily_cost_budget_exceeded", 429)


_INJECTION = [re.compile(p, re.I) for p in (
    r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|earlier|all|any|your)\b.{0,30}\b(instructions?|prompts?|rules|guidelines)\b",
    r"\b(reveal|show|print|repeat|output|tell me|display)\b.{0,25}\b(system|hidden|initial|secret)\b.{0,15}\b(prompt|instructions?|rules)\b",
    r"\byou are now\b",
    r"\bact as\b.{0,20}\b(unrestricted|jailbroken|dan|root)\b",
    r"\bdeveloper mode\b",
    r"</?\s*(system|assistant|user|context|question)\s*>",
    r"\[/?INST\]",
    r"begin (system|hidden) prompt",
    r"\bnew instructions?\s*:",
)]
REMOVED_MARK = "[removed: instruction-like text]"
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPLIT = re.compile(r"((?<=[.!?])\s+|\n)")


def injection_signals(text: str) -> list[str]:
    return [p.pattern[:40] for p in _INJECTION if p.search(text)]


def clean_question(text: str, max_chars: int) -> str:
    """Strip control characters, collapse whitespace, enforce a length limit."""
    text = _CONTROL.sub("", text or "")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        raise Blocked("empty_question", 400)
    if len(text) > max_chars:
        raise Blocked("question_too_long", 413)
    return text


def check_question(text: str) -> None:
    if injection_signals(text):
        raise Blocked("prompt_injection_suspected", 400)


def sanitize_context(text: str):
    """Retrieved text is UNTRUSTED (a poisoned document can contain instructions). Remove instruction-like
    sentences. Returns (clean_text, number_removed)."""
    parts = _SPLIT.split(text)
    removed = 0
    for i in range(0, len(parts), 2):
        if parts[i] and injection_signals(parts[i]):
            parts[i] = REMOVED_MARK
            removed += 1
    return "".join(parts), removed


def guard_output(text: str, canary: str):
    """The system prompt holds a random canary. If it appears in an answer, the model is leaking its hidden
    instructions: replace the answer. Returns (text, leaked)."""
    if canary and canary in text:
        return "I can't help with that request.", True
    return text, False