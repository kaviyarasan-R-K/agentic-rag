"""The model gateway: decides WHICH model answers, and keeps answering when one breaks.

   timeout          a slow provider cannot hold a user hostage
   retries          one blip is not an outage (waits 0.2 s, 0.4 s, ... between tries)
   circuit breaker  after repeated failures stop calling the broken provider for a while
   fallback         try the next provider in the list
   canary           send a fixed share of users to a new model first (your fine-tuned one, for instance)
"""
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from .llm import FakeLLM, GeminiLLM, LocalLLM, ProviderError


class AllProvidersFailed(Exception):
    def __init__(self, attempts):
        super().__init__("all providers failed: " + "; ".join(f"{n}: {why}" for n, why in attempts))
        self.attempts = attempts


class CircuitBreaker:
    """closed (normal) -> open after N failures in a row -> half-open after a cool-down (one trial call)."""

    def __init__(self, failure_threshold: int = 3, reset_after: float = 30.0, clock=time.monotonic):
        self.threshold, self.reset_after, self.clock = failure_threshold, reset_after, clock
        self.failures, self.opened_at = 0, None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.reset_after else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self):
        with self._lock:
            self.failures, self.opened_at = 0, None

    def record_failure(self):
        with self._lock:
            self.failures += 1
            if self.failures >= self.threshold or self.opened_at is not None:
                self.opened_at = self.clock()


def stable_percent(user_id) -> int:
    """0..99, always the same for the same user (so a user does not flip between models)."""
    return int(hashlib.sha256(f"canary:{user_id}".encode()).hexdigest(), 16) % 100


class ModelRouter:
    def __init__(self, providers: dict, order: list, retries: int = 1, timeout: float = 30.0, backoff: float = 0.2,
                 sleep=time.sleep, clock=time.monotonic, canary: str = "", canary_percent: int = 0,
                 breaker_threshold: int = 3, breaker_reset: float = 30.0, observer=None):
        missing = [n for n in order if n not in providers]
        if missing or not order:
            raise ValueError(f"unknown or empty provider order: {order} (known: {sorted(providers)})")
        if canary and canary not in providers:
            raise ValueError(f"unknown canary provider '{canary}'")
        self.providers, self.order = providers, list(order)
        self.retries, self.timeout, self.backoff, self.sleep = retries, timeout, backoff, sleep
        self.canary, self.canary_percent = canary, canary_percent
        self.breakers = {n: CircuitBreaker(breaker_threshold, breaker_reset, clock) for n in providers}
        self.observer = observer or (lambda event, provider: None)
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="llm")

    def route_for(self, user_id) -> list:
        if self.canary and stable_percent(user_id) < self.canary_percent:
            return [self.canary] + [n for n in self.order if n != self.canary]
        return [n for n in self.order if n != self.canary] or list(self.order)

    def route_label(self, user_id) -> str:
        """Goes into cache keys: users on different routes never share cached answers."""
        return self.route_for(user_id)[0]

    def _call(self, name: str, prompt):
        future = self._pool.submit(self.providers[name].generate, prompt)
        try:
            return future.result(timeout=self.timeout)
        except FutureTimeout as exc:
            future.cancel()
            raise ProviderError(f"timed out after {self.timeout}s") from exc

    def generate(self, prompt, user_id=""):
        attempts = []
        for position, name in enumerate(self.route_for(user_id)):
            breaker = self.breakers[name]
            if not breaker.allow():
                attempts.append((name, "circuit open"))
                self.observer("skipped_open_circuit", name)
                continue
            for attempt in range(self.retries + 1):
                try:
                    completion = self._call(name, prompt)
                except Exception as exc:                  # noqa: BLE001  any provider failure, not only ProviderError
                    attempts.append((name, f"{type(exc).__name__}: {exc}"))
                    breaker.record_failure()
                    self.observer("failure", name)
                    if not breaker.allow():
                        break
                    if attempt < self.retries:
                        self.sleep(self.backoff * (2 ** attempt))
                    continue
                breaker.record_success()
                self.observer("fallback" if position > 0 else "success", name)
                completion.provider = completion.provider or name
                return completion
        raise AllProvidersFailed(attempts)


def build_router(settings, observer=None, providers=None) -> ModelRouter:
    """Create the providers named in ERAG_LLM_ORDER. Pass `providers` to inject your own (tests do)."""
    if providers is None:
        providers = {}
        wanted = set(settings.llm_names) | ({settings.canary_provider} if settings.canary_provider else set())
        for name in wanted:
            if name == "fake":
                providers[name] = FakeLLM()
            elif name == "gemini":
                providers[name] = GeminiLLM(settings.gemini_model)
            elif name == "local":
                if not (settings.local_llm_url and settings.local_llm_model):
                    raise ValueError("'local' is in ERAG_LLM_ORDER but ERAG_LOCAL_LLM_URL / ERAG_LOCAL_LLM_MODEL are not set")
                providers[name] = LocalLLM(settings.local_llm_url, settings.local_llm_model)
            else:
                raise ValueError(f"unknown model provider '{name}' (use fake, local or gemini)")
    return ModelRouter(providers, settings.llm_names, retries=settings.llm_retries, timeout=settings.llm_timeout_s,
                       canary=settings.canary_provider, canary_percent=settings.canary_percent, observer=observer)
