"""A tiny metrics registry that prints the Prometheus text format (no client library needed).

counter: only goes up   gauge: up and down   histogram: counts values into buckets so Grafana can draw p95.
"""
import threading
import time
from contextlib import contextmanager

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _labels(labels: dict) -> tuple:
    return tuple(sorted(labels.items()))


def _fmt_labels(pairs, extra=()) -> str:
    items = list(pairs) + list(extra)
    if not items:
        return ""
    body = ",".join(f'{k}="{str(v).replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"' for k, v in items)
    return "{" + body + "}"


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self._counters: dict = {}
        self._gauges: dict = {}
        self._hists: dict = {}
        self._help: dict = {}

    def describe(self, name: str, text: str) -> None:
        self._help[name] = text

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        key = (name, _labels(labels))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value

    def set(self, name: str, value: float, **labels) -> None:
        with self._lock:
            self._gauges[(name, _labels(labels))] = float(value)

    def observe(self, name: str, value: float, buckets=LATENCY_BUCKETS, **labels) -> None:
        key = (name, _labels(labels))
        with self._lock:
            h = self._hists.setdefault(key, {"buckets": buckets, "counts": [0] * len(buckets), "sum": 0.0, "n": 0})
            for i, upper in enumerate(h["buckets"]):
                if value <= upper:
                    h["counts"][i] += 1
            h["sum"] += value
            h["n"] += 1

    @contextmanager
    def timer(self, name: str, **labels):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, time.perf_counter() - start, **labels)

    def value(self, name: str, **labels) -> float:
        """Read a counter or gauge back (handy in tests and the admin page)."""
        key = (name, _labels(labels))
        with self._lock:
            return self._counters.get(key, self._gauges.get(key, 0.0))

    def render(self) -> str:
        lines, seen = [], set()

        def header(name, kind):
            if name not in seen:
                seen.add(name)
                if name in self._help:
                    lines.append(f"# HELP {name} {self._help[name]}")
                lines.append(f"# TYPE {name} {kind}")

        with self._lock:
            for (name, labels), v in sorted(self._counters.items()):
                header(name, "counter")
                lines.append(f"{name}{_fmt_labels(labels)} {v:g}")
            for (name, labels), v in sorted(self._gauges.items()):
                header(name, "gauge")
                lines.append(f"{name}{_fmt_labels(labels)} {v:g}")
            for (name, labels), h in sorted(self._hists.items()):
                header(name, "histogram")
                for upper, c in zip(h["buckets"], h["counts"]):
                    lines.append(f"{name}_bucket{_fmt_labels(labels, [('le', upper)])} {c}")
                lines.append(f"{name}_bucket{_fmt_labels(labels, [('le', '+Inf')])} {h['n']}")
                lines.append(f"{name}_sum{_fmt_labels(labels)} {h['sum']:g}")
                lines.append(f"{name}_count{_fmt_labels(labels)} {h['n']}")
        return "\n".join(lines) + "\n"
