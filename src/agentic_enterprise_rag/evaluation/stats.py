
import math

import numpy as np


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Confidence interval for the mean, by resampling the items with replacement."""
    xs = np.asarray([v for v in values if v is not None], dtype=float)
    if len(xs) == 0:
        return None
    if len(xs) == 1:
        return float(xs[0]), float(xs[0]), float(xs[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(xs), size=(n_boot, len(xs)))
    means = xs[idx].mean(axis=1)
    return float(xs.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(candidate, baseline, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """Difference (candidate - baseline) on the SAME items, with a confidence interval.
    Pairing matters: it removes the question-difficulty noise, so smaller real changes become visible.
    Returns None when there are no usable pairs."""
    pairs = [(c, b) for c, b in zip(candidate, baseline) if c is not None and b is not None]
    if not pairs:
        return None
    d = np.asarray([c - b for c, b in pairs], dtype=float)
    delta = float(d.mean())
    if len(d) == 1 or float(d.std()) == 0.0:
        return {"n": len(d), "delta": delta, "lo": delta, "hi": delta}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return {"n": len(d), "delta": delta, "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2))}


def wilson(successes: int, n: int, z: float = 1.96):
    """Confidence interval for a proportion (e.g. '39 of 42 answers were correct'). Better than +-sqrt(p(1-p)/n)
    when n is small or p is near 0 or 1."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def min_detectable_effect(n: int, sd: float, z_alpha: float = 1.96, z_power: float = 0.84) -> float:
    """Smallest average change you could reliably detect with n paired items (80% power, 5% significance).
    With n = 40 and sd = 0.3 it is about 0.13: a 0.05 improvement is invisible on a 40-question set."""
    return (z_alpha + z_power) * sd / math.sqrt(max(1, n))
