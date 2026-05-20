"""
fuzzylib.membership.functions
------------------------------
All membership functions. Every MF is a callable that accepts a numpy array
and returns an array of the same shape with values in [0, 1].

Type 1 MFs
----------
- trimf      : triangular
- trapmf     : trapezoidal
- gaussmf    : Gaussian (bell)
- gauss2mf   : two-sided Gaussian
- gbellmf    : generalised bell
- sigmf      : sigmoid
- zmf        : Z-shaped
- smf        : S-shaped
- constant   : constant value (used in zero-order TSK)

Type 2 (Interval) helpers
--------------------------
- IT2MF      : wraps an upper + lower MF into an interval Type 2 MF
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Callable


# ──────────────────────────────────────────────
#  Type 1 membership functions
# ──────────────────────────────────────────────

def trimf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Triangular MF.  Peak at b, zero at a and c.

    μ(x) = 0           if x ≤ a or x ≥ c
           (x-a)/(b-a) if a ≤ x ≤ b
           (c-x)/(c-b) if b ≤ x ≤ c
    """
    x = np.asarray(x, dtype=float)
    if not (a <= b <= c):
        raise ValueError(f"trimf requires a <= b <= c, got ({a}, {b}, {c})")
    y = np.zeros_like(x)
    if b > a:
        mask = (x >= a) & (x <= b)
        y[mask] = (x[mask] - a) / (b - a)   # rising slope:  μ = (x−a) / (b−a)
    if c > b:
        mask = (x > b) & (x <= c)
        y[mask] = (c - x[mask]) / (c - b)   # falling slope: μ = (c−x) / (c−b)
    y[x == b] = 1.0
    return np.clip(y, 0.0, 1.0)


def trapmf(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Trapezoidal MF.  Flat top from b to c, slopes a→b and c→d.

    μ(x) = 0           if x ≤ a or x ≥ d
           (x-a)/(b-a) if a ≤ x ≤ b
           1           if b ≤ x ≤ c
           (d-x)/(d-c) if c ≤ x ≤ d
    """
    x = np.asarray(x, dtype=float)
    if not (a <= b <= c <= d):
        raise ValueError(f"trapmf requires a<=b<=c<=d, got ({a},{b},{c},{d})")
    y = np.zeros_like(x)
    if b > a:
        mask = (x >= a) & (x < b)
        y[mask] = (x[mask] - a) / (b - a)   # rising slope:  μ = (x−a) / (b−a)
    mask = (x >= b) & (x <= c)
    y[mask] = 1.0                            # flat top:      μ = 1  for b ≤ x ≤ c
    if d > c:
        mask = (x > c) & (x <= d)
        y[mask] = (d - x[mask]) / (d - c)   # falling slope: μ = (d−x) / (d−c)
    return np.clip(y, 0.0, 1.0)


def gaussmf(x: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    """Gaussian MF.

    μ(x) = exp(-(x - mean)² / (2·sigma²))
    """
    x = np.asarray(x, dtype=float)
    if sigma <= 0:
        raise ValueError("gaussmf: sigma must be > 0")
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)   # μ = exp(−(x−mean)² / (2·σ²))


def gauss2mf(x: np.ndarray,
             mean1: float, sigma1: float,
             mean2: float, sigma2: float) -> np.ndarray:
    """Two-sided Gaussian MF.
    Left side uses (mean1, sigma1), right side uses (mean2, sigma2).
    Flat top between mean1 and mean2.
    """
    x = np.asarray(x, dtype=float)
    y = np.ones_like(x)
    left = x <= mean1
    right = x >= mean2
    y[left] = gaussmf(x[left], mean1, sigma1)
    y[right] = gaussmf(x[right], mean2, sigma2)
    return np.clip(y, 0.0, 1.0)


def gbellmf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Generalised Bell MF.

    μ(x) = 1 / (1 + |(x-c)/a|^(2b))
    a controls width, b controls slope, c is centre.
    """
    x = np.asarray(x, dtype=float)
    if a == 0:
        raise ValueError("gbellmf: a must be != 0")
    return 1.0 / (1.0 + np.abs((x - c) / a) ** (2 * b))   # μ = 1 / (1 + |(x−c)/a|^(2b))


def sigmf(x: np.ndarray, a: float, c: float) -> np.ndarray:
    """Sigmoid MF.

    μ(x) = 1 / (1 + exp(-a·(x-c)))
    a controls slope/direction, c is the crossover point.
    """
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-a * (x - c)))   # μ = 1 / (1 + exp(−a·(x−c)))


def zmf(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Z-shaped MF — starts at 1, falls to 0 between a and b."""
    x = np.asarray(x, dtype=float)
    if a >= b:
        raise ValueError("zmf requires a < b")
    y = np.ones_like(x)
    mid = (a + b) / 2.0                                         # midpoint of transition band
    mask1 = (x >= a) & (x <= mid)
    y[mask1] = 1.0 - 2.0 * ((x[mask1] - a) / (b - a)) ** 2    # first half:  μ = 1 − 2·((x−a)/(b−a))²
    mask2 = (x > mid) & (x <= b)
    y[mask2] = 2.0 * ((x[mask2] - b) / (b - a)) ** 2          # second half: μ = 2·((x−b)/(b−a))²
    y[x > b] = 0.0
    return np.clip(y, 0.0, 1.0)


def smf(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """S-shaped MF — starts at 0, rises to 1 between a and b."""
    return 1.0 - zmf(x, a, b)


def constant(x: np.ndarray, value: float) -> np.ndarray:
    """Constant MF — always returns `value`.  Used in zero-order TSK."""
    x = np.asarray(x, dtype=float)
    return np.full_like(x, float(value))


# ──────────────────────────────────────────────
#  MembershipFunction wrapper — gives a clean OO API
# ──────────────────────────────────────────────

class MembershipFunction:
    """Wraps a callable MF so you can call it, inspect its params, and plot it.

    Parameters
    ----------
    func : callable
        Any of the functions above.
    params : dict
        Keyword arguments forwarded to `func` (excluding `x`).
    name : str
        Human-readable label (e.g. "hot", "medium").

    Example
    -------
    >>> mf = MembershipFunction(trimf, dict(a=0, b=50, c=100), name="medium")
    >>> mf(np.array([25, 50, 75]))
    array([0.5, 1. , 0.5])
    """

    def __init__(self, func: Callable, params: dict, name: str = ""):
        self.func = func
        self.params = params
        self.name = name

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.func(np.asarray(x, dtype=float), **self.params)

    def get_params(self) -> dict:
        return dict(self.params)

    def set_params(self, **kwargs):
        """Update parameters in-place (used by genetic tuner)."""
        self.params.update(kwargs)

    def __repr__(self):
        pstr = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"MembershipFunction({self.func.__name__}, {pstr}, name='{self.name}')"


# ──────────────────────────────────────────────
#  Interval Type 2 MF
# ──────────────────────────────────────────────

class IT2MF:
    """Interval Type 2 membership function.

    An IT2 MF is characterised by an upper MF (UMF) and a lower MF (LMF).
    The Footprint of Uncertainty (FOU) is the region between them.

    Parameters
    ----------
    umf : MembershipFunction
        Upper membership function  μ̄_Ã(x).
    lmf : MembershipFunction
        Lower membership function  μ_Ã(x).
    name : str
        Label for this fuzzy set.

    Example
    -------
    >>> umf = MembershipFunction(gaussmf, dict(mean=50, sigma=15), "hot_upper")
    >>> lmf = MembershipFunction(gaussmf, dict(mean=50, sigma=8),  "hot_lower")
    >>> it2 = IT2MF(umf, lmf, name="hot")
    >>> upper, lower = it2(np.array([40, 50, 60]))
    """

    def __init__(self, umf: MembershipFunction, lmf: MembershipFunction, name: str = ""):
        self.umf = umf
        self.lmf = lmf
        self.name = name

    def __call__(self, x: np.ndarray):
        """Return (upper, lower) membership arrays."""
        x = np.asarray(x, dtype=float)
        upper = self.umf(x)
        lower = self.lmf(x)
        if np.any(lower > upper):
            raise ValueError(f"IT2MF '{self.name}': LMF must be ≤ UMF at all x.")
        return upper, lower

    def __repr__(self):
        return f"IT2MF(umf={self.umf}, lmf={self.lmf}, name='{self.name}')"
