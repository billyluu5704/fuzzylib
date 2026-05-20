"""
fuzzylib.operators
-------------------
T-norms, t-conorms, implication operators, and defuzzification methods.

T-norms  (AND)      : minimum, product, lukasiewicz, drastic
T-conorms (OR/agg)  : maximum, probsum, lukasiewicz
Implication         : min (Mamdani), product
Defuzzification     : centroid (COG), mean_of_max (MOM), bisector,
                      weighted_average (FITA / TSK-style)
"""

import numpy as np
from typing import Literal


# ──────────────────────────────────────────────
#  T-norms  (AND operator / conjunction)
# ──────────────────────────────────────────────

def t_min(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimum t-norm: T(a,b) = min(a,b)"""
    return np.minimum(a, b)                       # T(a,b) = min(a, b)

def t_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Algebraic product t-norm: T(a,b) = a·b"""
    return a * b                                  # T(a,b) = a · b

def t_lukasiewicz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Łukasiewicz t-norm: T(a,b) = max(a+b−1, 0)"""
    return np.maximum(a + b - 1.0, 0.0)          # T(a,b) = max(a+b−1, 0)

def t_drastic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Drastic t-norm: b if a=1, a if b=1, else 0"""
    result = np.zeros_like(np.asarray(a, dtype=float))
    result[a == 1.0] = b[a == 1.0] if hasattr(b, '__len__') else b
    result[b == 1.0] = a[b == 1.0] if hasattr(a, '__len__') else a
    return result

TNORMS = {
    "min":         t_min,
    "product":     t_product,
    "lukasiewicz": t_lukasiewicz,
    "drastic":     t_drastic,
}


# ──────────────────────────────────────────────
#  T-conorms  (OR operator / aggregation)
# ──────────────────────────────────────────────

def s_max(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Maximum t-conorm: S(a,b) = max(a,b)"""
    return np.maximum(a, b)                       # S(a,b) = max(a, b)

def s_probsum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Probabilistic sum: S(a,b) = a + b − a·b"""
    return a + b - a * b                          # S(a,b) = a + b − a·b

def s_lukasiewicz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Łukasiewicz t-conorm: S(a,b) = min(a+b, 1)"""
    return np.minimum(a + b, 1.0)                 # S(a,b) = min(a+b, 1)

TCONORMS = {
    "max":         s_max,
    "probsum":     s_probsum,
    "lukasiewicz": s_lukasiewicz,
}


# ──────────────────────────────────────────────
#  Aggregation (combine array of μ values to a scalar firing strength)
# ──────────────────────────────────────────────

def aggregate_and(memberships: list, method: str = "min") -> float:
    """Aggregate a list of membership scalars using a t-norm (for rule antecedent).

    Parameters
    ----------
    memberships : list of floats
        Matching degrees for each clause in the rule antecedent.
    method : str
        One of 'min', 'product', 'lukasiewicz'.

    Returns
    -------
    float : firing strength  hᵢ ∈ [0, 1]
    """
    if not memberships:
        return 0.0
    result = float(memberships[0])
    fn = TNORMS.get(method)
    if fn is None:
        raise ValueError(f"Unknown t-norm '{method}'. Choose from {list(TNORMS)}")
    for m in memberships[1:]:
        result = float(fn(np.array([result]), np.array([float(m)]))[0])
    return result


def aggregate_rules(fuzzy_sets: list, method: str = "max") -> np.ndarray:
    """Aggregate multiple output fuzzy sets into one (Mode A-FATI).

    Parameters
    ----------
    fuzzy_sets : list of np.ndarray
        Each array is the clipped output fuzzy set from one rule.
    method : str
        't-conorm to aggregate, one of 'max', 'probsum', 'lukasiewicz'.

    Returns
    -------
    np.ndarray : aggregated membership array
    """
    if not fuzzy_sets:
        raise ValueError("No fuzzy sets to aggregate.")
    fn = TCONORMS.get(method)
    if fn is None:
        raise ValueError(f"Unknown t-conorm '{method}'. Choose from {list(TCONORMS)}")
    result = fuzzy_sets[0].copy()
    for fs in fuzzy_sets[1:]:
        result = fn(result, fs)
    return result


# ──────────────────────────────────────────────
#  Implication operators
# ──────────────────────────────────────────────

def implicate(firing_strength: float, consequent_mf: np.ndarray,
              method: str = "min") -> np.ndarray:
    """Apply implication: clip/scale consequent MF by firing strength hᵢ.

    Parameters
    ----------
    firing_strength : float
        hᵢ from the rule antecedent matching.
    consequent_mf : np.ndarray
        Raw membership values of the consequent fuzzy set over the output universe.
    method : str
        'min' (Mamdani clipping) or 'product' (Larsen scaling).

    Returns
    -------
    np.ndarray : implied (clipped or scaled) consequent MF
    """
    if method == "min":
        return np.minimum(firing_strength, consequent_mf)   # Mamdani clipping:  μ'(y) = min(h, μ(y))
    elif method == "product":
        return firing_strength * consequent_mf              # Larsen scaling:    μ'(y) = h · μ(y)
    else:
        raise ValueError(f"Unknown implication method '{method}'. Use 'min' or 'product'.")


# ──────────────────────────────────────────────
#  Defuzzification methods
# ──────────────────────────────────────────────

def centroid(universe: np.ndarray, mf: np.ndarray) -> float:
    """Centre of Gravity (COG) defuzzification.

    y₀ = ∫y·μ(y)dy / ∫μ(y)dy   (approximated as discrete sum)
    """
    denom = np.sum(mf)                                    # denominator: Σ μ(y)
    if denom == 0:
        return float(np.mean(universe))
    return float(np.sum(universe * mf) / denom)           # COG: y₀ = Σ(y·μ(y)) / Σμ(y)


def bisector(universe: np.ndarray, mf: np.ndarray) -> float:
    """Bisector defuzzification — the point that divides the area in half."""
    total_area = np.sum(mf)                               # total area under the MF
    if total_area == 0:
        return float(np.mean(universe))
    cumsum = np.cumsum(mf)                                # running sum of μ values
    idx = np.searchsorted(cumsum, total_area / 2.0)       # find point where left area = right area
    idx = min(idx, len(universe) - 1)
    return float(universe[idx])


def mean_of_max(universe: np.ndarray, mf: np.ndarray) -> float:
    """Mean of Maximum (MOM) defuzzification.

    yinf = inf{y | μ(y) = sup μ}
    ysup = sup{y | μ(y) = sup μ}
    y₀ = (yinf + ysup) / 2
    """
    peak = np.max(mf)
    if peak == 0:
        return float(np.mean(universe))
    peak_indices = np.where(mf >= peak - 1e-10)[0]
    return float((universe[peak_indices[0]] + universe[peak_indices[-1]]) / 2.0)  # y₀ = (yinf + ysup) / 2


def largest_of_max(universe: np.ndarray, mf: np.ndarray) -> float:
    """Largest of Maximum (LOM) — picks the rightmost maximum."""
    peak = np.max(mf)
    if peak == 0:
        return float(universe[-1])
    idx = np.where(mf >= peak - 1e-10)[0][-1]
    return float(universe[idx])


def smallest_of_max(universe: np.ndarray, mf: np.ndarray) -> float:
    """Smallest of Maximum (SOM) — picks the leftmost maximum."""
    peak = np.max(mf)
    if peak == 0:
        return float(universe[0])
    idx = np.where(mf >= peak - 1e-10)[0][0]
    return float(universe[idx])


def weighted_average(firing_strengths: list, crisp_values: list) -> float:
    """FITA / TSK weighted average defuzzification.

    y₀ = Σ hᵢ·yᵢ  /  Σ hᵢ

    Parameters
    ----------
    firing_strengths : list of floats
        hᵢ for each rule.
    crisp_values : list of floats
        Output value yᵢ for each rule (either a centre-of-gravity or a TSK function output).

    Returns
    -------
    float : defuzzified crisp output
    """
    total_h = sum(firing_strengths)                                                    # Σ hᵢ
    if total_h == 0:
        return 0.0
    return sum(h * y for h, y in zip(firing_strengths, crisp_values)) / total_h       # y₀ = Σ(hᵢ·yᵢ) / Σhᵢ


DEFUZZ_METHODS = {
    "centroid":      centroid,
    "bisector":      bisector,
    "mom":           mean_of_max,
    "lom":           largest_of_max,
    "som":           smallest_of_max,
}
