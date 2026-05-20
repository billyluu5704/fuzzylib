"""
fuzzylib.core
--------------
Core building blocks: LinguisticVariable, FuzzyRule, Antecedent, Consequent.

These are the objects you build a fuzzy system from:

    temp = LinguisticVariable("temperature", universe=(0, 100))
    temp.add_term("cold",   MembershipFunction(trimf, dict(a=0,  b=0,  c=40)))
    temp.add_term("medium", MembershipFunction(trimf, dict(a=20, b=50, c=80)))
    temp.add_term("hot",    MembershipFunction(trimf, dict(a=60, b=100,c=100)))
"""

import numpy as np
from typing import Dict, Optional, Union
from .membership.functions import MembershipFunction, IT2MF


class LinguisticVariable:
    """A linguistic variable with a universe of discourse and named fuzzy terms.

    Parameters
    ----------
    name : str
        Variable name (e.g. "temperature", "quality").
    universe : tuple (low, high)
        The range of possible crisp values.
    resolution : int
        Number of points used to discretise the universe for inference.

    Example
    -------
    >>> from fuzzylib.membership.functions import MembershipFunction, trimf
    >>> quality = LinguisticVariable("quality", universe=(0, 10))
    >>> quality.add_term("poor",    MembershipFunction(trimf, dict(a=0, b=0, c=5)))
    >>> quality.add_term("average", MembershipFunction(trimf, dict(a=2, b=5, c=8)))
    >>> quality.add_term("good",    MembershipFunction(trimf, dict(a=5, b=10,c=10)))
    >>> quality["average"](np.array([3.0, 5.0, 7.0]))
    array([0.6, 1. , 0.6])
    """

    def __init__(self, name: str, universe: tuple, resolution: int = 1000):
        self.name = name
        self.low, self.high = float(universe[0]), float(universe[1])
        if self.low >= self.high:
            raise ValueError(f"universe low must be < high, got {universe}")
        self.resolution = resolution
        self._terms: Dict[str, Union[MembershipFunction, IT2MF]] = {}

    @property
    def universe(self) -> np.ndarray:
        """Discretised universe of discourse as a numpy array."""
        return np.linspace(self.low, self.high, self.resolution)

    def add_term(self, label: str, mf: Union[MembershipFunction, IT2MF]):
        """Register a fuzzy term (label → membership function)."""
        self._terms[label] = mf
        if not mf.name:
            mf.name = label
        return self  # fluent API

    def __getitem__(self, label: str) -> Union[MembershipFunction, IT2MF]:
        if label not in self._terms:
            raise KeyError(f"Variable '{self.name}' has no term '{label}'. "
                           f"Available: {list(self._terms)}")
        return self._terms[label]

    def __contains__(self, label: str) -> bool:
        return label in self._terms

    @property
    def terms(self) -> Dict[str, Union[MembershipFunction, IT2MF]]:
        return dict(self._terms)

    def fuzzify(self, crisp_value: float) -> Dict[str, float]:
        """Fuzzify a crisp value → dict of {term: membership_degree}.

        Parameters
        ----------
        crisp_value : float
            A crisp measurement of this variable.

        Returns
        -------
        dict : membership degree for every term at this crisp value.
        """
        x = np.array([float(crisp_value)])
        result = {}
        for label, mf in self._terms.items():
            if isinstance(mf, IT2MF):
                upper, lower = mf(x)
                result[label] = (float(upper[0]), float(lower[0]))
            else:
                result[label] = float(mf(x)[0])
        return result

    def __repr__(self):
        return (f"LinguisticVariable('{self.name}', "
                f"universe=({self.low}, {self.high}), "
                f"terms={list(self._terms)})")


# ──────────────────────────────────────────────
#  Rule components
# ──────────────────────────────────────────────

class Clause:
    """A single clause: '<variable> is <term>'.

    Parameters
    ----------
    variable : LinguisticVariable
    term : str
        Must be a term registered on the variable.
    negated : bool
        If True, membership is 1 − μ(x).
    """

    def __init__(self, variable: LinguisticVariable, term: str, negated: bool = False):
        if term not in variable:
            raise KeyError(f"Term '{term}' not found in variable '{variable.name}'.")
        self.variable = variable
        self.term = term
        self.negated = negated

    def evaluate(self, crisp_value: float) -> float:
        """Return membership degree for this clause given a crisp input."""
        degrees = self.variable.fuzzify(crisp_value)
        deg = degrees[self.term]
        if isinstance(deg, tuple):
            # IT2: return (upper, lower)
            return (1.0 - deg[0], 1.0 - deg[1]) if self.negated else deg   # negation: μ_NOT = 1 − μ (applied to IT2 interval)
        return (1.0 - deg) if self.negated else deg                         # negation: μ_NOT = 1 − μ

    def __repr__(self):
        neg = "NOT " if self.negated else ""
        return f"{neg}{self.variable.name} IS {self.term}"


class Antecedent:
    """The IF-part of a fuzzy rule — one or more clauses joined by AND/OR.

    Example
    -------
    >>> ant = Antecedent([Clause(temp, "hot"), Clause(humidity, "high")], operator="and")
    >>> ant.evaluate({"temperature": 80, "humidity": 70})
    0.6
    """

    def __init__(self, clauses: list, operator: str = "and"):
        self.clauses = clauses
        self.operator = operator.lower()
        if self.operator not in ("and", "or"):
            raise ValueError("Antecedent operator must be 'and' or 'or'.")

    def evaluate(self, inputs: dict, and_method: str = "min") -> float:
        """Compute firing strength hᵢ.

        Parameters
        ----------
        inputs : dict
            {variable_name: crisp_value} for each variable referenced.
        and_method : str
            T-norm for AND: 'min', 'product', 'lukasiewicz'.

        Returns
        -------
        float : firing strength hᵢ ∈ [0, 1]
        """
        from .operators.core import aggregate_and, TCONORMS

        degrees = []
        for clause in self.clauses:
            var_name = clause.variable.name
            if var_name not in inputs:
                raise KeyError(f"Input '{var_name}' not provided for rule evaluation.")
            deg = clause.evaluate(inputs[var_name])
            if isinstance(deg, tuple):
                # IT2 — use interval [lower, upper]; here return (upper+lower)/2 as scalar
                deg = (deg[0] + deg[1]) / 2.0   # scalar approximation: μ̃ = (μ̄ + μ) / 2
            degrees.append(float(deg))

        if self.operator == "and":
            return aggregate_and(degrees, method=and_method)
        else:
            # OR — use max t-conorm
            return float(max(degrees))

    def __repr__(self):
        op_str = f" {self.operator.upper()} "
        return f"Antecedent({op_str.join(str(c) for c in self.clauses)})"


class Consequent:
    """The THEN-part of a Mamdani rule: '<variable> is <term>'.

    For TSK rules use TSKConsequent instead.
    """

    def __init__(self, variable: LinguisticVariable, term: str):
        if term not in variable:
            raise KeyError(f"Term '{term}' not found in variable '{variable.name}'.")
        self.variable = variable
        self.term = term

    def get_mf_values(self) -> np.ndarray:
        """Return the raw MF values over the output universe."""
        mf = self.variable[self.term]
        return mf(self.variable.universe)

    def __repr__(self):
        return f"Consequent({self.variable.name} IS {self.term})"


class TSKConsequent:
    """THEN-part of a TSK rule: Y = p₀ + p₁X₁ + ... + pₙXₙ.

    Parameters
    ----------
    variable : LinguisticVariable
        Output variable (used to identify which output this belongs to).
    coefficients : dict
        {input_variable_name: coefficient}  e.g. {"temperature": 0.5, "pressure": -0.2}
    bias : float
        p₀ — the constant term.

    Example
    -------
    >>> cons = TSKConsequent(output_var, {"temp": 0.8, "pressure": -0.3}, bias=5.0)
    >>> cons.evaluate({"temp": 30.0, "pressure": 2.0})   # = 0.8*30 - 0.3*2 + 5 = 28.4
    28.4
    """

    def __init__(self, variable: LinguisticVariable, coefficients: dict, bias: float = 0.0):
        self.variable = variable
        self.coefficients = dict(coefficients)
        self.bias = float(bias)

    def evaluate(self, inputs: dict) -> float:
        """Compute crisp rule output Yᵢ = bias + Σ pⱼ·xⱼ."""
        result = self.bias                                          # start with p₀ (constant/bias term)
        for var_name, coeff in self.coefficients.items():
            if var_name not in inputs:
                raise KeyError(f"Input '{var_name}' not found for TSK consequent.")
            result += coeff * inputs[var_name]                      # Yᵢ += pⱼ · xⱼ
        return float(result)

    def __repr__(self):
        terms = " + ".join(f"{v}·{k}" for k, v in self.coefficients.items())
        return f"TSKConsequent({self.variable.name} = {self.bias} + {terms})"


# ──────────────────────────────────────────────
#  FuzzyRule
# ──────────────────────────────────────────────

class FuzzyRule:
    """A complete fuzzy rule: IF <antecedent> THEN <consequent> [weight w].

    Parameters
    ----------
    antecedent : Antecedent
    consequent : Consequent or TSKConsequent
    weight : float
        Certainty/importance weight (default 1.0).
    label : str
        Optional human-readable name for this rule.

    Example
    -------
    >>> rule = FuzzyRule(
    ...     antecedent=Antecedent([Clause(temp, "hot"), Clause(humidity, "high")]),
    ...     consequent=Consequent(fan_speed, "fast"),
    ...     label="R1"
    ... )
    """

    def __init__(self, antecedent: Antecedent,
                 consequent: Union[Consequent, TSKConsequent],
                 weight: float = 1.0,
                 label: str = ""):
        self.antecedent = antecedent
        self.consequent = consequent
        self.weight = float(weight)
        self.label = label

    def firing_strength(self, inputs: dict, and_method: str = "min") -> float:
        """Compute hᵢ = weight · antecedent.evaluate(inputs)."""
        return self.weight * self.antecedent.evaluate(inputs, and_method=and_method)   # hᵢ = w · T(μ_A1(x₁), ..., μ_An(xn))

    def __repr__(self):
        lbl = f"[{self.label}] " if self.label else ""
        return f"FuzzyRule({lbl}IF {self.antecedent} THEN {self.consequent})"
