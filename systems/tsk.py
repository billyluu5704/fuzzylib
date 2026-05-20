"""
fuzzylib.systems.tsk  —  TSK + IT2 systems with scikit-style API
"""
import numpy as np
from typing import Dict, List, Optional
from ..core import LinguisticVariable, FuzzyRule, TSKConsequent, Consequent, Antecedent
from ..operators.core import weighted_average
from .api import FitMixin


class TSKSystem(FitMixin):
    """Takagi-Sugeno-Kang Fuzzy Rule-Based System.

    Rules: IF X₁ is A₁ AND ... THEN Y = p₀ + p₁X₁ + ... + pₙXₙ
    Output: y₀ = Σhᵢ·Yᵢ / Σhᵢ  (no defuzzification needed)
    """

    def __init__(self, name: str = "TSKSystem"):
        self.name = name
        self._inputs:  Dict[str, LinguisticVariable] = {}
        self._outputs: Dict[str, LinguisticVariable] = {}
        self._rules:   List[FuzzyRule] = []
        self._last_ga_result = None

    def add_input(self, v):  self._inputs[v.name] = v;  return self
    def add_output(self, v): self._outputs[v.name] = v; return self
    def add_rule(self, r):   self._rules.append(r);     return self
    def add_rules(self, rs): self._rules.extend(rs);    return self

    def compute(self, inputs: Dict[str, float],
                and_method: str = "product") -> Dict[str, float]:
        """Run TSK inference.

        Parameters
        ----------
        inputs : dict
        and_method : str   't-norm for antecedent: min or product'

        Returns
        -------
        dict : {output_variable_name: crisp_value}
        """
        self._validate_inputs(inputs)
        results = {}
        for out_name in self._outputs:
            hs, ys = [], []
            for rule in self._rules:
                if not isinstance(rule.consequent, TSKConsequent):
                    continue
                if rule.consequent.variable.name != out_name:
                    continue
                h = rule.firing_strength(inputs, and_method=and_method)  # hᵢ = T(μ_A1(x₁), ..., μ_An(xn))
                if h <= 0:
                    continue
                y = rule.consequent.evaluate(inputs)                     # Yᵢ = p₀ + Σpⱼ·xⱼ  (linear TSK function)
                hs.append(h)
                ys.append(y)
            results[out_name] = weighted_average(hs, ys) if hs else 0.0  # y₀ = Σhᵢ·Yᵢ / Σhᵢ
        return results

    def _validate_inputs(self, inputs):
        for name in self._inputs:
            if name not in inputs:
                raise KeyError(f"Missing input '{name}'.")

    def summary(self) -> str:
        lines = [f"TSKSystem: '{self.name}'",
                 f"  Inputs  : {list(self._inputs)}",
                 f"  Outputs : {list(self._outputs)}",
                 f"  Rules   : {len(self._rules)}"]
        for i, r in enumerate(self._rules):
            lines.append(f"    [{i+1}] {r}")
        return "\n".join(lines)

    def __repr__(self):
        return f"TSKSystem('{self.name}', {len(self._rules)} rules)"


class IT2MamdaniSystem:
    """Interval Type 2 Mamdani Fuzzy System."""

    def __init__(self, name: str = "IT2MamdaniSystem"):
        self.name = name
        self._inputs:  Dict[str, LinguisticVariable] = {}
        self._outputs: Dict[str, LinguisticVariable] = {}
        self._rules:   List[FuzzyRule] = []

    def add_input(self, v):  self._inputs[v.name] = v;  return self
    def add_output(self, v): self._outputs[v.name] = v; return self
    def add_rule(self, r):   self._rules.append(r);     return self
    def add_rules(self, rs): self._rules.extend(rs);    return self

    def compute(self, inputs: Dict[str, float], and_method: str = "min") -> Dict[str, float]:
        results = {}
        for out_name, out_var in self._outputs.items():
            universe = out_var.universe
            upper_sets, lower_sets = [], []
            for rule in self._rules:
                if not isinstance(rule.consequent, Consequent):
                    continue
                if rule.consequent.variable.name != out_name:
                    continue
                h_u, h_l = self._interval_firing(rule, inputs, and_method)
                if h_u <= 0:
                    continue
                raw_mf = rule.consequent.get_mf_values()
                upper_sets.append(np.minimum(h_u, raw_mf))
                lower_sets.append(np.minimum(max(0.0, h_l), raw_mf))
            if not upper_sets:
                results[out_name] = float(np.mean(universe))
                continue
            agg_upper = np.max(upper_sets, axis=0)
            agg_lower = np.max(lower_sets, axis=0)
            y_l = self._km_reduce(universe, agg_upper, agg_lower, side="left")
            y_r = self._km_reduce(universe, agg_upper, agg_lower, side="right")
            results[out_name] = (y_l + y_r) / 2.0   # final output: average of left and right KM reductions
        return results

    def _interval_firing(self, rule, inputs, and_method):
        h_uppers, h_lowers = [], []
        for clause in rule.antecedent.clauses:
            var = clause.variable
            x = np.array([float(inputs[var.name])])
            mf = var[clause.term]
            if hasattr(mf, 'umf'):
                u, l = mf(x)
                h_uppers.append(float(u[0]))
                h_lowers.append(float(l[0]))
            else:
                v = float(mf(x)[0])
                h_uppers.append(v)
                h_lowers.append(v)
        if and_method == "min":
            return min(h_uppers) * rule.weight, min(h_lowers) * rule.weight  # interval AND (min): (min(μ̄), min(μ))
        hu = float(np.prod(h_uppers)) * rule.weight   # interval product: ∏ μ̄ᵢ
        hl = float(np.prod(h_lowers)) * rule.weight   # interval product: ∏ μᵢ
        return hu, hl

    def _km_reduce(self, universe, upper, lower, side="left"):
        n = len(universe)
        switch = n // 3 if side == "left" else 2 * n // 3
        mf = (np.concatenate([lower[:switch], upper[switch:]]) if side == "left"
              else np.concatenate([upper[:switch], lower[switch:]]))
        denom = np.sum(mf)                              # Σ μ(y)
        if denom == 0:
            return float(np.mean(universe))
        return float(np.sum(universe * mf) / denom)    # KM centroid: y = Σ(u·μ) / Σμ

    def __repr__(self):
        return f"IT2MamdaniSystem('{self.name}', {len(self._rules)} rules)"
