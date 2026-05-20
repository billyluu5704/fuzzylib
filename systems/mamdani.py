"""
fuzzylib.systems.mamdani
-------------------------
Mamdani Fuzzy Rule-Based System (FRBS).

Supports:
  - Multiple input and output variables
  - Any t-norm for AND, any t-conorm for aggregation
  - Min (clipping) or product (scaling) implication
  - Centroid, bisector, MOM, LOM, SOM defuzzification
  - Mode A-FATI  (aggregate first, then defuzzify)
  - Mode B-FITA  (defuzzify each rule, then weighted average)
  - fit() / predict() / score() scikit-style API
"""

import numpy as np
from typing import Dict, List, Optional
from ..core import LinguisticVariable, FuzzyRule, Consequent
from ..operators.core import implicate, aggregate_rules, weighted_average, DEFUZZ_METHODS
from .api import FitMixin


class MamdaniSystem(FitMixin):
    """Mamdani Fuzzy Rule-Based System.

    Parameters
    ----------
    name : str

    Example
    -------
    >>> sys = MamdaniSystem("fan_controller")
    >>> sys.add_input(temperature).add_input(humidity)
    >>> sys.add_output(fan_speed)
    >>> sys.add_rules(rules)
    >>> sys.compute({"temperature": 75, "humidity": 60})
    {"fan_speed": 72.4}

    Scikit-style
    ------------
    >>> sys.fit(X_train, y_train)
    >>> sys.predict([{"temperature": 30}, {"temperature": 80}])
    >>> sys.score(X_test, y_test)
    """

    def __init__(self, name: str = "MamdaniSystem"):
        self.name = name
        self._inputs:  Dict[str, LinguisticVariable] = {}
        self._outputs: Dict[str, LinguisticVariable] = {}
        self._rules:   List[FuzzyRule] = []
        self._last_ga_result = None

    # ── Construction API ──────────────────────────────────

    def add_input(self, variable: LinguisticVariable) -> "MamdaniSystem":
        self._inputs[variable.name] = variable
        return self

    def add_output(self, variable: LinguisticVariable) -> "MamdaniSystem":
        self._outputs[variable.name] = variable
        return self

    def add_rule(self, rule: FuzzyRule) -> "MamdaniSystem":
        self._rules.append(rule)
        return self

    def add_rules(self, rules: List[FuzzyRule]) -> "MamdaniSystem":
        self._rules.extend(rules)
        return self

    def set_rules(self, rules: List[FuzzyRule]) -> "MamdaniSystem":
        """Replace all rules (used by rule learner)."""
        self._rules = list(rules)
        return self

    # ── Inference ────────────────────────────────────────

    def compute(self,
                inputs: Dict[str, float],
                and_method: str = "min",
                implication: str = "min",
                aggregation: str = "max",
                defuzz_method: str = "centroid",
                mode: str = "A") -> Dict[str, float]:
        """Run Mamdani inference.

        Parameters
        ----------
        inputs : dict   {variable_name: crisp_value}
        and_method : str    't-norm for AND: min, product, lukasiewicz'
        implication : str   'min (clipping) or product (Larsen)'
        aggregation : str   't-conorm: max, probsum, lukasiewicz'
        defuzz_method : str 'centroid, bisector, mom, lom, som'
        mode : str          'A' = FATI,  'B' = FITA

        Returns
        -------
        dict : {output_variable_name: crisp_value}
        """
        self._validate_inputs(inputs)
        if mode == "A":
            return self._compute_fati(inputs, and_method, implication, aggregation, defuzz_method)
        elif mode == "B":
            return self._compute_fita(inputs, and_method, defuzz_method)
        else:
            raise ValueError(f"mode must be 'A' or 'B', got '{mode}'.")

    def _compute_fati(self, inputs, and_method, implication, aggregation, defuzz_method):
        results = {}
        for out_name, out_var in self._outputs.items():
            universe = out_var.universe
            implied_sets = []
            for rule in self._rules:
                if not isinstance(rule.consequent, Consequent):
                    continue
                if rule.consequent.variable.name != out_name:
                    continue
                h = rule.firing_strength(inputs, and_method=and_method)  # hᵢ = w · T(μ_A1, ..., μ_An)
                if h <= 0:
                    continue
                raw_mf = rule.consequent.get_mf_values()
                implied = implicate(h, raw_mf, method=implication)       # μ'(y) = min(hᵢ, μ(y)) or hᵢ·μ(y)
                implied_sets.append(implied)
            if not implied_sets:
                results[out_name] = float(np.mean(universe))
                continue
            aggregated = aggregate_rules(implied_sets, method=aggregation)  # Mode A-FATI: aggregate all implied sets via t-conorm
            defuzz_fn = DEFUZZ_METHODS.get(defuzz_method)
            if defuzz_fn is None:
                raise ValueError(f"Unknown defuzz method '{defuzz_method}'. Choose from {list(DEFUZZ_METHODS)}")
            results[out_name] = defuzz_fn(universe, aggregated)
        return results

    def _compute_fita(self, inputs, and_method, defuzz_method):
        results = {}
        for out_name, out_var in self._outputs.items():
            universe = out_var.universe
            defuzz_fn = DEFUZZ_METHODS.get(defuzz_method)
            if defuzz_fn is None:
                raise ValueError(f"Unknown defuzz method '{defuzz_method}'.")
            hs, ys = [], []
            for rule in self._rules:
                if not isinstance(rule.consequent, Consequent):
                    continue
                if rule.consequent.variable.name != out_name:
                    continue
                h = rule.firing_strength(inputs, and_method=and_method)  # hᵢ = w · T(μ_A1, ..., μ_An)
                if h <= 0:
                    continue
                raw_mf = rule.consequent.get_mf_values()
                implied = np.minimum(h, raw_mf)                          # clip consequent MF: μ'(y) = min(hᵢ, μ(y))
                yi = defuzz_fn(universe, implied)                         # defuzzify each rule individually
                hs.append(h)
                ys.append(yi)
            if not hs:
                results[out_name] = float(np.mean(universe))
            else:
                results[out_name] = weighted_average(hs, ys)             # Mode B-FITA: y₀ = Σhᵢ·yᵢ / Σhᵢ
        return results

    # ── Inspection helpers ───────────────────────────────

    def get_rule_activations(self, inputs: Dict[str, float],
                              and_method: str = "min") -> List[dict]:
        self._validate_inputs(inputs)
        return [
            {"label": r.label, "rule": str(r), "firing_strength": r.firing_strength(inputs, and_method)}
            for r in self._rules
        ]

    def _validate_inputs(self, inputs: dict):
        for name in self._inputs:
            if name not in inputs:
                raise KeyError(f"Missing input '{name}'. Required: {list(self._inputs)}")

    def summary(self) -> str:
        lines = [f"MamdaniSystem: '{self.name}'",
                 f"  Inputs  : {list(self._inputs)}",
                 f"  Outputs : {list(self._outputs)}",
                 f"  Rules   : {len(self._rules)}"]
        for i, r in enumerate(self._rules):
            lines.append(f"    [{i+1}] {r}")
        return "\n".join(lines)

    def __repr__(self):
        return f"MamdaniSystem('{self.name}', {len(self._rules)} rules)"
