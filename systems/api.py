"""
fuzzylib.systems.api
---------------------
Scikit-style fit() / predict() / score() API mixin.

Adds the following methods to MamdaniSystem and TSKSystem:

    system.fit(X, y,
               param_bounds=None,  # if None, auto-discovers tunable params
               ga_config=None)     # GAConfig or RuleLearnerConfig

    system.predict(X)              # list of outputs
    system.predict_one(x_dict)     # single dict → single float

    system.score(X, y)             # R² for regression

Usage
-----
    sys = MamdaniSystem("fan").add_input(temp).add_output(fan).add_rules(rules)
    sys.fit(X_train, y_train)
    sys.predict([{"temperature": 30}, {"temperature": 80}])
    sys.score(X_test, y_test)
"""

import numpy as np
from typing import Dict, List, Optional, Union
from ..genetic.tuner import GeneticTuner, GAConfig
from ..membership.functions import MembershipFunction


def _auto_discover_bounds(system) -> dict:
    """Automatically discover all tunable float params across all MFs.

    Returns a bounds dict suitable for GeneticTuner.
    Each param gets ±30% of its current value as the tuning range,
    clamped to never go below 0.
    """
    bounds = {}
    all_vars = {}
    if hasattr(system, '_inputs'):
        all_vars.update(system._inputs)
    if hasattr(system, '_outputs'):
        all_vars.update(system._outputs)

    for var_name, var in all_vars.items():
        for term_name, mf in var.terms.items():
            if not isinstance(mf, MembershipFunction):
                continue
            for param_name, value in mf.params.items():
                if not isinstance(value, (int, float)):
                    continue
                v = float(value)
                margin = max(abs(v) * 0.4, 5.0)
                lo = max(0.0, v - margin)
                hi = v + margin
                bounds[(var_name, term_name, param_name)] = (lo, hi)

    return bounds


class FitMixin:
    """Mixin that adds scikit-style fit/predict/score to a fuzzy system."""

    def fit(self,
            X: list,
            y: list,
            output_name: Optional[str] = None,
            param_bounds: Optional[dict] = None,
            ga_config: Optional[GAConfig] = None,
            minimize: bool = True) -> "FitMixin":
        """Tune this system's MF parameters using a genetic algorithm.

        Parameters
        ----------
        X : list of dicts  {variable_name: crisp_value}
        y : list of floats  target output values
        output_name : str
            Which output variable to fit against. Defaults to first output.
        param_bounds : dict, optional
            {(var, term, param): (low, high)} — if None, auto-discovered.
        ga_config : GAConfig, optional
            GA hyperparameters. Defaults to GAConfig().
        minimize : bool
            True = minimise objective (RMSE). Default True.

        Returns
        -------
        self (fluent API)
        """
        if output_name is None:
            output_name = list(self._outputs.keys())[0]

        if param_bounds is None:
            param_bounds = _auto_discover_bounds(self)

        if not param_bounds:
            raise ValueError("No tunable parameters found. "
                             "Provide param_bounds or add MembershipFunctions with float params.")

        cfg = ga_config or GAConfig(verbose=True)
        cfg.minimize = minimize

        def rmse(system, X_, y_):
            preds = []
            for xi in X_:
                try:
                    out = system.compute(xi)
                    preds.append(out.get(output_name, 0.0))
                except Exception:
                    preds.append(0.0)
            return float(np.sqrt(np.mean((np.array(preds) - np.array(y_)) ** 2)))  # RMSE = √(mean((ŷ−y)²))

        tuner = GeneticTuner(self, param_bounds, rmse, config=cfg)
        self._last_ga_result = tuner.fit(X, y)
        return self

    def predict(self, X: list, output_name: Optional[str] = None) -> list:
        """Run inference on a list of input dicts.

        Parameters
        ----------
        X : list of dicts
        output_name : str, optional. Defaults to first output.

        Returns
        -------
        list of floats
        """
        if output_name is None:
            output_name = list(self._outputs.keys())[0]
        results = []
        for xi in X:
            try:
                out = self.compute(xi)
                results.append(out.get(output_name, 0.0))
            except Exception:
                results.append(0.0)
        return results

    def predict_one(self, x: dict, output_name: Optional[str] = None) -> float:
        """Convenience wrapper: predict a single sample."""
        return self.predict([x], output_name)[0]

    def score(self, X: list, y: list, output_name: Optional[str] = None) -> float:
        """R² score on a dataset.

        R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²

        Returns
        -------
        float : R² ∈ (−∞, 1]. 1.0 = perfect, 0 = predicts mean, <0 = worse than mean.
        """
        preds = np.array(self.predict(X, output_name))
        targets = np.array(y)
        ss_res = np.sum((targets - preds) ** 2)             # SS_res = Σ(yᵢ − ŷᵢ)²
        ss_tot = np.sum((targets - targets.mean()) ** 2)    # SS_tot = Σ(yᵢ − ȳ)²
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return float(1.0 - ss_res / ss_tot)                 # R² = 1 − SS_res / SS_tot

    def rmse(self, X: list, y: list, output_name: Optional[str] = None) -> float:
        """Root Mean Squared Error."""
        preds = np.array(self.predict(X, output_name))
        targets = np.array(y)
        return float(np.sqrt(np.mean((targets - preds) ** 2)))   # RMSE = √(mean((y−ŷ)²))

    def mae(self, X: list, y: list, output_name: Optional[str] = None) -> float:
        """Mean Absolute Error."""
        preds = np.array(self.predict(X, output_name))
        targets = np.array(y)
        return float(np.mean(np.abs(targets - preds)))           # MAE = mean(|y−ŷ|)
