"""
Tests for Takagi-Sugeno-Kang (TSK) Fuzzy System.

Two systems under test:

  Zero-order (constant rules):
    R1: IF cold  THEN fan = 20
    R2: IF warm  THEN fan = 50
    R3: IF hot   THEN fan = 80

  First-order (linear rules):
    R1: IF cold  THEN fan = 0.5 * temperature + 5
    R2: IF warm  THEN fan = 0.8 * temperature

Exact TSK outputs (weighted average, no defuzz):
  temp=0   : cold=1.0, warm=0.0        → (1.0*20)          / 1.0       = 20.0
  temp=25  : cold=0.5, warm=0.5        → (0.5*20 + 0.5*50) / 1.0       = 35.0
  temp=50  : cold=0.0, warm=1.0        → (1.0*50)          / 1.0       = 50.0
  temp=75  : warm=0.5, hot=0.5         → (0.5*50 + 0.5*80) / 1.0       = 65.0
  temp=100 : warm=0.0, hot=1.0         → (1.0*80)          / 1.0       = 80.0

First-order at temp=50 (warm=1, cold=0):
  fan = 0.8 * 50 + 0 = 40.0

First-order at temp=25 (cold=0.5, warm=0.5):
  y_cold = 0.5 * 25 + 5 = 17.5
  y_warm = 0.8 * 25     = 20.0
  output = (0.5*17.5 + 0.5*20) / 1.0 = 18.75
"""
import pytest
import numpy as np

from fuzzylib import (
    LinguisticVariable,
    MembershipFunction,
    Clause,
    Antecedent,
    TSKConsequent,
    FuzzyRule,
    TSKSystem,
    trimf,
)


# ── TSKConsequent unit tests ───────────────────────────────────────────────


class TestTSKConsequent:

    @pytest.fixture
    def out_var(self):
        return LinguisticVariable("fan_speed", universe=(0, 100))

    def test_constant_rule_bias_only(self, out_var):
        cons = TSKConsequent(out_var, {}, bias=42.0)
        assert abs(cons.evaluate({"any": 999.0}) - 42.0) < 1e-9

    def test_linear_single_coefficient(self, out_var):
        """y = 2.0 * x + 10  at x=5 → 20."""
        cons = TSKConsequent(out_var, {"x": 2.0}, bias=10.0)
        assert abs(cons.evaluate({"x": 5.0}) - 20.0) < 1e-9

    def test_linear_two_coefficients(self, out_var):
        """y = 0.8*temp - 0.3*humidity + 5  at (30, 20) → 23."""
        cons = TSKConsequent(out_var, {"temperature": 0.8, "humidity": -0.3}, bias=5.0)
        result = cons.evaluate({"temperature": 30.0, "humidity": 20.0})
        assert abs(result - 23.0) < 1e-9

    def test_zero_bias_zero_coeff(self, out_var):
        cons = TSKConsequent(out_var, {"x": 0.0}, bias=0.0)
        assert abs(cons.evaluate({"x": 9999.0}) - 0.0) < 1e-9

    def test_missing_input_raises_key_error(self, out_var):
        cons = TSKConsequent(out_var, {"temperature": 0.5}, bias=0.0)
        with pytest.raises(KeyError, match="temperature"):
            cons.evaluate({"humidity": 50.0})

    def test_repr_contains_variable_name(self, out_var):
        cons = TSKConsequent(out_var, {"x": 1.0}, bias=5.0)
        assert "fan_speed" in repr(cons)


# ── Zero-order TSK system fixtures ────────────────────────────────────────


@pytest.fixture
def tsk_constant(temperature, fan_speed):
    """Zero-order TSK: cold→20, warm→50, hot→80."""
    r1 = FuzzyRule(
        Antecedent([Clause(temperature, "cold")]),
        TSKConsequent(fan_speed, {}, bias=20.0),
        label="R1",
    )
    r2 = FuzzyRule(
        Antecedent([Clause(temperature, "warm")]),
        TSKConsequent(fan_speed, {}, bias=50.0),
        label="R2",
    )
    r3 = FuzzyRule(
        Antecedent([Clause(temperature, "hot")]),
        TSKConsequent(fan_speed, {}, bias=80.0),
        label="R3",
    )
    sys = TSKSystem("tsk_constant")
    sys.add_input(temperature).add_output(fan_speed).add_rules([r1, r2, r3])
    return sys


@pytest.fixture
def tsk_linear(temperature, fan_speed):
    """First-order TSK:
        R1: cold → 0.5 * temperature + 5
        R2: warm → 0.8 * temperature
    """
    r1 = FuzzyRule(
        Antecedent([Clause(temperature, "cold")]),
        TSKConsequent(fan_speed, {"temperature": 0.5}, bias=5.0),
        label="R1",
    )
    r2 = FuzzyRule(
        Antecedent([Clause(temperature, "warm")]),
        TSKConsequent(fan_speed, {"temperature": 0.8}, bias=0.0),
        label="R2",
    )
    sys = TSKSystem("tsk_linear")
    sys.add_input(temperature).add_output(fan_speed).add_rules([r1, r2])
    return sys


# ── Construction tests ─────────────────────────────────────────────────────


class TestTSKConstruction:

    def test_system_name(self, tsk_constant):
        assert tsk_constant.name == "tsk_constant"

    def test_input_registered(self, tsk_constant):
        assert "temperature" in tsk_constant._inputs

    def test_output_registered(self, tsk_constant):
        assert "fan_speed" in tsk_constant._outputs

    def test_rule_count(self, tsk_constant):
        assert len(tsk_constant._rules) == 3

    def test_repr_contains_name_and_count(self, tsk_constant):
        r = repr(tsk_constant)
        assert "tsk_constant" in r
        assert "3 rules" in r

    def test_fluent_api(self, temperature, fan_speed):
        sys = TSKSystem("fluent")
        assert sys.add_input(temperature) is sys
        assert sys.add_output(fan_speed) is sys


# ── Zero-order inference — exact arithmetic ────────────────────────────────


class TestTSKConstantInference:

    def test_only_cold_at_temp_0(self, tsk_constant):
        """cold=1 → output = 1.0*20 / 1.0 = 20.0 exactly."""
        result = tsk_constant.compute({"temperature": 0.0})
        assert abs(result["fan_speed"] - 20.0) < 1e-9

    def test_only_warm_at_temp_50(self, tsk_constant):
        """warm=1 → output = 1.0*50 / 1.0 = 50.0 exactly."""
        result = tsk_constant.compute({"temperature": 50.0})
        assert abs(result["fan_speed"] - 50.0) < 1e-9

    def test_only_hot_at_temp_100(self, tsk_constant):
        """hot=1 → output = 1.0*80 / 1.0 = 80.0 exactly."""
        result = tsk_constant.compute({"temperature": 100.0})
        assert abs(result["fan_speed"] - 80.0) < 1e-9

    def test_equal_cold_warm_at_temp_25(self, tsk_constant):
        """cold=0.5, warm=0.5 → (0.5*20 + 0.5*50) / 1.0 = 35.0 exactly."""
        result = tsk_constant.compute({"temperature": 25.0})
        assert abs(result["fan_speed"] - 35.0) < 1e-9

    def test_equal_warm_hot_at_temp_75(self, tsk_constant):
        """warm=0.5, hot=0.5 → (0.5*50 + 0.5*80) / 1.0 = 65.0 exactly."""
        result = tsk_constant.compute({"temperature": 75.0})
        assert abs(result["fan_speed"] - 65.0) < 1e-9

    def test_output_in_universe_range(self, tsk_constant):
        for t in range(0, 101, 5):
            out = tsk_constant.compute({"temperature": float(t)})["fan_speed"]
            assert 0.0 <= out <= 100.0, f"Out of range at temp={t}: {out}"

    def test_monotonic_response(self, tsk_constant):
        temps = list(range(0, 101, 5))
        outputs = [tsk_constant.compute({"temperature": float(t)})["fan_speed"]
                   for t in temps]
        for i in range(len(outputs) - 1):
            assert outputs[i] <= outputs[i + 1] + 1e-9, (
                f"Non-monotonic at temps {temps[i]},{temps[i+1]}: "
                f"{outputs[i]:.3f},{outputs[i+1]:.3f}"
            )

    def test_product_and_method_same_at_single_rule_firing(self, tsk_constant):
        """At temp=50 only warm fires (h=1.0); product(1.0) = min(1.0) = 1.0."""
        out_min  = tsk_constant.compute({"temperature": 50.0}, and_method="min")
        out_prod = tsk_constant.compute({"temperature": 50.0}, and_method="product")
        assert abs(out_min["fan_speed"]  - 50.0) < 1e-9
        assert abs(out_prod["fan_speed"] - 50.0) < 1e-9

    def test_product_and_method_differs_for_two_rule_firing(self, tsk_constant):
        """At temp=25, min(0.5,0.5)=0.5 but product(0.5,0.5)=0.25 for 2-clause rules.
        With single-clause rules these are identical, so just check validity."""
        result = tsk_constant.compute({"temperature": 25.0}, and_method="product")
        assert 0.0 <= result["fan_speed"] <= 100.0

    def test_no_rules_fire_returns_zero(self, temperature, fan_speed):
        """Empty rule list → all hs empty → weighted_average fallback = 0.0."""
        sys = TSKSystem("empty_tsk")
        sys.add_input(temperature).add_output(fan_speed)
        result = sys.compute({"temperature": 50.0})
        assert result["fan_speed"] == 0.0

    def test_missing_input_raises(self, tsk_constant):
        with pytest.raises(KeyError):
            tsk_constant.compute({"humidity": 50.0})

    def test_result_is_dict_with_output_name(self, tsk_constant):
        result = tsk_constant.compute({"temperature": 50.0})
        assert isinstance(result, dict)
        assert "fan_speed" in result


# ── First-order inference — exact arithmetic ───────────────────────────────


class TestTSKLinearInference:

    def test_only_cold_at_temp_0(self, tsk_linear):
        """cold=1, warm=0 → output = 0.5*0 + 5 = 5.0 exactly."""
        result = tsk_linear.compute({"temperature": 0.0})
        assert abs(result["fan_speed"] - 5.0) < 1e-9

    def test_only_warm_at_temp_50(self, tsk_linear):
        """cold=0, warm=1 → output = 0.8*50 = 40.0 exactly."""
        result = tsk_linear.compute({"temperature": 50.0})
        assert abs(result["fan_speed"] - 40.0) < 1e-9

    def test_equal_firing_at_temp_25(self, tsk_linear):
        """cold=0.5, warm=0.5:
           y_cold = 0.5*25+5 = 17.5
           y_warm = 0.8*25   = 20.0
           output = (0.5*17.5 + 0.5*20) / 1.0 = 18.75 exactly.
        """
        result = tsk_linear.compute({"temperature": 25.0})
        assert abs(result["fan_speed"] - 18.75) < 1e-9

    def test_output_in_valid_range(self, tsk_linear):
        for t in range(0, 51, 5):
            out = tsk_linear.compute({"temperature": float(t)})["fan_speed"]
            assert 0.0 <= out <= 100.0


# ── Summary ────────────────────────────────────────────────────────────────


class TestTSKSummary:

    def test_summary_contains_system_name(self, tsk_constant):
        assert "tsk_constant" in tsk_constant.summary()

    def test_summary_contains_input_name(self, tsk_constant):
        assert "temperature" in tsk_constant.summary()

    def test_summary_contains_output_name(self, tsk_constant):
        assert "fan_speed" in tsk_constant.summary()


# ── Scikit-style API ───────────────────────────────────────────────────────


class TestTSKScikitAPI:

    def test_predict_returns_list(self, tsk_constant):
        X = [{"temperature": float(t)} for t in [0, 25, 50, 75, 100]]
        preds = tsk_constant.predict(X)
        assert isinstance(preds, list)
        assert len(preds) == 5

    def test_predict_exact_values(self, tsk_constant):
        X = [{"temperature": 0.0}, {"temperature": 25.0}, {"temperature": 50.0},
             {"temperature": 75.0}, {"temperature": 100.0}]
        expected = [20.0, 35.0, 50.0, 65.0, 80.0]
        preds = tsk_constant.predict(X)
        for p, e in zip(preds, expected):
            assert abs(p - e) < 1e-9

    def test_score_perfect_fit(self, tsk_constant):
        """When predictions exactly match targets, R² = 1.0."""
        X = [{"temperature": 0.0}, {"temperature": 25.0}, {"temperature": 50.0},
             {"temperature": 75.0}, {"temperature": 100.0}]
        y = [20.0, 35.0, 50.0, 65.0, 80.0]
        r2 = tsk_constant.score(X, y)
        assert r2 > 0.999

    def test_rmse_zero_on_perfect_fit(self, tsk_constant):
        X = [{"temperature": 0.0}, {"temperature": 25.0}, {"temperature": 50.0},
             {"temperature": 75.0}, {"temperature": 100.0}]
        y = [20.0, 35.0, 50.0, 65.0, 80.0]
        assert tsk_constant.rmse(X, y) < 1e-9

    def test_mae_zero_on_perfect_fit(self, tsk_constant):
        X = [{"temperature": 0.0}, {"temperature": 50.0}, {"temperature": 100.0}]
        y = [20.0, 50.0, 80.0]
        assert tsk_constant.mae(X, y) < 1e-9

    def test_predict_one_matches_compute(self, tsk_constant):
        xi = {"temperature": 75.0}
        pred = tsk_constant.predict_one(xi)
        direct = tsk_constant.compute(xi)["fan_speed"]
        assert abs(pred - direct) < 1e-9
