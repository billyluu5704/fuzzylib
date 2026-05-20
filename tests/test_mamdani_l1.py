"""
Tests for Type 1 Mamdani Fuzzy Rule-Based System (Level 1).

System under test:  fan_controller
  Input  : temperature [0, 100]  trimf terms: cold | warm | hot
  Output : fan_speed   [0, 100]  trimf terms: slow | medium | fast
  Rules  : cold→slow  |  warm→medium  |  hot→fast

Centroid reference values (exact triangular MF centroids):
  trimf(0,  0,  50)  → centroid = 50/3  ≈ 16.67
  trimf(0, 50, 100)  → centroid = 150/3 = 50.00
  trimf(50,100,100)  → centroid = 250/3 ≈ 83.33
"""
import pytest
import numpy as np

from fuzzylib import (
    LinguisticVariable,
    MembershipFunction,
    Clause,
    Antecedent,
    Consequent,
    FuzzyRule,
    MamdaniSystem,
    trimf,
    gaussmf,
)


# ── 1. Construction ────────────────────────────────────────────────────────


class TestMamdaniConstruction:

    def test_system_name(self, mamdani_system):
        assert mamdani_system.name == "fan_controller"

    def test_input_registered(self, mamdani_system):
        assert "temperature" in mamdani_system._inputs

    def test_output_registered(self, mamdani_system):
        assert "fan_speed" in mamdani_system._outputs

    def test_rule_count(self, mamdani_system):
        assert len(mamdani_system._rules) == 3

    def test_repr_contains_name_and_rule_count(self, mamdani_system):
        r = repr(mamdani_system)
        assert "fan_controller" in r
        assert "3 rules" in r

    def test_fluent_api_returns_self(self, temperature, fan_speed, mamdani_rules):
        sys = MamdaniSystem("fluent_test")
        assert sys.add_input(temperature) is sys
        assert sys.add_output(fan_speed) is sys
        assert sys.add_rules(mamdani_rules) is sys

    def test_add_rule_singular(self, temperature, fan_speed):
        rule = FuzzyRule(
            Antecedent([Clause(temperature, "warm")]),
            Consequent(fan_speed, "medium"),
        )
        sys = MamdaniSystem("singular_test")
        sys.add_input(temperature).add_output(fan_speed)
        assert sys.add_rule(rule) is sys
        assert len(sys._rules) == 1

    def test_set_rules_replaces_existing(self, mamdani_system, temperature, fan_speed):
        new_rule = FuzzyRule(
            Antecedent([Clause(temperature, "hot")]),
            Consequent(fan_speed, "fast"),
        )
        mamdani_system.set_rules([new_rule])
        assert len(mamdani_system._rules) == 1

    def test_invalid_universe_raises(self):
        with pytest.raises(ValueError):
            LinguisticVariable("bad", universe=(100, 0))

    def test_invalid_term_raises_on_clause(self, temperature, fan_speed):
        with pytest.raises(KeyError):
            Clause(temperature, "nonexistent_term")


# ── 2. Inference — exact known values ─────────────────────────────────────


class TestMamdaniInferenceExact:

    def test_output_at_fully_cold_input(self, mamdani_system):
        """temp=0 → only cold→slow fires (h=1).  Centroid of slow ≈ 16.67."""
        result = mamdani_system.compute({"temperature": 0.0})
        assert "fan_speed" in result
        assert 10.0 < result["fan_speed"] < 25.0

    def test_output_at_fully_hot_input(self, mamdani_system):
        """temp=100 → only hot→fast fires (h=1).  Centroid of fast ≈ 83.33."""
        result = mamdani_system.compute({"temperature": 100.0})
        assert 75.0 < result["fan_speed"] < 92.0

    def test_output_at_peak_warm_input(self, mamdani_system):
        """temp=50 → only warm→medium fires (h=1).  Centroid of medium = 50.0."""
        result = mamdani_system.compute({"temperature": 50.0})
        assert abs(result["fan_speed"] - 50.0) < 1.5

    def test_output_strictly_lower_at_cold_than_at_hot(self, mamdani_system):
        cold_out = mamdani_system.compute({"temperature": 0.0})["fan_speed"]
        hot_out  = mamdani_system.compute({"temperature": 100.0})["fan_speed"]
        assert cold_out < hot_out

    def test_output_in_universe_bounds_for_all_temperatures(self, mamdani_system):
        for t in [0, 10, 25, 40, 50, 60, 75, 90, 100]:
            out = mamdani_system.compute({"temperature": float(t)})["fan_speed"]
            assert 0.0 <= out <= 100.0, f"Out of bounds at temp={t}: {out}"

    def test_monotonic_response(self, mamdani_system):
        """Fan speed must increase (or stay flat) as temperature increases."""
        temps = [0, 10, 25, 40, 50, 60, 75, 90, 100]
        outputs = [
            mamdani_system.compute({"temperature": float(t)})["fan_speed"]
            for t in temps
        ]
        for i in range(len(outputs) - 1):
            assert outputs[i] <= outputs[i + 1] + 1.0, (
                f"Non-monotonic between temp={temps[i]} ({outputs[i]:.2f}) "
                f"and temp={temps[i+1]} ({outputs[i+1]:.2f})"
            )


# ── 3. AND methods ─────────────────────────────────────────────────────────


class TestAndMethods:

    @pytest.mark.parametrize("and_method", ["min", "product", "lukasiewicz"])
    def test_and_method_returns_valid_output(self, mamdani_system, and_method):
        result = mamdani_system.compute({"temperature": 30.0}, and_method=and_method)
        assert 0.0 <= result["fan_speed"] <= 100.0

    def test_two_clause_and_with_min_vs_product(self, temperature, humidity, fan_speed):
        """With 2-clause AND rule at partial firing, min ≠ product."""
        rule = FuzzyRule(
            Antecedent([Clause(temperature, "warm"), Clause(humidity, "humid")]),
            Consequent(fan_speed, "fast"),
        )
        sys = MamdaniSystem("and_test")
        sys.add_input(temperature).add_input(humidity).add_output(fan_speed).add_rule(rule)

        # temp=40 → warm ≈ 0.8;  humidity=70 → humid = (70-40)/(100-40) = 0.5
        out_min  = sys.compute({"temperature": 40.0, "humidity": 70.0}, and_method="min")
        out_prod = sys.compute({"temperature": 40.0, "humidity": 70.0}, and_method="product")
        assert 0.0 <= out_min["fan_speed"]  <= 100.0
        assert 0.0 <= out_prod["fan_speed"] <= 100.0
        # min(0.8, 0.5) = 0.5  but  product(0.8, 0.5) = 0.4  →  different firing strengths
        assert out_min["fan_speed"] >= out_prod["fan_speed"] - 1.0


# ── 4. Implication methods ─────────────────────────────────────────────────


class TestImplicationMethods:

    @pytest.mark.parametrize("implication", ["min", "product"])
    def test_implication_returns_valid_output(self, mamdani_system, implication):
        result = mamdani_system.compute({"temperature": 30.0}, implication=implication)
        assert 0.0 <= result["fan_speed"] <= 100.0

    def test_unknown_implication_raises(self, mamdani_system):
        with pytest.raises(ValueError):
            mamdani_system.compute({"temperature": 50.0}, implication="bogus")

    def test_min_vs_product_implication_both_valid(self, mamdani_system):
        out_min  = mamdani_system.compute({"temperature": 25.0}, implication="min")
        out_prod = mamdani_system.compute({"temperature": 25.0}, implication="product")
        assert 0.0 <= out_min["fan_speed"]  <= 100.0
        assert 0.0 <= out_prod["fan_speed"] <= 100.0


# ── 5. Aggregation methods ─────────────────────────────────────────────────


class TestAggregationMethods:

    @pytest.mark.parametrize("agg", ["max", "probsum", "lukasiewicz"])
    def test_aggregation_returns_valid_output(self, mamdani_system, agg):
        result = mamdani_system.compute({"temperature": 25.0}, aggregation=agg)
        assert 0.0 <= result["fan_speed"] <= 100.0


# ── 6. Defuzzification methods ─────────────────────────────────────────────


class TestDefuzzMethods:

    @pytest.mark.parametrize("defuzz", ["centroid", "bisector", "mom", "lom", "som"])
    def test_defuzz_returns_valid_output(self, mamdani_system, defuzz):
        result = mamdani_system.compute({"temperature": 50.0}, defuzz_method=defuzz)
        assert 0.0 <= result["fan_speed"] <= 100.0

    def test_centroid_at_peak_warm_is_50(self, mamdani_system):
        result = mamdani_system.compute({"temperature": 50.0}, defuzz_method="centroid")
        assert abs(result["fan_speed"] - 50.0) < 1.5

    def test_mom_at_peak_warm_near_50(self, mamdani_system):
        """MOM of trimf(0,50,100) fired at h=1 should be 50."""
        result = mamdani_system.compute({"temperature": 50.0}, defuzz_method="mom")
        assert abs(result["fan_speed"] - 50.0) < 2.0

    def test_unknown_defuzz_raises(self, mamdani_system):
        with pytest.raises(ValueError, match="Unknown defuzz"):
            mamdani_system.compute({"temperature": 50.0}, defuzz_method="garbage")


# ── 7. FATI vs FITA modes ──────────────────────────────────────────────────


class TestModes:

    def test_mode_a_fati_returns_valid_output(self, mamdani_system):
        result = mamdani_system.compute({"temperature": 50.0}, mode="A")
        assert 0.0 <= result["fan_speed"] <= 100.0

    def test_mode_b_fita_returns_valid_output(self, mamdani_system):
        result = mamdani_system.compute({"temperature": 50.0}, mode="B")
        assert 0.0 <= result["fan_speed"] <= 100.0

    def test_fati_and_fita_agree_when_single_rule_fires_fully(self, mamdani_system):
        """At temp=50 only warm→medium fires at h=1; both modes should give ≈50."""
        out_a = mamdani_system.compute({"temperature": 50.0}, mode="A")["fan_speed"]
        out_b = mamdani_system.compute({"temperature": 50.0}, mode="B")["fan_speed"]
        assert abs(out_a - out_b) < 5.0

    def test_fati_and_fita_both_monotonic(self, mamdani_system):
        """Both modes must produce increasing output as temperature increases."""
        temps = [0, 25, 50, 75, 100]
        for mode in ("A", "B"):
            outputs = [
                mamdani_system.compute({"temperature": float(t)}, mode=mode)["fan_speed"]
                for t in temps
            ]
            for i in range(len(outputs) - 1):
                assert outputs[i] <= outputs[i + 1] + 2.0

    def test_invalid_mode_raises(self, mamdani_system):
        with pytest.raises(ValueError, match="mode must be"):
            mamdani_system.compute({"temperature": 50.0}, mode="Z")


# ── 8. Rule activations ────────────────────────────────────────────────────


class TestRuleActivations:

    def _strengths(self, mamdani_system, temp):
        acts = mamdani_system.get_rule_activations({"temperature": temp})
        return {a["label"]: a["firing_strength"] for a in acts}

    def test_only_cold_fires_at_zero(self, mamdani_system):
        s = self._strengths(mamdani_system, 0.0)
        assert abs(s["R1"] - 1.0) < 1e-9  # cold fully active
        assert abs(s["R2"] - 0.0) < 1e-9  # warm inactive
        assert abs(s["R3"] - 0.0) < 1e-9  # hot inactive

    def test_equal_cold_warm_at_temp_25(self, mamdani_system):
        """cold(25) = 0.5,  warm(25) = 0.5,  hot(25) = 0."""
        s = self._strengths(mamdani_system, 25.0)
        assert abs(s["R1"] - 0.5) < 1e-9
        assert abs(s["R2"] - 0.5) < 1e-9
        assert abs(s["R3"] - 0.0) < 1e-9

    def test_only_warm_fires_at_temp_50(self, mamdani_system):
        s = self._strengths(mamdani_system, 50.0)
        assert abs(s["R1"] - 0.0) < 1e-9
        assert abs(s["R2"] - 1.0) < 1e-9
        assert abs(s["R3"] - 0.0) < 1e-9

    def test_equal_warm_hot_at_temp_75(self, mamdani_system):
        """warm(75) = 0.5,  hot(75) = 0.5."""
        s = self._strengths(mamdani_system, 75.0)
        assert abs(s["R2"] - 0.5) < 1e-9
        assert abs(s["R3"] - 0.5) < 1e-9

    def test_only_hot_fires_at_100(self, mamdani_system):
        s = self._strengths(mamdani_system, 100.0)
        assert abs(s["R1"] - 0.0) < 1e-9
        assert abs(s["R2"] - 0.0) < 1e-9
        assert abs(s["R3"] - 1.0) < 1e-9

    def test_activation_dict_has_expected_keys(self, mamdani_system):
        acts = mamdani_system.get_rule_activations({"temperature": 50.0})
        for a in acts:
            assert "label" in a
            assert "firing_strength" in a
            assert "rule" in a

    def test_firing_strengths_in_unit_interval(self, mamdani_system):
        for t in [0, 25, 50, 75, 100]:
            for a in mamdani_system.get_rule_activations({"temperature": float(t)}):
                assert 0.0 <= a["firing_strength"] <= 1.0 + 1e-9


# ── 9. Error handling ──────────────────────────────────────────────────────


class TestErrorHandling:

    def test_missing_input_raises_key_error(self, mamdani_system):
        with pytest.raises(KeyError, match="temperature"):
            mamdani_system.compute({"humidity": 60.0})

    def test_missing_input_in_get_rule_activations_raises(self, mamdani_system):
        with pytest.raises(KeyError):
            mamdani_system.get_rule_activations({"humidity": 60.0})

    def test_unknown_and_method_raises(self, mamdani_system):
        with pytest.raises((ValueError, KeyError)):
            mamdani_system.compute({"temperature": 50.0}, and_method="invalid")


# ── 10. Advanced antecedent forms ──────────────────────────────────────────


class TestAdvancedAntecedents:

    def test_negated_clause_zero_at_peak(self, temperature, fan_speed):
        """NOT cold at temp=0: 1-cold(0) = 1-1 = 0 → rule does not fire."""
        rule = FuzzyRule(
            Antecedent([Clause(temperature, "cold", negated=True)]),
            Consequent(fan_speed, "fast"),
        )
        sys = MamdaniSystem("neg_test")
        sys.add_input(temperature).add_output(fan_speed).add_rule(rule)
        result = sys.compute({"temperature": 0.0})
        # No rule fires → returns mean of universe (50.0)
        assert abs(result["fan_speed"] - 50.0) < 2.0

    def test_negated_clause_fires_fully_at_opposite(self, temperature, fan_speed):
        """NOT cold at temp=100: 1-cold(100) = 1-0 = 1 → fires fully → fast ≈ 83."""
        rule = FuzzyRule(
            Antecedent([Clause(temperature, "cold", negated=True)]),
            Consequent(fan_speed, "fast"),
        )
        sys = MamdaniSystem("neg_full_test")
        sys.add_input(temperature).add_output(fan_speed).add_rule(rule)
        result = sys.compute({"temperature": 100.0})
        assert result["fan_speed"] > 60.0

    def test_or_antecedent_fires_at_cold_extreme(self, temperature, fan_speed):
        """IF cold OR hot THEN fast: at temp=0, cold=1 → OR=max(1,0)=1 → fast ≈ 83."""
        rule = FuzzyRule(
            Antecedent(
                [Clause(temperature, "cold"), Clause(temperature, "hot")],
                operator="or",
            ),
            Consequent(fan_speed, "fast"),
        )
        sys = MamdaniSystem("or_test")
        sys.add_input(temperature).add_output(fan_speed).add_rule(rule)
        result = sys.compute({"temperature": 0.0})
        assert result["fan_speed"] > 60.0

    def test_rule_weight_halves_firing_strength(self, temperature, fan_speed):
        """Rule weight=0.5 → firing_strength is half of weight=1.0."""
        r_full = FuzzyRule(
            Antecedent([Clause(temperature, "hot")]),
            Consequent(fan_speed, "fast"),
            weight=1.0,
        )
        r_half = FuzzyRule(
            Antecedent([Clause(temperature, "hot")]),
            Consequent(fan_speed, "fast"),
            weight=0.5,
        )
        h_full = r_full.firing_strength({"temperature": 100.0})
        h_half = r_half.firing_strength({"temperature": 100.0})
        assert abs(h_full - 1.0) < 1e-9
        assert abs(h_half - 0.5) < 1e-9

    def test_two_input_and_rule_fires_when_both_active(self, temperature, humidity, fan_speed):
        """cold AND dry → slow: at (temp=0, humidity=0) both are 1.0 → rule fires fully."""
        rule = FuzzyRule(
            Antecedent([Clause(temperature, "cold"), Clause(humidity, "dry")]),
            Consequent(fan_speed, "slow"),
        )
        sys = MamdaniSystem("two_input_test")
        sys.add_input(temperature).add_input(humidity).add_output(fan_speed).add_rule(rule)
        result = sys.compute({"temperature": 0.0, "humidity": 0.0})
        # Both at peak → rule fires fully → fan is slow → centroid ≈ 16.67
        assert result["fan_speed"] < 25.0

    def test_antecedent_invalid_operator_raises(self, temperature):
        with pytest.raises(ValueError):
            Antecedent([Clause(temperature, "cold")], operator="xor")


# ── 11. Summary ────────────────────────────────────────────────────────────


class TestSummary:

    def test_summary_contains_system_name(self, mamdani_system):
        assert "fan_controller" in mamdani_system.summary()

    def test_summary_contains_input_name(self, mamdani_system):
        assert "temperature" in mamdani_system.summary()

    def test_summary_contains_output_name(self, mamdani_system):
        assert "fan_speed" in mamdani_system.summary()

    def test_summary_contains_rule_labels(self, mamdani_system):
        s = mamdani_system.summary()
        assert "R1" in s
        assert "R2" in s
        assert "R3" in s


# ── 12. Scikit-style API ───────────────────────────────────────────────────


class TestScikitAPI:

    def test_predict_returns_list(self, mamdani_system):
        X = [{"temperature": float(t)} for t in [0, 25, 50, 75, 100]]
        preds = mamdani_system.predict(X)
        assert isinstance(preds, list)
        assert len(preds) == 5

    def test_predict_values_in_universe(self, mamdani_system):
        X = [{"temperature": float(t)} for t in range(0, 101, 10)]
        for p in mamdani_system.predict(X):
            assert 0.0 <= p <= 100.0

    def test_predict_one_returns_float(self, mamdani_system):
        result = mamdani_system.predict_one({"temperature": 50.0})
        assert isinstance(result, float)
        assert 0.0 <= result <= 100.0

    def test_score_returns_float(self, mamdani_system):
        X = [{"temperature": float(t)} for t in [0, 25, 50, 75, 100]]
        y = [16.7, 35.0, 50.0, 65.0, 83.3]
        r2 = mamdani_system.score(X, y)
        assert isinstance(r2, float)

    def test_rmse_is_nonnegative(self, mamdani_system):
        X = [{"temperature": float(t)} for t in [0, 50, 100]]
        y = [20.0, 50.0, 80.0]
        assert mamdani_system.rmse(X, y) >= 0.0

    def test_mae_is_nonnegative(self, mamdani_system):
        X = [{"temperature": float(t)} for t in [0, 50, 100]]
        y = [20.0, 50.0, 80.0]
        assert mamdani_system.mae(X, y) >= 0.0
