"""
Tests for Genetic Algorithm components:
  - GeneticTuner       (tunes MF parameters of an existing system)
  - PittsburghRuleLearner  (learns an entire rule base from data)

All GA tests use tiny configs (pop=10, gen=5) so they run fast.
Seed is fixed where reproducibility is expected.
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
    GeneticTuner,
    GAConfig,
    GAResult,
    PittsburghRuleLearner,
    RuleLearnerConfig,
    RuleLearnerResult,
)


# ── Helpers ────────────────────────────────────────────────────────────────


def rmse_objective(system, X, y):
    """Standard RMSE objective used by all GA tests."""
    preds = []
    for xi in X:
        try:
            preds.append(system.compute(xi)["fan_speed"])
        except Exception:
            preds.append(0.0)
    return float(np.sqrt(np.mean((np.array(preds) - np.array(y)) ** 2)))


# ── Shared fixtures ────────────────────────────────────────────────────────


@pytest.fixture
def regression_data():
    """Linear dataset: y = 0.5 * temperature over [0, 100]."""
    temps = list(range(0, 101, 10))
    X = [{"temperature": float(t)} for t in temps]
    y = [t / 2.0 for t in temps]
    return X, y


@pytest.fixture
def tiny_ga_cfg():
    return GAConfig(
        pop_size=10,
        max_generations=5,
        crossover_rate=0.8,
        mutation_rate=0.1,
        elitism=1,
        seed=42,
        verbose=False,
    )


@pytest.fixture
def tunable_system(temperature, fan_speed, mamdani_rules):
    sys = MamdaniSystem("tunable")
    sys.add_input(temperature).add_output(fan_speed).add_rules(mamdani_rules)
    return sys


@pytest.fixture
def two_param_bounds():
    """Tune the peak position of 'warm' (input) and 'medium' (output)."""
    return {
        ("temperature", "warm",   "b"): (30.0, 70.0),
        ("fan_speed",   "medium", "b"): (30.0, 70.0),
    }


# ── GAConfig tests ─────────────────────────────────────────────────────────


class TestGAConfig:

    def test_default_pop_size(self):
        assert GAConfig().pop_size == 50

    def test_default_max_generations(self):
        assert GAConfig().max_generations == 200

    def test_default_crossover_rate(self):
        assert GAConfig().crossover_rate == pytest.approx(0.85)

    def test_default_mutation_rate(self):
        assert GAConfig().mutation_rate == pytest.approx(0.1)

    def test_default_minimize_true(self):
        assert GAConfig().minimize is True

    def test_default_verbose_true(self):
        assert GAConfig().verbose is True

    def test_default_seed_none(self):
        assert GAConfig().seed is None

    def test_custom_overrides(self):
        cfg = GAConfig(pop_size=20, max_generations=50, seed=7, verbose=False,
                       minimize=False)
        assert cfg.pop_size == 20
        assert cfg.max_generations == 50
        assert cfg.seed == 7
        assert cfg.verbose is False
        assert cfg.minimize is False


# ── GAResult tests ─────────────────────────────────────────────────────────


class TestGAResult:

    def _make(self, n=3):
        return GAResult(
            best_chromosome=np.array([1.0, 2.0]),
            best_fitness=0.5,
            history=[1.0, 0.8, 0.5][:n],
            avg_history=[2.0, 1.5, 1.0][:n],
            generations_run=n,
        )

    def test_best_fitness_stored(self):
        assert self._make().best_fitness == 0.5

    def test_generations_run_stored(self):
        assert self._make(3).generations_run == 3

    def test_history_length(self):
        r = self._make(3)
        assert len(r.history) == 3
        assert len(r.avg_history) == 3

    def test_best_chromosome_is_ndarray(self):
        assert isinstance(self._make().best_chromosome, np.ndarray)


# ── GeneticTuner tests ─────────────────────────────────────────────────────


class TestGeneticTuner:

    def test_runs_without_error(self, tunable_system, two_param_bounds,
                                 regression_data, tiny_ga_cfg):
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        assert result is not None

    def test_returns_ga_result_instance(self, tunable_system, two_param_bounds,
                                         regression_data, tiny_ga_cfg):
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        assert isinstance(result, GAResult)

    def test_history_length_equals_max_generations(self, tunable_system, two_param_bounds,
                                                     regression_data, tiny_ga_cfg):
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        assert len(result.history) == tiny_ga_cfg.max_generations

    def test_avg_history_length_equals_max_generations(self, tunable_system, two_param_bounds,
                                                         regression_data, tiny_ga_cfg):
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        assert len(result.avg_history) == tiny_ga_cfg.max_generations

    def test_generations_run_field(self, tunable_system, two_param_bounds,
                                    regression_data, tiny_ga_cfg):
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        assert result.generations_run == tiny_ga_cfg.max_generations

    def test_chromosome_length_matches_param_count(self, tunable_system, two_param_bounds,
                                                     regression_data, tiny_ga_cfg):
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        assert len(result.best_chromosome) == len(two_param_bounds)

    def test_best_fitness_is_float(self, tunable_system, two_param_bounds,
                                    regression_data, tiny_ga_cfg):
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        assert isinstance(result.best_fitness, float)

    def test_best_fitness_nonnegative(self, tunable_system, two_param_bounds,
                                       regression_data, tiny_ga_cfg):
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        assert result.best_fitness >= 0.0

    def test_best_fitness_equals_min_of_history(self, tunable_system, two_param_bounds,
                                                  regression_data, tiny_ga_cfg):
        """History tracks the running best, so best_fitness == min(history)."""
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        assert abs(result.best_fitness - min(result.history)) < 1e-9

    def test_history_is_nonincreasing(self, tunable_system, two_param_bounds,
                                        regression_data, tiny_ga_cfg):
        """GA stores running best, so history[i] ≥ history[i+1]."""
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        for i in range(len(result.history) - 1):
            assert result.history[i] >= result.history[i + 1] - 1e-9, (
                f"History not non-increasing at gen {i}: "
                f"{result.history[i]:.6f} > {result.history[i+1]:.6f}"
            )

    def test_chromosome_within_param_bounds(self, tunable_system, two_param_bounds,
                                              regression_data, tiny_ga_cfg):
        X, y = regression_data
        tuner = GeneticTuner(tunable_system, two_param_bounds, rmse_objective, tiny_ga_cfg)
        result = tuner.fit(X, y)
        lows  = np.array([v[0] for v in two_param_bounds.values()])
        highs = np.array([v[1] for v in two_param_bounds.values()])
        assert np.all(result.best_chromosome >= lows  - 1e-6)
        assert np.all(result.best_chromosome <= highs + 1e-6)

    def test_best_params_written_back_to_system(self, temperature, fan_speed,
                                                  mamdani_rules, regression_data):
        """After fit(), the system's MF param should equal the best chromosome gene."""
        X, y = regression_data
        sys = MamdaniSystem("write_back")
        sys.add_input(temperature).add_output(fan_speed).add_rules(mamdani_rules)

        bounds = {("temperature", "warm", "b"): (20.0, 80.0)}
        cfg = GAConfig(pop_size=8, max_generations=3, seed=99, verbose=False)
        tuner = GeneticTuner(sys, bounds, rmse_objective, cfg)
        result = tuner.fit(X, y)

        new_b = sys._inputs["temperature"]["warm"].params["b"]
        assert 20.0 <= new_b <= 80.0
        assert abs(new_b - result.best_chromosome[0]) < 1e-9

    def test_reproducible_with_same_seed(self, temperature, fan_speed,
                                           mamdani_rules, regression_data, two_param_bounds):
        """Two runs with the same seed must produce identical best_fitness."""
        X, y = regression_data
        cfg = GAConfig(pop_size=8, max_generations=3, seed=123, verbose=False)

        def fresh_system():
            s = MamdaniSystem("repro")
            s.add_input(temperature).add_output(fan_speed).add_rules(mamdani_rules)
            return s

        t1 = GeneticTuner(fresh_system(), two_param_bounds, rmse_objective, cfg)
        r1 = t1.fit(X, y)

        t2 = GeneticTuner(fresh_system(), two_param_bounds, rmse_objective, cfg)
        r2 = t2.fit(X, y)

        assert abs(r1.best_fitness - r2.best_fitness) < 1e-9

    def test_single_gene_tuner(self, tunable_system, regression_data):
        """Tuner with a single gene still runs and returns correct chromosome length."""
        X, y = regression_data
        bounds = {("temperature", "warm", "b"): (40.0, 60.0)}
        cfg = GAConfig(pop_size=6, max_generations=3, seed=0, verbose=False)
        tuner = GeneticTuner(tunable_system, bounds, rmse_objective, cfg)
        result = tuner.fit(X, y)
        assert len(result.best_chromosome) == 1
        assert 40.0 <= result.best_chromosome[0] <= 60.0


# ── RuleLearnerConfig tests ────────────────────────────────────────────────


class TestRuleLearnerConfig:

    def test_default_n_rules(self):
        assert RuleLearnerConfig().n_rules == 10

    def test_default_pop_size(self):
        assert RuleLearnerConfig().pop_size == 40

    def test_default_max_generations(self):
        assert RuleLearnerConfig().max_generations == 150

    def test_default_verbose_true(self):
        assert RuleLearnerConfig().verbose is True

    def test_custom_overrides(self):
        cfg = RuleLearnerConfig(n_rules=5, pop_size=20, seed=0, verbose=False)
        assert cfg.n_rules == 5
        assert cfg.pop_size == 20
        assert cfg.seed == 0
        assert cfg.verbose is False


# ── PittsburghRuleLearner tests ────────────────────────────────────────────


@pytest.fixture
def tiny_learner_cfg():
    return RuleLearnerConfig(
        n_rules=4,
        pop_size=10,
        max_generations=5,
        seed=42,
        verbose=False,
    )


@pytest.fixture
def learner_data():
    """Dataset: y = 0.5 * temperature."""
    X = [{"temperature": float(t)} for t in range(0, 101, 10)]
    y = [t / 2.0 for t in range(0, 101, 10)]
    return X, y


class TestPittsburghRuleLearner:

    def _make_learner(self, temperature, fan_speed, cfg):
        return PittsburghRuleLearner(
            input_variables=[temperature],
            output_variable=fan_speed,
            objective_fn=rmse_objective,
            config=cfg,
        )

    def test_runs_without_error(self, temperature, fan_speed,
                                  learner_data, tiny_learner_cfg):
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        assert result is not None

    def test_returns_rule_learner_result(self, temperature, fan_speed,
                                           learner_data, tiny_learner_cfg):
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        assert isinstance(result, RuleLearnerResult)

    def test_best_rule_base_is_list(self, temperature, fan_speed,
                                      learner_data, tiny_learner_cfg):
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        assert isinstance(result.best_rule_base, list)

    def test_rules_are_fuzzy_rule_instances(self, temperature, fan_speed,
                                              learner_data, tiny_learner_cfg):
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        for rule in result.best_rule_base:
            assert isinstance(rule, FuzzyRule)

    def test_history_length_equals_max_generations(self, temperature, fan_speed,
                                                      learner_data, tiny_learner_cfg):
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        assert len(result.history) == tiny_learner_cfg.max_generations
        assert len(result.avg_history) == tiny_learner_cfg.max_generations

    def test_generations_run_field(self, temperature, fan_speed,
                                     learner_data, tiny_learner_cfg):
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        assert result.generations_run == tiny_learner_cfg.max_generations

    def test_best_fitness_nonnegative(self, temperature, fan_speed,
                                        learner_data, tiny_learner_cfg):
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        assert result.best_fitness >= 0.0

    def test_best_fitness_equals_min_of_history(self, temperature, fan_speed,
                                                   learner_data, tiny_learner_cfg):
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        assert abs(result.best_fitness - min(result.history)) < 1e-9

    def test_learned_rules_produce_valid_output(self, temperature, fan_speed,
                                                  learner_data, tiny_learner_cfg):
        """Learned rules applied to a MamdaniSystem should give outputs in [0, 100]."""
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)

        if not result.best_rule_base:
            pytest.skip("GA produced all-don't-care chromosome (valid edge case)")

        sys = MamdaniSystem("learned")
        sys.add_input(temperature).add_output(fan_speed)
        sys.add_rules(result.best_rule_base)

        for xi in X:
            out = sys.compute(xi)
            assert 0.0 <= out["fan_speed"] <= 100.0

    def test_reproducible_with_same_seed(self, temperature, fan_speed, learner_data):
        """Two runs with same seed produce identical best_fitness."""
        X, y = learner_data
        cfg = RuleLearnerConfig(n_rules=3, pop_size=8, max_generations=3,
                                seed=77, verbose=False)

        r1 = PittsburghRuleLearner([temperature], fan_speed,
                                   rmse_objective, cfg).fit(X, y)
        r2 = PittsburghRuleLearner([temperature], fan_speed,
                                   rmse_objective, cfg).fit(X, y)
        assert abs(r1.best_fitness - r2.best_fitness) < 1e-9

    def test_two_input_learner(self, temperature, humidity, fan_speed):
        """Learner handles two input variables without error."""
        X = [{"temperature": float(t), "humidity": float(t * 0.6)}
             for t in range(0, 101, 10)]
        y = [t / 2.0 for t in range(0, 101, 10)]

        cfg = RuleLearnerConfig(n_rules=3, pop_size=8, max_generations=3,
                                seed=42, verbose=False)
        learner = PittsburghRuleLearner(
            input_variables=[temperature, humidity],
            output_variable=fan_speed,
            objective_fn=rmse_objective,
            config=cfg,
        )
        result = learner.fit(X, y)
        assert isinstance(result, RuleLearnerResult)
        assert result.generations_run == cfg.max_generations

    def test_rule_antecedents_reference_correct_variables(self, temperature, fan_speed,
                                                            learner_data, tiny_learner_cfg):
        """Every clause in each learned rule must reference a known input variable."""
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        known_names = {temperature.name}
        for rule in result.best_rule_base:
            for clause in rule.antecedent.clauses:
                assert clause.variable.name in known_names

    def test_rule_consequents_reference_output_variable(self, temperature, fan_speed,
                                                          learner_data, tiny_learner_cfg):
        """Every consequent must reference the output variable."""
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)
        for rule in result.best_rule_base:
            assert rule.consequent.variable.name == fan_speed.name

    def test_set_rules_on_system_replaces_all(self, temperature, fan_speed,
                                                learner_data, tiny_learner_cfg):
        """MamdaniSystem.set_rules() correctly installs the learned rule base."""
        X, y = learner_data
        result = self._make_learner(temperature, fan_speed, tiny_learner_cfg).fit(X, y)

        sys = MamdaniSystem("set_rules_test")
        sys.add_input(temperature).add_output(fan_speed)
        sys.set_rules(result.best_rule_base)
        assert len(sys._rules) == len(result.best_rule_base)
