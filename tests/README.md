# fuzzylib — Test Suite

170 pytest tests covering all four major components of fuzzylib.

---

## Running the tests

```bash
# From the fuzzylib/ directory
pytest tests/ -v

# Run a specific file
pytest tests/test_mamdani_l1.py -v

# Run a specific class or test
pytest tests/test_tsk.py::TestTSKConstantInference -v
pytest tests/test_tsk.py::TestTSKConstantInference::test_equal_cold_warm_at_temp_25 -v

# Short summary (no per-test output)
pytest tests/
```

> **Python path:** `conftest.py` automatically adds the library's parent directory to `sys.path`, so you can run pytest from inside `fuzzylib/` without any special setup.

---

## Test files

### `conftest.py` — Shared fixtures

Provides reusable pytest fixtures injected into every test file automatically:

| Fixture | What it creates |
|---|---|
| `temperature` | `LinguisticVariable("temperature", [0,100])` — cold / warm / hot (trimf) |
| `fan_speed` | `LinguisticVariable("fan_speed", [0,100])` — slow / medium / fast (trimf) |
| `humidity` | `LinguisticVariable("humidity", [0,100])` — dry / humid (trimf) |
| `mamdani_rules` | Three `FuzzyRule` objects: cold→slow, warm→medium, hot→fast |
| `mamdani_system` | Fully wired `MamdaniSystem` using the above fixtures |

The triangular MFs are chosen so membership values are **exact fractions** at key test points:

| temp | cold | warm | hot |
|---:|---:|---:|---:|
| 0 | 1.0 | 0.0 | 0.0 |
| 25 | 0.5 | 0.5 | 0.0 |
| 50 | 0.0 | 1.0 | 0.0 |
| 75 | 0.0 | 0.5 | 0.5 |
| 100 | 0.0 | 0.0 | 1.0 |

---

### `test_mamdani_l1.py` — Type 1 Mamdani (55 tests)

| Class | Tests |
|---|---|
| `TestMamdaniConstruction` | Name, inputs, outputs, rule count, fluent API, invalid universe |
| `TestMamdaniInferenceExact` | Centroid values at temp=0 (≈16.67), 50 (=50.0), 100 (≈83.33); monotonicity |
| `TestAndMethods` | `min`, `product`, `lukasiewicz` t-norms |
| `TestImplicationMethods` | `min` and `product` implication; unknown method raises |
| `TestAggregationMethods` | `max`, `probsum`, `lukasiewicz` |
| `TestDefuzzMethods` | All 5 defuzz methods; unknown method raises `ValueError` |
| `TestModes` | FATI (A), FITA (B), agreement at single rule firing, invalid mode raises |
| `TestRuleActivations` | Exact firing strengths to 9 decimal places at key temperatures |
| `TestErrorHandling` | Missing input → `KeyError`; invalid term → `KeyError` |
| `TestAdvancedAntecedents` | NOT clause, OR operator, rule weights, two-input AND |
| `TestSummary` | `summary()` string content |
| `TestScikitAPI` | `predict`, `predict_one`, `score`, `rmse`, `mae` |

---

### `test_mamdani_l2.py` — Interval Type 2 Mamdani (25 tests)

| Class | Tests |
|---|---|
| `TestIT2MFConstruction` | Returns 2-tuple, correct shape, upper≥lower, peak=1, raises on invalid LMF |
| `TestIT2LinguisticVariable` | `fuzzify()` returns `(upper, lower)` tuples; upper≥lower at all temps |
| `TestIT2MamdaniSystem` | Output in [0,100], cold→low / hot→high, monotonic, min and product methods |
| `TestIT2vsType1` | Both Type-1 and IT2 systems stay within valid range |

---

### `test_tsk.py` — TSK System (45 tests)

| Class | Tests |
|---|---|
| `TestTSKConsequent` | Exact math: `0.8×30 − 0.3×20 + 5 = 23`; missing input raises |
| `TestTSKConstruction` | Name, inputs, outputs, rule count, fluent API |
| `TestTSKConstantInference` | **Exact** outputs: temp=0→20, temp=25→35, temp=50→50, temp=75→65, temp=100→80 |
| `TestTSKLinearInference` | **Exact** outputs with linear rules: temp=25→18.75, temp=50→40.0 |
| `TestTSKSummary` | `summary()` content |
| `TestTSKScikitAPI` | `predict` exact values; R²=1.0 and RMSE=0 on a perfect-fit dataset |

---

### `test_genetic.py` — Genetic Algorithms (45 tests)

All GA tests use tiny configs (`pop_size=10`, `max_generations=5`) for speed.

| Class | Tests |
|---|---|
| `TestGAConfig` | All defaults; custom overrides |
| `TestGAResult` | Dataclass fields stored correctly |
| `TestGeneticTuner` | Runs; returns `GAResult`; history non-increasing; chromosome in bounds; params written back to system; same seed → same `best_fitness` |
| `TestRuleLearnerConfig` | All defaults; custom overrides |
| `TestPittsburghRuleLearner` | Runs; returns `FuzzyRule` list; learned rules work in a system; antecedents reference correct variables; same seed → reproducible |

---

## Design notes

- **Exact arithmetic tests** — TSK tests assert results to `< 1e-9` because TSK weighted-average arithmetic is lossless given exact MF inputs.
- **Range tests** — Mamdani centroid tests use wider tolerances (`< 1.5`) because the centroid is computed over a discrete 1000-point universe.
- **GA speed** — `pop_size=10`, `max_generations=5` keeps every GA test under ~0.1 s.  All 170 tests complete in under 2 seconds total.
- **Seed reproducibility** — GA reproducibility tests reset `np.random.seed` via `GAConfig.seed` and confirm `best_fitness` is bit-identical across runs.
