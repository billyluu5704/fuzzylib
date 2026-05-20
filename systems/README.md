# fuzzylib.systems

Fuzzy inference engines.  All systems share a **fluent construction API** (`add_input().add_output().add_rules()` — each returns `self`).

---

## MamdaniSystem

The classic Mamdani Fuzzy Rule-Based System.  Rules map fuzzy input sets to fuzzy output sets; the output is defuzzified to a crisp number.

### Construction

```python
from fuzzylib import MamdaniSystem

sys = MamdaniSystem("fan_controller")
sys.add_input(temperature)      # LinguisticVariable
sys.add_output(fan_speed)       # LinguisticVariable
sys.add_rules([r1, r2, r3])     # list of FuzzyRule with Consequent
```

Single-rule shortcut: `sys.add_rule(r)`.  Replace all rules: `sys.set_rules([...])`.

### Inference

```python
result = sys.compute(
    inputs        = {"temperature": 72.0},
    and_method    = "min",        # t-norm: "min" | "product" | "lukasiewicz"
    implication   = "min",        # "min" (Mamdani/clipping) | "product" (Larsen/scaling)
    aggregation   = "max",        # t-conorm: "max" | "probsum" | "lukasiewicz"
    defuzz_method = "centroid",   # "centroid" | "bisector" | "mom" | "lom" | "som"
    mode          = "A",          # "A" = FATI (aggregate then defuzz)
                                  # "B" = FITA (defuzz each rule then combine)
)
# result = {"fan_speed": 75.4}
```

### Inspection

```python
sys.get_rule_activations({"temperature": 72.0})
# [{"label": "R1", "rule": "...", "firing_strength": 0.0},
#  {"label": "R2", "rule": "...", "firing_strength": 0.44},
#  {"label": "R3", "rule": "...", "firing_strength": 0.44}]

print(sys.summary())  # human-readable description
```

### Scikit-style API (via FitMixin)

```python
sys.fit(X_train, y_train,
        param_bounds=None,  # auto-discover if None
        ga_config=GAConfig(pop_size=50, max_generations=200))

preds = sys.predict(X_test)          # list[float]
val   = sys.predict_one({"temperature": 72.0})  # single float
r2    = sys.score(X_test, y_test)    # R²
rmse  = sys.rmse(X_test, y_test)
mae   = sys.mae(X_test, y_test)
```

---

## TSKSystem

Takagi-Sugeno-Kang system.  Each rule's consequent is a **linear function** of the inputs (no defuzzification — the crisp output is a weighted average of the rule outputs).

```
IF X₁ is A₁ AND X₂ is A₂  THEN  Y = p₀ + p₁·X₁ + p₂·X₂
```

### Construction

```python
from fuzzylib import TSKSystem, TSKConsequent, FuzzyRule, Antecedent, Clause

rules = [
    FuzzyRule(
        Antecedent([Clause(temperature, "cold")]),
        TSKConsequent(fan_speed, coefficients={"temperature": 0.3}, bias=10.0),
    ),
    FuzzyRule(
        Antecedent([Clause(temperature, "hot")]),
        TSKConsequent(fan_speed, coefficients={"temperature": 0.8}, bias=5.0),
    ),
]

tsk = TSKSystem("tsk_fan")
tsk.add_input(temperature).add_output(fan_speed).add_rules(rules)
```

**Zero-order TSK** (constant output) — pass empty coefficients:

```python
TSKConsequent(fan_speed, coefficients={}, bias=42.0)
```

### Inference

```python
result = tsk.compute(
    inputs     = {"temperature": 72.0},
    and_method = "product",   # "min" | "product"
)
# result = {"fan_speed": 58.7}
# Internally: y₀ = Σ(hᵢ · Yᵢ) / Σhᵢ
```

TSK also inherits the full `fit` / `predict` / `score` / `rmse` / `mae` scikit API.

---

## IT2MamdaniSystem

Interval Type 2 Mamdani system.  Accepts `IT2MF` terms on input variables.  Uses the **Karnik-Mendel (KM) type-reduction** algorithm for defuzzification.

```python
from fuzzylib import IT2MamdaniSystem

it2_sys = IT2MamdaniSystem("it2_fan")
it2_sys.add_input(temp_with_it2mf_terms)
it2_sys.add_output(fan_speed)          # output uses standard Type-1 MFs
it2_sys.add_rules([r1, r2])

result = it2_sys.compute({"temperature": 72.0}, and_method="min")
# result = {"fan_speed": 74.1}
```

Compared to `MamdaniSystem`:
- Input variables can carry `IT2MF` terms (each gives an interval `[lower, upper]`)
- Firing strength is also an interval `[h_lower, h_upper]`
- KM type-reduction produces two crisp values `y_l` and `y_r`; the final output is their average `(y_l + y_r) / 2`
- No separate `implication` / `aggregation` / `defuzz_method` options — all handled internally

---

## FuzzyClassifier

Rule-Based Fuzzy Classifier.  Rules map fuzzy input conditions to class labels with certainty degrees.

### Construction

```python
from fuzzylib import FuzzyClassifier, ClassificationRule

clf = FuzzyClassifier("iris_clf", reasoning="maximum_matching")
# reasoning options: "maximum_matching" | "additive"

clf.add_input(sepal_length)
clf.add_input(petal_width)
clf.add_classes(["setosa", "versicolor", "virginica"])
```

### ClassificationRule

```python
from fuzzylib import ClassificationRule, Antecedent, Clause

rule = ClassificationRule(
    antecedent       = Antecedent([Clause(sepal_length, "short"), Clause(petal_width, "narrow")]),
    class_certainties = {"setosa": 0.9, "versicolor": 0.1},
    weight           = 1.0,
    label            = "R1",
)
clf.add_rule(rule)
```

### Prediction

```python
label  = clf.predict({"sepal_length": 5.1, "petal_width": 0.3})
# "setosa"

probs  = clf.predict_proba({"sepal_length": 5.1, "petal_width": 0.3})
# {"setosa": 0.82, "versicolor": 0.12, "virginica": 0.06}

preds  = clf.predict_batch(X_test)
acc    = clf.score(X_test, y_test)
```

### Auto-generate rules from data (Wang & Mendel 1992)

```python
clf.fit(X_train, y_train,
        and_method           = "min",
        certainty_threshold  = 0.0)
```

---

## api.py — FitMixin

`FitMixin` is a mixin class that adds the scikit-style API to `MamdaniSystem` and `TSKSystem`.

| Method | Returns | Description |
|---|---|---|
| `fit(X, y, param_bounds, ga_config)` | `self` | Tune MF params using `GeneticTuner` |
| `predict(X, output_name)` | `list[float]` | Run inference on a list of input dicts |
| `predict_one(x, output_name)` | `float` | Single-sample shortcut |
| `score(X, y, output_name)` | `float` | R² coefficient of determination |
| `rmse(X, y, output_name)` | `float` | Root Mean Squared Error |
| `mae(X, y, output_name)` | `float` | Mean Absolute Error |

If `param_bounds` is `None`, `fit()` auto-discovers all tunable float parameters from the system's MFs (±40% of the current value as the tuning range).
