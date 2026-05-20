# fuzzylib

A pure-Python fuzzy logic library covering Type 1 Mamdani, Interval Type 2 (IT2) Mamdani, Takagi-Sugeno-Kang (TSK), fuzzy classification, and genetic fuzzy systems.

---

## Requirements

```
numpy>=1.24
matplotlib>=3.7   # only needed for viz/
pytest>=7.0       # only needed for tests/
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Quick Start

### 1 — Build a Mamdani fan controller

```python
import numpy as np
from fuzzylib import (
    LinguisticVariable, MembershipFunction,
    Clause, Antecedent, Consequent, FuzzyRule,
    MamdaniSystem, trimf,
)

# 1. Define linguistic variables
temperature = LinguisticVariable("temperature", universe=(0, 100))
temperature.add_term("cold", MembershipFunction(trimf, dict(a=0,  b=0,   c=50)))
temperature.add_term("warm", MembershipFunction(trimf, dict(a=0,  b=50,  c=100)))
temperature.add_term("hot",  MembershipFunction(trimf, dict(a=50, b=100, c=100)))

fan_speed = LinguisticVariable("fan_speed", universe=(0, 100))
fan_speed.add_term("slow",   MembershipFunction(trimf, dict(a=0,  b=0,   c=50)))
fan_speed.add_term("medium", MembershipFunction(trimf, dict(a=0,  b=50,  c=100)))
fan_speed.add_term("fast",   MembershipFunction(trimf, dict(a=50, b=100, c=100)))

# 2. Define rules
rules = [
    FuzzyRule(Antecedent([Clause(temperature, "cold")]), Consequent(fan_speed, "slow"),   label="R1"),
    FuzzyRule(Antecedent([Clause(temperature, "warm")]), Consequent(fan_speed, "medium"), label="R2"),
    FuzzyRule(Antecedent([Clause(temperature, "hot")]),  Consequent(fan_speed, "fast"),   label="R3"),
]

# 3. Build and run the system
sys = MamdaniSystem("fan_controller")
sys.add_input(temperature).add_output(fan_speed).add_rules(rules)

result = sys.compute({"temperature": 72.0})
print(result)   # {"fan_speed": 75.4}
```

---

### 2 — TSK system (linear consequents)

```python
from fuzzylib import TSKSystem, TSKConsequent, FuzzyRule, Antecedent, Clause

rules = [
    FuzzyRule(
        Antecedent([Clause(temperature, "cold")]),
        TSKConsequent(fan_speed, {"temperature": 0.3}, bias=10.0),
    ),
    FuzzyRule(
        Antecedent([Clause(temperature, "hot")]),
        TSKConsequent(fan_speed, {"temperature": 0.8}, bias=5.0),
    ),
]

tsk = TSKSystem("tsk_fan")
tsk.add_input(temperature).add_output(fan_speed).add_rules(rules)

result = tsk.compute({"temperature": 72.0})
print(result)   # {"fan_speed": 62.8}
```

---

### 3 — Interval Type 2 Mamdani

```python
from fuzzylib import IT2MamdaniSystem, IT2MF, gaussmf

temperature_it2 = LinguisticVariable("temperature", universe=(0, 100))
temperature_it2.add_term("cold", IT2MF(
    MembershipFunction(gaussmf, dict(mean=20, sigma=20)),  # upper MF
    MembershipFunction(gaussmf, dict(mean=20, sigma=10)),  # lower MF
))
temperature_it2.add_term("hot", IT2MF(
    MembershipFunction(gaussmf, dict(mean=80, sigma=20)),
    MembershipFunction(gaussmf, dict(mean=80, sigma=10)),
))

# Same rule and output construction as Mamdani — just use IT2MamdaniSystem
it2_sys = IT2MamdaniSystem("it2_fan")
it2_sys.add_input(temperature_it2).add_output(fan_speed).add_rules(rules)
result = it2_sys.compute({"temperature": 72.0})
```

---

### 4 — Tune MF parameters with a Genetic Algorithm

```python
from fuzzylib import GeneticTuner, GAConfig

# Training data
X_train = [{"temperature": float(t)} for t in range(0, 101, 5)]
y_train = [t * 0.7 + 5 for t in range(0, 101, 5)]

# Specify which parameters to tune and their allowed ranges
param_bounds = {
    ("temperature", "warm", "b"): (30.0, 70.0),   # peak of 'warm'
    ("fan_speed",   "fast", "a"): (40.0, 70.0),   # left foot of 'fast'
}

config = GAConfig(pop_size=50, max_generations=200, seed=42, verbose=True)
tuner  = GeneticTuner(sys, param_bounds, objective_fn=my_rmse, config=config)
result = tuner.fit(X_train, y_train)

print(f"Best RMSE: {result.best_fitness:.4f}")
```

---

### 5 — Learn the entire rule base with Pittsburgh GA

```python
from fuzzylib import PittsburghRuleLearner, RuleLearnerConfig

config = RuleLearnerConfig(n_rules=8, pop_size=40, max_generations=150, seed=0)
learner = PittsburghRuleLearner(
    input_variables=[temperature],
    output_variable=fan_speed,
    objective_fn=my_rmse,
    config=config,
)
result = learner.fit(X_train, y_train)

# Apply learned rules to a new system
learned_sys = MamdaniSystem("learned")
learned_sys.add_input(temperature).add_output(fan_speed)
learned_sys.add_rules(result.best_rule_base)
```

---

### 6 — Scikit-style fit / predict / score

Both `MamdaniSystem` and `TSKSystem` inherit `fit()`, `predict()`, and `score()`:

```python
sys.fit(X_train, y_train,
        ga_config=GAConfig(pop_size=30, max_generations=100, verbose=False))

preds = sys.predict(X_test)          # list of floats
r2    = sys.score(X_test, y_test)    # R²
rmse  = sys.rmse(X_test, y_test)
mae   = sys.mae(X_test, y_test)
```

---

### 7 — Visualization

```python
import matplotlib.pyplot as plt
from fuzzylib.viz import plot_variable, plot_system_output, plot_surface, plot_ga_history, plot_all_variables

plot_variable(temperature)                      # MF shapes
plot_all_variables(sys)                         # all inputs + outputs
plot_system_output(sys, {"temperature": 72.0})  # inference diagram
plot_surface(sys, ["temperature", "humidity"], "fan_speed")  # 3D surface
plot_ga_history(ga_result)                      # convergence curve

plt.show()
```

---

## Folder structure

```
fuzzylib/
├── core.py            # LinguisticVariable, Clause, Antecedent, Consequent, FuzzyRule
├── membership/        # All membership function types (trimf, gaussmf, IT2MF, …)
├── operators/         # T-norms, t-conorms, implication, defuzzification
├── systems/           # MamdaniSystem, TSKSystem, IT2MamdaniSystem, FuzzyClassifier
├── genetic/           # GeneticTuner (MF tuning) + PittsburghRuleLearner (rule learning)
├── viz/               # matplotlib plotting utilities
└── tests/             # pytest test suite (170 tests, all passing)
```

---

## Running tests

```bash
pytest tests/ -v
```

---

## Key concepts

| Term | Meaning |
|---|---|
| **Linguistic variable** | A variable described in words (e.g. temperature = cold / warm / hot) |
| **Membership function (MF)** | Maps a crisp number to a degree in [0, 1] |
| **IT2 MF** | Interval Type 2 — returns an interval [lower, upper] instead of a scalar |
| **Antecedent** | The IF-part of a rule, one or more clauses joined by AND / OR |
| **Consequent** | The THEN-part: a fuzzy term (Mamdani) or linear function (TSK) |
| **Firing strength h** | How strongly a rule's antecedent matches the current input |
| **Defuzzification** | Converting an output fuzzy set back to a crisp number |
| **FATI** | Fire-And-Then-Infer: aggregate all rule outputs first, then defuzzify (mode A) |
| **FITA** | Fire-Infer-Then-Aggregate: defuzzify each rule individually, then combine (mode B) |
