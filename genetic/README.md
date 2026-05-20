# fuzzylib.genetic

Two genetic algorithm components for **automatic optimization** of fuzzy systems:

| Module | Class | What it does |
|---|---|---|
| `tuner.py` | `GeneticTuner` | Tunes the **parameters** of existing MFs (e.g. peak position, width) |
| `rule_learner.py` | `PittsburghRuleLearner` | Learns the **entire rule base** from scratch |

---

## GeneticTuner

Encodes selected MF parameters as a real-valued chromosome and evolves it to minimise a user-supplied objective function (typically RMSE).

**When to use:** You already have a rule base you're happy with, but the MF shapes need tuning to fit your data better.

### GAConfig

All algorithm hyper-parameters in one dataclass:

| Parameter | Default | Description |
|---|---|---|
| `pop_size` | 50 | Number of chromosomes per generation |
| `max_generations` | 200 | Stopping criterion |
| `crossover_rate` | 0.85 | Probability of BLX-α crossover between two parents |
| `mutation_rate` | 0.1 | Per-gene probability of non-uniform mutation |
| `tournament_size` | 3 | Candidates in tournament selection |
| `elitism` | 1 | Best chromosomes carried unchanged to next generation |
| `alpha` | 0.5 | BLX-α crossover blend parameter |
| `mutation_b` | 5.0 | Non-uniform mutation decay speed (higher = faster decay) |
| `seed` | `None` | Random seed for reproducibility |
| `minimize` | `True` | `True` = minimise objective, `False` = maximise |
| `verbose` | `True` | Print progress every 10 generations |

```python
from fuzzylib import GAConfig

config = GAConfig(
    pop_size        = 50,
    max_generations = 200,
    seed            = 42,
    verbose         = True,
)
```

### Usage

```python
from fuzzylib import GeneticTuner, GAConfig
import numpy as np

# 1. Define which parameters to tune and their allowed ranges
param_bounds = {
    ("temperature", "warm",   "b"): (30.0, 70.0),   # peak of 'warm' in [30, 70]
    ("temperature", "hot",    "a"): (50.0, 80.0),   # left foot of 'hot'
    ("fan_speed",   "medium", "b"): (40.0, 60.0),   # peak of output 'medium'
}

# 2. Define an objective function: fn(system, X, y) → float
def my_rmse(system, X, y):
    preds = [system.compute(xi)["fan_speed"] for xi in X]
    return float(np.sqrt(np.mean((np.array(preds) - np.array(y)) ** 2)))

# 3. Run the GA
config = GAConfig(pop_size=50, max_generations=200, seed=42, verbose=True)
tuner  = GeneticTuner(mamdani_system, param_bounds, my_rmse, config)
result = tuner.fit(X_train, y_train)
```

### GAResult

Returned by `tuner.fit()`:

| Field | Type | Description |
|---|---|---|
| `best_chromosome` | `np.ndarray` | Best parameter vector found |
| `best_fitness` | `float` | Objective value at the best chromosome |
| `history` | `list[float]` | Best fitness per generation (non-increasing) |
| `avg_history` | `list[float]` | Average population fitness per generation |
| `generations_run` | `int` | Total generations executed |

```python
print(f"Best RMSE: {result.best_fitness:.4f}")
print(f"Converged in {result.generations_run} generations")
# The best params are automatically written back into mamdani_system
```

### Algorithm details

| Step | Method |
|---|---|
| Initialisation | Uniform random in `[low, high]` per gene |
| Selection | Tournament selection (size k) |
| Crossover | BLX-α: children sampled from `[x_min − α·I, x_max + α·I]` |
| Mutation | Non-uniform: step shrinks as `t → t_max` (exploits late, explores early) |
| Replacement | Generational with elitism |
| Post-step | Ordering constraints enforced for `trimf` (a≤b≤c) and `trapmf` (a≤b≤c≤d) |

---

## PittsburghRuleLearner

Pittsburgh-approach GA where each chromosome encodes a **complete rule base**.  The GA searches for the best combination of rules.

**When to use:** You don't have an initial rule base and want to discover rules automatically from data.

### RuleLearnerConfig

| Parameter | Default | Description |
|---|---|---|
| `n_rules` | 10 | Number of rules per chromosome |
| `pop_size` | 40 | Population size |
| `max_generations` | 150 | Stopping criterion |
| `crossover_rate` | 0.8 | Probability of two-point crossover |
| `mutation_rate` | 0.05 | Per-gene mutation probability |
| `tournament_size` | 3 | Tournament selection size |
| `elitism` | 1 | Elite chromosomes preserved |
| `complexity_penalty` | 0.01 | Weight λ on rule complexity: `fitness = error + λ · complexity` |
| `dont_care_prob` | 0.3 | Probability a gene is initialised as "don't-care" |
| `seed` | `None` | Random seed |
| `verbose` | `True` | Print progress every 10 generations |

### Encoding

Each chromosome is an integer array:
- `0` = don't-care (`#`) — that variable is excluded from the antecedent
- `1..T` = term index (selects one of the T terms for that variable)

Layout per rule: `[gene_var1, gene_var2, ..., gene_varN, gene_output]`

### Usage

```python
from fuzzylib import PittsburghRuleLearner, RuleLearnerConfig, MamdaniSystem

config = RuleLearnerConfig(
    n_rules         = 8,
    pop_size        = 40,
    max_generations = 150,
    seed            = 0,
    verbose         = True,
)

learner = PittsburghRuleLearner(
    input_variables = [temperature, humidity],
    output_variable = fan_speed,
    objective_fn    = my_rmse,      # fn(system, X, y) → float
    config          = config,
)

result = learner.fit(X_train, y_train)
```

### RuleLearnerResult

| Field | Type | Description |
|---|---|---|
| `best_rule_base` | `list[FuzzyRule]` | Best rule set found (ready to plug into a system) |
| `best_fitness` | `float` | Objective + complexity penalty at best chromosome |
| `history` | `list[float]` | Best fitness per generation |
| `avg_history` | `list[float]` | Average fitness per generation |
| `generations_run` | `int` | Total generations executed |

```python
# Plug learned rules into a MamdaniSystem
learned_sys = MamdaniSystem("learned")
learned_sys.add_input(temperature).add_input(humidity)
learned_sys.add_output(fan_speed)
learned_sys.add_rules(result.best_rule_base)

output = learned_sys.compute({"temperature": 72.0, "humidity": 55.0})
```

### Algorithm details

| Step | Method |
|---|---|
| Initialisation | Random integer genes with `dont_care_prob` chance of `0` |
| Selection | Tournament (minimise fitness) |
| Crossover | Two-point at **rule boundaries** (whole rules are swapped) |
| Mutation | Per-gene reassignment to any term or don't-care |
| Fitness | `RMSE(system, X, y) + λ · fraction_of_non_dont_care_genes` |
| Empty rules | All-don't-care rules are silently skipped |

---

## Comparing the two GA approaches

| | GeneticTuner | PittsburghRuleLearner |
|---|---|---|
| **What evolves** | MF parameter values (floats) | Entire rule base (integers) |
| **Chromosome type** | Real-coded | Integer-coded |
| **Starting point** | Existing system + rules | Just variables with term sets |
| **Best for** | Fine-tuning a known system | Automatic rule discovery |
| **Output** | Updated MF params in system | List of `FuzzyRule` objects |
