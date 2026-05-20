# fuzzylib.operators

Low-level mathematical operators used internally by the inference engines.  You can also call them directly for custom logic.

---

## T-norms (AND operator)

A t-norm `T(a, b)` combines two membership degrees for the **AND** connective.  All t-norms satisfy `T(1, x) = x` and are commutative, associative, and monotone.

| Function | Formula | Notes |
|---|---|---|
| `t_min(a, b)` | `min(a, b)` | Mamdani default; never reduces below the lower value |
| `t_product(a, b)` | `a · b` | Algebraic product; weakens both degrees |
| `t_lukasiewicz(a, b)` | `max(a + b − 1, 0)` | Strongest t-norm; produces 0 unless both are high |
| `t_drastic(a, b)` | `b if a=1, a if b=1, else 0` | Strictest; fires only when one input is 1 |

```python
from fuzzylib import t_min, t_product, t_lukasiewicz
import numpy as np

a, b = np.array([0.8]), np.array([0.5])
t_min(a, b)          # [0.5]
t_product(a, b)      # [0.4]
t_lukasiewicz(a, b)  # [0.3]
```

---

## T-conorms (OR operator / aggregation)

A t-conorm `S(a, b)` is the dual of a t-norm, used for **OR** and for **aggregating** rule outputs.

| Function | Formula | Notes |
|---|---|---|
| `s_max(a, b)` | `max(a, b)` | Default aggregation; keeps the highest membership |
| `s_probsum(a, b)` | `a + b − a·b` | Probabilistic sum; always ≥ max |
| `s_lukasiewicz(a, b)` | `min(a + b, 1)` | Bounded sum; saturates at 1 |

```python
from fuzzylib import s_max, s_probsum, s_lukasiewicz

s_max(np.array([0.4]), np.array([0.6]))        # [0.6]
s_probsum(np.array([0.4]), np.array([0.6]))    # [0.76]
s_lukasiewicz(np.array([0.4]), np.array([0.6]))# [1.0]
```

---

## Aggregation helpers

### `aggregate_and(memberships, method)`

Combines a **list of scalar membership degrees** using a t-norm.  Used internally to compute the antecedent firing strength when a rule has multiple AND clauses.

```python
from fuzzylib.operators.core import aggregate_and

aggregate_and([0.8, 0.5, 0.9], method="min")      # 0.5
aggregate_and([0.8, 0.5, 0.9], method="product")  # 0.36
```

### `aggregate_rules(fuzzy_sets, method)`

Combines a **list of numpy arrays** (one per fired rule) into a single aggregated fuzzy set.  Used in FATI (Mode A) inference.

```python
from fuzzylib.operators.core import aggregate_rules

agg = aggregate_rules([implied_set_1, implied_set_2], method="max")
# agg[i] = max(implied_set_1[i], implied_set_2[i])
```

---

## Implication operators

### `implicate(firing_strength, consequent_mf, method)`

Clips or scales the consequent MF by the rule's firing strength `h`.

| Method | Formula | Name |
|---|---|---|
| `"min"` | `min(h, μ(y))` | Mamdani clipping |
| `"product"` | `h · μ(y)` | Larsen scaling |

```python
from fuzzylib.operators.core import implicate
import numpy as np

universe  = np.linspace(0, 100, 1000)
cons_mf   = np.clip(universe / 100, 0, 1)   # example output MF
implied   = implicate(0.6, cons_mf, method="min")
# every point capped at 0.6
```

---

## Defuzzification methods

All defuzz functions take `(universe, mf)` and return a single crisp float.

| Function | Method | Description |
|---|---|---|
| `centroid(universe, mf)` | Centre of Gravity (COG) | `Σ(y·μ) / Σμ` — most common |
| `bisector(universe, mf)` | Bisector | Point that splits the area in half |
| `mean_of_max(universe, mf)` | MOM | Average of all points at the peak |
| `largest_of_max(universe, mf)` | LOM | Rightmost point at the peak |
| `smallest_of_max(universe, mf)` | SOM | Leftmost point at the peak |
| `weighted_average(firing_strengths, crisp_values)` | FITA / TSK | `Σ(hᵢ·yᵢ) / Σhᵢ` |

```python
from fuzzylib import centroid, bisector, mean_of_max, weighted_average
import numpy as np

universe = np.linspace(0, 100, 1000)
mf       = np.where((universe >= 40) & (universe <= 80), 1.0, 0.0)  # flat top

centroid(universe, mf)      # 60.0
bisector(universe, mf)      # ~60.0
mean_of_max(universe, mf)   # 60.0

# TSK-style: 3 rules with firing strengths and crisp outputs
weighted_average([0.8, 0.3, 0.5], [20.0, 50.0, 80.0])  # weighted avg
```

---

## Which AND method to choose

| Situation | Recommended |
|---|---|
| Standard Mamdani (follows literature) | `min` |
| Smooth, differentiable system | `product` |
| Strict conjunction (must both be very high) | `lukasiewicz` |

## Which aggregation to choose

| Situation | Recommended |
|---|---|
| Standard (follows literature) | `max` |
| Stronger overlap effects | `probsum` |
| Bounded output | `lukasiewicz` |

## Which defuzz to choose

| Situation | Recommended |
|---|---|
| General purpose | `centroid` |
| Robust to flat tops | `bisector` |
| Only care about the peak | `mom` |
| Favour high output | `lom` |
| Favour low output | `som` |
