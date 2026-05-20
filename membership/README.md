# fuzzylib.membership

Membership functions (MFs) and the wrapper classes used to attach them to linguistic variables.

Every MF accepts a NumPy array `x` and returns an array of the same shape with values in **[0, 1]**.

---

## MembershipFunction

A wrapper around any of the raw MF functions below.  Stores parameters as a dict so the genetic tuner can read and update them.

```python
from fuzzylib import MembershipFunction, trimf

mf = MembershipFunction(trimf, dict(a=0, b=50, c=100), name="warm")
mf(np.array([0, 25, 50, 75, 100]))   # → [0.  0.5 1.  0.5 0. ]

mf.params           # {'a': 0, 'b': 50, 'c': 100}
mf.set_params(b=60) # update in-place (used by GeneticTuner)
mf.get_params()     # returns a copy of the params dict
```

---

## IT2MF

Interval Type 2 membership function.  Wraps an **upper MF** (UMF) and a **lower MF** (LMF).  The region between them is the Footprint of Uncertainty (FOU).

```python
from fuzzylib import IT2MF, MembershipFunction, gaussmf

umf = MembershipFunction(gaussmf, dict(mean=50, sigma=15))  # wider
lmf = MembershipFunction(gaussmf, dict(mean=50, sigma=8))   # narrower

it2 = IT2MF(umf, lmf, name="warm_it2")
upper, lower = it2(np.array([40, 50, 60]))
# upper ≥ lower at every point — if not, a ValueError is raised
```

**Rule:** `lmf(x) ≤ umf(x)` at every x.  Passing a wider LMF than UMF raises `ValueError`.

---

## Type 1 membership functions

### `trimf(x, a, b, c)` — Triangular

```
μ(x) = 0           for x ≤ a or x ≥ c
       (x-a)/(b-a) for a ≤ x ≤ b   (rising slope)
       (c-x)/(c-b) for b ≤ x ≤ c   (falling slope)
       1            at x = b         (peak)
```

Constraint: `a ≤ b ≤ c`

```python
mf = MembershipFunction(trimf, dict(a=20, b=50, c=80))
```

---

### `trapmf(x, a, b, c, d)` — Trapezoidal

```
μ(x) = 0           for x ≤ a or x ≥ d
       (x-a)/(b-a) for a ≤ x ≤ b
       1            for b ≤ x ≤ c   (flat top)
       (d-x)/(d-c) for c ≤ x ≤ d
```

Constraint: `a ≤ b ≤ c ≤ d`

```python
mf = MembershipFunction(trapmf, dict(a=10, b=30, c=70, d=90))
```

---

### `gaussmf(x, mean, sigma)` — Gaussian

```
μ(x) = exp( -(x - mean)² / (2·sigma²) )
```

Peaks at `mean` with value 1.  Width controlled by `sigma`.

```python
mf = MembershipFunction(gaussmf, dict(mean=50, sigma=15))
```

---

### `gauss2mf(x, mean1, sigma1, mean2, sigma2)` — Two-sided Gaussian

Left side uses `(mean1, sigma1)`, right side uses `(mean2, sigma2)`.  Flat top between the two means.

```python
mf = MembershipFunction(gauss2mf, dict(mean1=40, sigma1=10, mean2=60, sigma2=10))
```

---

### `gbellmf(x, a, b, c)` — Generalised Bell

```
μ(x) = 1 / ( 1 + |(x-c)/a|^(2b) )
```

`a` controls width, `b` controls slope sharpness, `c` is the centre.

```python
mf = MembershipFunction(gbellmf, dict(a=10, b=2, c=50))
```

---

### `sigmf(x, a, c)` — Sigmoid

```
μ(x) = 1 / ( 1 + exp(-a·(x-c)) )
```

`a > 0` → rising (S-shape).  `a < 0` → falling (Z-shape).  `c` is the crossover point (μ = 0.5).

```python
mf = MembershipFunction(sigmf, dict(a=0.5, c=50))   # rises through 50
```

---

### `zmf(x, a, b)` — Z-shaped

Starts at μ = 1 for x ≤ a, smoothly falls to μ = 0 for x ≥ b.

```python
mf = MembershipFunction(zmf, dict(a=30, b=70))
```

---

### `smf(x, a, b)` — S-shaped

Mirror image of Z-shaped: starts at 0, rises to 1 between a and b.

```python
mf = MembershipFunction(smf, dict(a=30, b=70))
```

---

### `constant(x, value)` — Constant

Always returns `value`, regardless of x.  Used for zero-order TSK rules.

```python
mf = MembershipFunction(constant, dict(value=0.75))
```

---

## Choosing a membership function

| Shape | Good for |
|---|---|
| `trimf` | Simple, fast; good default for beginners |
| `trapmf` | When the "fully active" zone spans a range, not just a point |
| `gaussmf` | Smooth transitions; commonly used in literature |
| `gauss2mf` | Asymmetric ranges with a flat top |
| `gbellmf` | Smooth with adjustable steepness |
| `sigmf` | Open-ended ranges (e.g. "very high") |
| `zmf` / `smf` | Edge terms at the boundaries of the universe |
| `constant` | Zero-order TSK consequents |
| `IT2MF` | Handling uncertainty in the MF shape itself |
