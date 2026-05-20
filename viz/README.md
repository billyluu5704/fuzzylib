# fuzzylib.viz

Matplotlib-based plotting utilities for inspecting and visualising fuzzy systems.

Requires `matplotlib` (`pip install matplotlib`).

---

## Functions

### `plot_variable(variable, ax=None, title=None, figsize=(8, 3.5))`

Plots all membership functions of a single `LinguisticVariable` on one axes.

- Type 1 MFs are drawn as filled line plots
- IT2 MFs are drawn with the FOU shaded between LMF and UMF

```python
from fuzzylib.viz import plot_variable
import matplotlib.pyplot as plt

fig = plot_variable(temperature, title="Input: Temperature")
plt.show()
```

---

### `plot_all_variables(system, figsize_per_var=(7, 3))`

Plots every input and output variable of a system in a grid.  Labels each sub-plot `[input]` or `[output]`.

```python
from fuzzylib.viz import plot_all_variables

fig = plot_all_variables(fan_system)
plt.show()
```

---

### `plot_system_output(system, inputs, output_name=None, and_method="min", implication="min", aggregation="max", defuzz_method="centroid", figsize=(8, 4))`

Visualises a full Mamdani inference step for a given set of crisp inputs.

Returns a figure with **two panels**:
- **Left** — aggregated output fuzzy set with each rule's implied set overlaid, and a vertical line at the defuzzified value
- **Right** — horizontal bar chart of rule firing strengths

Works only with `MamdaniSystem` (TSK output is already crisp).

```python
from fuzzylib.viz import plot_system_output

fig = plot_system_output(
    fan_system,
    inputs        = {"temperature": 72.0, "humidity": 55.0},
    defuzz_method = "centroid",
)
plt.show()
```

---

### `plot_surface(system, input_names, output_name, fixed_inputs=None, n_points=50, figsize=(8, 5), colormap="viridis")`

Generates a **3D response surface** by sweeping two input variables across their universes while holding all other inputs fixed.

```python
from fuzzylib.viz import plot_surface

fig = plot_surface(
    fan_system,
    input_names  = ["temperature", "humidity"],
    output_name  = "fan_speed",
    fixed_inputs = {},          # other inputs (if any) to hold constant
    n_points     = 50,          # grid resolution (50×50 = 2500 evaluations)
    colormap     = "viridis",
)
plt.show()
```

> Note: `n_points=50` makes 2500 `compute()` calls.  For slow systems, reduce this.

---

### `plot_ga_history(result, figsize=(8, 4))`

Plots the **convergence curve** from a `GeneticTuner` or `PittsburghRuleLearner` run.

- **Solid blue line** — best fitness seen so far (non-increasing)
- **Dashed grey line** — average population fitness
- **Red dotted line** — global best value

```python
from fuzzylib.viz import plot_ga_history

result = tuner.fit(X_train, y_train)
fig    = plot_ga_history(result)
plt.show()
```

---

## Quick reference

| Function | Use when you want to… |
|---|---|
| `plot_variable` | Inspect the shape of a single variable's MFs |
| `plot_all_variables` | Get an overview of every variable in the system |
| `plot_system_output` | Understand what happened during one inference step |
| `plot_surface` | See how the output changes across the input space |
| `plot_ga_history` | Check whether the GA converged |

---

## Example: full visualisation pipeline

```python
import matplotlib.pyplot as plt
from fuzzylib.viz import (
    plot_all_variables,
    plot_system_output,
    plot_surface,
    plot_ga_history,
)

# 1. Inspect MF shapes
plot_all_variables(fan_system)
plt.show()

# 2. Single inference step
plot_system_output(fan_system, {"temperature": 72.0, "humidity": 60.0})
plt.show()

# 3. Response surface
plot_surface(fan_system, ["temperature", "humidity"], "fan_speed")
plt.show()

# 4. After tuning
result = tuner.fit(X_train, y_train)
plot_ga_history(result)
plt.show()
```
