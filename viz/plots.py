"""
fuzzylib.viz
-------------
Plotting utilities built on matplotlib.

Functions
---------
- plot_variable      : plot all MFs of a LinguisticVariable
- plot_system_output : plot aggregated output fuzzy set + defuzz point
- plot_surface       : 2D input → 1 output response surface
- plot_ga_history    : training curve from GeneticTuner
- plot_rule_activations : bar chart of firing strengths for a given input
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional, Dict


COLORS = [
    "#378ADD", "#1D9E75", "#D85A30", "#BA7517",
    "#A32D2D", "#7F77DD", "#3B6D11", "#D4537E",
]


def plot_variable(variable, ax=None, title: Optional[str] = None,
                  figsize=(8, 3.5)) -> plt.Figure:
    """Plot all membership functions of a LinguisticVariable.

    Parameters
    ----------
    variable : LinguisticVariable
    ax : matplotlib Axes, optional. If None, a new figure is created.
    title : str, optional
    figsize : tuple

    Returns
    -------
    matplotlib Figure
    """
    from ..core import LinguisticVariable
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    universe = variable.universe

    for i, (label, mf) in enumerate(variable.terms.items()):
        color = COLORS[i % len(COLORS)]
        from ..membership.functions import IT2MF
        if isinstance(mf, IT2MF):
            upper, lower = mf(universe)
            ax.fill_between(universe, lower, upper,
                            alpha=0.25, color=color, label=f"{label} (FOU)")
            ax.plot(universe, upper, color=color, linewidth=1.5, label=f"{label} UMF")
            ax.plot(universe, lower, color=color, linewidth=1.5,
                    linestyle="--", label=f"{label} LMF")
        else:
            y = mf(universe)
            ax.plot(universe, y, color=color, linewidth=2, label=label)
            ax.fill_between(universe, y, alpha=0.12, color=color)

    ax.set_xlim(variable.low, variable.high)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel(variable.name, fontsize=11)
    ax.set_ylabel("Membership μ(x)", fontsize=11)
    ax.set_title(title or f"Variable: {variable.name}", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axhline(1, color="gray", linewidth=0.5, linestyle=":")

    if fig is not None:
        fig.tight_layout()
    return fig or ax.figure


def plot_system_output(system, inputs: dict,
                       output_name: Optional[str] = None,
                       and_method: str = "min",
                       implication: str = "min",
                       aggregation: str = "max",
                       defuzz_method: str = "centroid",
                       figsize=(8, 4)) -> plt.Figure:
    """Plot the aggregated output fuzzy set and defuzzified crisp value.

    Works only for Mamdani systems (TSK output is already crisp).
    """
    from ..systems.mamdani import MamdaniSystem
    from ..operators.core import implicate, aggregate_rules, DEFUZZ_METHODS

    if not isinstance(system, MamdaniSystem):
        raise TypeError("plot_system_output requires a MamdaniSystem.")

    # Pick first output if not specified
    if output_name is None:
        output_name = list(system._outputs)[0]

    out_var = system._outputs[output_name]
    universe = out_var.universe

    # Build implied sets
    implied_sets = []
    for rule in system._rules:
        from ..core import Consequent
        if not isinstance(rule.consequent, Consequent):
            continue
        if rule.consequent.variable.name != output_name:
            continue
        h = rule.firing_strength(inputs, and_method=and_method)
        if h <= 0:
            continue
        raw_mf = rule.consequent.get_mf_values()
        implied_sets.append((h, implicate(h, raw_mf, method=implication),
                              rule.consequent.term, rule.label))

    fig, axes = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [2, 1]})

    # Left: aggregated output
    ax = axes[0]
    if implied_sets:
        agg = aggregate_rules([s[1] for s in implied_sets], method=aggregation)
        ax.fill_between(universe, agg, alpha=0.35, color="#378ADD", label="Aggregated output")
        ax.plot(universe, agg, color="#185FA5", linewidth=2)

        for i, (h, imp, term, lbl) in enumerate(implied_sets):
            color = COLORS[(i + 2) % len(COLORS)]
            ax.fill_between(universe, imp, alpha=0.18, color=color)
            ax.plot(universe, imp, color=color, linewidth=1.2,
                    linestyle="--", label=f"{lbl or 'R' + str(i+1)}: {term} (h={h:.2f})")

        defuzz_fn = DEFUZZ_METHODS.get(defuzz_method)
        y0 = defuzz_fn(universe, agg)
        ax.axvline(y0, color="#A32D2D", linewidth=2, linestyle="-",
                   label=f"Defuzz ({defuzz_method}) = {y0:.3f}")
        ax.scatter([y0], [0], color="#A32D2D", s=80, zorder=5)

    ax.set_xlim(out_var.low, out_var.high)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel(output_name, fontsize=11)
    ax.set_ylabel("μ(y)", fontsize=11)
    ax.set_title(f"Output: {output_name}", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Right: bar chart of firing strengths
    ax2 = axes[1]
    if implied_sets:
        labels = [s[3] or f"R{i+1}" for i, s in enumerate(implied_sets)]
        heights = [s[0] for s in implied_sets]
        colors = [COLORS[i % len(COLORS)] for i in range(len(implied_sets))]
        bars = ax2.barh(labels, heights, color=colors, alpha=0.75, height=0.5)
        ax2.set_xlim(0, 1.1)
        ax2.set_xlabel("Firing strength hᵢ", fontsize=10)
        ax2.set_title("Rule activations", fontsize=11, fontweight="bold")
        ax2.grid(True, axis="x", alpha=0.3)
        for bar, h in zip(bars, heights):
            ax2.text(h + 0.02, bar.get_y() + bar.get_height() / 2,
                     f"{h:.2f}", va="center", fontsize=9)

    fig.tight_layout()
    return fig


def plot_surface(system, input_names: list, output_name: str,
                 fixed_inputs: Optional[dict] = None,
                 n_points: int = 50,
                 figsize=(8, 5),
                 colormap: str = "viridis") -> plt.Figure:
    """Plot the input→output response surface for 2 inputs.

    Parameters
    ----------
    system : MamdaniSystem | TSKSystem
    input_names : list of 2 variable names to sweep
    output_name : str
    fixed_inputs : dict of any additional fixed inputs
    n_points : int  resolution of the grid

    Returns
    -------
    matplotlib Figure
    """
    in1_name, in2_name = input_names[0], input_names[1]
    in1_var = system._inputs[in1_name]
    in2_var = system._inputs[in2_name]

    x1 = np.linspace(in1_var.low, in1_var.high, n_points)
    x2 = np.linspace(in2_var.low, in2_var.high, n_points)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.zeros_like(X1)

    for i in range(n_points):
        for j in range(n_points):
            inp = {in1_name: X1[i, j], in2_name: X2[i, j]}
            if fixed_inputs:
                inp.update(fixed_inputs)
            try:
                out = system.compute(inp)
                Z[i, j] = out.get(output_name, 0)
            except Exception:
                Z[i, j] = 0.0

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X1, X2, Z, cmap=colormap, alpha=0.85, edgecolor="none")
    ax.set_xlabel(in1_name, fontsize=10)
    ax.set_ylabel(in2_name, fontsize=10)
    ax.set_zlabel(output_name, fontsize=10)
    ax.set_title(f"Response surface: {output_name}", fontsize=12, fontweight="bold")
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label=output_name)
    fig.tight_layout()
    return fig


def plot_ga_history(result, figsize=(8, 4)) -> plt.Figure:
    """Plot best and average fitness over GA generations.

    Parameters
    ----------
    result : GAResult from GeneticTuner.fit()
    """
    fig, ax = plt.subplots(figsize=figsize)
    gens = range(1, result.generations_run + 1)
    ax.plot(gens, result.history, color="#378ADD", linewidth=2, label="Best fitness")
    ax.plot(gens, result.avg_history, color="#888780", linewidth=1.2,
            linestyle="--", label="Average fitness")
    ax.fill_between(gens, result.avg_history, result.history,
                    alpha=0.12, color="#378ADD")
    ax.axhline(result.best_fitness, color="#A32D2D", linewidth=1,
               linestyle=":", label=f"Global best = {result.best_fitness:.4f}")
    ax.set_xlabel("Generation", fontsize=11)
    ax.set_ylabel("Fitness", fontsize=11)
    ax.set_title("Genetic tuning — convergence", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_all_variables(system, figsize_per_var=(7, 3)) -> plt.Figure:
    """Plot all input and output variables of a fuzzy system in a grid."""
    all_vars = list(system._inputs.values()) + list(system._outputs.values())
    n = len(all_vars)
    cols = min(2, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols,
                             figsize=(figsize_per_var[0] * cols,
                                      figsize_per_var[1] * rows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for i, var in enumerate(all_vars):
        role = "input" if var.name in system._inputs else "output"
        plot_variable(var, ax=axes[i], title=f"[{role}] {var.name}")

    for j in range(len(all_vars), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Variables — {system.name}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig
