"""
fuzzylib.genetic.tuner
-----------------------
Genetic Algorithm for tuning membership function parameters.

The GA encodes all tunable MF parameters of a fuzzy system as a real-valued
chromosome, evaluates fitness using a user-supplied objective function, then
applies selection, crossover, and mutation to evolve better parameter sets.

Supported encoding: real-coded GA (natural representation of float params).

Operators
---------
- Selection   : tournament (default) or roulette wheel
- Crossover   : BLX-α (blend crossover)  or  arithmetic
- Mutation    : non-uniform (step shrinks with generation)
- Replacement : generational with elitism (keep best 1)

References (from the book)
--------------------------
- Schema theorem (Eq. 2.6): short, high-fitness, low-order schemata grow.
- Non-uniform mutation (Michalewicz 1996): Δ(t,x)=x(1−r^((1−t/t_max)^b))
- BLX-α crossover (Herrera et al. 1998b)
"""

import numpy as np
from typing import Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from copy import deepcopy


@dataclass
class GAConfig:
    """Configuration for the genetic algorithm.

    Attributes
    ----------
    pop_size : int
        Number of chromosomes in the population (M). Typical: 30–100.
    max_generations : int
        Stopping criterion. Typical: 100–500.
    crossover_rate : float
        Pₓ ∈ [0.6, 0.95].
    mutation_rate : float
        Pₘ per gene ∈ [0.01, 0.2] for real-coded GAs.
    tournament_size : int
        Number of candidates in tournament selection. k=3 is a good default.
    elitism : int
        Number of best individuals to carry over each generation.
    alpha : float
        BLX-α crossover parameter. α=0.5 is Eshelman & Schaffer default.
    mutation_b : float
        Non-uniform mutation decay parameter b (Michalewicz). Larger = faster decay.
    seed : Optional[int]
        Random seed for reproducibility.
    minimize : bool
        True = minimise objective, False = maximise.
    verbose : bool
        Print progress every 10 generations.
    """
    pop_size: int = 50
    max_generations: int = 200
    crossover_rate: float = 0.85
    mutation_rate: float = 0.1
    tournament_size: int = 3
    elitism: int = 1
    alpha: float = 0.5
    mutation_b: float = 5.0
    seed: Optional[int] = None
    minimize: bool = True
    verbose: bool = True


@dataclass
class GAResult:
    """Output from a GA run."""
    best_chromosome: np.ndarray
    best_fitness: float
    history: List[float]          # best fitness per generation
    avg_history: List[float]      # avg fitness per generation
    generations_run: int


class GeneticTuner:
    """Genetic Algorithm tuner for fuzzy system membership function parameters.

    Builds a real-coded chromosome from the parameters of all tunable MFs,
    runs the GA, then writes the best chromosome back into the system.

    Parameters
    ----------
    system : MamdaniSystem | TSKSystem
        The fuzzy system whose MF parameters to tune.
    param_bounds : dict
        {(variable_name, term_name, param_name): (low, high)}
        Defines which parameters to tune and their allowed ranges.
        Example: {("temperature", "hot", "a"): (50, 100)}
    objective_fn : callable
        fn(system, X, y) -> float
        Evaluates how well the system fits the data.
        X : list of dicts (inputs), y : list of floats (target outputs).
    config : GAConfig
        Algorithm hyper-parameters.

    Example
    -------
    >>> # Tune the 'a' and 'c' params of the "hot" term in a Mamdani system
    >>> bounds = {
    ...     ("temperature", "hot",  "a"): (40, 80),
    ...     ("temperature", "hot",  "c"): (80, 120),
    ...     ("temperature", "cold", "c"): (10, 60),
    ... }
    >>> def my_rmse(system, X, y):
    ...     preds = [system.compute(xi)["fan_speed"] for xi in X]
    ...     return float(np.sqrt(np.mean((np.array(preds) - np.array(y))**2)))
    ...
    >>> tuner = GeneticTuner(mamdani_sys, bounds, my_rmse)
    >>> result = tuner.fit(X_train, y_train)
    >>> result.best_fitness
    2.34
    """

    def __init__(self, system, param_bounds: dict,
                 objective_fn: Callable,
                 config: Optional[GAConfig] = None):
        self.system = system
        self.param_bounds = param_bounds
        self.objective_fn = objective_fn
        self.config = config or GAConfig()

        # Build ordered list of (key, low, high) for the chromosome
        self._gene_keys = list(param_bounds.keys())   # (var, term, param)
        self._lows  = np.array([param_bounds[k][0] for k in self._gene_keys], dtype=float)
        self._highs = np.array([param_bounds[k][1] for k in self._gene_keys], dtype=float)
        self._n_genes = len(self._gene_keys)

        if self.config.seed is not None:
            np.random.seed(self.config.seed)

    # ── Chromosome helpers ────────────────────────────────

    def _random_chromosome(self) -> np.ndarray:
        """Uniform random initialisation within bounds."""
        return self._lows + np.random.rand(self._n_genes) * (self._highs - self._lows)

    def _decode(self, chrom: np.ndarray):
        """Apply chromosome to system's MF parameters, preserving ordering constraints."""
        for i, (var_name, term_name, param_name) in enumerate(self._gene_keys):
            var = None
            if hasattr(self.system, '_inputs') and var_name in self.system._inputs:
                var = self.system._inputs[var_name]
            elif hasattr(self.system, '_outputs') and var_name in self.system._outputs:
                var = self.system._outputs[var_name]
            if var is None:
                raise KeyError(f"Variable '{var_name}' not found in system.")
            mf = var[term_name]
            mf.params[param_name] = float(np.clip(chrom[i], self._lows[i], self._highs[i]))

        # Enforce ordering constraints for trimf / trapmf after all params are set
        for var_name, term_name, _ in self._gene_keys:
            var = (self.system._inputs.get(var_name) or
                   self.system._outputs.get(var_name))
            if var is None:
                continue
            mf = var[term_name]
            p = mf.params
            # trimf: a <= b <= c
            if mf.func.__name__ == "trimf" and {"a", "b", "c"} <= p.keys():
                a, b, c = sorted([p["a"], p["b"], p["c"]])
                p["a"], p["b"], p["c"] = a, b, c
            # trapmf: a <= b <= c <= d
            elif mf.func.__name__ == "trapmf" and {"a", "b", "c", "d"} <= p.keys():
                a, b, c, d = sorted([p["a"], p["b"], p["c"], p["d"]])
                p["a"], p["b"], p["c"], p["d"] = a, b, c, d

    def _evaluate(self, chrom: np.ndarray, X: list, y: list) -> float:
        """Decode chromosome into system, then evaluate fitness."""
        sys_copy = deepcopy(self.system)
        tuner_copy = GeneticTuner.__new__(GeneticTuner)
        tuner_copy._gene_keys = self._gene_keys
        tuner_copy._lows  = self._lows
        tuner_copy._highs = self._highs
        tuner_copy._n_genes = self._n_genes
        tuner_copy.system = sys_copy
        tuner_copy._decode(chrom)
        return self.objective_fn(sys_copy, X, y)

    # ── Genetic operators ─────────────────────────────────

    def _tournament_select(self, pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        """Tournament selection — pick k random, return best."""
        k = self.config.tournament_size
        idx = np.random.choice(len(pop), k, replace=False)
        if self.config.minimize:
            winner = idx[np.argmin(fitness[idx])]
        else:
            winner = idx[np.argmax(fitness[idx])]
        return pop[winner].copy()

    def _blx_crossover(self, parent_a: np.ndarray, parent_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """BLX-α crossover (Herrera et al. 1998b).

        x' ∈ [x_min − α·I, x_max + α·I]  where I = |x_max − x_min|
        """
        alpha = self.config.alpha
        x_min = np.minimum(parent_a, parent_b)             # lower bound of parent interval
        x_max = np.maximum(parent_a, parent_b)             # upper bound of parent interval
        I = x_max - x_min                                  # I = |x_max − x_min|  (interval width)
        lo = x_min - alpha * I                             # extended lower bound: x_min − α·I
        hi = x_max + alpha * I                             # extended upper bound: x_max + α·I
        child_a = lo + np.random.rand(self._n_genes) * (hi - lo)   # x' ~ Uniform[lo, hi]
        child_b = lo + np.random.rand(self._n_genes) * (hi - lo)   # x' ~ Uniform[lo, hi]
        return (np.clip(child_a, self._lows, self._highs),
                np.clip(child_b, self._lows, self._highs))

    def _non_uniform_mutate(self, chrom: np.ndarray, t: int) -> np.ndarray:
        """Non-uniform mutation (Michalewicz 1996).

        Δ(t,x) = x · (1 − r^((1 − t/t_max)^b))
        Step size shrinks as t → t_max.
        """
        cfg = self.config
        mutated = chrom.copy()
        for i in range(self._n_genes):
            if np.random.rand() < cfg.mutation_rate:
                r = np.random.rand()
                exponent = (1.0 - t / cfg.max_generations) ** cfg.mutation_b        # (1 − t/t_max)^b  — shrinks toward 0 as t→t_max
                delta_range = (self._highs[i] - self._lows[i]) * (1.0 - r ** exponent)  # Δ(t) = range · (1 − r^exponent)
                if np.random.rand() < 0.5:
                    mutated[i] = min(mutated[i] + delta_range, self._highs[i])       # perturb upward
                else:
                    mutated[i] = max(mutated[i] - delta_range, self._lows[i])        # perturb downward
        return mutated

    # ── Main loop ─────────────────────────────────────────

    def fit(self, X: list, y: list) -> GAResult:
        """Run the genetic algorithm.

        Parameters
        ----------
        X : list of dicts
            Training inputs. Each dict = {variable_name: crisp_value}.
        y : list of floats
            Target outputs (one per sample).

        Returns
        -------
        GAResult with best_chromosome and fitness history.
        """
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        # Initialise population
        pop = np.array([self._random_chromosome() for _ in range(cfg.pop_size)])
        fitness = np.array([self._evaluate(c, X, y) for c in pop])

        history, avg_history = [], []
        best_idx = np.argmin(fitness) if cfg.minimize else np.argmax(fitness)
        best_chrom = pop[best_idx].copy()
        best_fit = fitness[best_idx]

        for gen in range(cfg.max_generations):
            new_pop = []

            # Elitism — keep top chromosomes unchanged
            if cfg.elitism > 0:
                elite_idx = np.argsort(fitness)[:cfg.elitism] if cfg.minimize \
                            else np.argsort(fitness)[-cfg.elitism:]
                for ei in elite_idx:
                    new_pop.append(pop[ei].copy())

            # Fill rest with offspring
            while len(new_pop) < cfg.pop_size:
                p1 = self._tournament_select(pop, fitness)
                p2 = self._tournament_select(pop, fitness)

                if np.random.rand() < cfg.crossover_rate:
                    c1, c2 = self._blx_crossover(p1, p2)
                else:
                    c1, c2 = p1.copy(), p2.copy()

                c1 = self._non_uniform_mutate(c1, gen)
                c2 = self._non_uniform_mutate(c2, gen)
                new_pop.extend([c1, c2])

            pop = np.array(new_pop[:cfg.pop_size])
            fitness = np.array([self._evaluate(c, X, y) for c in pop])

            # Track best
            cur_best_idx = np.argmin(fitness) if cfg.minimize else np.argmax(fitness)
            cur_best_fit = fitness[cur_best_idx]

            improved = (cur_best_fit < best_fit) if cfg.minimize else (cur_best_fit > best_fit)
            if improved:
                best_fit = cur_best_fit
                best_chrom = pop[cur_best_idx].copy()

            history.append(best_fit)
            avg_history.append(float(np.mean(fitness)))

            if cfg.verbose and (gen + 1) % 10 == 0:
                print(f"  Gen {gen+1:4d}/{cfg.max_generations}  "
                      f"best={best_fit:.6f}  avg={avg_history[-1]:.6f}")

        # Write best chromosome into the original system
        self._decode(best_chrom)

        return GAResult(
            best_chromosome=best_chrom,
            best_fitness=best_fit,
            history=history,
            avg_history=avg_history,
            generations_run=cfg.max_generations,
        )
