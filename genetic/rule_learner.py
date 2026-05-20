"""
fuzzylib.genetic.rule_learner
------------------------------
Genetic Algorithm for LEARNING the fuzzy rule base (not just tuning MF params).

This is the Pittsburgh approach (Chapter 7 of the book): each chromosome
encodes an ENTIRE rule base. The GA searches for the best set of rules.

Each rule is encoded as a fixed-length integer string where each gene
selects a linguistic term (0 = don't-care, 1..T = term index) for each
input variable, plus one gene for the consequent term.

Chromosome layout (Pittsburgh encoding):
  [rule_1_var1, rule_1_var2, ..., rule_1_varN, rule_1_output,
   rule_2_var1, ..., rule_2_output,
   ...
   rule_M_var1, ..., rule_M_output]

Don't-care (#) genes mean the variable is excluded from that rule's antecedent,
allowing the GA to discover compact rules.

The fitness function is the mean squared error (MSE) on training data,
plus an optional complexity penalty for too many non-don't-care genes.
"""

import numpy as np
from typing import Dict, List, Optional, Callable, Tuple
from copy import deepcopy
from dataclasses import dataclass, field

from ..core import (
    LinguisticVariable, FuzzyRule, Antecedent, Clause, Consequent, TSKConsequent
)
from ..systems.mamdani import MamdaniSystem


@dataclass
class RuleLearnerConfig:
    """Configuration for the Pittsburgh rule learner GA.

    Attributes
    ----------
    n_rules : int
        Number of rules in each chromosome (rule base size).
    pop_size : int
        Population size.        
    max_generations : int
        Stopping criterion.
    crossover_rate : float
        Pₓ for two-point crossover.
    mutation_rate : float
        Pₘ per gene.
    tournament_size : int
        Tournament selection size.
    elitism : int
        Elite chromosomes preserved each generation.
    complexity_penalty : float
        Weight λ on rule complexity: fitness = error + λ · complexity.
        Encourages compact (fewer non-don't-care) rules.
    dont_care_prob : float
        Probability a gene is initialised as don't-care (0).
    seed : Optional[int]
    verbose : bool
    """
    n_rules: int = 10
    pop_size: int = 40
    max_generations: int = 150
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    tournament_size: int = 3
    elitism: int = 1
    complexity_penalty: float = 0.01
    dont_care_prob: float = 0.3
    seed: Optional[int] = None
    verbose: bool = True


@dataclass
class RuleLearnerResult:
    best_rule_base: List[FuzzyRule]
    best_fitness: float
    history: List[float]
    avg_history: List[float]
    generations_run: int


class PittsburghRuleLearner:
    """Pittsburgh-style GA that learns the entire Mamdani rule base.

    Parameters
    ----------
    input_variables : list of LinguisticVariable
        Input variables with their term sets already defined.
    output_variable : LinguisticVariable
        Output variable with term set defined.
    objective_fn : callable
        fn(system, X, y) -> float   lower = better.
        E.g. RMSE, MAE, or (1 - accuracy) for classification.
    config : RuleLearnerConfig

    Example
    -------
    >>> learner = PittsburghRuleLearner(
    ...     input_variables=[temperature, humidity],
    ...     output_variable=fan_speed,
    ...     objective_fn=my_rmse,
    ...     config=RuleLearnerConfig(n_rules=5, pop_size=30, max_generations=100)
    ... )
    >>> result = learner.fit(X_train, y_train)
    >>> result.best_rule_base   # list of FuzzyRule objects
    >>> # Apply to a new system:
    >>> new_sys = MamdaniSystem("learned")
    >>> for var in [temperature, humidity]: new_sys.add_input(var)
    >>> new_sys.add_output(fan_speed)
    >>> new_sys.add_rules(result.best_rule_base)
    """

    def __init__(self, input_variables: list, output_variable: LinguisticVariable,
                 objective_fn: Callable, config: Optional[RuleLearnerConfig] = None):
        self.input_vars = input_variables
        self.output_var = output_variable
        self.objective_fn = objective_fn
        self.config = config or RuleLearnerConfig()

        # Build term index maps: 0 = don't care, 1..T = term
        self._in_terms = [list(v.terms.keys()) for v in input_variables]
        self._out_terms = list(output_variable.terms.keys())
        self._n_inputs = len(input_variables)
        # Genes per rule: N input genes + 1 output gene
        self._rule_len = self._n_inputs + 1
        # Total chromosome length
        self._chrom_len = self.config.n_rules * self._rule_len

        if self.config.seed is not None:
            np.random.seed(self.config.seed)

    # ── Encoding / Decoding ───────────────────────────────

    def _random_chromosome(self) -> np.ndarray:
        """Integer chromosome: 0=don't-care, 1..T=term index."""
        chrom = np.zeros(self._chrom_len, dtype=int)
        for r in range(self.config.n_rules):
            base = r * self._rule_len
            for i in range(self._n_inputs):
                if np.random.rand() > self.config.dont_care_prob:
                    n_terms = len(self._in_terms[i])
                    chrom[base + i] = np.random.randint(1, n_terms + 1)
            # Output gene — always assigned (no don't-care for output)
            chrom[base + self._n_inputs] = np.random.randint(1, len(self._out_terms) + 1)
        return chrom

    def _decode(self, chrom: np.ndarray) -> List[FuzzyRule]:
        """Convert integer chromosome → list of FuzzyRule objects."""
        rules = []
        for r in range(self.config.n_rules):
            base = r * self._rule_len
            clauses = []
            for i in range(self._n_inputs):
                gene = chrom[base + i]
                if gene == 0:  # don't-care
                    continue
                term_idx = int(gene) - 1
                terms = self._in_terms[i]
                if term_idx >= len(terms):
                    term_idx = len(terms) - 1
                clauses.append(Clause(self.input_vars[i], terms[term_idx]))

            out_gene = chrom[base + self._n_inputs]
            out_idx = max(0, int(out_gene) - 1)
            if out_idx >= len(self._out_terms):
                out_idx = len(self._out_terms) - 1
            out_term = self._out_terms[out_idx]

            if not clauses:
                continue  # skip all-don't-care rules

            ant = Antecedent(clauses, operator="and")
            cons = Consequent(self.output_var, out_term)
            rules.append(FuzzyRule(ant, cons, label=f"R{r+1}"))

        return rules

    def _complexity(self, chrom: np.ndarray) -> float:
        """Count non-don't-care input genes (normalised)."""
        total_genes = self.config.n_rules * self._n_inputs
        non_dc = sum(1 for i in range(self._chrom_len)
                     if (i % self._rule_len) < self._n_inputs and chrom[i] != 0)
        return non_dc / max(total_genes, 1)

    def _evaluate(self, chrom: np.ndarray, X: list, y: list) -> float:
        """Decode chromosome → system → compute objective + complexity penalty."""
        rules = self._decode(chrom)
        if not rules:
            return 1e9

        sys = MamdaniSystem("_eval")
        for v in self.input_vars:
            sys.add_input(v)
        sys.add_output(self.output_var)
        sys.add_rules(rules)

        try:
            err = self.objective_fn(sys, X, y)
        except Exception:
            return 1e9

        penalty = self.config.complexity_penalty * self._complexity(chrom)   # λ · complexity (fraction of non-don't-care genes)
        return err + penalty                                                  # fitness = error + λ·complexity

    # ── Genetic operators ─────────────────────────────────

    def _tournament_select(self, pop, fitness) -> np.ndarray:
        k = self.config.tournament_size
        idx = np.random.choice(len(pop), k, replace=False)
        return pop[idx[np.argmin(fitness[idx])]].copy()

    def _two_point_crossover(self, p1: np.ndarray, p2: np.ndarray):
        """Two-point crossover at rule boundaries."""
        n_rules = self.config.n_rules
        if n_rules < 2:
            return p1.copy(), p2.copy()
        pts = sorted(np.random.choice(n_rules, 2, replace=False))
        cut1 = pts[0] * self._rule_len
        cut2 = pts[1] * self._rule_len
        c1 = np.concatenate([p1[:cut1], p2[cut1:cut2], p1[cut2:]])
        c2 = np.concatenate([p2[:cut1], p1[cut1:cut2], p2[cut2:]])
        return c1, c2

    def _mutate(self, chrom: np.ndarray) -> np.ndarray:
        """Per-gene mutation: randomly reassign term (or don't-care)."""
        mutated = chrom.copy()
        for r in range(self.config.n_rules):
            base = r * self._rule_len
            for i in range(self._n_inputs):
                if np.random.rand() < self.config.mutation_rate:
                    n_terms = len(self._in_terms[i])
                    # 0 = don't-care, 1..T = term
                    mutated[base + i] = np.random.randint(0, n_terms + 1)
            # Mutate output gene (no don't-care allowed)
            if np.random.rand() < self.config.mutation_rate:
                mutated[base + self._n_inputs] = np.random.randint(1, len(self._out_terms) + 1)
        return mutated

    # ── Main loop ─────────────────────────────────────────

    def fit(self, X: list, y: list) -> RuleLearnerResult:
        """Run Pittsburgh GA to learn the rule base.

        Parameters
        ----------
        X : list of dicts
        y : list of floats (regression) or class labels (classification)

        Returns
        -------
        RuleLearnerResult
        """
        cfg = self.config
        pop = np.array([self._random_chromosome() for _ in range(cfg.pop_size)])
        fitness = np.array([self._evaluate(c, X, y) for c in pop])

        best_idx = np.argmin(fitness)
        best_chrom = pop[best_idx].copy()
        best_fit = fitness[best_idx]
        history, avg_history = [], []

        for gen in range(cfg.max_generations):
            new_pop = []

            # Elitism
            if cfg.elitism > 0:
                elite_idx = np.argsort(fitness)[:cfg.elitism]
                for ei in elite_idx:
                    new_pop.append(pop[ei].copy())

            while len(new_pop) < cfg.pop_size:
                p1 = self._tournament_select(pop, fitness)
                p2 = self._tournament_select(pop, fitness)
                if np.random.rand() < cfg.crossover_rate:
                    c1, c2 = self._two_point_crossover(p1, p2)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                new_pop.extend([self._mutate(c1), self._mutate(c2)])

            pop = np.array(new_pop[:cfg.pop_size])
            fitness = np.array([self._evaluate(c, X, y) for c in pop])

            cur_best_idx = np.argmin(fitness)
            if fitness[cur_best_idx] < best_fit:
                best_fit = fitness[cur_best_idx]
                best_chrom = pop[cur_best_idx].copy()

            history.append(best_fit)
            avg_history.append(float(np.mean(fitness)))

            if cfg.verbose and (gen + 1) % 10 == 0:
                print(f"  Gen {gen+1:4d}/{cfg.max_generations}  "
                      f"best={best_fit:.6f}  avg={avg_history[-1]:.6f}  "
                      f"rules={len(self._decode(best_chrom))}")

        best_rules = self._decode(best_chrom)
        return RuleLearnerResult(
            best_rule_base=best_rules,
            best_fitness=best_fit,
            history=history,
            avg_history=avg_history,
            generations_run=cfg.max_generations,
        )
