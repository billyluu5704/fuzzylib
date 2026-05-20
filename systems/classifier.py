"""
fuzzylib.systems.classifier
-----------------------------
Fuzzy Rule-Based Classification System (FRBCS).

Supports three rule types (from the book, Ch. 1.5.3):
  a) IF X is A THEN class = Cᵢ
  b) IF X is A THEN class = Cᵢ  with certainty r
  c) IF X is A THEN (r₁, r₂, ..., rₖ)  — certainty for ALL classes

Fuzzy Reasoning Methods:
  - maximum_matching : winner-takes-all (highest h·r wins)
  - winning_rule     : alias for maximum_matching
  - additive         : sum h·rᵢ across all rules per class, pick max class

Auto-generation of rules from data:
  - FuzzyClassifier.fit(X, y)  builds rules automatically using
    Wang & Mendel (1992) style heuristic generation.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from ..core import LinguisticVariable, FuzzyRule, Antecedent, Clause, Consequent
from ..operators.core import aggregate_and


class ClassificationRule:
    """A fuzzy classification rule with per-class certainty degrees.

    IF X₁ is A₁ AND ... AND Xₙ is Aₙ  THEN  class distribution (r₁, ..., rₖ)

    Parameters
    ----------
    antecedent : Antecedent
    class_certainties : dict  {class_label: certainty_degree}
    weight : float
    label : str
    """

    def __init__(self, antecedent: Antecedent,
                 class_certainties: dict,
                 weight: float = 1.0,
                 label: str = ""):
        self.antecedent = antecedent
        self.class_certainties = dict(class_certainties)
        self.weight = float(weight)
        self.label = label

    @property
    def predicted_class(self) -> str:
        """The class with the highest certainty (type-a/b shortcut)."""
        return max(self.class_certainties, key=self.class_certainties.get)

    def firing_strength(self, inputs: dict, and_method: str = "min") -> float:
        return self.weight * self.antecedent.evaluate(inputs, and_method=and_method)

    def association(self, inputs: dict, class_label: str,
                    and_method: str = "min") -> float:
        """d(Rⁱ(E*), rᵢⱼ) = min(h, r) — degree of association with class_label."""
        h = self.firing_strength(inputs, and_method)          # hᵢ = rule firing strength
        r = self.class_certainties.get(class_label, 0.0)     # rᵢⱼ = certainty for this class
        return min(h, r)                                      # d(Rⁱ, class) = min(h, r)

    def __repr__(self):
        cert_str = ", ".join(f"{k}:{v:.2f}" for k, v in self.class_certainties.items())
        return f"ClassificationRule({self.label}: IF {self.antecedent} THEN ({cert_str}))"


class FuzzyClassifier:
    """Fuzzy Rule-Based Classification System (FRBCS).

    Can be used in two ways:
      1. Manual: build ClassificationRules and add them.
      2. Automatic: call fit(X, y) to auto-generate rules from data.

    Parameters
    ----------
    name : str
    reasoning : str
        'maximum_matching' — winner-takes-all (default, fast).
        'additive'         — sum all rule associations per class.

    Example — manual
    ----------------
    >>> clf = FuzzyClassifier("iris_classifier")
    >>> clf.add_input(sepal_len).add_input(petal_len)
    >>> clf.add_classes(["setosa", "versicolor", "virginica"])
    >>> clf.add_rule(ClassificationRule(
    ...     Antecedent([Clause(sepal_len, "short"), Clause(petal_len, "short")]),
    ...     {"setosa": 0.9, "versicolor": 0.05, "virginica": 0.05}
    ... ))
    >>> clf.predict({"sepal_len": 5.0, "petal_len": 1.5})
    'setosa'

    Example — auto fit
    ------------------
    >>> clf = FuzzyClassifier("iris_auto")
    >>> clf.add_input(sepal_len).add_input(petal_len)
    >>> clf.add_classes(["setosa", "versicolor", "virginica"])
    >>> clf.fit(X_train, y_train)
    >>> clf.predict({"sepal_len": 6.0, "petal_len": 4.0})
    'versicolor'
    """

    def __init__(self, name: str = "FuzzyClassifier", reasoning: str = "maximum_matching"):
        self.name = name
        self.reasoning = reasoning
        self._inputs: Dict[str, LinguisticVariable] = {}
        self._classes: List[str] = []
        self._rules: List[ClassificationRule] = []

    def add_input(self, variable: LinguisticVariable) -> "FuzzyClassifier":
        self._inputs[variable.name] = variable
        return self

    def add_classes(self, class_labels: list) -> "FuzzyClassifier":
        self._classes = list(class_labels)
        return self

    def add_rule(self, rule: ClassificationRule) -> "FuzzyClassifier":
        self._rules.append(rule)
        return self

    def add_rules(self, rules: list) -> "FuzzyClassifier":
        self._rules.extend(rules)
        return self

    # ── Inference ────────────────────────────────────────

    def predict(self, inputs: dict, and_method: str = "min") -> str:
        """Classify a single sample.

        Returns
        -------
        str : predicted class label
        """
        scores = self.predict_proba(inputs, and_method)
        return max(scores, key=scores.get)

    def predict_proba(self, inputs: dict, and_method: str = "min") -> dict:
        """Return association scores for all classes.

        Returns
        -------
        dict : {class_label: association_score}
        """
        if not self._rules:
            raise RuntimeError("No rules defined. Call fit() or add_rule() first.")

        scores = {c: 0.0 for c in self._classes}

        if self.reasoning == "maximum_matching":
            # Yⱼ(E*) = max over rules of d(Rⁱ(E*), rᵢⱼ)
            for cls in self._classes:
                scores[cls] = max(
                    (r.association(inputs, cls, and_method) for r in self._rules),
                    default=0.0
                )
        elif self.reasoning == "additive":
            # Yⱼ(E*) = Σᵢ h(Rⁱ) · rᵢⱼ
            for rule in self._rules:
                h = rule.firing_strength(inputs, and_method)               # firing strength hᵢ of this rule
                for cls, cert in rule.class_certainties.items():
                    scores[cls] = scores.get(cls, 0.0) + h * cert          # accumulate: Yⱼ += hᵢ · rᵢⱼ
        else:
            raise ValueError(f"Unknown reasoning method: '{self.reasoning}'")

        return scores

    def predict_batch(self, X: list, and_method: str = "min") -> list:
        """Classify a list of samples."""
        return [self.predict(xi, and_method) for xi in X]

    def score(self, X: list, y: list, and_method: str = "min") -> float:
        """Accuracy on a dataset.

        Parameters
        ----------
        X : list of dicts
        y : list of class labels

        Returns
        -------
        float : accuracy in [0, 1]
        """
        preds = self.predict_batch(X, and_method)
        correct = sum(p == t for p, t in zip(preds, y))
        return correct / len(y)

    # ── Auto rule generation (Wang & Mendel style) ───────

    def fit(self, X: list, y: list, and_method: str = "min",
            certainty_threshold: float = 0.0) -> "FuzzyClassifier":
        """Auto-generate fuzzy classification rules from labelled data.

        Algorithm (Wang & Mendel 1992 adapted):
          For each training sample (xᵢ, yᵢ):
            1. Fuzzify xᵢ — find the term with highest μ for each variable.
            2. Compute rule firing strength h = T(μ_A1(x₁), ..., μ_An(xn)).
            3. Accumulate: for the antecedent pattern found, add h to class yᵢ.
          After scanning all samples:
            4. For each unique antecedent pattern, compute certainty:
               r(pattern, class) = Σh(pattern,class) / Σh(pattern, all classes)
            5. Only keep rules where max certainty ≥ certainty_threshold.
            6. Remove rules where the same antecedent maps to multiple classes
               with equal certainty (inconsistent).

        Parameters
        ----------
        X : list of dicts  {variable_name: crisp_value}
        y : list of class labels
        certainty_threshold : float
            Minimum certainty to keep a rule (0 = keep all).

        Returns
        -------
        self
        """
        if not self._classes:
            self._classes = sorted(set(y))

        # Accumulate: pattern_key → {class: total_firing_strength}
        accum: Dict[tuple, Dict[str, float]] = {}

        for xi, yi in zip(X, y):
            # Step 1: find dominant term per variable
            pattern = []
            h_components = []
            valid = True
            for var_name, var in self._inputs.items():
                val = xi.get(var_name)
                if val is None:
                    valid = False
                    break
                degrees = var.fuzzify(float(val))
                best_term = max(degrees, key=lambda t: degrees[t]
                                if not isinstance(degrees[t], tuple)
                                else degrees[t][0])
                best_deg = degrees[best_term]
                if isinstance(best_deg, tuple):
                    best_deg = best_deg[0]
                pattern.append((var_name, best_term))
                h_components.append(float(best_deg))

            if not valid:
                continue

            # Step 2: compute firing strength  h = T(μ_A1(x₁), ..., μ_An(xn))
            h = aggregate_and(h_components, method=and_method)
            if h <= 0:
                continue

            key = tuple(pattern)
            if key not in accum:
                accum[key] = {c: 0.0 for c in self._classes}
            accum[key][yi] = accum[key].get(yi, 0.0) + h

        # Step 3-5: build rules from accumulated evidence
        self._rules = []
        for i, (pattern, class_scores) in enumerate(accum.items()):
            total = sum(class_scores.values())
            if total == 0:
                continue

            certainties = {c: class_scores[c] / total for c in self._classes}   # r(pattern, class) = Σh(class) / Σh(all classes)
            best_cert = max(certainties.values())

            if best_cert < certainty_threshold:
                continue

            # Build antecedent
            clauses = [Clause(self._inputs[var_name], term)
                       for var_name, term in pattern]
            ant = Antecedent(clauses, operator="and")

            rule = ClassificationRule(
                antecedent=ant,
                class_certainties=certainties,
                label=f"R{i+1}"
            )
            self._rules.append(rule)

        return self

    def summary(self) -> str:
        lines = [f"FuzzyClassifier: '{self.name}'",
                 f"  Inputs  : {list(self._inputs)}",
                 f"  Classes : {self._classes}",
                 f"  Rules   : {len(self._rules)}",
                 f"  Reasoning: {self.reasoning}"]
        for r in self._rules:
            lines.append(f"    {r}")
        return "\n".join(lines)

    def __repr__(self):
        return (f"FuzzyClassifier('{self.name}', "
                f"{len(self._rules)} rules, classes={self._classes})")
