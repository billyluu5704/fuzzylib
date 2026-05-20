"""
fuzzylib — A fuzzy logic library for Python
============================================
Type 1 Mamdani · TSK · Interval Type 2 · Genetic Fuzzy Systems
"""
from .core import (
    LinguisticVariable, Clause, Antecedent, Consequent,
    TSKConsequent, FuzzyRule,
)
from .membership.functions import (
    MembershipFunction, IT2MF,
    trimf, trapmf, gaussmf, gauss2mf, gbellmf, sigmf, zmf, smf, constant,
)
from .systems.mamdani import MamdaniSystem
from .systems.tsk import TSKSystem, IT2MamdaniSystem
from .systems.classifier import FuzzyClassifier, ClassificationRule
from .genetic.tuner import GeneticTuner, GAConfig, GAResult
from .genetic.rule_learner import PittsburghRuleLearner, RuleLearnerConfig, RuleLearnerResult
from .operators.core import (
    t_min, t_product, t_lukasiewicz,
    s_max, s_probsum, s_lukasiewicz,
    centroid, bisector, mean_of_max, weighted_average,
)
__version__ = "0.1.0"
