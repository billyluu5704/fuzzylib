"""
Shared pytest fixtures for the fuzzylib test suite.

Run from the project root:
    python3 -m pytest tests/

Or with the VR virtualenv python:
    /path/to/python3 -m pytest tests/
"""
import sys
import os

# Make `import fuzzylib` work regardless of CWD.
# __file__ is /…/fuzzylib/tests/conftest.py  →  parent of parent = /…/Documents/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pytest
import numpy as np

from fuzzylib import (
    LinguisticVariable,
    MembershipFunction,
    Clause,
    Antecedent,
    Consequent,
    TSKConsequent,
    FuzzyRule,
    MamdaniSystem,
    TSKSystem,
    trimf,
    gaussmf,
)


# ── Shared linguistic variables ────────────────────────────────


@pytest.fixture
def temperature():
    """Temperature [0, 100] — cold | warm | hot (triangular MFs).

    cold : trimf(a=0,  b=0,   c=50)  → peak at 0,  zero at 50
    warm : trimf(a=0,  b=50,  c=100) → peak at 50
    hot  : trimf(a=50, b=100, c=100) → peak at 100, zero at 50

    Key membership values used in tests:
      temp=0   : cold=1.0, warm=0.0, hot=0.0
      temp=25  : cold=0.5, warm=0.5, hot=0.0
      temp=50  : cold=0.0, warm=1.0, hot=0.0
      temp=75  : cold=0.0, warm=0.5, hot=0.5
      temp=100 : cold=0.0, warm=0.0, hot=1.0
    """
    temp = LinguisticVariable("temperature", universe=(0, 100))
    temp.add_term("cold", MembershipFunction(trimf, dict(a=0,  b=0,   c=50),  name="cold"))
    temp.add_term("warm", MembershipFunction(trimf, dict(a=0,  b=50,  c=100), name="warm"))
    temp.add_term("hot",  MembershipFunction(trimf, dict(a=50, b=100, c=100), name="hot"))
    return temp


@pytest.fixture
def fan_speed():
    """Fan speed [0, 100] — slow | medium | fast (triangular MFs).

    slow   : trimf(a=0,  b=0,   c=50)  centroid ≈ 16.67
    medium : trimf(a=0,  b=50,  c=100) centroid = 50.00
    fast   : trimf(a=50, b=100, c=100) centroid ≈ 83.33
    """
    fan = LinguisticVariable("fan_speed", universe=(0, 100))
    fan.add_term("slow",   MembershipFunction(trimf, dict(a=0,  b=0,   c=50),  name="slow"))
    fan.add_term("medium", MembershipFunction(trimf, dict(a=0,  b=50,  c=100), name="medium"))
    fan.add_term("fast",   MembershipFunction(trimf, dict(a=50, b=100, c=100), name="fast"))
    return fan


@pytest.fixture
def humidity():
    """Humidity [0, 100] — dry | humid (triangular MFs)."""
    hum = LinguisticVariable("humidity", universe=(0, 100))
    hum.add_term("dry",   MembershipFunction(trimf, dict(a=0,  b=0,   c=60),  name="dry"))
    hum.add_term("humid", MembershipFunction(trimf, dict(a=40, b=100, c=100), name="humid"))
    return hum


@pytest.fixture
def mamdani_rules(temperature, fan_speed):
    """Three Mamdani rules:
        R1: IF cold  THEN slow
        R2: IF warm  THEN medium
        R3: IF hot   THEN fast
    """
    r1 = FuzzyRule(
        Antecedent([Clause(temperature, "cold")]),
        Consequent(fan_speed, "slow"),
        label="R1",
    )
    r2 = FuzzyRule(
        Antecedent([Clause(temperature, "warm")]),
        Consequent(fan_speed, "medium"),
        label="R2",
    )
    r3 = FuzzyRule(
        Antecedent([Clause(temperature, "hot")]),
        Consequent(fan_speed, "fast"),
        label="R3",
    )
    return [r1, r2, r3]


@pytest.fixture
def mamdani_system(temperature, fan_speed, mamdani_rules):
    """Pre-built Mamdani fan controller: temperature → fan_speed."""
    sys = MamdaniSystem("fan_controller")
    sys.add_input(temperature).add_output(fan_speed).add_rules(mamdani_rules)
    return sys
