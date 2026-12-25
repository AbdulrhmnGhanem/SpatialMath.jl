"""Time common operations of spatialmath-python.

The operations and inputs are those of benchmarks.jl. Run with

    python benchmark/benchmarks.py
"""

from math import inf, sin
from time import perf_counter

import numpy as np
from spatialmath import SE3, SO3, Twist3, UnitQuaternion
from spatialmath.spline import BSplineSE3

INPUTS = 100  # different inputs per operation
BUDGET = 0.5  # seconds per operation


def mintime(f, inputs):
    """Nanoseconds per call of f, the minimum over samples of one call per input."""
    best = inf
    stop = perf_counter() + BUDGET
    while perf_counter() < stop:
        t0 = perf_counter()
        for x in inputs:
            f(x)
        best = min(best, perf_counter() - t0)
    return best / len(inputs) * 1e9


def total(x):
    """Sum of the elements of a result, to compare with the other script."""
    if isinstance(x, UnitQuaternion):
        x = x.vec
    return np.sum(getattr(x, "A", x))


def report(name, f, inputs):
    check = round(float(total(f(inputs[0]))), 9)
    print(f"{name:34}{mintime(f, inputs):10.1f} ns   check {check}")


def pose(i):
    return SE3.Trans(0.1 * i, -0.2, 0.3) * SE3.RPY(0.01 * i, 0.2, -0.3)


def main():
    indices = range(1, INPUTS + 1)
    X = [pose(i) for i in indices]
    Y = SE3.Trans(1, 2, 3) * SE3.RPY(0.5, -0.4, 1.1)
    S = [Twist3(x) for x in X]
    q = [UnitQuaternion(x) for x in X]
    r = UnitQuaternion(Y)
    s = [i / (INPUTS + 1) for i in indices]
    p = np.array([1.0, -2.0, 0.5])
    P = np.array([[sin(i * j) for j in range(1, 1001)] for i in range(1, 4)])
    w = [np.array([0.01 * i, 0.2, -0.3]) for i in indices]
    curve = BSplineSE3([pose(10 * i) for i in range(1, 9)])

    report("compose: X * Y", lambda X: X * Y, X)
    report("invert: X.inv()", lambda X: X.inv(), X)
    report("transform 1 point: X * p", lambda X: X * p, X)
    report("transform 1000 points: X * P", lambda X: X * P, X)
    report("exponential: SO3.Exp(w)", lambda w: SO3.Exp(w), w)
    report("logarithm: X.log(twist=True)", lambda X: X.log(twist=True), X)
    report("from RPY: SE3.RPY(r, p, y)", lambda a: SE3.RPY(a, 0.2, -0.3), s)
    report("to RPY: X.rpy()", lambda X: X.rpy(), X)
    report("slerp: q.interp(r, 0.3)", lambda q: q.interp(r, 0.3), q)
    report("interpolate: X.interp(Y, 0.3)", lambda X: X.interp(Y, 0.3), X)
    report("adjoint: X.Ad()", lambda X: X.Ad(), X)
    report("twist exponential: S.exp()", lambda S: S.exp(), S)
    report("B-spline: curve(t)", lambda t: curve(t), s)


if __name__ == "__main__":
    main()
