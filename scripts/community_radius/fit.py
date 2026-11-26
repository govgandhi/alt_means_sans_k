"""Matched full gradients and stochastic updates on one frozen SGNS tape."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

RANK = 16
RATE = 0.025
TIMES = (16, 32)


def pack(centers, positive, negatives):
    """Skip same-target proposals and collect duplicate IDs at their first slot."""
    negatives = np.sort(negatives, axis=1)
    targets = np.column_stack([positive, negatives])
    weight = np.ones_like(targets, dtype=np.uint8)
    for j in range(negatives.shape[1]):
        keep = negatives[:, j] != positive
        if j:
            keep &= negatives[:, j] != negatives[:, j-1]
        weight[:, j+1] = keep * (negatives[:, j:] == negatives[:, j, None]).sum(axis=1)
    return np.ascontiguousarray(np.column_stack([centers, targets]), dtype=np.int32), weight


class Objective:
    def __init__(self, pairs, weights):
        self.pairs = np.ascontiguousarray(pairs, dtype=np.int32)
        self.weights = np.ascontiguousarray(weights, dtype=np.uint8)
        lib = ct.CDLL(str(Path(os.environ["RADIUS_SGNS_LIB"]).resolve()))
        ptr = np.ctypeslib.ndpointer
        ids, mult = ptr(np.int32, flags="C"), ptr(np.uint8, flags="C")
        factors = ptr(np.float64, flags="C")
        self.full = lib.full_gradient
        self.full.argtypes = [ct.c_int, ct.c_int, ids, mult, factors, factors, ct.c_double, ct.c_int]
        self.full.restype = ct.c_double
        self.stochastic = lib.stochastic_epoch
        self.stochastic.argtypes = [ct.c_int, ct.c_int, ids, mult, ids, factors, ct.c_double]
        self.stochastic.restype = None

    def evaluate(self, x, eta, measure=False):
        n = x.shape[1]
        assert x.shape == (2, n, RANK)
        g = np.empty_like(x)
        value = self.full(n, len(self.pairs), self.pairs, self.weights, x, g, eta, int(measure))
        # Dimensionless time t = cumulative epoch step size times pairs / node.
        return value / len(self.pairs), g * (n / len(self.pairs))

    def midpoint(self, initial, eta, dt, times=TIMES):
        """Second-order midpoint integration at a common finite training time."""
        x = initial.copy()
        result = {}
        step = 0
        for t in times:
            target = round(t / dt)
            assert np.isclose(target*dt, t)
            for _ in range(step, target):
                _, g = self.evaluate(x, eta)
                _, mid = self.evaluate(x - (dt/2)*g, eta)
                x -= dt*mid
            if not np.all(np.isfinite(x)):
                raise ArithmeticError("Nonfinite full-gradient fit")
            result[t] = x.copy()
            step = target
        return result

    def flows(self, initial, eta, times=TIMES, rtol=2e-6, atol=1e-8):
        def velocity(t, flat):
            return -self.evaluate(flat.reshape(initial.shape), eta)[1].ravel()

        sol = solve_ivp(velocity, (0,times[-1]), initial.ravel(), method="DOP853",
                        t_eval=times, rtol=rtol, atol=atol)
        if not sol.success or len(sol.t) != len(times) or not np.isfinite(sol.y).all():
            raise ArithmeticError(sol.message)
        self.nfev = sol.nfev
        return {t: np.ascontiguousarray(row.reshape(initial.shape)) for t,row in zip(times,sol.y.T)}

    def sgd(self, initial, rng, times=TIMES):
        x = initial.copy()
        n = x.shape[1]
        result = {}
        epoch = 0
        for t in times:
            target = round(t*n/(RATE*len(self.pairs)))
            assert np.isclose(target*RATE*len(self.pairs)/n, t)
            for _ in range(epoch, target):
                order = rng.permutation(len(self.pairs)).astype(np.int32)
                self.stochastic(n, len(order), self.pairs, self.weights, order, x, RATE)
            result[t] = x.copy()
            epoch = target
        return result


def initialize(n, rng):
    x = np.zeros((2, n, RANK))
    x[0] = rng.uniform(-1/RANK, 1/RANK, (n, RANK))
    return x
