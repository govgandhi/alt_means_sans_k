"""Matched two-means decodings and radius swaps. Labels enter only the score."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sgns_saturation import balanced_factors


def starts(n, seed, count=10):
    rng = np.random.default_rng(seed)
    a = rng.integers(n, size=count)
    b = (a + rng.integers(1,n,size=count)) % n
    return a, b


def two_means(x, anchors):
    """Lloyd iterations for K=2 with the same starting nodes under each swap."""
    x = np.ascontiguousarray(x, dtype=float)
    n = len(x)
    sums = x.sum(axis=0)[:,None]
    c0, c1 = (x[i].T.copy() for i in anchors)
    old = None
    for _ in range(500):
        side = 2*x@(c1-c0) > ((c1-c0)*(c1+c0)).sum(axis=0)
        sizes = side.sum(axis=0)
        for col in np.flatnonzero((sizes==0) | (sizes==n)):
            farthest = ((x - x.mean(axis=0))**2).sum(axis=1).argmax()
            side[farthest,col] = not side[farthest,col]
        if old is not None and np.array_equal(side, old):
            break
        old = side
        sizes = side.sum(axis=0)
        s1 = x.T @ side.astype(float)
        c1 = s1 / sizes
        c0 = (sums-s1) / (n-sizes)
    else:
        raise ArithmeticError("K-means iteration cap")
    between = ((c1**2).sum(axis=0)*sizes + (c0**2).sum(axis=0)*(n-sizes))
    return side[:,between.argmax()].astype(int)


def metric(y, pred, high):
    table = np.bincount(2*y+pred,minlength=4).reshape(2,2)
    row, col = table.sum(axis=1)[:,None], table.sum(axis=0)[None,:]
    n = len(y)
    weight = 1 / np.maximum(np.maximum(row,col),1)
    similarity = (table**2 * weight).sum()/n
    chance = ((row*col/n)**2 * weight).sum()/n
    correct = y == pred
    if correct.mean() < 0.5:
        correct = ~correct
    return {"esim": float((similarity-chance)/(1-chance)), "accuracy": float(correct.mean()),
            "accuracy_hubs": float(correct[high].mean()), "accuracy_others": float(correct[~high].mean())}


def degree_groups(degree):
    order = np.argsort(degree, kind="stable")
    n = len(order)
    high = np.zeros(n,dtype=bool)
    high[order[-max(1,round(n/10)):]] = True
    middle = order[round(.4*n):round(.6*n)]
    return high, middle


def representations(factors):
    native = factors[0]
    balanced, _ = balanced_factors(*factors)
    return {"native":native, "balanced":balanced}


def compare(x0, x1, y, degree, anchors, center=False):
    if center:
        x0, x1 = x0-x0.mean(axis=0), x1-x1.mean(axis=0)
    r0, r1 = (np.linalg.norm(x,axis=1) for x in (x0,x1))
    if min(r0.min(),r1.min()) <= 0:
        raise ValueError("Undefined direction at a zero-length input vector")
    u0, u1 = x0/r0[:,None], x1/r1[:,None]
    high, middle = degree_groups(degree)
    shift = np.log(r1/r0)
    # Equal global scale before exchanging just the hub subset.
    normalized = r1*np.sqrt(np.sum(r0**2)/np.sum(r1**2))
    radii = {"high_log":float(shift[high].mean()), "middle_log":float(shift[middle].mean()),
             "relative_log":float(shift[high].mean()-shift[middle].mean()),
             "high_before":float(r0[high].mean()), "high_after":float(r1[high].mean())}
    scores = {}
    for key,u,r in (("00",u0,r0),("01",u0,r1),("10",u1,r0),("11",u1,r1),
                    ("unit0",u0,None),("unit1",u1,None),
                    ("hub01",u0,np.where(high,normalized,r0)),
                    ("hub10",u1,np.where(high,r0,normalized))):
        pred = two_means(u if r is None else u*r[:,None], anchors)
        scores[key] = metric(y,pred,high)
    return {"scores":scores,"radii":radii}
