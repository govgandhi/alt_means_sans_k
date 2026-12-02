"""Check the walkthrough tables and complete the ordinary-walk calibration.

Uses the frozen size grids and graph seeds in sgns_saturation. No embeddings
are trained. Pass --walkthrough PATH to compare its inert JSON to the Git data.
"""

import argparse
import hashlib
import itertools
import json
import re
import subprocess
from pathlib import Path

import numpy as np

import sgns_saturation as original

ROOT = original.ROOT
REV = "a6e6ad38ce2304979801b43c2ab7b6eeb46d3182"
RHO = 0.5


def branch_data(file):
    archived = ROOT / "results/norm_synthesis/sources" / str(file).removeprefix("results/")
    if archived.is_file():
        return json.loads(archived.read_bytes())
    blob = subprocess.check_output(["git", "show", f"{REV}:{file}"], cwd=ROOT)
    return json.loads(blob)


def cycle_log_context(n):
    """Periodize the resolvent on the integer line, then exclude lag zero."""
    j = np.arange(n)
    root = np.sqrt(1 - RHO**2)
    log_a = np.log(RHO / (1 + root))
    log_g = (
        np.logaddexp(j * log_a, (n - j) * log_a)
        - np.log(root)
        - np.log1p(-np.exp(n * log_a))
    )
    log_g[0] = np.log(np.expm1(log_g[0]))
    return log_g + np.log((1 - RHO) / RHO)


def log_walk_series(n, offsets):
    """Sum positive walk powers. Bound each entry's relative residual by 1e-12."""
    log_term = np.full(n, -np.inf)
    log_term[0] = 0
    log_total = np.full(n, -np.inf)
    log_weight = np.log(RHO / len(offsets))
    for lag in range(1, 20_001):
        shifted = [np.roll(log_term, offset) for offset in offsets]
        log_term = np.logaddexp.reduce(shifted) + log_weight
        log_total = np.logaddexp(log_total, log_term + np.log((1 - RHO) / RHO))
        # Every coordinate of the omitted tail is bounded by its total mass.
        if lag * np.log(RHO) - log_total.min() < np.log(1e-12):
            return log_total
    raise ArithmeticError("Could not certify the walk tail")


def walk_readout(n, d, order):
    neighbors = np.flatnonzero(original.circulant_row(n, d, order))
    log_p = cycle_log_context(n) if d == 2 else log_walk_series(n, neighbors)
    # Entrywise residual of P=(1-rho)T + rho TP, including very small entries.
    log_one = np.full(n, -np.inf)
    log_one[neighbors] = np.log((1 - RHO) / d)
    propagated = np.logaddexp.reduce([np.roll(log_p, h) for h in neighbors])
    residual = np.max(abs(log_p - np.logaddexp(log_one, propagated + np.log(RHO / d))))
    np.testing.assert_allclose(np.exp(log_p).sum(), 1, rtol=1e-11)
    if residual > 1e-9:
        raise ArithmeticError(f"Log-probability residual {residual}")
    score = log_p + np.log(n / original.NEGATIVES)
    reflected = score[(-np.arange(n)) % n]
    np.testing.assert_allclose(score, reflected, rtol=0, atol=1e-9)
    # Unique Fourier modes with exact conjugate multiplicities for even n.
    eig = np.fft.rfft((score + reflected) / 2).real
    centered2 = (abs(eig[-1]) + 2 * abs(eig[1:-1]).sum()) / n
    return {
        "degree": d,
        "raw_norm": float(np.sqrt(centered2 + abs(eig[0]) / n)),
        "centered_norm": float(np.sqrt(centered2)),
        "log_equation_residual": float(residual),
    }


def finish_walk_curves():
    small = original.DEFAULT_OUTPUT / "calibration.json.gz"
    large = original.DEFAULT_OUTPUT / "calibration_large.json.gz"
    curves, recovered, overlaps, example = [], [], [], []
    for path in (small, large):
        data = original.read_json(path)
        cells = original.grouped(data["global"], ("n", "seed", "kernel"))
        for (n, seed, kernel), measured in cells.items():
            if kernel != "geometric":
                continue
            mixed = cells[n, seed, "mixture"]
            observed = {r["degree"]: r for r in measured}
            rng = np.random.default_rng(10000 + seed)
            order = np.r_[1, rng.permutation(np.arange(2, n // 2))]
            expected_grid = {r["degree"] for r in mixed}
            missing = expected_grid - observed.keys()
            logged = {
                f["degree"] for f in data["numerical_failures"]
                if (f["n"], f["seed"], f["kernel"]) == (n, seed, kernel)
            }
            assert missing == logged
            first = min(observed)
            check = walk_readout(n, first, order)
            for key in ("raw_norm", "centered_norm"):
                rel = abs(check[key] / observed[first][key] - 1)
                if rel > 2e-4:
                    raise ArithmeticError(f"Disagreement with retained FFT row: {rel}")
                overlaps.append(rel)
            for d in sorted(missing):
                fixed = walk_readout(n, d, order)
                observed[d] = fixed
                recovered.append({"n": n, "seed": seed, **fixed})
            assert observed.keys() == expected_grid
            for name, rows in (("geometric", list(observed.values())), ("mixture", mixed)):
                for metric in ("raw_norm", "centered_norm"):
                    curves.append({"n": n, "seed": seed, "kernel": name,
                                   "metric": metric, **original.peak(rows, metric)})
                if n == 512:
                    example.extend({"seed": seed, "kernel": name, "degree": r["degree"],
                                    "raw_norm": r["raw_norm"]} for r in rows)
    # Check the closed form independently against positive path sums on a cycle.
    for n in (16, 32, 128):
        np.testing.assert_allclose(cycle_log_context(n), log_walk_series(n, (1, n-1)),
                                   rtol=0, atol=1e-10)
    return {
        "curves": curves, "recovered": recovered, "n512": example,
        "max_relative_overlap_error": float(max(overlaps)),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (small, large)},
    }


def collision_check():
    # One input of length one, two zero contexts, q=(1/2,1/2), true target 0.
    # Equal negative IDs accumulate on the same parameter in a grouped gradient.
    trials = list(itertools.product(range(2), repeat=5))
    exact = np.mean([0.25 * (1 + trial.count(1)**2) for trial in trials])
    code = 0.25 * (1 + 5 + 5 * 4 * 0.5)
    assert exact == 2.125 and code == 4.0
    probabilities = []
    for seed in original.SEEDS + (3, 4):
        data = original.read_json(
            ROOT / f"results/training_trajectory/graphs/seed{seed}_t0.json"
        )
        q = np.array(data["noise_probability"])
        # No subsampling, symmetric fixed one-hop window:
        # target and input pair-count marginals coincide on this corpus.
        p = np.array(data["expected_positive_pairs_by_node"], dtype=float)
        p /= p.sum()
        probabilities.append({"seed": seed, "per_draw": float(p @ q),
                              "at_least_one_of_five": float(p @ (1 - (1 - q)**5))})
    return {"enumerated_toy": exact, "unmasked_formula_toy": code,
            "observed_proposals": probabilities}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walkthrough", type=Path)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/norm_synthesis/verified.json")
    args = parser.parse_args()
    tests = branch_data("results/norm_tests/summary.json")
    fresh = {k: v["balanced_norm"] for k, v in tests["fresh"].items()}
    t2 = branch_data("results/norm_theory/t2.json")
    source = {"training_revision": REV}
    if args.walkthrough:
        content = args.walkthrough.read_bytes()
        data = json.loads(re.search(rb"^const DATA = (.+);$", content, re.M)[1])
        # Parser reads only the JSON literal. No attachment code is executed.
        assert data["mech"]["theory"] == t2
        for k in fresh:
            for field in ("range_reused", "range_fresh", "fresh", "reused"):
                assert fresh[k][field] == data["tests"]["fresh"][k][field]
        source["walkthrough_sha256"] = hashlib.sha256(content).hexdigest()
    step_rows = []
    for step in ("0.000625", "0.00125", "0.0025", "0.00625", "0.0125", "0.025"):
        fitted = t2["0.0628"][step]
        step_rows.append({"step": float(step), **{
            model: fitted[model]["gap"] for model in ("gensim", "replica_exact", "flow")
            if model in fitted}})
    result = {"source": source, "training_gaps": step_rows,
              "fresh_profiles": fresh, "walk": finish_walk_curves(),
              "collisions": collision_check()}
    original.write_json(args.output, result)
    for key, rows in original.grouped(result["walk"]["curves"], ("kernel", "metric")).items():
        print(key, "qualified", sum(r["qualifies"] for r in rows), "/", len(rows),
              "degree-two maxima", sum(r["degree"] == 2 for r in rows))
    print(f"Recovered {len(result['walk']['recovered'])} rows; "
          f"max relative overlap error {result['walk']['max_relative_overlap_error']:.2g}")


if __name__ == "__main__":
    main()
