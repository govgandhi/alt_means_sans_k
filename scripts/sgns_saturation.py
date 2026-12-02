"""Exact SGNS saturation and a fixed-background hub intervention.

Run with the pinned analysis/sgns_saturation_requirements.txt environment.
Stages are resumable; no historical experiment outputs are overwritten.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, xlogy
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/sgns_saturation"
NODES = (128, 256, 512)
COMMUNITIES = (32, 64)
SEEDS = (0, 1, 2)
RANK = 16
NEGATIVES = 5


def digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def read_json(path: Path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def provenance() -> dict:
    paths = [
        Path(__file__),
        ROOT / "analysis/sgns_saturation_protocol.md",
        ROOT / "analysis/sgns_saturation_requirements.txt",
    ]
    return {
        "sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
        "python": platform.python_version(),
        "packages": {
            p: version(p) for p in ("numpy", "scipy", "matplotlib", "threadpoolctl")
        },
    }


def occupancy_shape(p: np.ndarray | float, beta: float = 0.5):
    """Exact centered squared score contrast per context coordinate."""
    p = np.asarray(p)
    return p * (1 - p) * np.log1p(beta / ((1 - beta) * p)) ** 2


def circulant_row(n: int, degree: int, order: np.ndarray) -> np.ndarray:
    row = np.zeros(n)
    pairs = degree // 2
    selected = order[:pairs]
    row[selected] = row[-selected] = 1
    if degree % 2:
        row[n // 2] = 1
    if row.sum() != degree:
        raise AssertionError("Invalid circulant degree")
    return row


def degree_grid(n: int, count: int = 17) -> np.ndarray:
    return np.unique(np.rint(np.geomspace(1, n - 1, count)).astype(int))


def calibration_degrees(n: int) -> np.ndarray:
    values = np.concatenate(
        [np.geomspace(2, n - 2, 55), np.linspace(0.03 * n, 0.5 * n, 75)]
    )
    even = np.clip(2 * np.rint(values / 2).astype(int), 2, n - 2)
    return np.unique(np.r_[even, n - 1])


def spectral_circulant_norm(row: np.ndarray) -> dict:
    eig = np.fft.fft(row)
    if np.max(abs(eig.imag)) > 1e-9:
        raise AssertionError("Score matrix is not symmetric circulant")
    eig = eig.real
    raw2 = np.mean(abs(eig))
    centered2 = raw2 - abs(eig[0]) / len(eig)
    return {
        "raw_norm": float(np.sqrt(max(raw2, 0))),
        "centered_norm": float(np.sqrt(max(centered2, 0))),
    }


def run_calibration(output: Path, large: bool = False) -> None:
    records = []
    failures = []
    global_sizes = (4096, 8192) if large else (128, 256, 512, 1024, 2048)
    local_sizes = (1024, 2048, 4096) if large else (256, 512, 1024)
    block_sizes = (128, 256, 512) if large else (32, 64, 128)
    for n in global_sizes:
        for seed in range(5):
            rng = np.random.default_rng(10000 + seed)
            order = np.r_[1, rng.permutation(np.arange(2, n // 2))]
            for d in calibration_degrees(n):
                a = circulant_row(n, int(d), order)
                for kernel in ("mixture", "geometric"):
                    if kernel == "mixture":
                        p = 0.5 * a / d + 0.5 / n
                    else:
                        eig = np.fft.fft(a / d)
                        p = np.fft.ifft(0.5 * eig / (1 - 0.5 * eig)).real
                    if p.min() <= 1e-12 * p.max():
                        failures.append(
                            {
                                "n": n,
                                "seed": seed,
                                "degree": int(d),
                                "kernel": kernel,
                                "min_p": float(p.min()),
                                "reason": "support below relative precision threshold",
                            }
                        )
                        continue
                    # Enforce the exact reflection symmetry after the FFT solve.
                    # This changes only roundoff; no pseudocounts are introduced.
                    mirror = (-np.arange(n)) % n
                    np.testing.assert_allclose(p, p[mirror], atol=1e-14)
                    p = (p + p[mirror]) / 2
                    np.testing.assert_allclose(p.sum(), 1, atol=1e-12)
                    m = np.log(n * p / NEGATIVES)
                    metrics = spectral_circulant_norm(m)
                    records.append(
                        {
                            "n": n,
                            "s": n,
                            "seed": seed,
                            "degree": int(d),
                            "kernel": kernel,
                            **metrics,
                        }
                    )
    local = []
    for n in local_sizes:
        for s in block_sizes:
            for seed in range(5):
                rng = np.random.default_rng(20000 + seed)
                order = np.r_[1, rng.permutation(np.arange(2, s // 2))]
                for tau in (0.001, 0.01, 0.1):
                    for d in calibration_degrees(s):
                        a = circulant_row(s, int(d), order)
                        p = (1 - tau) * (0.5 * a / d + 0.5 / s) + tau / n
                        outside = np.log(tau / NEGATIVES)
                        block = np.log(n * p / NEGATIVES) - outside
                        eig = np.fft.fft(block).real
                        common = eig[0] + n * outside
                        community2 = (n // s - 1) * abs(eig[0]) / n
                        residual2 = float(np.sum(abs(eig[1:])) / s)
                        local.append(
                            {
                                "n": n,
                                "s": s,
                                "seed": seed,
                                "tau": tau,
                                "degree": int(d),
                                "raw_norm": float(
                                    np.sqrt(abs(common) / n + community2 + residual2)
                                ),
                                "centered_norm": float(np.sqrt(community2 + residual2)),
                                "residual_norm": float(np.sqrt(residual2)),
                                "community_norm": float(np.sqrt(community2)),
                            }
                        )
    optimum = minimize_scalar(
        lambda p: -occupancy_shape(p), bounds=(1e-8, 1 - 1e-8), method="bounded"
    )
    filename = "calibration_large.json.gz" if large else "calibration.json.gz"
    write_json(
        output / filename,
        {
            "provenance": provenance(),
            "global": records,
            "local": local,
            "numerical_failures": failures,
            "analytic_peak_fraction": float(optimum.x),
        },
    )
    print(
        f"calibration: {len(records)} global, {len(local)} local, "
        f"{len(failures)} numerical failures; p*={optimum.x:.6f}",
        flush=True,
    )


def background_graph(n: int, s: int, seed: int):
    if n % s or s >= n:
        raise ValueError("Equal proper communities required")
    rng = np.random.default_rng(np.random.SeedSequence([20261113, n, s, seed]))
    group = np.arange(n) // s
    probabilities = np.where(
        group[:, None] == group, 12 * 0.9 / (s - 1), 12 * 0.1 / (n - s)
    )
    np.fill_diagonal(probabilities, 0)
    for attempt in range(100):
        a = np.triu(rng.random((n, n)) < probabilities, 1)
        a = (a + a.T).astype(float)
        a[0] = a[:, 0] = 0
        if connected_components(a[1:, 1:])[0] == 1:
            break
    else:
        raise RuntimeError("No connected background in 100 attempts")
    weights = np.where(group[1:] == 0, 9 * (n - s) / (s - 1), 1)
    order = 1 + np.argsort(-np.log(rng.random(n - 1)) / weights)
    return a, order, group, attempt + 1


def add_hub(background: np.ndarray, order: np.ndarray, d: int) -> np.ndarray:
    a = background.copy()
    a[0, order[:d]] = a[order[:d], 0] = 1
    return a


def context_kernel(a: np.ndarray, kernel: str = "geometric"):
    degree = a.sum(axis=1)
    if np.min(degree) <= 0:
        raise ValueError("Connected, nontrivial graph required")
    pi = degree / degree.sum()
    normalized = a / np.sqrt(degree[:, None] * degree[None, :])
    if kernel == "geometric":
        symmetric = solve(
            np.eye(len(a)) - 0.5 * normalized, 0.5 * normalized, assume_a="pos"
        )
    elif kernel == "window10":
        eig, vec = eigh(normalized)
        weights = sum(eig**lag for lag in range(1, 11)) / 10
        symmetric = (vec * weights) @ vec.T
    else:
        raise ValueError(kernel)
    p = symmetric * np.sqrt(degree[None, :] / degree[:, None])
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-12)
    np.testing.assert_allclose(pi[:, None] * p, (pi[:, None] * p).T, atol=2e-14)
    if np.min(p) <= 0:
        raise ValueError(f"Nonpositive context probability {p.min()}; no smoothing")
    return p, pi, degree


def balanced_factors(u: np.ndarray, v: np.ndarray):
    qu, ru = np.linalg.qr(u)
    qv, rv = np.linalg.qr(v)
    left, singular, right = np.linalg.svd(ru @ rv.T, full_matrices=False)
    return (qu @ left) * np.sqrt(singular), (qv @ right.T) * np.sqrt(singular)


def factor_metrics(u: np.ndarray, group: np.ndarray) -> dict:
    centered = u - u.mean(0)
    own = centered[(group == 0) & (np.arange(len(group)) != 0)].mean(0)
    norms = np.linalg.norm(u, axis=1)
    centered_norms = np.linalg.norm(centered, axis=1)
    cosine = np.dot(centered[0], own) / (centered_norms[0] * np.linalg.norm(own))
    return {
        "raw_norm": float(norms[0]),
        "centered_norm": float(centered_norms[0]),
        "rms_norm": float(np.sqrt(np.mean(norms**2))),
        "rms_centered_norm": float(np.sqrt(np.mean(centered_norms**2))),
        "community_cosine": float(cosine),
        "community_projection": float(np.dot(centered[0], own) / np.linalg.norm(own)),
    }


def loss_gradient(x: np.ndarray, positive: np.ndarray, negative: np.ndarray, rank: int):
    n = len(positive)
    u, v = x.reshape(2, n, rank)
    m = u @ v.T
    loss = np.sum(positive * np.logaddexp(0, -m) + negative * np.logaddexp(0, m))
    derivative = -positive * expit(-m) + negative * expit(m)
    grad = np.stack([derivative @ v, derivative.T @ u]).ravel()
    return float(loss), grad


def free_loss(positive: np.ndarray, negative: np.ndarray) -> float:
    total = positive + negative
    return float(
        np.sum(
            xlogy(total, total) - xlogy(positive, positive) - xlogy(negative, negative)
        )
    )


def exact_factors(p: np.ndarray, pi: np.ndarray):
    m = np.log(p / (NEGATIVES * pi))
    np.testing.assert_allclose(m, m.T, atol=1e-8)
    eigenvalues, vectors = eigh((m + m.T) / 2)
    u = vectors * np.sqrt(abs(eigenvalues))
    v = u * np.sign(eigenvalues)
    return m, eigenvalues, u, v


def exact_metrics(p: np.ndarray, pi: np.ndarray, group: np.ndarray):
    m, eig, u, v = exact_factors(p, pi)
    positive = pi[:, None] * p
    negative = NEGATIVES * pi[:, None] * pi
    optimum = free_loss(positive, negative)
    loss = float(np.sum(positive * np.logaddexp(0, -m) + negative * np.logaddexp(0, m)))
    if abs(loss - optimum) > 1e-11:
        raise AssertionError("Exact target does not attain SGNS free-score optimum")
    return {
        **factor_metrics(u, group),
        "free_loss": optimum,
        "optimal_loss_error": abs(loss - optimum),
        "score_gradient_max": float(
            np.max(abs(-positive * expit(-m) + negative * expit(m)))
        ),
        "min_context_probability": float(p.min()),
        "context_kl": float(np.sum(p[0] * np.log(p[0] / pi))),
        "target_sha256": digest(m),
    }


def fit_target(p, pi, group, start: str, seed: int, rank: int = RANK):
    n = len(p)
    positive = pi[:, None] * p
    negative = NEGATIVES * pi[:, None] * pi
    optimum = free_loss(positive, negative)
    if start == "spectral":
        _, eig, u, v = exact_factors(p, pi)
        selected = np.argsort(abs(eig))[-rank:]
        u, v = u[:, selected], v[:, selected]
    elif start == "random":
        rng = np.random.default_rng(seed)
        u, v = rng.normal(scale=0.05, size=(2, n, rank))
    else:
        raise ValueError(start)
    x = np.stack([u, v]).ravel()
    snapshots = []
    for cap in (1200, 300):
        result = minimize(
            loss_gradient,
            x,
            args=(positive, negative, rank),
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": cap,
                "maxfun": 15000,
                "maxls": 40,
                "gtol": 1e-8,
                "ftol": 1e-13,
                "maxcor": 10,
            },
        )
        u, v = balanced_factors(*result.x.reshape(2, n, rank))
        x = np.stack([u, v]).ravel()
        loss, grad = loss_gradient(x, positive, negative, rank)
        snapshots.append(
            {
                **factor_metrics(u, group),
                "loss": loss,
                "loss_gap": loss - optimum,
                "gradient_max": float(max(abs(grad))),
                "iterations": int(result.nit),
                "success": bool(result.success),
                "message": str(result.message),
            }
        )
    drift = abs(snapshots[-1]["raw_norm"] / snapshots[-2]["raw_norm"] - 1)
    centered_drift = abs(
        snapshots[-1]["centered_norm"] / snapshots[-2]["centered_norm"] - 1
    )
    final = snapshots[-1]
    scores = u @ v.T
    estimate = pi[None, :] * np.exp(scores - scores.max(1, keepdims=True))
    estimate /= estimate.sum(1, keepdims=True)
    return (
        {
            **final,
            "start": start,
            "rank": rank,
            "snapshots": snapshots,
            "norm_drift": float(drift),
            "centered_norm_drift": float(centered_drift),
            "stable": bool(
                drift <= 0.01
                and centered_drift <= 0.01
                and final["gradient_max"] <= 1e-6
            ),
            "hub_context_tv": float(np.sum(abs(estimate[0] - p[0])) / 2),
            "factor_sha256": digest(np.stack([u, v])),
            "target_sha256": digest(np.log(p / (NEGATIVES * pi))),
        },
        u,
        v,
    )


def hub_job(args):
    output, n, s, seed, stage = args
    output = Path(output)
    dest = output / stage / f"n{n}_s{s}_seed{seed}.json.gz"
    if dest.exists():
        return f"existing {stage} n={n} s={s} seed={seed}"
    started = time.monotonic()
    with threadpool_limits(1):
        background, order, group, attempts = background_graph(n, s, seed)
        rows, failures = [], []
        for degree in degree_grid(n):
            a = add_hub(background, order, int(degree))
            base = {
                "n": n,
                "s": s,
                "seed": seed,
                "degree": int(degree),
                "within_neighbors": int(np.sum(group[order[:degree]] == 0)),
                "adjacency_sha256": digest(a),
            }
            if stage == "hub":
                for kernel in ("geometric", "window10"):
                    try:
                        p, pi, _ = context_kernel(a, kernel)
                        rows.append(
                            {**base, "kernel": kernel, **exact_metrics(p, pi, group)}
                        )
                    except ValueError as exc:
                        failures.append({**base, "kernel": kernel, "error": str(exc)})
            else:
                p, pi, _ = context_kernel(a)
                for start in ("spectral", "random"):
                    fit, u, v = fit_target(
                        p, pi, group, start, 400000 + 1000 * seed + int(degree)
                    )
                    rows.append({**base, "kernel": "geometric", **fit})
                    if n == 256 and s == 64 and seed == 0:
                        folder = output / "factors"
                        folder.mkdir(exist_ok=True, parents=True)
                        np.savez_compressed(
                            folder / f"d{degree}_{start}.npz",
                            u=u,
                            v=v,
                            degree=a.sum(1),
                            pi=pi,
                        )
            print(f"{stage} n={n} s={s} seed={seed} degree={degree}", flush=True)
        write_json(
            dest,
            {
                "provenance": provenance(),
                "n": n,
                "s": s,
                "seed": seed,
                "attempts": attempts,
                "background_sha256": digest(background),
                "neighbor_order": order.tolist(),
                "records": rows,
                "failures": failures,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
    return f"finished {stage} n={n} s={s} seed={seed} ({len(rows)} records)"


def peak(rows: list[dict], metric: str) -> dict:
    rows = sorted(rows, key=lambda row: row["degree"])
    values = np.array([row[metric] for row in rows])
    best = int(np.argmax(values))
    prominence = float((values[best] - max(values[0], values[-1])) / values[best])
    return {
        "degree": rows[best]["degree"],
        "height": float(values[best]),
        "prominence": prominence,
        "interior": bool(0 < best < len(rows) - 1),
        "qualifies": bool(0 < best < len(rows) - 1 and prominence >= 0.05),
    }


def grouped(records, keys):
    result = {}
    for row in records:
        key = tuple(row[k] for k in keys)
        result.setdefault(key, []).append(row)
    return result


def summarize(output: Path) -> None:
    calibration = read_json(output / "calibration.json.gz")
    summary = {
        "analytic_peak_fraction": calibration["analytic_peak_fraction"],
        "calibration_numerical_failures": calibration["numerical_failures"],
    }
    for name, keys, metric in (
        ("global", ("kernel", "n", "seed"), "centered_norm"),
        ("local", ("tau", "n", "s", "seed"), "residual_norm"),
    ):
        peaks = []
        for key, rows in grouped(calibration[name], keys).items():
            labels = dict(zip(keys, key))
            result = peak(rows, metric)
            complete = name != "global" or not any(
                all(failure[k] == labels[k] for k in ("kernel", "n", "seed"))
                for failure in calibration["numerical_failures"]
            )
            peaks.append(
                {
                    **labels,
                    **result,
                    "complete_curve": complete,
                    "observed_qualifies": result["qualifies"],
                    "qualifies": bool(result["qualifies"] and complete),
                }
            )
        summary[name + "_peaks"] = peaks
    for stage in ("hub", "fit"):
        records, failures = [], []
        for path in sorted((output / stage).glob("*.json.gz")):
            data = read_json(path)
            records += data["records"]
            failures += data["failures"]
        if not records:
            continue
        peaks = []
        keys = ("kernel", "n", "s", "seed") + (("start",) if stage == "fit" else ())
        for key, rows in grouped(records, keys).items():
            for metric in ("raw_norm", "centered_norm"):
                peaks.append(
                    {**dict(zip(keys, key)), "metric": metric, **peak(rows, metric)}
                )
        summary[stage] = {"count": len(records), "failures": failures, "peaks": peaks}
        if stage == "fit":
            summary[stage]["stable_count"] = sum(r["stable"] for r in records)
            differences = []
            for key, pair in grouped(records, ("n", "s", "seed", "degree")).items():
                if len(pair) != 2:
                    raise AssertionError("Missing initialization")
                a, b = pair
                differences.append(
                    {
                        **dict(zip(("n", "s", "seed", "degree"), key)),
                        "relative_norm_difference": abs(a["raw_norm"] - b["raw_norm"])
                        / ((a["raw_norm"] + b["raw_norm"]) / 2),
                        "loss_difference": abs(a["loss"] - b["loss"]),
                        "both_stable": a["stable"] and b["stable"],
                    }
                )
            summary[stage]["start_agreement"] = differences
        else:
            summary[stage]["max_optimal_loss_error"] = max(
                r["optimal_loss_error"] for r in records
            )
    write_json(output / "summary.json", summary)
    print(
        json.dumps(
            {
                k: (
                    {"count": v["count"], "stable_count": v.get("stable_count")}
                    if k in ("hub", "fit")
                    else v
                )
                for k, v in summary.items()
                if k
                not in ("global_peaks", "local_peaks", "calibration_numerical_failures")
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("calibration", "calibration-large", "hub", "fit", "summary")
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--nodes", type=int, nargs="+", default=NODES)
    parser.add_argument("--communities", type=int, nargs="+", default=COMMUNITIES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.stage in ("calibration", "calibration-large"):
        with threadpool_limits(1):
            run_calibration(args.output, large=args.stage == "calibration-large")
    elif args.stage == "summary":
        summarize(args.output)
    else:
        jobs = [
            (str(args.output), n, s, seed, args.stage)
            for n in args.nodes
            for s in args.communities
            for seed in args.seeds
            if s < n
        ]
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(hub_job, jobs):
                print(result, flush=True)


if __name__ == "__main__":
    main()
