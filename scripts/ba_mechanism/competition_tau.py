"""Turnaround time of the competition model from the degree sequence alone (no corpus, no training).

Derivation and pass rules: analysis/ba_turnover_theory.md, "Competition model: turnaround time ...".
Gaussian surrogate noise A with v_ij = sigma(-a_j)^2 * 2*sum(w^2) * tok'_i * pi'_j; curvature
h_ij = r_i c_j with r_i = 2*sum(w) * tok'_i and c_j = k q_j sigma(a_j). With A = P S Q^T,
t_k = P_k^T D_r^-1 A D_c^-1 Q_k, g = (d-1)/(12 d^2), and tau_k = ln(4 t_k / g) / (2 s_k).
tau* = median of tau_k over modes d-6 .. d+4.
Inputs: expected-BA degree sequence (results/step0/runs/ba_A_s0.npz, field x) and toy degrees (n = 2000).
Output: results/ba_mechanism/competition_tau.json
Run: .venv-toy/bin/python -I scripts/ba_mechanism/competition_tau.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ba_mechanism"))
from toy_sgns import degrees  # noqa: E402


def keep_probability(counts: np.ndarray, sample: float) -> np.ndarray:
    """Gensim 4 retention (copied from scripts/step0/theory.py, which imports gensim)."""
    if sample == 0:
        return np.ones_like(counts, dtype=float)
    threshold = sample * counts.sum()
    return np.minimum(1.0, (np.sqrt(counts / threshold) + 1) * (threshold / counts))

K, W, L = 5, 10, 80
SETTINGS = {  # name: window, exponent, sample, d
    "defaults_d100": (5, 0.75, 1e-3, 100),
    "defaults_d50": (5, 0.75, 1e-3, 50),
    "defaults_d200": (5, 0.75, 1e-3, 200),
    "pnas_d300": (1, 1.0, 0.0, 300),
    "sw_d100": (10, 0.75, 1e-4, 100),
}


def modes(deg, window, exponent, sample, m, seed):
    w = (window + 1 - np.arange(1, window + 1)) / window
    tok = W * L * len(deg) * deg / deg.sum()
    kept = tok * keep_probability(tok, sample)
    pi = kept / kept.sum()
    q = tok**exponent / (tok**exponent).sum()
    a = np.log(pi / (K * q * (1 - pi)))
    std = np.sqrt(np.outer(kept, expit(-a) ** 2 * 2 * (w**2).sum() * pi))
    A = (std * np.random.default_rng(seed).standard_normal(std.shape)).astype(np.float64)
    del std
    n = len(deg)
    ev, P = eigh(A @ A.T, subset_by_index=[n - m, n - 1])
    ev, P = ev[::-1], P[:, ::-1]
    s = np.sqrt(ev)
    Q = (A.T @ P) / s
    r, c = 2 * w.sum() * kept, K * q * expit(a)
    t = np.abs(np.sum(((P / r[:, None]).T @ A) * (Q / c[:, None]).T, axis=1))
    return s, t


def main() -> None:
    out = {}
    deg = np.load(ROOT / "results/step0/runs/ba_A_s0.npz")["x"].astype(float)
    for name, (window, exponent, sample, d) in SETTINGS.items():
        g = (d - 1) / (12 * d**2)
        s, t = modes(deg, window, exponent, sample, d + 5, seed=0)
        tau = np.log(4 * t / g) / (2 * s)
        band = slice(d - 7, d + 4)
        out[name] = {"s_d-1": float(s[d - 2]), "s_band_median": float(np.median(s[band])),
                     "tau_star": float(np.median(tau[band])), "s_top": float(s[0]),
                     "half_log_4t_over_g_band": float(np.median(np.log(4 * t[band] / g) / 2))}
        print(name, {k: round(v, 4) for k, v in out[name].items()}, flush=True)
    # check at n = 2000: derived midpoint 1/2 ln(4t/g) over modes 1-400 vs measured filter midpoint 7.03
    s, t = modes(degrees(2000, 0).astype(float), 5, 0.75, 0.0, 400, seed=0)
    g = 99 / (12 * 100**2)
    out["check_n2000"] = {"s_99": float(s[98]), "x_mid_derived_median": float(np.median(np.log(4 * t / g) / 2)),
                          "x_mid_measured": 7.03, "tau_star": float(np.median((np.log(4 * t / g) / (2 * s))[92:103]))}
    print("check_n2000", out["check_n2000"], flush=True)
    (ROOT / "results/ba_mechanism/competition_tau.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
