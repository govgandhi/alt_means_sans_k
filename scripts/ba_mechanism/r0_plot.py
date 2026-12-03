"""R0 plot: competition turnaround tau* predicted from the degree sequence vs observed hub turnarounds.

Predicted: results/ba_mechanism/competition_tau.json (defaults d = 100, N = 10^4; toy n = 2000).
Observed: Gensim tracking runs (results/ba_mechanism/side_tracking/tr_*.npz, Fig. 1(d) corpus s0,
N = 10^4): tau at which the median total norm of each hub bin peaks, with a 95% bootstrap interval
over nodes (500 resamples); and the n = 2000 exact flow (toy E = 20) top bin.
Output: results/ba_mechanism/r0_turnaround.png
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[2] / "results/ba_mechanism"
RUNS = {"tr_a025_E5": (0.025, 5), "tr_a025_E10": (0.025, 10), "tr_a025_E20": (0.025, 20), "tr_a0125_E20": (0.0125, 20),
        "tr_a02_E7": (0.02, 7), "tr_a035_E4": (0.035, 4)}
BINS = [(40, 56), (56, 80), (80, 1000)]
RNG = np.random.default_rng(0)


def peak_tau(traj, tau):
    return tau[int(np.argmax(np.median(traj, axis=1)))]


def main() -> None:
    pred = json.loads((R / "competition_tau.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = 0
    labels = []
    for name, (a, E) in RUNS.items():
        t = np.load(R / "side_tracking" / f"{name}.npz")
        tau = E * (a * t["frac"] - (a - 1e-4) * t["frac"] ** 2 / 2)
        for (lo, hi), mk in zip(BINS, "osD"):
            idx = np.flatnonzero((t["k"] >= lo) & (t["k"] < hi))
            boot = [peak_tau(t["tot"][:, RNG.choice(idx, len(idx))], tau) for _ in range(500)]
            c = peak_tau(t["tot"][:, idx], tau)
            ax.errorbar(c, y, xerr=[[c - np.percentile(boot, 2.5)], [np.percentile(boot, 97.5) - c]], fmt=mk, color="k",
                        capsize=3, label=f"Gensim hub bin k {lo}–{hi}" if name == "tr_a025_E5" else None)
            ax.text(np.percentile(boot, 97.5) + 0.002, y, f"n={len(idx)}", fontsize=7, va="center")
            y += 1
        labels.append((y - 2, f"Gensim α={a}, E={E}"))
    ax.axvline(pred["defaults_d100"]["tau_star"], color="tab:blue", lw=2,
               label=f"predicted τ* (defaults, d=100, N=10⁴) = {pred['defaults_d100']['tau_star']:.3f}")
    toy = json.loads((R / "rung_eval_toy_n2000_W10_E20_a0.025_d100_s0.json").read_text())
    ax.plot(toy["bins"]["k25-400"]["tau_peak"], y + 1, "^", color="tab:red", ms=8, label="exact flow n=2000, top bin (k ≥ 25)")
    ax.axvline(pred["check_n2000"]["tau_star"], color="tab:red", ls="--",
               label=f"predicted τ* for n=2000 = {pred['check_n2000']['tau_star']:.3f}")
    ax.set_yticks([p for p, _ in labels] + [y + 1])
    ax.set_yticklabels([l for _, l in labels] + ["exact flow n=2000"])
    ax.set(xlabel="accumulated learning τ at the hub turnaround", xlim=(0, 0.12),
           title="Hub turnaround: predicted τ* (lines) vs observed peak τ per hub bin\n(Gensim N=10⁴ tracking, seed 0; bars = 95% bootstrap over nodes; E=5 bins at τ≈0.063 are censored by the end of training)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(R / "r0_turnaround.png", dpi=120)


if __name__ == "__main__":
    main()
