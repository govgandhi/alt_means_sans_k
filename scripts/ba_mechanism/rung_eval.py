"""Rung R1/R2 evaluation (analysis/ba_turnover_theory.md, "Working plan for a theory of the shapes").

For full-batch runs with snapshots: per degree bin, median flat-direction norm o2 (o2_sv) against
accumulated learning tau = E (alpha f - (alpha - 1e-4) f^2 / 2). Reports, per bin, the tau of the peak,
the peak and final values, and the peak bin over time.
R1 pass: the top bin (k >= 25) peaks before the end and falls >= 20% from its peak; the k 5-8 bin never falls.
Usage: .venv-toy/bin/python -I scripts/ba_mechanism/rung_eval.py TAG [TAG ...]
Output: results/ba_mechanism/rung_eval_<TAG>.json and rung_eval.png (all tags)
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[2] / "results/ba_mechanism"
BINS = [(5, 8), (8, 14), (14, 25), (25, 400)]


def evaluate(tag: str) -> dict:
    d = np.load(R / "toy" / f"{tag}.npz")
    alpha, E = float(tag.split("_a")[1].split("_")[0]), int(tag.split("_E")[1].split("_")[0])
    f = d["epochs"] / E
    tau = E * (alpha * f - (alpha - 1e-4) * f**2 / 2)
    deg, o2 = d["degree"], d["o2_sv"]
    rows = {}
    for lo, hi in BINS:
        m = (deg >= lo) & (deg < hi)
        tr = np.median(o2[:, m], axis=1)
        i = int(np.argmax(tr))
        rows[f"k{lo}-{hi}"] = {"n": int(m.sum()), "tau_peak": float(tau[i]), "peak": float(tr[i]),
                               "end": float(tr[-1]), "drop_from_peak": float(1 - tr[-1] / tr[i]), "traj": tr.tolist()}
    top, low = rows["k25-400"], rows["k5-8"]
    ok = top["drop_from_peak"] >= 0.2 and low["drop_from_peak"] <= 1e-3
    return {"tag": tag, "tau": tau.tolist(), "bins": rows, "R1_pass": bool(ok)}


def main() -> None:
    fig, axes = plt.subplots(1, len(sys.argv) - 1, figsize=(6 * (len(sys.argv) - 1), 4.5), squeeze=False)
    for ax, tag in zip(axes[0], sys.argv[1:]):
        out = evaluate(tag)
        (R / f"rung_eval_{tag}.json").write_text(json.dumps(out, indent=1))
        for name, r in out["bins"].items():
            ax.plot(out["tau"], r["traj"], label=f"{name} (n={r['n']})")
            print(tag, name, {k: round(v, 4) for k, v in r.items() if k != "traj"})
        print(tag, "R1 pass:", out["R1_pass"])
        ax.set(xlabel="accumulated learning τ", ylabel="median o² (flat part)", yscale="log",
               title=f"{tag}\nR1 {'PASS' if out['R1_pass'] else 'FAIL'}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "rung_eval.png", dpi=120)


if __name__ == "__main__":
    main()
