"""Stage 1 figure from results/split/graphs/eval.json (plotting only).

Main: for every block of every graph, trained norm / exact theory (thin) and trained structural part /
exact theory (thick) against degree; structure collapses on 1, the gap above is the run-specific part.
Inset 1: predicted vs measured structural level (block median over degree bins).
Inset 2: agreement between independently trained runs (structural, remainder, planted control).
Output: results/split/graphs/stage1_figure.{png,pdf}
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results/split/graphs"
LABEL = {"G1": "expected BA", "G2": "DCSBM, 3 communities", "G3": "DCSBM, 10 unequal communities",
         "G4": "DCSBM, 3, disassortative", "G5": "DCSBM, 3, heavy tail"}
COL = {"G1": "k", "G2": "tab:blue", "G3": "tab:orange", "G4": "tab:green", "G5": "tab:purple"}


def main() -> None:
    res = json.loads((OUT / "eval.json").read_text())
    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1])
    ax = fig.add_subplot(gs[:, 0])
    for g, r in res.items():
        for i, b in enumerate(r["blocks"]):
            if not b["scored"]:
                continue
            k, n = np.array(b["k"]), b["n_a"]
            ax.plot(k, np.array(b["total_median"]) / n, "-", color=COL[g], lw=0.8, alpha=0.6)
            ax.plot(k, np.array(b["struct_median"]) / n, "-", color=COL[g], lw=2.2, label=LABEL[g] if i == 0 else None)
    ax.axhline(1, color="0.3", ls="--", lw=1)
    ax.set(xscale="log", xlabel="expected degree", ylabel="norm / exact theory (bin median, 3 runs)", ylim=(0.6, 1.4))
    ax.set_title("thick: structural part, thin: total trained norm; gap above the dashed line = run-specific part", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")

    ins = fig.add_subplot(gs[0, 1])
    pts = np.array([(b["n_a"], np.median(b["struct_median"])) for r in res.values() for b in r["blocks"] if b["scored"]])
    cols = [COL[g] for g, r in res.items() for b in r["blocks"] if b["scored"]]
    ins.scatter(pts[:, 0], pts[:, 1], c=cols, s=14)
    lim = [pts.min() * 0.97, pts.max() * 1.03]
    ins.plot(lim, lim, "k:", lw=1)
    ins.set(xlim=lim, ylim=lim, xlabel="exact theory", ylabel="trained structural", title="levels: no fitted parameters")
    ins.tick_params(labelsize=7)
    for a in (ins.xaxis.label, ins.yaxis.label, ins.title):
        a.set_fontsize(8)

    ins2 = fig.add_subplot(gs[1, 1])
    for key, c, lab in (("structural", "0.3", "structural"), ("remainder", "tab:red", "run-specific"),
                        ("planted", "tab:red", "run-specific + planted\nshared signal (10%)")):
        ks = np.concatenate([r["agreement"]["k"] for r in res.values()])
        vs = np.concatenate([r["agreement"][key] for r in res.values()])
        e = np.logspace(np.log10(ks.min()), np.log10(ks.max()) + 1e-9, 9)
        m = [(np.exp(np.log(ks[s]).mean()), vs[s].mean(), vs[s].min(), vs[s].max())
             for lo, hi in zip(e[:-1], e[1:]) if (s := (ks >= lo) & (ks < hi)).any()]
        m = np.array(m)
        ins2.plot(m[:, 0], m[:, 1], "--" if key == "planted" else "-", color=c, label=lab)
        ins2.fill_between(m[:, 0], m[:, 2], m[:, 3], color=c, alpha=0.15)
    ins2.set(xscale="log", ylim=(-0.05, 1.05), xlabel="expected degree", ylabel="agreement",
             title="do two independent runs agree?")
    ins2.legend(fontsize=6, loc="center right")
    ins2.tick_params(labelsize=7)
    for a in (ins2.xaxis.label, ins2.yaxis.label, ins2.title):
        a.set_fontsize(8)
    fig.tight_layout()
    fig.savefig(OUT / "stage1_figure.png", dpi=150)
    fig.savefig(OUT / "stage1_figure.pdf")


if __name__ == "__main__":
    main()
