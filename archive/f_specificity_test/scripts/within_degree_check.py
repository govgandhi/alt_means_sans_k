"""Check 1 of analysis/within_degree_protocol.md: among BlogCatalog nodes of one degree, does the shortfall
to the optimum vary with specificity? Rules are frozen in the protocol; this script only applies them.

Inputs:  results/overnight/blog/defaults/reduced.npz (5-seed median r = trained/optimal balanced norm,
         window 5, fresh walks), results/sampled_target/blog/defaults/spec.npz (KL_q, pairs M_i),
         the BlogCatalog graph (blog.graph()).
Output:  results/sampled_target/within_degree/check1.json, check1.png
Run:     .venv/bin/python -I scripts/sampled_target/within_degree_check.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blog  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "results/sampled_target/within_degree"
EPOCHS, MIN_NODES, MIN_SHORT = (5, 10, 15, 20), 30, 0.05


def partial_spearman(x, y, z) -> float:
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = [r - np.polyval(np.polyfit(rz, r, 1), rz) for r in (rx, ry)]
    return float(np.corrcoef(*res)[0, 1])


def units(deg: np.ndarray, live: np.ndarray) -> list[list[int]]:
    out, cur = [], []
    for d in np.unique(deg[live]).astype(int):
        cur.append(d)
        if ((np.isin(deg, cur)) & live).sum() >= MIN_NODES:
            out.append(cur)
            cur = []
    return out


def main() -> None:
    z = np.load(ROOT / "results/overnight/blog/defaults/reduced.npz")
    s = np.load(ROOT / "results/sampled_target/blog/defaults/spec.npz")
    A = blog.graph()
    deg = np.asarray(A.sum(1)).ravel()
    assert np.array_equal(deg, s["degree"]) and np.allclose(s["kl_q"], z["kl_q"])
    nbr = (A @ np.log(deg)) / deg  # mean log degree of the neighbours
    live = z["E5_opt_length"] > 0
    short = {E: 1 - z[f"E{E}_r"][-1].astype(float) for E in EPOCHS}
    kl, M = s["kl_q"], s["pairs"]

    rows = []
    for u in units(deg, live):
        m = np.isin(deg, u) & live
        med5 = float(np.median(short[5][m]))
        row = dict(degrees=u, n=int(m.sum()), median_short={E: float(np.median(short[E][m])) for E in EPOCHS},
                   cv_pairs=float(M[m].std() / M[m].mean()), scored=med5 >= MIN_SHORT,
                   rho_short_kl={E: float(spearmanr(short[E][m], kl[m])[0]) for E in EPOCHS},
                   rho_short_logM=float(spearmanr(short[5][m], np.log(M[m]))[0]),
                   rho_short_nbr=float(spearmanr(short[5][m], nbr[m])[0]),
                   rho_kl_nbr=float(spearmanr(kl[m], nbr[m])[0]),
                   partial_short_kl_given_logM=partial_spearman(short[5][m], kl[m], np.log(M[m])))
        rows.append(row)
        if not row["scored"]:
            break  # degrees are increasing; past the shortfall region
    scored = [r for r in rows if r["scored"]]
    rho = np.array([r["rho_short_kl"][5] for r in scored])
    no_dep = float((np.abs(rho) < 0.2).mean())
    dep = float(max((rho >= 0.3).mean(), (rho <= -0.3).mean()))
    verdict = ("no within-degree dependence" if no_dep >= 0.8 else
               "within-degree dependence" if dep >= 0.8 else "unresolved")
    res = dict(units_scored=len(scored), share_abs_rho_below_0p2=no_dep, share_same_sign_abs_rho_ge_0p3=dep,
               verdict=verdict, flagged_cv_pairs_above_0p2=[r["degrees"] for r in scored if r["cv_pairs"] > 0.2],
               M_star_degree=max(r["degrees"][-1] for r in scored),
               M_star=float(np.median(M[np.isin(deg, scored[-1]["degrees"]) & live])), units=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check1.json").write_text(json.dumps(res, indent=1, default=int))

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    x = [r["degrees"][0] for r in scored]
    for E, c in zip(EPOCHS, plt.cm.Blues(np.linspace(0.35, 0.95, 4))):
        ax[0].plot(x, [r["rho_short_kl"][E] for r in scored], "o-", ms=3, color=c, label=f"{E} epochs")
    ax[0].axhspan(-0.2, 0.2, color="0.9")
    ax[0].set(xlabel="degree", ylabel="Spearman ρ(shortfall, KL_q)", title="within each degree")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].plot(x, [r["rho_short_nbr"] for r in scored], "o-", ms=3, label="ρ(shortfall, nbr log degree)")
    ax[1].plot(x, [r["rho_kl_nbr"] for r in scored], "s-", ms=3, label="ρ(KL_q, nbr log degree)")
    ax[1].plot(x, [r["partial_short_kl_given_logM"] for r in scored], "^-", ms=3, label="partial ρ(shortfall, KL | log M)")
    ax[1].set(xlabel="degree", title="neighbourhood and pair count (5 epochs)")
    ax[1].legend(frameon=False, fontsize=7)
    ax[2].plot(x, [r["cv_pairs"] for r in scored], "o-", ms=3)
    ax[2].axhline(0.2, color="k", lw=0.8, ls="--")
    ax[2].set(xlabel="degree", ylabel="CV of pairs per epoch", title="is frequency fixed within a degree?")
    fig.savefig(OUT / "check1.png", dpi=200)
    print(json.dumps({k: v for k, v in res.items() if k != "units"}, indent=1, default=int))


if __name__ == "__main__":
    main()
