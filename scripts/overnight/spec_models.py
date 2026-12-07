"""Does the optimum read specificity rather than degree on the overnight model graphs? (exact optima, no training)

The BlogCatalog check (scripts/sampled_target/spec_check.py) repeated on the five model graphs (N = 5000, window 5,
Gensim defaults; analysis/overnight_spec.md): random regular (degree 20), block model (degree 20, blocks of 250 /
2000), and one BA degree sequence rewired neutral / assortative / disassortative ("trio").
Specificity KL_q(i) = sum_j p_i(j) log(p_i(j) / q_j), from the expected pair counts (SETTING/spec.npz).
Two length measures, each scored on its own:
  balanced   row norm of the balanced split of opt_s0
  centred    |X_i - mean_j X_ij| with X = U V^T (split-free, as in scripts/factorial/score_objective.py)

Rules (written 2026-12-04, before computing anything on these graphs; thresholds copied from spec_check.py):
  P1  at fixed degree the length follows specificity: Spearman(length, KL_q) >= 0.7 in every degree group with
      >= 30 nodes (spec_check.groups). Scored on block, each trio graph, and the trio pooled (15000 nodes; the
      same degree sequence, so pooled groups compare the same degree across wirings).
  P2  degree adds nothing once specificity is known: |partial Spearman(length, log degree | KL_q)| <= 0.2, on all
      nodes. Scored on each trio graph and the trio pooled (block and random regular have one degree).
  R   random regular, reported: KL spread and length spread (p95/p5 - 1) should both be small.
Known confound, stated before running: assort has 18% of its negative weight beyond Gensim's -6 cut-off (D),
so its optimum is partly clipped; P1/P2 are also reported on the trio without assort.
Output (server): results/sampled_target/models/spec_models.{json,npz}
Run (ash): .venv/bin/python -I scripts/overnight/spec_models.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampled_target"))
from spec_check import groups, partial_spearman, spearman  # noqa: E402
from trajectory import balanced_factors  # noqa: E402

M = Path(__file__).resolve().parents[2] / "results/sampled_target/models"
GRAPHS = ("rrg", "block", "neutral", "assort", "disassort")
TRIO = ("neutral", "assort", "disassort")


def lengths(g: str) -> dict:
    d = M / g / "defaults"
    o = np.load(d / "opt_s0.npz", allow_pickle=True)
    U, V = o["U"].astype(np.float64), o["V"].astype(np.float64)
    X = U @ V.T
    s = np.load(d / "spec.npz")
    return dict(balanced=np.linalg.norm(balanced_factors(U, V), axis=1),
                centred=np.linalg.norm(X - X.mean(1, keepdims=True), axis=1),
                kl=s["kl_q"].astype(np.float64), degree=np.load(d / "setup.npz")["degree"].astype(np.float64))


def score(z: dict, measure: str, p2: bool) -> dict:
    L, kl, deg = z[measure], z["kl"], z["degree"]
    rows = [dict(group=name, n=int(m.sum()), rho=spearman(L[m], kl[m]),
                 kl_iqr=[float(np.quantile(kl[m], q)) for q in (0.25, 0.75)]) for name, m in groups(deg)]
    r = dict(groups=rows, P1=dict(min_rho=min(x["rho"] for x in rows), passed=all(x["rho"] >= 0.7 for x in rows)),
             rho_len_kl_all=spearman(L, kl))
    if p2:
        pr = partial_spearman(L, np.log(deg), kl)
        r.update(rho_len_logdeg_all=spearman(L, np.log(deg)), P2=dict(partial=pr, passed=abs(pr) <= 0.2),
                 partial_len_kl_given_logdeg=partial_spearman(L, kl, np.log(deg)))
    return r


def main() -> None:
    Z = {g: lengths(g) for g in GRAPHS}
    pool = lambda gs: {k: np.concatenate([Z[g][k] for g in gs]) for k in Z[gs[0]]}  # noqa: E731
    sets = dict(block=(Z["block"], False), **{g: (Z[g], True) for g in TRIO},
                trio_pooled=(pool(TRIO), True), trio_pooled_no_assort=(pool(("neutral", "disassort")), True))
    res = {name: {ms: score(z, ms, p2) for ms in ("balanced", "centred")} for name, (z, p2) in sets.items()}
    r = Z["rrg"]
    sp = lambda x: float(np.quantile(x, 0.95) / np.quantile(x, 0.05) - 1)  # noqa: E731
    res["rrg"] = dict(kl_spread=sp(r["kl"]), balanced_spread=sp(r["balanced"]), centred_spread=sp(r["centred"]))
    (M / "spec_models.json").write_text(json.dumps(res, indent=1))
    np.savez(M / "spec_models.npz", **{f"{g}_{k}": v for g in GRAPHS for k, v in Z[g].items()})
    for name, v in res.items():
        if name == "rrg":
            print(">", name, v)
            continue
        for ms, x in v.items():
            print(f"> {name:22s} {ms:8s} P1 min rho {x['P1']['min_rho']:.2f} ({x['P1']['passed']})"
                  + (f"  P2 partial {x['P2']['partial']:+.2f} ({x['P2']['passed']})" if "P2" in x else ""))


if __name__ == "__main__":
    main()
