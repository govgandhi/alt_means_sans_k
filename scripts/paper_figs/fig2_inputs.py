"""Per-node balanced norms behind Fig. 2(b)-(c) and Supp. Fig. S2, extracted on the cluster (the vectors are 33 GB).

Inputs (cluster work dir results/):
  sampled_target/blog/{defaults,w3,w7,w10}/seed{S}/{setup.npz, opt_s{0,1,2}.npz, accepted.flag, stats.json,
      runs/E{E}_s{S}/vec_e{E}.npz}                        BlogCatalog, fresh walks, E = 5, 10, 15, 20, seeds 0-4
  linkpred_pilot/NAME/defaults/seed{S}/{same; runs/E5_s{S}/vec_e5.npz}    Fig. 2(c) networks, E = 5, seeds 0-2
Optimum: the start with the lowest final loss (as optimum_ba_uniform.py). Rows: kappa > 0 (as stage.py accept);
balanced norms computed on those rows. A run that train_run.py skipped (optimum rejected) has no vec file and is
recorded as missing, not filled.
Output: results/paper_figs/fig2_inputs.npz  (keys GROUP/seedS/{degree, opt, E{E}}; GROUP/seedS/meta as JSON string)
Run (cluster, from the work dir): .venv-toy/bin/python -I scripts/paper_figs/fig2_inputs.py
"""
import json
from pathlib import Path

import numpy as np

RES = Path("results")
OUT = RES / "paper_figs/fig2_inputs.npz"
GROUPS = {**{f"blog/{s}": (RES / "sampled_target/blog" / s, range(5), (5, 10, 15, 20)) for s in ("defaults", "w3", "w7", "w10")},
          **{n: (RES / "linkpred_pilot" / n / "defaults", range(3), (5,))
             for n in ("wiki-Vote", "ca-AstroPh", "subelj-cora-cora", "as-22july06", "bitcoinotc")}}


def balanced(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U.astype(np.float64))
    _, rv = np.linalg.qr(V.astype(np.float64))
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def main() -> None:
    out = {}
    for g, (root, seeds, epochs) in GROUPS.items():
        for s in seeds:
            o, k = root / f"seed{s}", f"{g}/seed{s}"
            st = np.load(o / "setup.npz")
            live = st["kappa"] > 0
            starts = sorted(o.glob("opt_s*.npz"))
            zs = [np.load(f, allow_pickle=True) for f in starts]
            loss = [float(z["hist"][-1][2]) for z in zs]
            best = int(np.argmin(loss))
            out[f"{k}/degree"] = st["degree"][live].astype(np.float32)
            out[f"{k}/opt"] = balanced(zs[best]["U"][live], zs[best]["V"][live]).astype(np.float32)
            missing = []
            for E in epochs:
                f = o / f"runs/E{E}_s{s}/vec_e{E}.npz"
                if f.exists():
                    v = np.load(f)
                    out[f"{k}/E{E}"] = balanced(v["U"][live], v["V"][live]).astype(np.float32)
                else:
                    missing.append(E)
            stats = json.loads((o / "stats.json").read_text())
            meta = dict(accepted=(o / "accepted.flag").exists(), spread=stats["start_bin_median_spread"],
                        optimum_start=starts[best].name, final_loss=loss, missing_epochs=missing)
            out[f"{k}/meta"] = np.array(json.dumps(meta))
            print(k, meta)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)


if __name__ == "__main__":
    main()
