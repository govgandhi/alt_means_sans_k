"""Raw vs balanced norms for every series of Fig. 1(a)-(b) and Fig. 2(b): rank agreement and curve shape.

Per series (and seed): Spearman correlation between the raw norm |u_i| of the vector Gensim returns and its balanced
norm (Appendix B); and, on the bins of Fig. 1 (4 per decade, >= 10 nodes), the bin-mean ratio raw/balanced and whether
both curves peak in the same bin. Seeds are averaged for the step-0 runs (5 seeds); link-prediction networks
have one seed.
Inputs: results/step0/runs/{real,text,blog}_{A,B,SW}_s*.npz (raw_norm, balanced_norm, x);
        results/linkpred_pilot/NAME/normal_s0.npz (norm_raw, norm_balanced, degree, kept);
        results/sampled_target/blog/defaults/{setup,normal_s*}.npz (U, V; BlogCatalog of Fig. 2(b)).
Output: results/paper_figs/raw_vs_balanced.json
Run: .venv/bin/python scripts/paper_figs/raw_vs_balanced.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/paper_figs"))
from style import balanced_center, binned, log_bins  # noqa: E402


def summary(pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
    """pairs: (frequency, raw, balanced) per seed. Ratios and peaks per seed; ranges over seeds."""
    rho, lo, hi, same = [], [], [], []
    for x, r, b in pairs:
        e = log_bins(x)
        xr, mr, _ = binned(x, r, np.mean, e)
        _, mb, _ = binned(x, b, np.mean, e)
        rho.append(spearmanr(r, b)[0])
        lo.append((mr / mb).min())
        hi.append((mr / mb).max())
        same.append(bool(np.argmax(mr / r.mean()) == np.argmax(mb / b.mean())))
    return dict(spearman=float(np.mean(rho)), ratio_min=float(min(lo)), ratio_max=float(max(hi)),
                same_peak_bin_all_seeds=all(same), seeds=len(pairs))


def main() -> None:
    out = {}
    for corpus, name in (("real", "organizations"), ("text", "hep-th"), ("blog", "BlogCatalog")):
        for col in ("A", "B", "SW"):
            runs = [np.load(p) for p in sorted((ROOT / "results/step0/runs").glob(f"{corpus}_{col}_s*.npz"))]
            if runs:
                out[f"{name} {col}"] = summary([(r["x"].astype(float), r["raw_norm"], r["balanced_norm"]) for r in runs])
    for name, folder in (("wiki-Vote", "wiki-Vote"), ("ca-AstroPh", "ca-AstroPh"), ("Cora", "subelj-cora-cora"),
                         ("AS Internet", "as-22july06"), ("Bitcoin OTC", "bitcoinotc")):
        t = np.load(ROOT / "results/linkpred_pilot" / folder / "normal_s0.npz")
        k = t["kept"].astype(bool)
        out[f"{name} A"] = summary([(t["degree"][k].astype(float), t["norm_raw"][k], t["norm_balanced"][k])])
    d = ROOT / "results/sampled_target/blog/defaults"
    deg = np.load(d / "setup.npz")["degree"].astype(float)
    pairs = []
    for s in range(5):
        z = np.load(d / f"normal_s{s}.npz")
        pairs.append((deg, np.linalg.norm(z["U"], axis=1), np.linalg.norm(balanced_center(z["U"], z["V"]), axis=1)))
    out["BlogCatalog (Fig. 2b) A"] = summary(pairs)
    path = ROOT / "results/paper_figs/raw_vs_balanced.json"
    path.write_text(json.dumps(out, indent=1))
    for k_, v in out.items():
        print(f"{k_:26s} rho {v['spearman']:.3f}  raw/bal {v['ratio_min']:.2f}-{v['ratio_max']:.2f}  "
              f"same peak bin {v['same_peak_bin_all_seeds']}")


if __name__ == "__main__":
    main()
