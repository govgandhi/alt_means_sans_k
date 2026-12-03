"""Build the norm-degree slider page for one longer schedule (E epochs), Gensim and smooth walk.

Inputs:  results/sampled_target/blog/trajectory_E{E}.npz (Gensim fresh walks, seed 0, trajectory.py E;
         per-node record every 0.05 epoch)
         results/sampled_target/blog/defaults/smooth/walk_E{E}_K4000.npz (smooth walk, smooth_walk.py run 4000 E;
         its dense record, every 0.05 epoch)
         results/sampled_target/blog/defaults/opt_s0.npz
Output:  results/sampled_target/blog/defaults/smooth/curve_E{E}.html, long_E{E}_summary.json
Run: .venv/bin/python -I scripts/sampled_target/long_page.py E
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajectory import balanced_factors  # noqa: E402

BLOG = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
S = BLOG / "defaults/smooth"


def main(E: int) -> None:
    f_tr, f_w = BLOG / f"trajectory_E{E}.npz", S / f"walk_E{E}_K4000.npz"
    partial = not (f_tr.exists() and f_w.exists())  # live view: use the partial saves, up to the shorter run
    tr = dict(np.load(f_tr if f_tr.exists() else BLOG / f"trajectory_E{E}_partial.npz"))
    w = dict(np.load(f_w if f_w.exists() else S / f"walk_E{E}_K4000_partial.npz"))
    T, Ts = len(tr["progress"]), len(w["dense_progress"])  # Gensim may run ahead of the smooth walk
    deg, nstar = tr["degree"], tr["opt_norm"]
    m = min(T, Ts)
    assert np.allclose(w["dense_progress"][:m], tr["progress"][:m], atol=1e-9), "dense records must share time points"
    snorm = w["dense_norm"] * nstar[None]  # dense record stores norm / optimal norm
    edges = 10 ** np.arange(0, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, edges)
    bins = [b for b in np.unique(idx) if (idx == b).sum() >= 10]

    def q(series: np.ndarray) -> list:
        return [[[round(float(np.quantile(s[idx == b], p)), 4) for b in bins] for p in (0.25, 0.5, 0.75)] for s in series]

    data = dict(progress=tr["progress"].round(5).tolist(), epochs=E, start=int(np.argmin(np.abs(tr["progress"] * E - 5))),
                title=f"Norm–degree curve over {E} epochs",
                live=(f"Live: Gensim to epoch {(T - 1) / 20:.1f}, smooth walk to epoch {(Ts - 1) / 20:.1f} of {E}" if partial else ""),
                lede=(f"BlogCatalog at Gensim's default settings, but trained for {E} epochs (Gensim stretches its step-size decay "
                      f"over all {E}, so epoch 5 here is not the end of a 5-epoch run). Dashed: the exact optimum, fixed. Solid: "
                      "Gensim (one fresh-walk run) and the smooth walk (Gensim's average update, no sampling noise) at the same "
                      "moment. Lines are medians per degree bin; shading spans the middle half of the nodes."),
                deg=[round(float(np.exp(np.log(deg[idx == b]).mean())), 2) for b in bins], n=[int((idx == b).sum()) for b in bins],
                opt=q(nstar[None])[0], gensim=q(tr["norm"]), smooth=q(snorm))
    html = (Path(__file__).resolve().parent / "curve_page.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    (S / f"curve_E{E}.html").write_text(html)
    ep = tr["progress"] * E
    summ = {"degree_bins": data["deg"], "rows": []}
    for e in [1, 5, 10, 15, 20, 25, 30]:
        if e > E or e > (T - 1) / 20:
            continue
        s = int(np.argmin(np.abs(ep - e)))
        has = s < Ts
        summ["rows"].append(dict(epoch=e, gensim=[round(float(np.median((tr["norm"][s] / nstar)[idx == b])), 3) for b in bins],
                                 smooth=[round(float(np.median((snorm[s] / nstar)[idx == b])), 3) for b in bins] if has else None,
                                 smooth_loss_above_opt=float(w["dense_loss"][s] / 113134586.61001407 - 1) if has else None))
    (S / f"long_E{E}_summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[long page E={E}] {len(html) / 1e6:.2f} MB")
    for r in summ["rows"]:
        print(f"epoch {r['epoch']:>2}:" + (f" smooth loss +{100 * r['smooth_loss_above_opt']:.3f}%" if r["smooth"] else " (smooth walk not there yet)"))
        print("   gensim", r["gensim"]); print("   smooth", r["smooth"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
