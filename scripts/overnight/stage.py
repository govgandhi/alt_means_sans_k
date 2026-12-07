"""Per-(graph, setting) stages around the exact optimum (analysis/overnight_spec.md).

  dstats    GPU   D = share of negative weight on pairs whose unconstrained optimal score log(J/N) is below -6
                  (J = 0 included); tracked, not a gate                                  -> SETTING/stats.json
  freeze    CPU   predictions from specificity, written BEFORE the optimum is solved     -> SETTING/frozen.json
  accept    CPU   solver-start agreement (degree-bin medians of balanced length within 0.5%), and per start the
                  share of negative / positive weight on fitted scores beyond -6 / +6 and score quantiles;
                  writes accepted.flag or rejected.flag                                  -> SETTING/stats.json
Run: BLOG_OUT=... BLOG_GRAPH=... python -I scripts/overnight/stage.py STAGE SETTING
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampled_target"))
import blog  # noqa: E402


def balanced_norms(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def update(path: Path, **kw) -> None:
    d = json.loads(path.read_text()) if path.exists() else {}
    d.update(kw)
    path.write_text(json.dumps(d, indent=1))


def bins(deg: np.ndarray) -> tuple[np.ndarray, list]:
    e = 10 ** np.arange(0, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, e)
    return idx, [b for b in np.unique(idx) if (idx == b).sum() >= 10]


def dstats(setting: str) -> None:
    import torch

    o = blog.out(setting)
    J, Nn = blog.load_target(setting)
    Jt, Nt = torch.tensor(J, device="cuda"), torch.tensor(Nn, device="cuda")
    with torch.no_grad():
        x = torch.where(Jt > 0, torch.log(Jt) - torch.log(Nt.clamp_min(1e-300)), torch.full_like(Jt, -1e9))
        below = (x < -6) & (Nt > 0)
        D = float(Nt[below].sum() / Nt.sum())
        zero = float(Nt[Jt == 0].sum() / Nt.sum())
    update(o / "stats.json", D_negative_weight_below_minus6=D, negative_weight_on_never_cooccurring=zero,
           window=blog.SETTINGS[setting]["window"])
    print(f"[dstats {setting}] D = {D:.4g}, never co-occurring share {zero:.4g}")


def freeze(setting: str, kind: str) -> None:
    o = blog.out(setting)
    s = np.load(o / "spec.npz")
    deg, kq = s["degree"], s["kl_q"]
    out = dict(frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), kind=kind,
               note="from expected pair counts only, before any optimum of this graph x setting was solved")
    if kind == "block":
        nodes = np.load(Path(blog.GRAPH_FILE).parent / "nodes.npz")
        sizes = sorted(set(nodes["block_size"].tolist()))
        med = {int(sz): float(np.median(kq[nodes["block_size"] == sz])) for sz in sizes}
        out.update(kl_median_by_block_size=med, predicted_longer=int(max(med, key=med.get)),
                   rule="optimal length median of the predicted-longer block size exceeds the other's, at equal degree")
    else:
        idx, keep = bins(deg)
        out.update(degree_bins=[float(np.exp(np.log(deg[idx == b]).mean())) for b in keep],
                   kl_median_by_bin=[float(np.median(kq[idx == b])) for b in keep])
        if kind == "rrg":
            out.update(rule="optimal length spread (max/min - 1 of the 5th-95th percentile) below 5% of the mean")
    (o / "frozen.json").write_text(json.dumps(out, indent=1))
    print(f"[freeze {setting} {kind}] written")


def accept(setting: str) -> None:
    o = blog.out(setting)
    files = sorted(o.glob("opt_s*.npz"))
    deg = np.load(o / "setup.npz")["degree"]
    live = np.load(o / "setup.npz")["kappa"] > 0
    J, Nn = blog.load_target(setting)
    norms, per_start = [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        U, V = z["U"].astype(np.float64), z["V"].astype(np.float64)
        norms.append(balanced_norms(U[live], V[live]))
        neg6 = pos6 = negw = posw = 0.0
        qs = []
        for i in range(0, len(U), 1000):
            x = U[i:i + 1000] @ V.T
            neg6 += float(Nn[i:i + 1000][x < -6].sum()); negw += float(Nn[i:i + 1000].sum())
            pos6 += float(J[i:i + 1000][x > 6].sum()); posw += float(J[i:i + 1000].sum())
            qs.append(np.quantile(x[:, live], [0.001, 0.5, 0.999], axis=None))
        per_start.append(dict(file=f.name, negative_weight_beyond_minus6=neg6 / negw, positive_weight_beyond_6=pos6 / posw,
                              score_q001_q50_q999=np.mean(qs, 0).tolist()))
    idx, keep = bins(deg[live])
    meds = np.array([[np.median(nn[idx == b]) for b in keep] for nn in norms])
    spread = float((meds.max(0) / meds.min(0) - 1).max())
    ok = len(files) >= 3 and spread <= 0.005
    update(o / "stats.json", starts=len(files), start_bin_median_spread=spread, accepted=ok, per_start=per_start)
    (o / ("accepted.flag" if ok else "rejected.flag")).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[accept {setting}] {len(files)} starts, spread {spread:.4f} -> {'accepted' if ok else 'rejected'}")


if __name__ == "__main__":
    stage, setting = sys.argv[1], sys.argv[2]
    if stage == "freeze":
        freeze(setting, sys.argv[3])
    else:
        {"dstats": dstats, "accept": accept}[stage](setting)
