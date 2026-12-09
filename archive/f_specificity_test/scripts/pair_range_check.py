"""Check 2 of analysis/within_degree_protocol.md: do F's low-degree cells get as few pairs per epoch as the
BlogCatalog degrees that show a shortfall? Rule frozen in the protocol.

Inputs:  results/sampled_target/within_degree/check1.json (M*), results/sampled_target/factorial/{F,C}/
         {defaults/spec.npz, nodes.npz}
Output:  results/sampled_target/within_degree/check2.json
Run:     python -I scripts/factorial/pair_range_check.py   (after within_degree_check.py)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/sampled_target/factorial"
OUT = ROOT / "results/sampled_target/within_degree"


def main() -> None:
    c1 = json.loads((OUT / "check1.json").read_text())
    m_star = c1["M_star"]
    res = dict(M_star=m_star, M_star_degree=c1["M_star_degree"])
    M = np.load(R / "F/defaults/spec.npz")["pairs"]
    nodes = np.load(R / "F/nodes.npz")
    for name, mask in (("small_low", nodes["small"] & ~nodes["high"]), ("large_low", ~nodes["small"] & ~nodes["high"]),
                       ("small_high", nodes["small"] & nodes["high"]), ("large_high", ~nodes["small"] & nodes["high"])):
        res[f"F_{name}"] = dict(n=int(mask.sum()), below_M_star=int((M[mask] <= m_star).sum()),
                                pairs_p5_p50_p95=np.percentile(M[mask], [5, 50, 95]).tolist())
    Mc = np.load(R / "C/defaults/spec.npz")["pairs"]
    res["C"] = dict(n=len(Mc), below_M_star=int((Mc <= m_star).sum()), pairs_p5_p50_p95=np.percentile(Mc, [5, 50, 95]).tolist())
    res["F_informative"] = bool(res["F_small_low"]["below_M_star"] >= 100 and res["F_large_low"]["below_M_star"] >= 100)
    (OUT / "check2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
