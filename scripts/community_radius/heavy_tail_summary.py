"""Aggregate heavy-tailed DCSBM experiment results with 9,999 paired bootstrap CIs."""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results" / "community_radius" / "heavy_tail"


def boot_ci(vals, seed_tag=0):
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return [None, None, None]
    n = len(arr)
    idx = np.random.default_rng([20261202, seed_tag, n]).integers(n, size=(9999, n))
    draws = arr[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return [float(arr.mean()), float(lo), float(hi)]


def load_all(out_dir=OUT):
    by_group = defaultdict(list)
    for sub in ("ode", "scale"):
        p = out_dir / sub
        if not p.exists():
            continue
        for f in sorted(p.glob("*.json.gz")):
            d = json.loads(gzip.decompress(f.read_bytes()))
            by_group[(sub, d["cell"])].append(d)
    return by_group


def fmt_ci(t, signed=False):
    if t[0] is None:
        return "n/a"
    s = "+" if signed else ""
    return f"{t[0]:{s}.4f} [{t[1]:{s}.4f}, {t[2]:{s}.4f}]"


def summarize(out_dir=OUT):
    groups = load_all(out_dir)
    summary = {}
    for g_idx, ((sub, cell), rows) in enumerate(sorted(groups.items())):
        rows = sorted(rows, key=lambda r: r["info"]["seed"])
        rec = {
            "stage": sub,
            "cell": cell,
            "n_graphs": len(rows),
            "info_mean": {
                k: float(np.mean([r["info"][k] for r in rows]))
                for k in ("n_lcc", "mean_deg", "max_deg", "q2", "lam_ks", "p_max")
            },
            "refs": {
                k: boot_ci([r["refs"][k] for r in rows], g_idx * 100 + i)
                for i, k in enumerate(("bh", "nb", "bp"))
            },
            "embeddings": {},
            "swaps": {},
            "dose": {},
        }
        if "ode_meta" in rows[0]:
            rec["ode_meta"] = {
                k: boot_ci([r["ode_meta"][k] for r in rows], g_idx * 100 + 50 + i)
                for i, k in enumerate(("positives_per_node", "t", "shrink_spearman"))
            }
        for emb_name in rows[0]["embeddings"]:
            rec["embeddings"][emb_name] = {
                m: boot_ci([r["embeddings"][emb_name][m] for r in rows], g_idx * 1000 + i)
                for i, m in enumerate(rows[0]["embeddings"][emb_name])
            }
        for sw_name in rows[0]["swaps"]:
            rec["swaps"][sw_name] = {
                "scores": {
                    m: boot_ci([r["swaps"][sw_name]["scores"][m] for r in rows], g_idx * 2000 + i)
                    for i, m in enumerate(rows[0]["swaps"][sw_name]["scores"])
                },
                "radii": {
                    m: boot_ci([r["swaps"][sw_name]["radii"][m] for r in rows], g_idx * 3000 + i)
                    for i, m in enumerate(rows[0]["swaps"][sw_name]["radii"])
                },
            }
        for arm in rows[0]["dose"]:
            rec["dose"][arm] = {}
            for grp in ("hub10", "rand10", "hub2", "rand2"):
                rec["dose"][arm][grp] = {
                    fac: boot_ci([r["dose"][arm][grp][fac] for r in rows], g_idx * 4000 + i)
                    for i, fac in enumerate(("0.5", "0.75", "1.5", "2.0"))
                }
            # Paired hub minus random
            for h_g, r_g in (("hub10", "rand10"), ("hub2", "rand2")):
                rec["dose"][arm][f"{h_g}_minus_{r_g}"] = {
                    fac: boot_ci(
                        [r["dose"][arm][h_g][fac] - r["dose"][arm][r_g][fac] for r in rows],
                        g_idx * 5000 + i,
                    )
                    for i, fac in enumerate(("0.5", "0.75", "1.5", "2.0"))
                }
        summary[f"{sub}/{cell}"] = rec

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def print_report(summary):
    print("=" * 100)
    print("HEAVY-TAILED DCSBM FULL-CORPUS RANK-64 BRIDGE & SCALING SUMMARY")
    print("=" * 100)
    for key, rec in summary.items():
        inf = rec["info_mean"]
        print(
            f"\n### {key} (N={rec['n_graphs']} | n_lcc={inf['n_lcc']:.0f}, mean_d={inf['mean_deg']:.2f}, "
            f"max_d={inf['max_deg']:.1f}, q2={inf['q2']:.2f}, lam_KS={inf['lam_ks']:.2f})"
        )
        print(
            f"  Refs: BH={rec['refs']['bh'][0]:.4f}  NB={rec['refs']['nb'][0] if rec['refs']['nb'][0] is not None else float('nan'):.4f}  "
            f"BP={rec['refs']['bp'][0]:.4f}"
        )
        print("  Embeddings (Euc / Unit-Euc / Spherical | q99/med | hub2/med | deg1/med | rho(d,r) | top1% deg, hub2%):")
        for ename in ("eighR64", "cong64", "cong4", "normA64", "plain", "penalty", "gensim1", "gensim4"):
            if ename not in rec["embeddings"]:
                continue
            e = rec["embeddings"][ename]
            d1 = e["deg1_over_med"][0]
            d1s = f"{d1:5.2f}" if d1 is not None else "  n/a"
            print(
                f"    {ename:8s}: euc={e['esim_euc'][0]:.4f}  unit={e['esim_unit'][0]:.4f}  sph={e['esim_sph'][0]:.4f} | "
                f"q99={e['q99_over_med'][0]:5.2f} hub2={e['hub2_over_med'][0]:4.2f} d1={d1s} rho={e['spearman_deg_r'][0]:+.2f} | "
                f"top1d={e['top1pct_mean_deg'][0]:5.2f} top1h2={e['top1pct_frac_hub2'][0]*100:4.1f}% min={e['minority_frac'][0]*100:4.1f}%"
            )
        print("  Key swaps:")
        for sname in ("plain_to_penalty", "plain_to_penalty_50", "plain_to_gensim1", "gensim4_to_gensim1", "eighR64_to_gensim1", "cong64_to_gensim1"):
            if sname not in rec["swaps"]:
                continue
            s = rec["swaps"][sname]["scores"]
            r = rec["swaps"][sname]["radii"]
            print(
                f"    {sname:20s}: 00={s['00'][0]:.4f} 01={s['01'][0]:.4f} 10={s['10'][0]:.4f} 11={s['11'][0]:.4f} | "
                f"tot={fmt_ci(s['total'], True)} rad={fmt_ci(s['radial'], True)} unit={fmt_ci(s['unit_diff'], True)} sph={fmt_ci(s['sph_diff'], True)} | "
                f"rel10={(np.exp(r['rel10_log'][0])-1)*100:+.2f}% rel2={(np.exp(r['rel2_log'][0])-1)*100:+.2f}%"
            )
        print("  Direct hub-halving / doubling (gensim1):")
        d = rec["dose"]["gensim1"]
        for lbl, grp, fac in (
            ("hub10 x0.5", "hub10", "0.5"),
            ("rand10 x0.5", "rand10", "0.5"),
            ("hub10-rand10 x0.5", "hub10_minus_rand10", "0.5"),
            ("hub2 x0.5", "hub2", "0.5"),
            ("rand2 x0.5", "rand2", "0.5"),
            ("hub2-rand2 x0.5", "hub2_minus_rand2", "0.5"),
            ("hub2 x2.0", "hub2", "2.0"),
            ("rand2 x2.0", "rand2", "2.0"),
        ):
            print(f"    {lbl:18s}: {fmt_ci(d[grp][fac], True)}")


if __name__ == "__main__":
    summary = summarize()
    print_report(summary)
