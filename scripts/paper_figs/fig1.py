"""Fig. 1 (3 panels, page width): the norm-frequency curve is widespread, depends on settings, and training alone can draw it.

(a) Balanced norm / mean (Appendix B of the draft) against each data set's own frequency (node degree; node strength for organizations; word
    count for hep-th) at Gensim defaults, one series per data set: walks on
    Murray et al.'s organization-flow network (x = node strength), hep-th words, BlogCatalog (5 seeds each, as in
    (b)-(c)), and the link-prediction networks wiki-Vote, ca-AstroPh and Cora (full graph, seed 0, one reused
    corpus; blog.py `train defaults normal`, Gensim's tables from that corpus). Colour and marker = data set; networks as in Fig. 2(b).
(b) BlogCatalog: balanced norm / mean against degree under the three settings.
--raw: Supplemental Fig. S3, panels (a)-(b) with the raw norms Gensim returns (figS3_raw_norms.{pdf,png}).
(c) Expected Barabasi-Albert graph: balanced norm against degree under the three settings; dotted = exact optimum
    of Gensim's expected loss per setting under uniform walk starts (optimum_ba_uniform.json, from
    scripts/sampled_target/optimum_ba_uniform.py), dashed = Qiu et al.'s full-rank optimum; inset zooms.
Points: per-seed bin means, then mean +/- s.e. over 5 seeds ((a) organizations: s.e. over organizations);
4 log bins per decade, >= 10 tokens in every seed; hollow = < 30 tokens in some seed.
Every walk corpus starts 10 walks at every node (analysis/walk_starts_uniform_spec.md); runs from the cluster.
Inputs: results/step0/runs/{text,blog,real,ba}_{A,B,SW}_s*.npz, results/step0/optimum_ba_uniform.json,
results/linkpred_pilot/{wiki-Vote,ca-AstroPh,subelj-cora-cora}/{graph.npz,defaults/seed0/normal_s0.npz}, Murray et al. factors and
sizes (data/external/pnas_murray2023/extracted/...).
--sbm: candidate with the expected block model as (a) and the data sets as (c) (order of graphs as Fig. 2); block model (results/illustration/sbm/summary_defaults_normal.npz, scripts/paper_figs/fig1c_sbm.py):
    balanced norm against degree per community at Gensim defaults, trained (solid) and exact optimum (dotted), one hue in
    three shades (one data set); written to fig1_problem_sbm.{pdf,png}, the paper's Fig. 1 since 2026-12-23
    (fig1_problem_v2, expected BA as (c), is archived in archive/figures_superseded/).
Output: paper/current/figures/fig1_problem_v2.{pdf,png}
--sbm --d3: the same with the block model at d = 3 (summary_d3_normal.npz; run_sbm_d3_reused.sh) -> fig1_problem_sbm_d3_preview.
Run: .venv/bin/python scripts/paper_figs/fig1.py [--raw | --sbm [--d3]]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/paper_figs"), str(ROOT / "scripts/step0")]
import matplotlib.pyplot as plt  # noqa: E402
from anchor_pnas import read_sizes  # noqa: E402
from style import (INK, MUTED, GRID, MIN_PER_BIN, NETWORK_COLORS, NETWORK_MARKERS, PAGE, SETTINGS, SETTING_LABELS, SETTING_MARKERS,  # noqa: E402
                   DATASET_STYLE, SETTING_LS, log_bins, panel, plain_log_ticks, series, setup)

RUNS = ROOT / "results/step0/runs"
PNAS = ROOT / "data/external/pnas_murray2023/extracted"
FACTORS = PNAS / "derived/Derived/Embeddings/precedence/factors/d300_ws1_precedence_w2vfactors.csv"
SIZES = PNAS / "additional/Additional/2008-2019_inst_sizes.txt"
RAW = "--raw" in sys.argv  # Supplemental Fig. S3: (a)-(b) with the raw norms Gensim returns
SBM = "--sbm" in sys.argv  # candidate (c): expected block model instead of expected BA
D3 = "--d3" in sys.argv  # with --sbm: block model at d = 3 (blog.py SETTINGS d3), the rank of its optimum
SBM_SHADES = ["#3f1d78", "#7a5cb8", "#b3a3dc"]  # one hue (no network uses purple), dark = largest community
OUT = ROOT / ("paper/current/figures/figS3_raw_norms.pdf" if RAW else
              "paper/current/figures/fig1_problem_sbm" + ("_d3_preview" if D3 else "") + ".pdf" if SBM else "paper/current/figures/fig1_problem_v2.pdf")
FIELD, PFIELD, YLAB = ("raw_norm", "norm_raw", "raw norm / mean") if RAW else ("balanced_norm", "norm_balanced", "balanced norm / mean")


def seed_bins(values: list[tuple[np.ndarray, np.ndarray]]):
    """Per-seed bin means on shared log bins; keep bins with >= MIN_PER_BIN tokens in every seed."""
    edges = log_bins(np.concatenate([x for x, _ in values]))
    per = []
    for x, y in values:
        idx = np.digitize(x, edges)
        per.append({b: (y[idx == b].mean(), (idx == b).sum(), np.log(x[idx == b]).mean()) for b in np.unique(idx)})
    keep = sorted(b for b in per[0] if all(b in s and s[b][1] >= MIN_PER_BIN for s in per))
    st = np.array([[s[b] for b in keep] for s in per])
    m = st[..., 0]
    se = m.std(0, ddof=1) / np.sqrt(len(m)) if len(m) > 1 else None
    return np.exp(st[..., 2].mean(0)), m.mean(0), se, st[..., 1].min(0)


def runs(corpus: str, col: str, field: str, normalize: bool, scale_x: bool = False):
    vals = []
    for p in sorted(RUNS.glob(f"{corpus}_{col}_s*.npz")):
        r = np.load(p)
        x, y = r["x"].astype(float), r[field] / (r[field].mean() if normalize else 1)
        vals.append((x / np.median(x) if scale_x else x, y))
    return seed_bins(vals)


PILOT = ROOT / "results/linkpred_pilot"
LINKPRED = [("wiki-Vote", "wiki-Vote", 1), ("ca-AstroPh", "ca-AstroPh", 2), ("Cora", "subelj-cora-cora", 3)]  # index into NETWORK_*


def pilot(folder: str):
    """Link-prediction networks, full graph: norm / mean of Gensim-default vectors (seed 0, one reused corpus)."""
    t = np.load(PILOT / folder / "defaults/seed0/normal_s0.npz")
    g = np.load(PILOT / folder / "graph.npz")
    degree = np.diff(g["indptr"]).astype(float) if np.all(g["data"] == 1) else None
    assert degree is not None, f"{folder}: weighted graph, degree is not the row count"
    keep = np.abs(t["U"]).sum(1) > 0  # nodes in Gensim's vocabulary (rows of absent nodes are zero)
    y = balanced(t["U"][keep], t["V"][keep]) if not RAW else np.linalg.norm(t["U"][keep], axis=1)
    return seed_bins([(degree[keep], y / y.mean())])


def balanced(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def murray():
    sizes = read_sizes(SIZES)
    with FACTORS.open() as f:
        pairs = np.array([(sizes[r["cwts_org_no"]], float(r["l2norm"])) for r in csv.DictReader(f)
                          if r["cwts_org_no"] in sizes])
    x, y = pairs[:, 0] / np.median(pairs[:, 0]), pairs[:, 1] / pairs[:, 1].mean()
    edges = log_bins(x)
    idx = np.digitize(x, edges)
    bins = [b for b in np.unique(idx) if (idx == b).sum() >= MIN_PER_BIN]
    g = [idx == b for b in bins]
    return (np.array([np.exp(np.log(x[k]).mean()) for k in g]), np.array([y[k].mean() for k in g]),
            np.array([y[k].std(ddof=1) / np.sqrt(k.sum()) for k in g]), np.array([k.sum() for k in g]))


def main() -> None:
    setup()
    opt = json.loads((ROOT / "results/step0/optimum_ba_uniform.json").read_text())
    fig, axes = plt.subplots(1, 2 if RAW else 3, figsize=(PAGE * (2 / 3 if RAW else 1), 2.35), constrained_layout=True)
    a, b = axes[:2]
    c = None if RAW else axes[2]
    if SBM:  # block model first, data from earlier studies last: the order of graphs in Fig. 2
        a, c = c, a
    la, lc = ("c", "a") if SBM else ("a", "c")

    # (a) widespread: every data set at Gensim defaults; colour and marker = data set (networks as in Fig. 2(b))
    data = [("organizations", runs("real", "A", FIELD, True), *DATASET_STYLE["organizations"]),
            ("hep-th words", runs("text", "A", FIELD, True), *DATASET_STYLE["hep-th words"]),
            ("BlogCatalog", runs("blog", "A", FIELD, True), NETWORK_COLORS[0], NETWORK_MARKERS[0])]
    data += [(name, pilot(folder), NETWORK_COLORS[i], NETWORK_MARKERS[i]) for name, folder, i in LINKPRED]
    for name, (x, m, se, n), col, mk in data:
        series(a, x, m, n, col, mk, err=se, label=name)
    a.legend(loc="upper left", handlelength=1.4, borderaxespad=0.2, ncol=2, columnspacing=0.6, handletextpad=0.4)
    a.set_xscale("log")
    plain_log_ticks(a, every=2)
    a.set_xlabel("frequency (degree, strength, or word count)")
    a.set_ylabel(YLAB)
    a.set_ylim(top=1.95)
    panel(a, la, "Data from earlier studies, Gensim defaults" if SBM else "Across data, at Gensim defaults")

    # (b) settings change the curve on the same data
    for col in SETTINGS:
        x, m, se, n = runs("blog", col, FIELD, True)
        series(b, x, m, n, NETWORK_COLORS[0] if col == "A" else SETTINGS[col], SETTING_MARKERS[col], err=se, ls=SETTING_LS[col],  # defaults in BlogCatalog's colour, as (c) and Fig. 2
               label=SETTING_LABELS[col].replace(" settings", ""))
    b.legend(loc="upper left", handlelength=2.4, borderaxespad=0.2, handletextpad=0.4)
    b.set_xscale("log")
    plain_log_ticks(b)
    b.set_ylim(top=b.get_ylim()[1] + 0.15)
    b.set_xlabel("node degree")
    b.set_ylabel(YLAB)
    panel(b, "b", "BlogCatalog: depends on settings")

    if SBM:
        # (c) expected block model: optimum flat in degree within each community, trained norms are not
        z = np.load(ROOT / f"results/illustration/sbm/summary_{'d3' if D3 else 'defaults'}_normal.npz")
        deg, g, sizes = z["degree"], z["community"], z["sizes"]
        seeds = sorted({k.split("_")[0] for k in z.files if k.startswith("s") and k.endswith("_trained")})
        for k, shade in enumerate(SBM_SHADES):
            sel = g == k
            x, m, se, n = seed_bins([(deg[sel], z[f"{s}_trained"][sel]) for s in seeds])
            series(c, x, m, n, shade, "o", err=se)
            ox, om, _, _ = seed_bins([(deg[sel], z[f"{s}_optimum"][sel]) for s in seeds])
            c.plot(ox, om, color=shade, ls=":", lw=1.3)
            c.annotate(f"{sizes[k]:,} nodes", (ox[0], om[0]), xytext=(-3, 0), textcoords="offset points", ha="right",
                       va="center", color=shade, fontsize=6.5)
        c.plot([], [], color=MUTED, lw=1.1, marker="o", ms=3.6, label="trained, Gensim defaults" + (", d = 3" if D3 else ""))
        c.plot([], [], color=MUTED, lw=1.3, ls=":", label="optimum")
        c.legend(loc="upper left", handlelength=1.8, borderaxespad=0.2, handletextpad=0.4)
        c.set_xscale("log")
        plain_log_ticks(c)
        c.set_xlim(left=c.get_xlim()[0] / 4)
        c.set_ylim(top=c.get_ylim()[1] + 0.12)
        c.set_xlabel("expected degree")
        c.set_ylabel("balanced norm")
        panel(c, lc, "Block model, d = 3" if D3 else "Block model: training adds degree")
    elif not RAW:
        # (c) expected BA: flat optimum, trained curves are all training
        inset = c.inset_axes([0.14, 0.62, 0.38, 0.3])
        for col in SETTINGS:
            x, m, se, n = runs("ba", col, "balanced_norm", False)
            series(c, x, m, n, SETTINGS[col], SETTING_MARKERS[col], err=se, ls=SETTING_LS[col])
            ox, om, _, _ = seed_bins([(np.array(r["degree"], float), np.array(r["norm"]["gensim"]))
                                      for r in opt["settings"][col]["runs"]])
            for t in (c, inset):
                t.plot(ox, om, color=SETTINGS[col], ls=":", lw=1.3)
        for t in (c, inset):
            t.axhline(opt["qiu_level"], color=INK, ls="--", lw=0.8, dashes=(4, 2))
            t.set_xscale("log")
            plain_log_ticks(t)
        inset.set_xlim(c.get_xlim())
        inset.set_ylim(1.25, 1.315)
        inset.set_title("optima, zoomed", fontsize=6.5, pad=1.5)
        inset.tick_params(labelsize=6, length=2)
        inset.yaxis.tick_right()
        inset.set_xticklabels([], minor=True)
        inset.grid(True, which="major", color=GRID, linewidth=0.3)
        c.set_xlabel("node degree")
        c.set_ylabel("balanced norm")
        panel(c, "c", "No degree in the optimum")

    if not RAW and not SBM:  # (a) and (b) carry their own legends; this one keys the optima in (c), above (c)
        handles = [plt.Line2D([], [], color=MUTED, lw=1.3, ls=":", label="optimum (grey of its setting)"),
                   plt.Line2D([], [], color=INK, lw=0.8, ls="--", dashes=(4, 2), label="Qiu et al. optimum")]
        fig.legend(handles=handles, loc="outside upper right", ncol=2, handlelength=1.8, columnspacing=0.9,
                   handletextpad=0.4)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    print("saved", OUT)


if __name__ == "__main__":
    main()
