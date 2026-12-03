"""Draw the citation genealogy for the latent-property geometry review.

Inputs: none (the graph is transcribed from the lineage notes 01-04 in the parent folder;
each node's claim is documented in the paper cards there).
Outputs: genealogy.dot, genealogy.pdf, genealogy.png next to this script.
Run: python3 make_genealogy.py   (needs Graphviz `dot` on PATH)
"""

import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent

LINEAGES = {
    "I": ("I. Statistical latent-space and spectral geometry", "#e8f0fb"),
    "II": ("II. Hidden metric spaces and hyperbolic geometry", "#eaf6ec"),
    "III": ("III. Skip-gram as factorization, on graphs", "#fdf1e3"),
    "IV": ("IV. Static word-vector norms and directions", "#f6e9f4"),
}

# (id, lineage, label, is_seed)
NODES = [
    ("hoff02", "I", "Hoff, Raftery & Handcock 2002\nprojection model: activity = length,\ntraits = direction", True),
    ("kriv09", "I", "Krivitsky et al. 2009\nno sociality term: degree goes into position", False),
    ("mamayuan20", "I", "Ma, Ma & Yuan 2020\nsplit of degree between bias and norm\nis a convention", False),
    ("ys07", "I", "Young & Scheinerman 2007\nRDPG", True),
    ("lyz14", "I", "Lyzinski et al. 2014\nDCSBM = rays; low-norm nodes\nhave worst directions", False),
    ("grdpg22", "I", "Rubin-Delanchy et al. 2022 GRDPG\nindefinite B: degree distribution\nshifts Euclidean angles", True),
    ("mrd21", "I", "Modell & Rubin-Delanchy 2021\nrandom-walk Laplacian removes degree", False),
    ("parkhao26", "I", "Park & Hao 2026 (preprint)\nD^-a A D^-a: norm ~ theta^(1-a)", False),
    ("kn11", "I", "Karrer & Newman 2011\nDCSBM", True),
    ("qr13", "I", "Qin & Rohe 2013\nregularized Laplacian: degree in length,\ncommunity in direction", True),
    ("jin15", "I", "Jin 2015 SCORE\neigenvector ratios cancel theta", True),
    ("sesh20", "I", "Seshadhri et al. 2020\ntied low-rank cannot fit triangles", False),
    ("chan20", "I", "Chanpuriya et al. 2020\nuntied factors can", False),

    ("s1_08", "II", "Serrano, Krioukov & Boguna 2008\nS1: expected degree kappa is\na separate hidden variable", True),
    ("krio10", "II", "Krioukov et al. 2010\nr = R - 2 ln kappa (by construction)", True),
    ("bog10", "II", "Boguna et al. 2010\nlikelihood forces expected = observed degree", True),
    ("pso12", "II", "Papadopoulos et al. 2012\nradius = popularity, angle = similarity", True),
    ("merc19", "II", "Garcia-Perez et al. 2019 Mercator\nradius from degree matching", False),
    ("fopr18", "II", "Faqeeh, Osat & Radicchi 2018\nangle ~ community", False),
    ("zyr21", "II", "Zhang, Yang & Radicchi 2021\nnode2vec centroid distance vs degree\n|rho| ~ 0.24 (Mercator 0.95)", False),
    ("nk17", "II", "Nickel & Kiela 2017 Poincare\nnorm ~ generality (empirical)", True),
    ("tifrea19", "II", "Tifrea et al. 2019 Poincare GloVe\ndistance loss: origin not identified", False),

    ("mik13", "III", "Mikolov et al. 2013\nSGNS, unigram^0.75 negatives", True),
    ("lg14", "III", "Levy & Goldberg 2014\noptimum = shifted PMI (scores, not factors)", True),
    ("dw14", "III", "DeepWalk 2014 / LINE 2015 /\nnode2vec 2016", True),
    ("netmf18", "III", "Qiu et al. 2018 NetMF\nclosed-form target at exponent 1", True),
    ("carr19", "III", "Carrington et al. 2019\nGL(d) gauge: norms, cosines\nnot identified", False),
    ("zt23", "III", "Zhang & Tang 2023\nDCSBM, exponent 1: target degree-free", False),
    ("r2v21", "III", "Kojaku et al. 2021 residual2vec\nnegatives = null model removed", True),
    ("da23", "III", "Davison & Austern 2023\ngraphon limits; sampler is the model", True),
    ("dmw24", "III", "Davison, Morgan & Ward 2024\nexponent 1: minimizers degree-free\n(balanced gauge)", True),
    ("hss21", "III", "Huang, Silva & Singh 2021\nPMI norms ~ degree-free,\nautocovariance norms ~ degree", False),
    ("zls18", "III", "Zhang, Lu & Shai 2018\ntrained norm-degree order\nreverses with epochs", False),

    ("sw15", "IV", "Schakel & Wilson 2015\nnorm rises then falls with frequency", True),
    ("ws15", "IV", "Wilson & Schakel 2015\ncontrolled: frequency up, length up;\nnoise up, length down", True),
    ("arora16", "IV", "Arora et al. 2016 RAND-WALK\nnorm^2 increases with log p", True),
    ("eth19", "IV", "Ethayarajh et al. 2019\nnorm^2 decreases with log p", False),
    ("mt17", "IV", "Mimno & Thompson 2017\nSGNS cone; W and C anti-aligned", True),
    ("mv18", "IV", "Mu & Viswanath 2018\ncommon direction, frequency in top PCs", True),
    ("murray23", "IV", "Murray et al. 2023 PNAS\ninverted-U; exposure vs context diversity", True),
    ("yokoi20", "IV", "Yokoi et al. 2020 WRD\nnorm = weight, direction = meaning", False),
    ("oyama23", "IV", "Oyama, Yokoi & Shimodaira 2023\nnorm^2 ~ 2 KL at the optimum;\ninverted-U at 10 epochs only", True),
    ("zw24", "IV", "Yokoi et al. 2024 Zipfian whitening\nbase measure sets the sign", False),
]

BUILDS = [
    ("hoff02", "kriv09"), ("kriv09", "mamayuan20"), ("hoff02", "mamayuan20"),
    ("ys07", "lyz14"), ("lyz14", "grdpg22"), ("grdpg22", "mrd21"), ("mrd21", "parkhao26"),
    ("kn11", "qr13"), ("kn11", "jin15"), ("qr13", "parkhao26"),
    ("s1_08", "krio10"), ("krio10", "bog10"), ("krio10", "pso12"), ("pso12", "merc19"),
    ("pso12", "fopr18"), ("merc19", "zyr21"), ("nk17", "tifrea19"),
    ("mik13", "lg14"), ("mik13", "dw14"), ("lg14", "netmf18"), ("dw14", "netmf18"),
    ("lg14", "carr19"), ("netmf18", "zt23"), ("netmf18", "r2v21"), ("da23", "dmw24"),
    ("netmf18", "hss21"), ("dw14", "zls18"),
    ("sw15", "ws15"), ("sw15", "murray23"), ("ws15", "murray23"), ("yokoi20", "oyama23"),
    ("sw15", "oyama23"), ("oyama23", "zw24"), ("arora16", "mv18"), ("mv18", "zw24"),
]

CROSS = [  # citation links between lineages
    ("netmf18", "zt23"), ("qr13", "zt23"), ("kn11", "dmw24"), ("lg14", "arora16"),
    ("krio10", "nk17"), ("dw14", "zyr21"), ("murray23", "zls18"),
]

TENSIONS = [  # contradictions or forks noted in the lineage notes
    ("sesh20", "chan20", "untied refutes"),
    ("arora16", "eth19", "opposite sign"),
    ("arora16", "zw24", "reconciled"),
    ("zt23", "dmw24", "exponent != 1:\nsymmetric vs ordered"),
]

LINKS = [  # conceptual links drawn by this review, not by the papers
    ("r2v21", "zw24", "null / base measure\ndecides placement"),
    ("mrd21", "zt23", "same cancellation"),
    ("bog10", "r2v21", "uniform null puts\ndegree in a node bias"),
]


def dot_source() -> str:
    lines = [
        "digraph G {",
        '  graph [rankdir=LR, fontname="Helvetica", fontsize=11, nodesep=0.18, ranksep=0.35, newrank=true];',
        '  node [shape=box, style="rounded,filled", fillcolor=white, fontname="Helvetica", fontsize=8, margin="0.06,0.03"];',
        '  edge [color="#555555", arrowsize=0.5, fontname="Helvetica"];',
    ]
    for key, (title, color) in LINEAGES.items():
        lines += [f"  subgraph cluster_{key} {{", f'    label="{title}"; style=filled; color="{color}"; fontsize=11;']
        for nid, lin, label, seed in NODES:
            if lin == key:
                extra = ', penwidth=2, color="#222222"' if seed else ', color="#888888"'
                lines.append(f'    {nid} [label="{label}"{extra}];')
        lines.append("  }")
    lines += [f"  {a} -> {b};" for a, b in BUILDS]
    lines += [f'  {a} -> {b} [color="#1f5fbf", style=dashed];' for a, b in CROSS if (a, b) not in BUILDS]
    lines += [f'  {a} -> {b} [dir=none, color="#c0392b", penwidth=1.4, label="{t}", fontsize=7, fontcolor="#c0392b"];' for a, b, t in TENSIONS]
    lines += [f'  {a} -> {b} [dir=none, color="#7d7d7d", style=dotted, penwidth=1.4, label="{t}", fontsize=7, fontcolor="#555555", constraint=false];' for a, b, t in LINKS]
    lines.append("}")
    return "\n".join(lines)


def main() -> None:
    dot_path = OUT / "genealogy.dot"
    dot_path.write_text(dot_source())
    for fmt in ("pdf", "png"):
        extra = ["-Gdpi=200"] if fmt == "png" else []
        subprocess.run(["dot", f"-T{fmt}", *extra, str(dot_path), "-o", str(OUT / f"genealogy.{fmt}")], check=True)


if __name__ == "__main__":
    main()
