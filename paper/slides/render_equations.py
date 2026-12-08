"""Render the slide equations (SGNS loss, expected loss, target, optimum, gauge) to PNGs for Google Slides.

Sources: Gensim 4.4.0 word2vec_inner.pyx (loss, update, subsampling), scripts/sampled_target/target.py
(expected counts J, N), scripts/step0/theory.py and the paper draft, paper/current (expected-graph optimum -log k).
Run: python paper/slides/render_equations.py   -> paper/slides/equations/NN_name.png + equations.tex
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "cm"

OUT = Path(__file__).resolve().parent / "equations"
EQS = {
    "score": r"x_{ij} = \mathbf{u}_i \cdot \mathbf{v}_j, \qquad X = U V^{\top}",
    "pair_loss": r"\ell_{ij} = -\log\sigma(x_{ij}) - \sum_{n=1}^{k} \log\sigma(-x_{i j_n}), \qquad j_n \sim q",
    "neg_dist": r"q_j = \frac{c_j^{\,\alpha}}{\sum_l c_l^{\,\alpha}}, \qquad \alpha = 0.75 \ \mathrm{(default)}\ \mathrm{or}\ 1",
    "corpus_loss": r"\mathcal{L} = -\sum_{i,j} \left[ n^{+}_{ij} \log\sigma(x_{ij}) + n^{-}_{ij} \log\sigma(-x_{ij}) \right]",
    "expected_loss": r"\mathbb{E}[\mathcal{L}] = -\sum_{i,j} \left[ J_{ij} \log\sigma(x_{ij}) + N_{ij} \log\sigma(-x_{ij}) \right], \qquad J_{ij} = \mathbb{E}[n^{+}_{ij}],\ N_{ij} = \mathbb{E}[n^{-}_{ij}]",
    "neg_counts": r"N_{ij} \approx k\, q_j \sum_l J_{il}",
    "pos_counts": r"J_{ij} = R \sum_{r=1}^{W} \rho_r \sum_{t=0}^{L-1-r} \left[ (\mathbf{s}_t)_i (P^r)_{ij} + (\mathbf{s}_t)_j (P^r)_{ji} \right], \qquad P = D^{-1}A,\ \ \mathbf{s}_t = \mathbf{s}_0 P^t",
    "window": r"\rho_r = \frac{W + 1 - r}{W}\ \ \mathrm{(shrinking\ window)}, \qquad \rho_r = 1\ \ \mathrm{(fixed)}",
    "optimum_full": r"x^{*}_{ij} = \log \frac{J_{ij}}{N_{ij}}",
    "optimum_expected": r"\mathrm{expected\ graph},\ \alpha = 1,\ \mathrm{no\ subsampling:}\quad x^{*}_{ij} = -\log k\ \ \mathrm{for\ every}\ i,j",
    "optimum_rank_d": r"(U^{*}, V^{*}) = \arg\min_{U, V \in \mathbb{R}^{n \times d}} \ \mathbb{E}[\mathcal{L}](U V^{\top})",
    "gauge": r"U V^{\top} = (U G)(V G^{-\top})^{\top} \quad \mathrm{for\ any\ invertible}\ G",
    "balanced": r"\mathrm{balanced\ gauge:}\quad U^{\top} U = V^{\top} V, \qquad \mathrm{balanced\ norm} = \Vert \mathbf{u}_i \Vert",
    "balanced_svd": r"U V^{\top} = A S B^{\top}\ \mathrm{(SVD)} \ \Rightarrow\ U_{\mathrm{bal}} = A S^{1/2},\ \ V_{\mathrm{bal}} = B S^{1/2}",
    "sgd": r"\mathbf{u}_i \leftarrow \mathbf{u}_i + \eta_t \left[ (1 - \sigma(x_{ij}))\, \mathbf{v}_j - \sum_{n=1}^{k} \sigma(x_{i j_n})\, \mathbf{v}_{j_n} \right], \qquad \eta_t: 0.025 \rightarrow 10^{-4}\ \mathrm{linearly}",
    "subsample": r"\kappa_i = \min\left(1,\ \left(\sqrt{\frac{c_i}{s\,T}} + 1\right) \frac{s\,T}{c_i}\right), \qquad T = \sum_l c_l",
}

OUT.mkdir(parents=True, exist_ok=True)
lines = []
for n, (name, tex) in enumerate(EQS.items(), 1):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=28)
    fig.savefig(OUT / f"{n:02d}_{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.08, transparent=True)
    plt.close(fig)
    lines.append(f"% {n:02d} {name}\n{tex}\n")
(OUT / "equations.tex").write_text("\n".join(lines))
print(f"{len(EQS)} equations -> {OUT}")
