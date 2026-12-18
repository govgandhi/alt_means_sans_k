# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "numpy", "scipy", "networkx", "matplotlib", "gensim==4.4.0"]
# ///
"""Sadamori's full-rank norm formula, step by step (2026-12-17/18 discussion).

Run from the repo root:  uvx marimo edit --sandbox notebooks/20261218_pmi_norm_formula/pmi_norm_formula.py
Sections 1-5 compute everything on the 8-node lollipop. Section 6 loads the expected-BA results in
results/pmi_norm/ (made by ba_train.py and ba_layers.py in this folder; git-ignored, regenerate with them).
"""

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import networkx as nx
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    return mo, np, nx, plt, spearmanr


@app.cell
def _(mo):
    mo.md(r"""
    # Sadamori's norm formula, step by step

    **Optimum (full rank, any K, any exponent α).** Gensim skips a negative equal to the target, so pair $(i,j)$ has
    positive weight $p(j\mid i)$ and negative weight $K\,q(j)\,(1-p(j\mid i))$, with $q(j)=c_j^\alpha/\sum_k c_k^\alpha$. Setting each score's
    gradient to zero:

    $$M_{ij}=\log\frac{p(j\mid i)}{1-p(j\mid i)}-\log q(j)-\log K .$$

    **Norm (balanced gauge, exact for any matrix).** With $M=QSR^\top$, $u_i=(QS^{1/2})_i$, $v_i=(RS^{1/2})_i$:

    $$\|u_i\|^2=\underbrace{\log\tfrac{p(i\mid i)}{1-p(i\mid i)}}_{\text{logit of return}}\;\underbrace{-\log q(i)}_{\text{degree term}}\;-\log K\;+\underbrace{\textstyle\sum_k s_k Q_{ik}(Q_{ik}-R_{ik})}_{\text{mismatch}=u_i\cdot(u_i-v_i)} .$$

    Change the settings below; everything downstream reruns.
    """)
    return


@app.cell
def _(mo):
    T_ = mo.ui.slider(2, 50, value=10, label="window T")
    K_ = mo.ui.slider(1, 10, value=1, label="negatives K")
    a_ = mo.ui.slider(0.0, 1.0, step=0.05, value=1.0, label="exponent α")
    mo.hstack([T_, K_, a_])
    return T_, K_, a_


@app.cell
def _(np, nx):
    # Sadamori's lollipop: 4-cycle 0-1-2-3 with tail 0-4-5-6-7 (bipartite)
    A = nx.to_numpy_array(nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5), (5, 6), (6, 7)]), nodelist=range(8))
    N = len(A)
    deg = A.sum(1)
    P = A / deg[:, None]
    pi = deg / deg.sum()                      # stationary share = token share of long walks
    return A, N, P, deg, pi


@app.cell
def _(K_, P, T_, a_, np, pi):
    T, K, alpha = T_.value, K_.value, a_.value
    Pt = sum(np.linalg.matrix_power(P, r) for r in range(1, T + 1)) / T   # p(j|i), fixed window, infinite walks
    q = pi**alpha / (pi**alpha).sum()                                        # negative proposal
    M = np.log(Pt / ((1 - Pt) * q[None, :])) - np.log(K)
    return K, M, Pt, T, alpha, q


@app.cell
def _(mo):
    mo.md("## 1. The four terms, and the identity check")
    return


@app.cell
def _(K, M, Pt, np, q):
    Q, s, Rt = np.linalg.svd(M)
    U, V = Q * np.sqrt(s), Rt.T * np.sqrt(s)
    logit = np.log(np.diag(Pt) / (1 - np.diag(Pt)))
    degterm = -np.log(q)
    mismatch = (s * Q * (Q - Rt.T)).sum(1)                  # Sadamori's line, verbatim
    len2 = (U**2).sum(1)
    terms = {"p(i|i)": np.diag(Pt), "logit": logit, "-log q": degterm, "-log K": np.full(len(q), -np.log(K)),
             "mismatch": mismatch, "|u|^2": len2}
    print("identity error:", np.abs(logit + degterm - np.log(K) + mismatch - len2).max())
    return U, V, len2, logit, mismatch, terms


@app.cell
def _(mo, np, terms):
    mo.ui.table([{"node": i, **{k: round(float(v[i]), 3) for k, v in terms.items()}} for i in range(len(terms["logit"]))],
                selection=None)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Where the mismatch comes from
    Without the collision factor and at α = 1, $M$ is exactly symmetric (detailed balance), so the mismatch is
    $2\sum_{\lambda_k<0}|\lambda_k|\,e_{ik}^2$: the node's weight on $M$'s negative eigenvalues. Collision and α ≠ 1 add asymmetry.
    """)
    return


@app.cell
def _(M, np):
    S = (M + M.T) / 2
    lam, ev = np.linalg.eigh(S)
    neg_part = 2 * (ev**2 * np.where(lam < 0, -lam, 0)).sum(1)
    print("max |M - M^T|           ", np.abs(M - M.T).max().round(3))
    print("eigenvalues of sym part ", lam.round(3))
    print("2*neg-eigen part (sym)  ", neg_part.round(3))
    return


@app.cell
def _(mismatch, np):
    np.round(mismatch, 3)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Specificity vs the terms
    Plain KL: $\mathrm{KL}(p(\cdot\mid i)\,\|\,q)$ (project definition). Sadamori's (Slack): $\sum_j p(i,j)\log\frac{p(i,j)}{q(i)q(j)}$ with
    $p(i,j)=\pi_i\,p(j\mid i)$; at α = 1 it equals $\pi_i\times$ KL, so it carries degree. His notebook has no specificity cell,
    so this is our reading of his formula. 8 nodes, two of them mirror images: treat the numbers as fragile.
    """)
    return


@app.cell
def _(M, Pt, len2, logit, mismatch, np, pi, q, spearmanr):
    kl = (Pt * np.log(Pt / q[None, :])).sum(1)
    pij = pi[:, None] * Pt
    spec_sk = (pij * np.log(pij / np.outer(q, q))).sum(1)
    rows = []
    for _name, _x in [("mismatch", mismatch), ("diag M", np.diag(M)), ("logit", logit), ("|u|^2", len2)]:
        rows.append({"term": _name, "Spearman vs KL": round(spearmanr(kl, _x)[0], 3),
                     "Spearman vs Sadamori's": round(spearmanr(spec_sk, _x)[0], 3)})
    rows
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Full rank vs rank-d optimum vs Gensim (lollipop)
    The rank-d optimum minimizes the same expected loss with $U,V\in\mathbb{R}^{N\times d}$. At d = N it equals the
    formula; below N it departs from both the formula and its truncated SVD. Gensim: Sadamori's settings
    (shrink_windows off, sample 0, 500 walks of 200 per node, 10 epochs), exponent and K from the sliders.
    """)
    return


@app.cell
def _(K, M, Pt, np, pi, q):
    from scipy.optimize import minimize

    pos = pi[:, None] * Pt
    neg = pi[:, None] * K * q[None, :] * (1 - Pt)

    def rank_d(d, starts=5):
        n = len(q)

        def f(z):
            U, V = z[: n * d].reshape(n, d), z[n * d:].reshape(n, d)
            X = U @ V.T
            sp = 1 / (1 + np.exp(-X))
            G = neg * sp - pos * (1 - sp)
            return (pos * np.logaddexp(0, -X) + neg * np.logaddexp(0, X)).sum(), np.r_[(G @ V).ravel(), (G.T @ U).ravel()]

        best = min((minimize(f, np.random.default_rng(s).normal(0, 0.1, 2 * n * d), jac=True, method="L-BFGS-B",
                             options={"maxiter": 20000, "gtol": 1e-12}) for s in range(starts)), key=lambda r: r.fun)
        return best.x[: n * d].reshape(n, d) @ best.x[n * d:].reshape(n, d).T

    def bal_len2(X, d=None):
        a, s, _ = np.linalg.svd(X)
        d = d or len(s)
        return (a[:, :d] ** 2 * s[:d]).sum(1)

    print("full-rank |u|^2", bal_len2(M).round(3))
    return bal_len2, rank_d


@app.cell
def _(mo):
    run_gensim = mo.ui.run_button(label="train Gensim (≈1 min)")
    run_gensim
    return (run_gensim,)


@app.cell
def _(A, K, N, T, alpha, mo, np, run_gensim):
    mo.stop(not run_gensim.value, mo.md("*Press the button to train Gensim.*"))
    from gensim.models import Word2Vec
    from scipy import sparse

    Asp = sparse.csr_matrix(A)
    rng = np.random.default_rng(0)

    def walk(start, L=200):
        w = [start]
        for _ in range(L - 1):
            w.append(rng.choice(Asp.indices[Asp.indptr[w[-1]]: Asp.indptr[w[-1] + 1]]))
        return [str(x) for x in w]

    walks = [walk(i) for i in range(N) for _ in range(500)]

    def gensim_X(d):
        m = Word2Vec(walks, vector_size=d, window=T, negative=K, sg=1, ns_exponent=alpha, sample=0,
                     shrink_windows=False, epochs=10, workers=1, seed=0)
        idx = [m.wv.key_to_index[str(i)] for i in range(N)]
        return m.wv.vectors[idx].astype(float) @ m.syn1neg[idx].astype(float).T
    return (gensim_X,)


@app.cell
def _(M, bal_len2, deg, gensim_X, np, rank_d):
    table = []
    for _d in (8, 4, 2):
        _opt, _svd, _gen = bal_len2(rank_d(_d), _d), bal_len2(M, _d), bal_len2(gensim_X(_d), _d)
        table.append({"d": _d, "max|opt - svd(M)|": round(np.abs(_opt - _svd).max(), 3),
                      "max|gensim - opt|": round(np.abs(_gen - _opt).max(), 3),
                      "optimum": _opt.round(3).tolist(), "gensim": _gen.round(3).tolist()})
    table
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Expected BA graph (N = 10⁴, defaults, seed 0, uniform starts) — three layers
    Loaded from `results/pmi_norm/` (exact $J$, $N^-$ from `results/expected_graph/ba_s0/defaults`). Here $M$ has
    numerical rank ≈ 2, so the rank-100 optimum *is* the full-rank optimum: the dimension layer is zero, and the
    whole Gensim curve is training. Each norm is split into the gauge-free self-score $x_{ii}=u_i\cdot v_i$ and the mismatch.
    """)
    return


@app.cell
def _(np):
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "results/pmi_norm"
    Lz, Gz = np.load(root / "ba_layers.npz"), np.load(root / "ba_gensim_A_s0.npz")

    def bal(U, V):
        Lq, Lr = np.linalg.qr(U)
        _, Rr = np.linalg.qr(V)
        a, s, _ = np.linalg.svd(Lr @ Rr.T)
        return ((Lq @ a) ** 2 * s).sum(1)

    kba = Lz["degree"]
    layers = {"full rank": (Lz["l2_full"], Lz["diagM"]), "rank 100": (Lz["l2_d"], Lz["diag_d"]),
              "Gensim": (bal(Gz["U"], Gz["V"]), np.einsum("ij,ij->i", Gz["U"], Gz["V"]))}
    print("singular values of M, first 3:", Lz["sv"][:3].round(4))
    return kba, layers


@app.cell
def _(kba, layers, np, plt):
    edges = np.unique(np.round(np.geomspace(5, kba.max() + 1, 12)))
    bins = [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:]) if ((kba >= lo) & (kba < hi)).sum() >= 10]
    centre = [np.sqrt(lo * (hi - 1)) for lo, hi in bins]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    for _name, (_l2, _dg) in layers.items():
        for _a, _y, _title in zip(ax, (_l2, _dg, _l2 - _dg), ("balanced |u|² (gauge-dependent)", "self-score u·v (gauge-free)", "mismatch")):
            _a.plot(centre, [np.median(_y[(kba >= lo) & (kba < hi)]) for lo, hi in bins], "o",
                    ms=3, label=_name, ls="--" if _name == "rank 100" else "-")
            _a.set(xscale="log", xlabel="degree", title=_title)
    ax[0].legend()
    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()
