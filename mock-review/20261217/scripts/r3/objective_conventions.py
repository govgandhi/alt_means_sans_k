"""R3 check: does the Appendix A loss check test the objective the solver minimizes?

Appendix A (main.tex:448) says the expected loss "with x~" was compared with Gensim's own loss.
check_loss_formula.py instead evaluates Gensim's *loss-counter* convention: exact 1000-bin table,
index int((x+6)*83), negatives read at -x, |x|>=6 -> 0. The solver (step1.py / blog.py) minimizes
sum J softplus(-x~) + N softplus(x~), x~ = 0.996 x - 0.030, i.e. the *update* convention.
Here, on the Appendix A graph (BA N=500, m=5, seed 0; d=20; settings 'stage0' and 'defaults'), we
(1) evaluate the three conventions at the check's 'svd' vectors, and
(2) minimize each convention at d=20 from the same start and compare balanced norms (bin medians).
Run (from r3/): uv run --no-project --python 3.13 --with gensim==4.4.0,networkx,numpy,scipy \
    python -I checks/objective_conventions.py WT_ROOT
"""
import json, sys
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.optimize import minimize

WT = Path(sys.argv[1])
sys.path.insert(0, str(WT / "scripts/sampled_target"))
sys.dont_write_bytecode = True
from target import SETTINGS, expected_counts, gensim_tables  # noqa: E402
from gensim.models import Word2Vec  # noqa: E402

N, M_BA, R, L, WIN, NEG, D = 500, 5, 10, 80, 5, 5, 20
TABLE = np.log(1 / (1 + np.exp(-((np.arange(1000) / 1000 * 2 - 1) * 6).astype(np.float32))))


def walks(indptr, indices, rng):
    w = np.empty((N * R, L), dtype=np.int64); w[:, 0] = np.repeat(np.arange(N), R)
    for t in range(1, L):
        c = w[:, t - 1]; deg = indptr[c + 1] - indptr[c]
        w[:, t] = indices[indptr[c] + (rng.random(len(c)) * deg).astype(np.int64)]
    return w


def table_terms(x):
    idx = np.clip(((x.astype(np.float32) + 6) * 83).astype(np.int64), 0, 999)
    return np.where(np.abs(x) < 6, -TABLE[idx], 0.0)


def sp(z):
    return np.logaddexp(0, z)


def loss(kind, J, Nn, x):
    if kind == "counter_table":      # what check_loss_formula.py compares to Gensim's reported loss
        return float((J * table_terms(x) + Nn * table_terms(-x)).sum())
    xt = 0.996 * x - 0.030 if kind == "solver_xtilde" else x
    return float((J * sp(-xt) + Nn * sp(xt)).sum())


def solve(kind, J, Nn, U0, V0):
    a, b = (0.996, -0.030) if kind == "solver_xtilde" else ((0.996, 0.0) if kind == "counter_linear" else (1.0, 0.0))

    def f(p):
        U, V = p[:N * D].reshape(N, D), p[N * D:].reshape(N, D)
        x = U @ V.T
        if kind == "counter_linear":   # linearized counter: positives at 0.996x-0.030, negatives at 0.996x+0.030
            xp, xn = 0.996 * x - 0.030, 0.996 * x + 0.030
            val = (J * sp(-xp) + Nn * sp(xn)).sum()
            G = 0.996 * (-J / (1 + np.exp(xp)) + Nn / (1 + np.exp(-xn)))
        else:
            xt = a * x + b
            val = (J * sp(-xt) + Nn * sp(xt)).sum()
            G = a * (-J / (1 + np.exp(xt)) + Nn / (1 + np.exp(-xt)))
        return val, np.concatenate([(G @ V).ravel(), (G.T @ U).ravel()])
    r = minimize(f, np.concatenate([U0.ravel(), V0.ravel()]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=20000, gtol=1e-9, ftol=1e-15))
    U, V = r.x[:N * D].reshape(N, D), r.x[N * D:].reshape(N, D)
    qu, ru = np.linalg.qr(U); _, rv = np.linalg.qr(V); A, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ A * np.sqrt(s), axis=1), r.nit, float(r.fun)


def main():
    G = nx.barabasi_albert_graph(N, M_BA, seed=0)
    csr = nx.to_scipy_sparse_array(G, nodelist=range(N), format="csr")
    deg = np.asarray(csr.sum(1)).ravel()
    out = {}
    for setting in ("stage0", "defaults"):
        rng = np.random.default_rng(1)
        keys = np.array([str(i) for i in range(N)], dtype=object)
        cfg = SETTINGS[setting]
        m = Word2Vec(vector_size=D, window=WIN, sg=1, hs=0, negative=NEG, workers=1, seed=0, **cfg)
        m.build_vocab(keys[walks(csr.indptr.astype(np.int64), csr.indices.astype(np.int64), rng)].tolist())
        q, kappa = gensim_tables(m, N)
        J, Nn = expected_counts(csr.astype(float), q, kappa, R, L, WIN, NEG, cfg["shrink_windows"])
        X = np.log(J) - np.log(Nn)
        u, s, vt = np.linalg.svd(np.where(np.isfinite(X), X, -20))
        U0, V0 = u[:, :D] * np.sqrt(s[:D]), vt[:D].T * np.sqrt(s[:D])
        x = U0 @ V0.T
        ev = {k: loss(k, J, Nn, x) for k in ("counter_table", "solver_xtilde", "exact")}
        res = {"loss_at_svd_vectors": ev,
               "rel_solver_vs_counter": ev["solver_xtilde"] / ev["counter_table"] - 1,
               "rel_exact_vs_counter": ev["exact"] / ev["counter_table"] - 1}
        norms = {}
        for kind in ("solver_xtilde", "counter_linear", "exact"):
            nrm, nit, fun = solve(kind, J, Nn, U0, V0)
            norms[kind] = nrm
            res[f"opt_{kind}_iters"] = nit
        bins = np.unique(np.floor(np.log10(deg) * 4))
        idx = np.floor(np.log10(deg) * 4)
        med = {k: np.array([np.median(v[idx == b]) for b in bins if (idx == b).sum() >= 10]) for k, v in norms.items()}
        res["bin_median_rel_diff_counter_vs_solver_max"] = float(np.max(np.abs(med["counter_linear"] / med["solver_xtilde"] - 1)))
        res["bin_median_rel_diff_exact_vs_solver_max"] = float(np.max(np.abs(med["exact"] / med["solver_xtilde"] - 1)))
        res["mean_norm"] = {k: float(v.mean()) for k, v in norms.items()}
        out[setting] = res
        print(setting, json.dumps(res, indent=1), flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
