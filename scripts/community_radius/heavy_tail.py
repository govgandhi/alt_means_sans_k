"""Full-corpus rank-64 matched-corpus bridge and spectral/decoder study on heavy-tailed DCSBMs.

Tests sparse (c=5) strongly heavy-tailed DCSBMs (hub10x and powerlaw) across
lam in {1.10, 1.25} and n in {1024, 4096, 16384}, comparing:
  - Plain deterministic full-gradient SGNS (eta = 0)
  - Collision-corrected penalized full-gradient SGNS (Smith et al. penalty)
  - Native Gensim 1-epoch (large step) and 4-epoch (quarter rate, matched cumulative rate)
  - Linearized node2vec matrix Eq. (5): eigh(R) rank-64
  - Congruence truncation: D^{-1/2} Gamma_r Phi_r^{1/2} (r = 64, 4) and Gamma_r Phi_r^{1/2}
  - Graph-only references: Bethe Hessian, Nonbacktracking, Belief Propagation
Evaluated with Euclidean K-means, unit-vector Euclidean K-means, true spherical (cosine)
K-means, reciprocal length swaps, and direct hub-halving/doubling (top 10% and top 2%)
with matched random-node placebos.
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigs, eigsh
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(SCRIPT_DIR))

from bridge import TracedGensim, noise_law
from data import walks
from expectation import ExpectedObjective
from gensim_training import require_correct_blas, set_negative_table, train_checked
from readout import metric, representations, starts, two_means

OUT_DEFAULT = ROOT / "results" / "community_radius" / "heavy_tail"


def digest(*parts):
    h = hashlib.sha256()
    for part in parts:
        h.update(np.ascontiguousarray(part).tobytes())
    return h.hexdigest()


def make_propensities(n, kind, rng):
    """Exact block-mean-1 propensities for two equal communities."""
    m = n // 2
    theta = np.empty(n, dtype=float)
    for b in (0, 1):
        sl = slice(b * m, (b + 1) * m)
        if kind == "hub10x":
            k_hub = max(1, round(0.02 * m))
            t = np.full(m, (m - 10.0 * k_hub) / (m - k_hub))
            hub_idx = rng.choice(m, size=k_hub, replace=False)
            t[hub_idx] = 10.0
        elif kind == "powerlaw":
            # Truncated Pareto PDF ~ x^{-2.5} on [1, 22], rescaled per block to exact mean 1
            u = rng.random(m)
            alpha = 1.5
            xmax = 22.0
            t = (1.0 - u * (1.0 - xmax ** (-alpha))) ** (-1.0 / alpha)
            t /= t.mean()
        else:
            raise ValueError(f"Unknown kind: {kind}")
        theta[sl] = t
    return theta


def _sample_bipartite_exact(w_u, w_v, scale, same_block, rng):
    """Exact O(|E|+n) Miller-Hagberg Bernoulli sampling for P(i,j) = min(1, scale * w_u[i] * w_v[j])."""
    ord_u = np.argsort(w_u)[::-1]
    ord_v = np.argsort(w_v)[::-1] if not same_block else ord_u
    su = w_u[ord_u]
    sv = w_v[ord_v]
    nu, nv = len(su), len(sv)
    rows, cols = [], []
    for a in range(nu):
        b = a + 1 if same_block else 0
        wa = scale * su[a]
        while b < nv:
            p = min(1.0, wa * sv[b])
            if p <= 0.0:
                break
            if p >= 1.0:
                rows.append(ord_u[a])
                cols.append(ord_v[b])
                b += 1
                continue
            u = rng.random()
            skip = int(np.floor(np.log(1.0 - u) / np.log1p(-p)))
            b += skip
            if b >= nv:
                break
            p_actual = min(1.0, wa * sv[b])
            if rng.random() * p < p_actual:
                rows.append(ord_u[a])
                cols.append(ord_v[b])
            b += 1
    return np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)


def sample_dcsbm(n, c, lam, kind, seed, parameterization="paper"):
    """Sample sparse heavy-tailed two-block DCSBM and retain the largest connected component."""
    p_id = 0 if parameterization == "paper" else 1
    k_id = 0 if kind == "hub10x" else 1
    rng = np.random.default_rng([20261202, n, c, round(100 * lam), k_id, p_id, seed])
    theta_raw = make_propensities(n, kind, rng)
    perm = rng.permutation(n)
    groups = np.empty(n, dtype=int)
    groups[perm[: n // 2]] = 0
    groups[perm[n // 2 :]] = 1
    theta = np.empty(n, dtype=float)
    theta[perm[: n // 2]] = theta_raw[: n // 2]
    theta[perm[n // 2 :]] = theta_raw[n // 2 :]

    q2 = float(np.mean(theta ** 2))
    if parameterization == "paper":
        delta = lam * np.sqrt(c)
        lam_ks = lam * np.sqrt(q2)
    elif parameterization == "ks":
        delta = lam * np.sqrt(c / q2)
        lam_ks = lam
    else:
        raise ValueError(parameterization)
    c_in = c + delta
    c_out = c - delta
    assert c_out > 0, f"Invalid c_out={c_out}"
    p_max = float(theta.max() ** 2 * c_in / n)

    idx0 = np.flatnonzero(groups == 0)
    idx1 = np.flatnonzero(groups == 1)
    r00, c00 = _sample_bipartite_exact(theta[idx0], theta[idx0], c_in / n, True, rng)
    r11, c11 = _sample_bipartite_exact(theta[idx1], theta[idx1], c_in / n, True, rng)
    r01, c01 = _sample_bipartite_exact(theta[idx0], theta[idx1], c_out / n, False, rng)

    ii = np.concatenate([idx0[r00], idx1[r11], idx0[r01]])
    jj = np.concatenate([idx0[c00], idx1[c11], idx1[c01]])
    adj = sparse.csr_matrix(
        (np.ones(2 * len(ii), dtype=float), (np.r_[ii, jj], np.r_[jj, ii])),
        shape=(n, n),
    )
    _, comp = connected_components(adj, directed=False)
    ids = np.flatnonzero(comp == np.bincount(comp).argmax())
    adj_lcc = adj[ids][:, ids]
    y_lcc = groups[ids]
    th_lcc = theta[ids]
    deg = np.diff(adj_lcc.indptr).astype(float)
    info = {
        "n_orig": int(n),
        "n_lcc": int(len(y_lcc)),
        "c": int(c),
        "lam": float(lam),
        "lam_ks": float(lam_ks),
        "q2": float(q2),
        "delta": float(delta),
        "p_max": float(p_max),
        "mean_deg": float(deg.mean()),
        "max_deg": int(deg.max()),
        "parameterization": parameterization,
        "kind": kind,
        "seed": int(seed),
    }
    return adj_lcc, y_lcc, th_lcc, ids, info


def degree_masks(degree):
    order = np.argsort(degree, kind="stable")
    n = len(order)
    high10 = np.zeros(n, dtype=bool)
    high10[order[-max(1, round(0.10 * n)) :]] = True
    high2 = np.zeros(n, dtype=bool)
    high2[order[-max(1, round(0.02 * n)) :]] = True
    middle = order[round(0.40 * n) : round(0.60 * n)]
    return high10, high2, middle


def spherical_two_means(x, anchors):
    """True spherical (cosine) K=2 K-means with unit-normalized centroids every Lloyd step."""
    x = np.ascontiguousarray(x, dtype=float)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if norms.min() <= 0:
        raise ValueError("Zero vector in spherical_two_means")
    u = x / norms
    n = len(u)
    a, b = anchors
    c0 = u[a].T.copy()
    c1 = u[b].T.copy()
    old = None
    for _ in range(500):
        side = (u @ c1) > (u @ c0)
        sizes = side.sum(axis=0)
        for col in np.flatnonzero((sizes == 0) | (sizes == n)):
            mu = u.mean(axis=0)
            far = int(np.argmin(u @ mu))
            side[far, col] = not side[far, col]
        if old is not None and np.array_equal(side, old):
            break
        old = side
        s1 = u.T @ side.astype(float)
        s0 = u.T @ (~side).astype(float)
        c1 = s1 / np.maximum(np.linalg.norm(s1, axis=0, keepdims=True), 1e-15)
        c0 = s0 / np.maximum(np.linalg.norm(s0, axis=0, keepdims=True), 1e-15)
    else:
        raise ArithmeticError("Spherical K-means iteration cap")
    obj = np.linalg.norm(u.T @ side.astype(float), axis=0) + np.linalg.norm(u.T @ (~side).astype(float), axis=0)
    return side[:, int(np.argmax(obj))].astype(int)


def sparse_spectral_factors(adj, degree, rank=64, window=10):
    """Exact rank-64 eigh(R), congruence D^{-1/2} Gamma_r Phi_r^{1/2} (r=64, 4), and Gamma_r Phi_r^{1/2}."""
    n = len(degree)
    vol = float(degree.sum())
    inv_d = 1.0 / degree
    inv_sqrt_d = np.sqrt(inv_d)
    T = adj.multiply(inv_d[:, None]).tocsr()

    def matvec_R(v):
        x = v * inv_d
        acc = np.zeros_like(v)
        for _ in range(window):
            x = T @ x
            acc += x
        return (vol / window) * acc - float(v.sum())

    R_op = LinearOperator((n, n), matvec=matvec_R, dtype=float)
    v0_R = np.random.default_rng(4201).normal(size=n)
    evals_R, evecs_R = eigsh(R_op, k=rank, which="LM", v0=v0_R, tol=1e-7)
    X_eighR = evecs_R * np.sqrt(np.abs(evals_R))[None, :]

    S = adj.multiply(inv_sqrt_d[:, None]).multiply(inv_sqrt_d[None, :]).tocsr()
    v0_S = np.random.default_rng(4202).normal(size=n)
    evals_S, evecs_S = eigsh(S, k=rank + 1, which="LA", v0=v0_S, tol=1e-7)
    order = np.argsort(evals_S)[::-1]
    evals_S, evecs_S = evals_S[order], evecs_S[:, order]
    assert abs(evals_S[0] - 1.0) < 1e-6, f"Top S eval={evals_S[0]}"
    lam = evals_S[1 : rank + 1]
    gam = evecs_S[:, 1 : rank + 1]
    phi = sum(lam ** t for t in range(1, window + 1)) / window
    w_phi = np.sqrt(np.maximum(phi, 0.0) * vol)
    X_cong64 = (gam * w_phi[None, :]) * inv_sqrt_d[:, None]
    X_cong4 = X_cong64[:, :4]
    X_normA64 = gam * np.sqrt(np.maximum(phi, 0.0))[None, :]
    X_normA4 = X_normA64[:, :4]
    return {
        "eighR64": X_eighR,
        "cong64": X_cong64,
        "cong4": X_cong4,
        "normA64": X_normA64,
        "normA4": X_normA4,
    }


def graph_refs(adj, y, theta, info):
    """Bethe Hessian, Ihara-Bass nonbacktracking, and damped Belief Propagation."""
    n = len(y)
    deg = np.diff(adj.indptr).astype(float)
    high10, _, _ = degree_masks(deg)

    r = np.sqrt(deg.dot(deg - 1.0) / deg.sum())
    H = sparse.diags(deg + r * r - 1.0) - r * adj
    v0 = np.random.default_rng(193).normal(size=n)
    val, vec = eigsh(H, k=2, which="SA", v0=v0, tol=1e-7)
    v = vec[:, np.argsort(val)[1]]
    bh = metric(y, (v > 0).astype(int), high10)["esim"]

    nb = sparse.bmat([[adj, sparse.diags(1.0 - deg)], [sparse.eye(n), None]], format="csr")
    v0_nb = np.random.default_rng(802).normal(size=2 * n)
    try:
        vals_nb, vec_nb = eigs(nb, k=3, which="LR", v0=v0_nb, tol=1e-6, maxiter=5000)
        idx = int(np.argsort(vals_nb.real)[-2])
        vn = vec_nb[n:, idx]
        vn = (vn * np.exp(-1j * np.angle(vn[np.abs(vn).argmax()]))).real
        nb_score = metric(y, (vn > 0).astype(int), high10)["esim"]
    except Exception:
        nb_score = None

    i, j = adj.nonzero()
    rev = np.searchsorted(i.astype(np.int64) * n + j, j.astype(np.int64) * n + i)
    channel = info["delta"] / info["c"]
    diff = 2.0 * info["delta"]
    field = v * 0.05 / max(v.std(), 1e-12)
    messages = field[i].copy()
    change = np.inf
    for damping, limit in ((0.2, 600), (0.05, 1200)):
        for _ in range(limit):
            incoming = 2.0 * np.arctanh(np.clip(channel * np.tanh(messages[rev] * 0.5), -0.999999, 0.999999))
            external = -diff * theta.dot(np.tanh(field * 0.5)) / info["n_orig"]
            new_field = theta * external + np.bincount(i, incoming, minlength=n)
            delta_m = new_field[i] - incoming - messages
            change = float(np.max(np.abs(delta_m)))
            messages += damping * delta_m
            field += damping * (new_field - field)
            if change < 1e-6:
                break
        if change < 1e-6:
            break
    bp = metric(y, (field > 0).astype(int), high10)["esim"]
    return {"bh": float(bh), "nb": None if nb_score is None else float(nb_score), "bp": float(bp), "bp_change": float(change)}


def describe_embedding(x, y, degree, anchors):
    """Euclidean, unit-Euclidean, spherical/cosine K-means, and outlier-length diagnostics."""
    high10, high2, _ = degree_masks(degree)
    r = np.linalg.norm(x, axis=1)
    u = x / r[:, None]
    pred_euc = two_means(x, anchors)
    pred_unit = two_means(u, anchors)
    pred_sph = spherical_two_means(x, anchors)

    small = pred_euc.astype(bool)
    if small.mean() > 0.5:
        small = ~small
    top1 = r >= np.quantile(r, 0.99)
    med = float(np.median(r))
    m_euc = metric(y, pred_euc, high10)
    return {
        "esim_euc": float(m_euc["esim"]),
        "esim_unit": float(metric(y, pred_unit, high10)["esim"]),
        "esim_sph": float(metric(y, pred_sph, high10)["esim"]),
        "acc_hub10_euc": float(m_euc["accuracy_hubs"]),
        "acc_other_euc": float(m_euc["accuracy_others"]),
        "q99_over_med": float(np.quantile(r, 0.99) / med),
        "hub2_over_med": float(r[high2].mean() / med),
        "hub10_over_med": float(r[high10].mean() / med),
        "deg1_over_med": float(r[degree == 1].mean() / med) if (degree == 1).any() else None,
        "spearman_deg_r": float(spearmanr(degree, r).statistic),
        "top1pct_mean_deg": float(degree[top1].mean()),
        "top1pct_frac_le2": float((degree[top1] <= 2).mean()),
        "top1pct_frac_hub2": float(high2[top1].mean()),
        "top1pct_frac_hub10": float(high10[top1].mean()),
        "minority_frac": float(small.mean()),
        "minority_mean_deg": float(degree[small].mean()),
    }


def compare_pair(x0, x1, y, degree, anchors, center=False):
    """Reciprocal length swaps + unit + spherical + hub-only comparisons."""
    if center:
        x0 = x0 - x0.mean(axis=0)
        x1 = x1 - x1.mean(axis=0)
    high10, high2, middle = degree_masks(degree)
    r0, r1 = np.linalg.norm(x0, axis=1), np.linalg.norm(x1, axis=1)
    u0, u1 = x0 / r0[:, None], x1 / r1[:, None]
    shift = np.log(r1 / r0)
    norm_r1 = r1 * np.sqrt(np.sum(r0 ** 2) / np.sum(r1 ** 2))

    radii = {
        "high10_log": float(shift[high10].mean()),
        "high2_log": float(shift[high2].mean()),
        "middle_log": float(shift[middle].mean()),
        "rel10_log": float(shift[high10].mean() - shift[middle].mean()),
        "rel2_log": float(shift[high2].mean() - shift[middle].mean()),
    }
    scores = {}
    for key, u, r in (
        ("00", u0, r0),
        ("01", u0, r1),
        ("10", u1, r0),
        ("11", u1, r1),
        ("unit0", u0, None),
        ("unit1", u1, None),
        ("hub10_01", u0, np.where(high10, norm_r1, r0)),
        ("hub10_10", u1, np.where(high10, r0, norm_r1)),
        ("hub2_01", u0, np.where(high2, norm_r1, r0)),
        ("hub2_10", u1, np.where(high2, r0, norm_r1)),
    ):
        pred = two_means(u if r is None else u * r[:, None], anchors)
        scores[key] = float(metric(y, pred, high10)["esim"])
    scores["sph0"] = float(metric(y, spherical_two_means(x0, anchors), high10)["esim"])
    scores["sph1"] = float(metric(y, spherical_two_means(x1, anchors), high10)["esim"])
    scores["fwd"] = scores["01"] - scores["00"]
    scores["rev"] = scores["11"] - scores["10"]
    scores["radial"] = 0.5 * (scores["fwd"] + scores["rev"])
    scores["direction"] = 0.5 * ((scores["10"] - scores["00"]) + (scores["11"] - scores["01"]))
    scores["total"] = scores["11"] - scores["00"]
    scores["unit_diff"] = scores["unit1"] - scores["unit0"]
    scores["sph_diff"] = scores["sph1"] - scores["sph0"]
    scores["hub10_only"] = 0.5 * ((scores["hub10_01"] - scores["00"]) + (scores["11"] - scores["hub10_10"]))
    scores["hub2_only"] = 0.5 * ((scores["hub2_01"] - scores["00"]) + (scores["11"] - scores["hub2_10"]))
    return {"scores": scores, "radii": radii}


def dose_intervention(x, y, degree, anchors, seed):
    """Direct length scaling on top-10%, top-2% extreme hubs, and matched random placebos."""
    high10, high2, _ = degree_masks(degree)
    n = len(y)
    rng = np.random.default_rng([20261202, 701, n, seed])
    rand10 = np.zeros(n, dtype=bool)
    rand10[rng.choice(n, int(high10.sum()), replace=False)] = True
    rand2 = np.zeros(n, dtype=bool)
    rand2[rng.choice(n, int(high2.sum()), replace=False)] = True

    ref = float(metric(y, two_means(x, anchors), high10)["esim"])
    out = {"ref": ref}
    for label, mask in (("hub10", high10), ("rand10", rand10), ("hub2", high2), ("rand2", rand2)):
        out[label] = {}
        for fac in (0.5, 0.75, 1.0, 1.5, 2.0):
            xc = x.copy()
            xc[mask] *= fac
            out[label][str(fac)] = float(metric(y, two_means(xc, anchors), high10)["esim"] - ref)
    return out


def solve_piecewise_ode(obj, initial, jobs, penalized, method="RK45", rtol=1e-4, atol=1e-6):
    """Integrate expected SGNS flow piecewise across each native batch boundary."""
    x = initial.copy()
    n = x.shape[1]
    fev = 0
    for count, rate in jobs:
        end = count * rate / n
        eta = rate if penalized else 0.0
        sol = solve_ivp(
            lambda t, fl: -obj.evaluate(fl.reshape(x.shape), eta)[1].ravel(),
            (0.0, end),
            x.ravel(),
            method=method,
            rtol=rtol,
            atol=atol,
            t_eval=[end],
        )
        if not sol.success or not np.isfinite(sol.y).all():
            raise ArithmeticError(sol.message)
        x = sol.y[:, -1].copy().reshape(x.shape)
        fev += sol.nfev
    return x, fev


def cell_name(kind, n, lam, param):
    tag = "" if param == "paper" else f"_{param}"
    return f"{kind}_n{n}_c5_z{lam:g}{tag}"


def run_one(args):
    kind, n, lam, param, seed, run_ode, out_dir = args
    cname = cell_name(kind, n, lam, param)
    sub = "ode" if run_ode else "scale"
    dest = Path(out_dir) / sub / f"{cname}_s{seed:02d}.json.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return f"cached {sub}/{dest.name}"

    t_start = time.monotonic()
    with threadpool_limits(limits=1):
        require_correct_blas()
        adj, y, theta, ids, info = sample_dcsbm(n, 5, lam, kind, seed, parameterization=param)
        n_lcc = len(y)
        deg = np.diff(adj.indptr).astype(float)
        anchors = starts(n_lcc, seed + 650, 10)
        refs = graph_refs(adj, y, theta, info)
        spec = sparse_spectral_factors(adj, deg, rank=64, window=10)

        # Shared walk corpus for native Gensim 1-epoch, 4-epoch, and (when run_ode) exact ODE bridge
        rng_w = np.random.default_rng([20261202, n, 5, round(100 * lam), 0 if kind == "hub10x" else 1, 0 if param == "paper" else 1, seed, 81])
        corpus = walks(adj, rng_w, 10, 80)
        sentences = corpus.tolist()

        # Native Gensim 1-epoch (traced if run_ode)
        if run_ode:
            g1 = TracedGensim(
                vector_size=64, negative=5, sg=1, min_count=0, window=10, sample=0.001,
                ns_exponent=0.75, workers=1, epochs=1, alpha=0.025, min_alpha=0.0001, seed=7000 + seed,
            )
            g1.build_vocab(sentences)
            set_negative_table(g1)
            g1.prepare_trace()
        else:
            g1 = Word2Vec(
                vector_size=64, negative=5, sg=1, min_count=0, window=10, sample=0.001,
                ns_exponent=0.75, workers=1, epochs=1, alpha=0.025, min_alpha=0.0001, seed=7000 + seed,
            )
            g1.build_vocab(sentences)
            set_negative_table(g1)
        ix = np.argsort(g1.wv.index_to_key)
        initial = np.array([g1.wv.vectors[ix], g1.syn1neg[ix]], dtype=float)
        q = noise_law(g1.cum_table, ix)
        train_checked(g1, sentences)
        nat1 = np.array([g1.wv.vectors[ix], g1.syn1neg[ix]], dtype=float)

        # Native Gensim 4-epoch quarter-rate (matched cumulative rate, 4x smaller step)
        g4 = Word2Vec(
            vector_size=64, negative=5, sg=1, min_count=0, window=10, sample=0.001,
            ns_exponent=0.75, workers=1, epochs=4, alpha=0.025 / 4.0, min_alpha=0.0001 / 4.0, seed=7000 + seed,
        )
        g4.build_vocab(sentences)
        set_negative_table(g4)
        ix4 = np.argsort(g4.wv.index_to_key)
        train_checked(g4, sentences)
        nat4 = np.array([g4.wv.vectors[ix4], g4.syn1neg[ix4]], dtype=float)

        result = {
            "cell": cname,
            "info": info,
            "graph_hash": digest(adj.indptr, adj.indices, ids, y),
            "walk_hash": digest(corpus),
            "initial_hash": digest(initial),
            "native1_hash": digest(nat1),
            "refs": refs,
            "embeddings": {
                "gensim1": describe_embedding(nat1[0], y, deg, anchors),
                "gensim4": describe_embedding(nat4[0], y, deg, anchors),
                **{k: describe_embedding(v, y, deg, anchors) for k, v in spec.items()},
            },
            "swaps": {
                "gensim4_to_gensim1": compare_pair(nat4[0], nat1[0], y, deg, anchors),
                "eighR64_to_gensim1": compare_pair(spec["eighR64"], nat1[0], y, deg, anchors),
                "eighR64_to_gensim1_centered": compare_pair(spec["eighR64"], nat1[0], y, deg, anchors, center=True),
                "cong64_to_gensim1": compare_pair(spec["cong64"], nat1[0], y, deg, anchors),
                "cong64_to_gensim1_centered": compare_pair(spec["cong64"], nat1[0], y, deg, anchors, center=True),
                "cong4_to_gensim1": compare_pair(spec["cong4"], nat1[0], y, deg, anchors),
            },
            "dose": {
                "gensim1": dose_intervention(nat1[0], y, deg, anchors, seed),
            },
        }

        if run_ode:
            assert sum(j[0] for j in g1.jobs) == g1.positive.sum()
            obj = ExpectedObjective(g1.positive, q, library=os.environ["RADIUS_EXPECTED64_LIB"])
            plain, fev0 = solve_piecewise_ode(obj, initial, g1.jobs, penalized=False)
            pen, fev1 = solve_piecewise_ode(obj, initial, g1.jobs, penalized=True)
            result["ode_meta"] = {
                "positives_per_node": float(g1.positive.sum() / n_lcc),
                "t": float(sum(m * a / n_lcc for m, a in g1.jobs)),
                "fev_plain": int(fev0),
                "fev_pen": int(fev1),
            }
            r0 = np.linalg.norm(plain[0], axis=1)
            rp = np.linalg.norm(pen[0], axis=1)
            rg = np.linalg.norm(nat1[0], axis=1)
            result["ode_meta"]["shrink_spearman"] = float(spearmanr(np.log(rp / r0), np.log(rg / r0)).statistic)

            result["embeddings"]["plain"] = describe_embedding(plain[0], y, deg, anchors)
            result["embeddings"]["penalty"] = describe_embedding(pen[0], y, deg, anchors)
            result["swaps"]["plain_to_penalty"] = compare_pair(plain[0], pen[0], y, deg, anchors)
            result["swaps"]["plain_to_penalty_centered"] = compare_pair(plain[0], pen[0], y, deg, anchors, center=True)
            result["swaps"]["plain_to_gensim1"] = compare_pair(plain[0], nat1[0], y, deg, anchors)
            if n <= 1024:
                anchors50 = starts(n_lcc, seed + 650, 50)
                result["swaps"]["plain_to_penalty_50"] = compare_pair(plain[0], pen[0], y, deg, anchors50)
                b_plain = representations(plain)["balanced"]
                b_pen = representations(pen)["balanced"]
                result["swaps"]["plain_to_penalty_balanced"] = compare_pair(b_plain, b_pen, y, deg, anchors)
            result["dose"]["plain"] = dose_intervention(plain[0], y, deg, anchors, seed)
            result["dose"]["penalty"] = dose_intervention(pen[0], y, deg, anchors, seed)

        result["elapsed_s"] = float(time.monotonic() - t_start)
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
        tmp.replace(dest)
        return (
            f"done {sub}/{dest.name} ({result['elapsed_s']:.1f}s) "
            f"BP={refs['bp']:.3f} g1={result['embeddings']['gensim1']['esim_euc']:.3f}"
            + (
                f" pl={result['embeddings']['plain']['esim_euc']:.3f} pe={result['embeddings']['penalty']['esim_euc']:.3f}"
                if run_ode
                else f" g4={result['embeddings']['gensim4']['esim_euc']:.3f}"
            )
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["ode1024", "scale4096", "scale16384", "ode4096", "ode_ks"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    jobs = []
    if args.stage == "ode1024":
        for kind in ("hub10x", "powerlaw"):
            for lam in (1.10, 1.25):
                for s in range(args.seeds):
                    jobs.append((kind, 1024, lam, "paper", s, True, args.out))
    elif args.stage == "ode_ks":
        for kind, lam in (("powerlaw", 1.50), ("hub10x", 1.50)):
            for s in range(args.seeds):
                jobs.append((kind, 1024, lam, "ks", s, True, args.out))
    elif args.stage == "scale4096":
        for kind in ("hub10x", "powerlaw"):
            for lam in (1.10, 1.25):
                for s in range(args.seeds):
                    jobs.append((kind, 4096, lam, "paper", s, False, args.out))
    elif args.stage == "scale16384":
        for kind in ("hub10x", "powerlaw"):
            for lam in (1.10, 1.25):
                for s in range(args.seeds):
                    jobs.append((kind, 16384, lam, "paper", s, False, args.out))
    elif args.stage == "ode4096":
        for kind in ("hub10x", "powerlaw"):
            for s in range(args.seeds):
                jobs.append((kind, 4096, 1.25, "paper", s, True, args.out))

    t0 = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            msg = f.result()
            if k == 1 or k % 4 == 0 or k == len(jobs):
                print(f"[{args.stage} {k}/{len(jobs)} | {time.monotonic()-t0:.1f}s] {msg}", flush=True)


if __name__ == "__main__":
    main()
