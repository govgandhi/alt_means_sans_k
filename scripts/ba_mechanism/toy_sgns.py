"""Controllable full-batch toy of Gensim SGNS on the expected BA graph (theory testbed).

Corpus: BA degrees (networkx, n nodes, m = 5, seed), tokens iid in proportion to degree,
W walks per node of length 80 (rng 9000 + seed; a "fresh" run redraws the corpus each epoch).
Positive weights C_ij = window-weighted counts per epoch (weight (6 - d)/5, window 5, both
directions: Gensim's expected shrink_windows weighting). Negatives: expected k = 5 per positive
pair, distributed as q ~ count^0.75 (Neg_ij = k M_i q_j); no subsampling, no collision skipping.
Dynamics: Gensim init (centers U(-0.5/d, 0.5/d), contexts 0); each epoch is full-batch gradient
flow of the epoch-summed loss over time eta(t), with eta decaying linearly from alpha to 1e-4
over training (Gensim's schedule), integrated with S explicit sub-steps per epoch chosen for
stability. Per-row update rates are therefore proportional to counts, as in per-token SGD.
Outputs per snapshot (end of each epoch): balanced norms, parallel/orthogonal split along the
theory-defined optimum direction, flat context field ||V_perp||_F^2 and flat spectrum.
Usage: .venv-toy/bin/python scripts/ba_mechanism/toy_sgns.py --n 2000 --W 10 --E 5 --alpha 0.025
         --d 100 --seed 0 [--fresh] [--gensim] [--quad] [--snaps K] [--save-vectors] [--save-snap-vectors]
(--snaps K: K analysis snapshots per epoch; --save-vectors: final U, V and optimum scores.
The toy's optimum omits Gensim's (1 - pi) collision factor, which the toy does not implement.)
(--implicit adds SGD's first-order implicit drift, (eta/4) sum_e ||grad l_e||^2, as decays of rate
 (eta/2) beta M_x on center rows and (eta/2)[M_t sigma(-a)^2 + k q_t M_tot sigma(a)^2] on context rows.)
(--chunks S: minibatch flow, each epoch's walks in S contiguous chunks in fixed order, flow on each chunk's loss.)
(--sampled, with --chunks: per chunk, fresh random window sizes and Poisson negatives, as Gensim draws them.)
(--quad replaces the loss by its quadratic expansion around the rank-one optimum: R = H o (X - 1a^T) - A.)
(--gensim instead trains Gensim on the same corpus, sample = 0, with the project's pinned venv.)
Output: results/ba_mechanism/toy/<tag>.npz
"""

import argparse
import sys
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/ba_mechanism/toy"
K, WINDOW, LENGTH, MIN_ALPHA = 5, 5, 80, 1e-4


def degrees(n, seed):
    g = nx.barabasi_albert_graph(n, 5, seed=seed)
    return np.array([d for _, d in sorted(g.degree())], dtype=float)


def walks(deg, W, rng):
    return rng.choice(len(deg), size=(W * len(deg), LENGTH), p=deg / deg.sum())


def counts(block, n):
    C = np.zeros(n * n)
    for d in range(1, WINDOW + 1):
        w = (WINDOW + 1 - d) / WINDOW
        for c, x in ((block[:, :-d], block[:, d:]), (block[:, d:], block[:, :-d])):
            C += w * np.bincount(c.ravel().astype(np.int64) * n + x.ravel(), minlength=n * n)
    return C.reshape(n, n), np.bincount(block.ravel(), minlength=n).astype(float)


def sampled_counts(block, n, rng):
    """Realized skip-gram pair counts with Gensim's random reduced window b in 1..WINDOW per position."""
    b = rng.integers(1, WINDOW + 1, size=block.shape)
    C = np.zeros(n * n)
    for d in range(1, WINDOW + 1):
        for c, x, keep in ((block[:, :-d], block[:, d:], b[:, :-d] >= d), (block[:, d:], block[:, :-d], b[:, d:] >= d)):
            C += np.bincount(c[keep].astype(np.int64) * n + x[keep], minlength=n * n)
    return C.reshape(n, n)


def optimum_scores(tok, collision=True):
    pi = tok / tok.sum()
    q = tok**0.75 / (tok**0.75).sum()
    # theory.py, sample = 0; the (1 - pi) factor is Gensim's collision skipping, absent in the toy
    return np.log(pi / (K * q * ((1 - pi) if collision else 1)))


def analyse(U, V, a, q):
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    A, s, Bt = np.linalg.svd(ru @ rv.T)
    Ub, Vb = qu @ A * np.sqrt(s), qv @ Bt.T * np.sqrt(s)
    sw = np.sqrt(q)[:, None]
    b = np.linalg.lstsq(Vb * sw, a * sw[:, 0], rcond=None)[0]
    e = b / np.linalg.norm(b)
    p = Ub @ e
    o2 = (Ub**2).sum(1) - p**2
    Vperp = Vb - np.outer(Vb @ e, e)
    sv = np.linalg.svd(Vperp, compute_uv=False)
    return dict(norm=np.linalg.norm(Ub, axis=1), par=p, o2=o2, o2_sv=(Ub[:, 1:] ** 2).sum(1), vperp2=float((Vperp**2).sum()), vperp_sv=sv[:20])


def run_toy(a):
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    deg = degrees(a.n, a.seed)
    rng = np.random.default_rng(9000 + a.seed)
    C, tok = counts(walks(deg, a.W, rng), a.n)
    q = tok**0.75 / (tok**0.75).sum()
    opt = optimum_scores(tok, collision=False)
    g = torch.Generator().manual_seed(a.seed)
    U = ((torch.rand(a.n, a.d, generator=g) - 0.5) / a.d).to(dev)
    V = torch.zeros(a.n, a.d, device=dev)
    U0 = U.cpu().numpy().copy()
    snaps = []
    total = a.E
    if a.chunks > 1:
        return run_chunked(a, deg, walks(deg, a.W, np.random.default_rng(9000 + a.seed)), tok, q, opt, U, V, U0, dev, torch)
    for ep in range(a.E):
        if a.fresh and ep > 0:
            C, tok = counts(walks(deg, a.W, rng), a.n)
        M = C.sum(1)
        Neg = K * np.outer(M, q)
        Ct, Nt = torch.tensor(C, dtype=torch.float32, device=dev), torch.tensor(Neg, dtype=torch.float32, device=dev)
        if a.implicit:  # SGD implicit drift (eta/4) sum_e ||grad l_e||^2 as decays on U rows and V rows
            sa, sma = 1 / (1 + np.exp(-opt)), 1 / (1 + np.exp(opt))
            pi = tok / tok.sum()
            beta_u = float((pi * sma**2).sum() + K * (q * sa**2).sum()) * M
            beta_v = M * sma**2 + K * q * M.sum() * sa**2
            Bu = torch.tensor(beta_u, dtype=torch.float32, device=dev)[:, None]
            Bv = torch.tensor(beta_v, dtype=torch.float32, device=dev)[:, None]
        if a.quad:  # quadratic expansion of the loss around the rank-one optimum X0 = 1 a^T
            at = torch.tensor(opt, dtype=torch.float32, device=dev)[None, :]
            At = Ct * torch.sigmoid(-at) - Nt * torch.sigmoid(at)
            Ht = (Ct + Nt) * torch.sigmoid(at) * torch.sigmoid(-at)
        row = (C + Neg).sum(1).max() * 0.25
        eta0 = a.alpha - (a.alpha - MIN_ALPHA) * ep / total
        S = int(np.ceil(eta0 * row * max(1.0, float((U**2).sum(1).max()), float((V**2).sum(1).max()) if ep else 1.0) / 0.5)) + 1
        S = min(max(S, 50), a.max_substeps)
        every = max(1, S // a.snaps)
        for s in range(S):
            frac = (ep + (s + 0.5) / S) / total
            eta = (a.alpha - (a.alpha - MIN_ALPHA) * frac) / S
            X = U @ V.T
            R = Ht * (X - at) - At if a.quad else Nt * torch.sigmoid(X) - Ct * torch.sigmoid(-X)
            if a.implicit:
                step = a.alpha - (a.alpha - MIN_ALPHA) * frac  # current per-update step
                U, V = U - eta * (R @ V + 0.5 * step * Bu * U), V - eta * (R.T @ U + 0.5 * step * Bv * V)
            else:
                U, V = U - eta * (R @ V), V - eta * (R.T @ U)
            if a.snaps > 1 and (s + 1) % every == 0 and s + 1 < S:
                r = analyse(U.cpu().double().numpy(), V.cpu().double().numpy(), opt, q)
                r["epoch"], r["substeps"] = ep + (s + 1) / S, S
                if a.save_snap_vectors:
                    r["U"], r["V"] = U.cpu().numpy().copy(), V.cpu().numpy().copy()
                snaps.append(r)
        if not torch.isfinite(U).all():
            raise FloatingPointError(f"diverged at epoch {ep}; increase --max-substeps")
        r = analyse(U.cpu().double().numpy(), V.cpu().double().numpy(), opt, q)
        r["epoch"], r["substeps"] = ep + 1, S
        if a.save_snap_vectors:
            r["U"], r["V"] = U.cpu().numpy().copy(), V.cpu().numpy().copy()
        snaps.append(r)
        final = (U.cpu().numpy(), V.cpu().numpy())
        print(f"epoch {ep + 1}: substeps {S}, median par {np.median(r['par']):.4f}, median o2 {np.median(r['o2']):.4f}, "
              f"||Vperp||^2 {r['vperp2']:.2f}", flush=True)
    return deg, tok, opt, snaps, final + (U0,)


def run_chunked(a, deg, block, tok, q, opt, U, V, U0, dev, torch):
    """Minibatch flow: each epoch's walks in S contiguous chunks (fixed order); flow on each chunk's loss."""
    chunks = np.array_split(np.arange(len(block)), a.chunks)
    snaps = []
    for ep in range(a.E):
        for ci, idx in enumerate(chunks):
            if a.sampled:  # Gensim's fresh draws: window size b per position, negatives per pair (Poisson)
                srng = np.random.default_rng([a.seed, ep, ci])
                C = sampled_counts(block[idx], a.n, srng)
                M = C.sum(1)
                Neg = srng.poisson(K * np.outer(M, q)).astype(float)
            else:
                C, _ = counts(block[idx], a.n)
                M = C.sum(1)
                Neg = K * np.outer(M, q)
            Ct = torch.tensor(C, dtype=torch.float32, device=dev)
            Nt = torch.tensor(Neg, dtype=torch.float32, device=dev)
            f0, f1 = (ep + ci / a.chunks) / a.E, (ep + (ci + 1) / a.chunks) / a.E
            span = a.chunks * a.E * ((a.alpha * f1 - (a.alpha - MIN_ALPHA) * f1**2 / 2) - (a.alpha * f0 - (a.alpha - MIN_ALPHA) * f0**2 / 2))
            row = (M * (1 + K)).max() * 0.25
            S = int(np.ceil(span * row * max(1.0, float((U**2).sum(1).max()), float((V**2).sum(1).max())) / 0.5)) + 1
            for _ in range(S):
                X = U @ V.T
                R = Nt * torch.sigmoid(X) - Ct * torch.sigmoid(-X)
                U, V = U - span / S * (R @ V), V - span / S * (R.T @ U)
        if not torch.isfinite(U).all():
            raise FloatingPointError(f"diverged at epoch {ep}")
        r = analyse(U.cpu().double().numpy(), V.cpu().double().numpy(), opt, q)
        r["epoch"], r["substeps"] = ep + 1, S
        snaps.append(r)
        print(f"epoch {ep + 1}: median o2 {np.median(r['o2_sv']):.4f}, ||Vperp||^2 {r['vperp2']:.2f}", flush=True)
    return deg, tok, opt, snaps, (U.cpu().numpy(), V.cpu().numpy(), U0)


def run_gensim(a):
    sys.path.insert(0, str(ROOT / "scripts"))
    from gensim.models import Word2Vec
    from gensim_training import require_correct_blas
    from threadpoolctl import threadpool_limits
    deg = degrees(a.n, a.seed)
    rng = np.random.default_rng(9000 + a.seed)
    block = walks(deg, a.W, rng)
    _, tok = counts(block, a.n)
    names = np.array([f"n{i}" for i in range(a.n)], dtype=object)
    sents = [names[r].tolist() for r in block]
    require_correct_blas()
    with threadpool_limits(1):
        m = Word2Vec(vector_size=a.d, window=5, shrink_windows=True, negative=K, ns_exponent=0.75, sample=0,
                     min_count=1, sg=1, hs=0, alpha=a.alpha, min_alpha=MIN_ALPHA, workers=1, seed=a.seed, epochs=a.E)
        m.build_vocab(sents)
        m.train(sents, total_examples=len(sents), epochs=a.E)
    ids = np.array([int(t[1:]) for t in m.wv.index_to_key])
    U, V = np.zeros((a.n, a.d)), np.zeros((a.n, a.d))
    U[ids], V[ids] = m.wv.vectors, m.syn1neg
    q = tok**0.75 / (tok**0.75).sum()
    opt = optimum_scores(tok, collision=True)
    r = analyse(U, V, opt, q)
    r["epoch"] = a.E
    return deg, tok, opt, [r], (U, V)


def main() -> None:
    p = argparse.ArgumentParser()
    for k, v in dict(n=2000, W=10, E=5, d=100, seed=0, max_substeps=20000, snaps=1, chunks=1).items():
        p.add_argument(f"--{k.replace('_', '-')}", type=int, default=v)
    p.add_argument("--alpha", type=float, default=0.025)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--gensim", action="store_true")
    p.add_argument("--save-vectors", action="store_true")
    p.add_argument("--save-snap-vectors", action="store_true")
    p.add_argument("--quad", action="store_true")
    p.add_argument("--implicit", action="store_true")
    p.add_argument("--sampled", action="store_true")
    a = p.parse_args()
    tag = f"{'gensim' if a.gensim else 'toy'}_n{a.n}_W{a.W}_E{a.E}_a{a.alpha:g}_d{a.d}_s{a.seed}{'_fresh' if a.fresh else ''}{'_quad' if a.quad else ''}{'_impl' if a.implicit else ''}{f'_ch{a.chunks}' if a.chunks > 1 else ''}{'_smp' if a.sampled else ''}"
    deg, tok, opt, snaps, final = (run_gensim if a.gensim else run_toy)(a)
    n0 = float(np.mean(opt**2) ** 0.25)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{tag}.npz", degree=deg, tokens=tok, n0=n0,
                        epochs=np.array([s["epoch"] for s in snaps]),
                        norm=np.array([s["norm"] for s in snaps]), par=np.array([s["par"] for s in snaps]),
                        o2=np.array([s["o2"] for s in snaps]), o2_sv=np.array([s["o2_sv"] for s in snaps]), vperp2=np.array([s["vperp2"] for s in snaps]),
                        vperp_sv=np.array([s["vperp_sv"] for s in snaps]))
    if a.save_vectors:
        extra = {"U0": final[2]} if len(final) > 2 else {}
        if a.save_snap_vectors:
            extra |= {"snapU": np.array([s["U"] for s in snaps]), "snapV": np.array([s["V"] for s in snaps])}
        np.savez_compressed(OUT / f"{tag}_vectors.npz", U=final[0], V=final[1], opt=opt, tokens=tok, **extra)
    print(f"saved {tag}; n0 = {n0:.4f}")


if __name__ == "__main__":
    main()
