"""Compute real SGNS data for the two-scene interactive hub-geometry animation
and build analysis/hub_geometry_animation.html (+ optional MP4/GIF)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.integrate import solve_ivp

ROOT = Path("/Users/vye7zw/.codex/worktrees/6727/alt_means_sans_k")
OUT_HTML = ROOT / "analysis" / "hub_geometry_animation.html"
OUT_JSON = ROOT / "results" / "norm_synthesis" / "hub_animation_data.json"


def window_walk_kernel(adj, window=5):
    deg = adj.sum(axis=1)
    T = adj / deg[:, None]
    pw = np.eye(len(deg))
    P = np.zeros_like(pw)
    for _ in range(window):
        pw = T @ pw
        P += pw
    P /= window
    pi = deg / deg.sum()
    return P, pi, deg


def balanced_from_scores(M):
    """Canonical balanced input factors U from symmetric/general score matrix M."""
    U, s, _ = svd(M, full_matrices=False)
    return U * np.sqrt(np.maximum(s, 0.0))[None, :]


def canonical_2d_basis(U, groups, exclude_idx=None):
    """Canonical 2D plane spanned by the 3 community centroids (Comm 0 straight up +y)."""
    n = len(groups)
    mask = np.ones(n, dtype=bool)
    if exclude_idx is not None:
        mask[exclude_idx] = False
    origin = U[mask].mean(axis=0)
    Uc = U - origin[None, :]
    mus = np.array([Uc[(groups == c) & mask].mean(axis=0) for c in range(3)])
    # e_y points straight along mu_0
    ey = mus[0] / np.linalg.norm(mus[0])
    # e_x orthogonal to ey, pointing toward mu_2 - mu_1 (so comm 1 is bottom-left, comm 2 is bottom-right)
    v = mus[2] - mus[1]
    v = v - np.dot(v, ey) * ey
    ex = v / np.linalg.norm(v)
    coords = np.column_stack([Uc @ ex, Uc @ ey])
    mu_coords = np.column_stack([mus @ ex, mus @ ey])
    return coords, mu_coords, origin, mus


def build_scene1():
    """Scene 1: Single focal node sweeping degree d = 1..119 in a 3-community graph (s=40, n=120).
    Phase 1 (d=1..39): provincial hub (edges strictly inside Community 0).
    Phase 2 (d=40..119): global connector hub (edges spilling evenly into Communities 1 and 2).
    """
    rng = np.random.default_rng(20261202)
    K, s = 3, 40
    n = K * s
    groups = np.repeat(np.arange(K), s)

    # Background on nodes 1..n-1
    bg = np.zeros((n, n), dtype=float)
    for i in range(1, n):
        for j in range(i + 1, n):
            p = 0.25 if groups[i] == groups[j] else 0.015
            if rng.random() < p:
                bg[i, j] = bg[j, i] = 1.0
    # Ensure every background node has degree >= 2
    for i in range(1, n):
        while bg[i].sum() < 2:
            cands = [j for j in range(1, n) if j != i and groups[j] == groups[i] and bg[i, j] == 0]
            j = int(rng.choice(cands))
            bg[i, j] = bg[j, i] = 1.0

    # Nested neighbor order for focal node 0: all 39 inside comm 0 first, then interleaved comm 1 & 2
    in_nodes = list(rng.permutation(np.arange(1, s)))
    c1_nodes = list(rng.permutation(np.arange(s, 2 * s)))
    c2_nodes = list(rng.permutation(np.arange(2 * s, 3 * s)))
    out_nodes = []
    for a, b in zip(c1_nodes, c2_nodes):
        out_nodes.extend([int(a), int(b)])
    order = [int(x) for x in in_nodes] + out_nodes

    degrees_grid = sorted(set(
        [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 30, 34, 37, 39]
        + [41, 44, 48, 52, 57, 62, 68, 75, 82, 90, 99, 109, 119]
    ))

    frames = []
    for d in degrees_grid:
        A = bg.copy()
        nbrs = order[:d]
        A[0, nbrs] = 1.0
        A[nbrs, 0] = 1.0
        P, pi, _ = window_walk_kernel(A, window=5)
        assert P.min() > 0, f"Zero entry at d={d}"
        M = np.log(P / (5.0 * pi[None, :]))
        U = balanced_from_scores(M)
        coords, mu_coords, origin, mus = canonical_2d_basis(U, groups, exclude_idx=0)
        uh = U[0] - origin
        mu0 = mus[0]
        r_total = float(np.linalg.norm(uh))
        r_comm_proj = float(np.dot(uh, mu0) / np.linalg.norm(mu0))
        r_within = float(np.linalg.norm(uh - mu0))
        cos_comm = float(np.dot(uh, mu0) / (np.linalg.norm(uh) * np.linalg.norm(mu0)))
        kl = float(np.sum(P[0] * np.log(P[0] / pi)))
        frames.append({
            "d": int(d),
            "phase": "provincial" if d <= s - 1 else "connector",
            "in_frac": float(min(d, s - 1) / d),
            "hub_xy": [round(float(coords[0, 0]), 4), round(float(coords[0, 1]), 4)],
            "mu_xy": [[round(float(m[0]), 4), round(float(m[1]), 4)] for m in mu_coords],
            "bg_xy": [[round(float(c[0]), 3), round(float(c[1]), 3)] for c in coords[1:]],
            "r_total": round(r_total, 4),
            "r_comm": round(r_comm_proj, 4),
            "r_within": round(r_within, 4),
            "cos_comm": round(cos_comm, 4),
            "kl": round(kl, 4),
        })

    print(f"Scene 1 built: {len(frames)} frames.")
    for f in (frames[0], frames[6], frames[16], frames[21], frames[-1]):
        print(f"  d={f['d']:3d} ({f['phase']:10s}): xy={f['hub_xy']} r_tot={f['r_total']:.2f} r_comm={f['r_comm']:.2f} r_within={f['r_within']:.2f} cos={f['cos_comm']:.3f} KL={f['kl']:.2f}")
    return {"n": n, "s": s, "K": K, "bg_groups": [int(g) for g in groups[1:]], "frames": frames}


def build_scene2():
    """Scene 2: Real SGNS gradient flow (plain vs. SGD-penalized) on a 3-community heterogeneous graph
    with 4 explicit node roles: rare peripheral, typical, local/provincial hubs, and global/connector hubs.
    """
    rng = np.random.default_rng(20261203)
    K, s = 3, 50
    n = K * s
    groups = np.repeat(np.arange(K), s)
    # Roles per community of 50 nodes:
    #   0..1  (2 nodes): local/provincial hubs (degree ~28, >92% inside community)
    #   2..3  (2 nodes): global/connector hubs (degree ~28, split equally across all 3 communities)
    #   4..19 (16 nodes): rare peripheral nodes (degree ~2-3, inside community)
    #   20..49 (30 nodes): typical community nodes (degree ~7-11, mostly inside community)
    role = np.empty(n, dtype=object)
    for c in range(K):
        base = c * s
        role[base : base + 2] = "provincial_hub"
        role[base + 2 : base + 4] = "connector_hub"
        role[base + 4 : base + 20] = "rare"
        role[base + 20 : base + 50] = "typical"

    A = np.zeros((n, n), dtype=float)
    # Connect typical nodes inside community (p=0.22) and weakly across (p=0.01)
    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = role[i], role[j]
            if ri in ("typical",) and rj in ("typical",):
                p = 0.24 if groups[i] == groups[j] else 0.012
                if rng.random() < p:
                    A[i, j] = A[j, i] = 1.0
    # Attach each rare node to 2-3 typical nodes in its own community
    for i in range(n):
        if role[i] == "rare":
            c = groups[i]
            typ = [j for j in range(c * s + 20, (c + 1) * s)]
            deg_target = int(rng.choice([2, 2, 3]))
            nbrs = rng.choice(typ, size=deg_target, replace=False)
            A[i, nbrs] = A[nbrs, i] = 1.0
    # Attach each provincial hub to 28 nodes inside its own community + 2 outside
    for i in range(n):
        if role[i] == "provincial_hub":
            c = groups[i]
            same = [j for j in range(c * s, (c + 1) * s) if j != i and role[j] != "connector_hub"]
            diff = [j for j in range(n) if groups[j] != c and role[j] == "typical"]
            in_nbrs = rng.choice(same, size=28, replace=False)
            out_nbrs = rng.choice(diff, size=2, replace=False)
            for j in np.r_[in_nbrs, out_nbrs]:
                A[i, j] = A[j, i] = 1.0
    # Attach each global connector hub to 10 nodes in EACH of the 3 communities (total degree ~30)
    for i in range(n):
        if role[i] == "connector_hub":
            for c in range(K):
                cands = [j for j in range(c * s, (c + 1) * s) if j != i and role[j] == "typical"]
                nbrs = rng.choice(cands, size=10, replace=False)
                for j in nbrs:
                    A[i, j] = A[j, i] = 1.0

    # Ensure every node has degree >= 1
    assert A.sum(axis=1).min() >= 2
    P, pi, deg = window_walk_kernel(A, window=5)
    assert P.min() > 0
    M_opt = np.log(P / (5.0 * pi[None, :]))
    U_opt = balanced_from_scores(M_opt)
    opt_origin = U_opt.mean(axis=0)
    opt_norms = np.linalg.norm(U_opt - opt_origin[None, :], axis=1)
    opt_raw_norms = np.linalg.norm(U_opt, axis=1)

    # Now run real expected-SGNS gradient flow at rank d_emb = 32 with stationary exposure c_i = pi_i
    # Loss: sum_{i,j} pi_i [ P_ij log(1 + exp(-u_i.v_j)) + 5 pi_j log(1 + exp(u_i.v_j)) ]
    # Plus optional SGD penalty proxy: (eta/4) * sum_i pi_i [ ||u_i||^2 * sum_j (P_ij r_ij^2 + 5 pi_j p_ij^2) ]
    # Scale time so average node has 1 unit of exposure per unit t (multiply grad by n).
    d_emb = 32
    pos_w = n * pi[:, None] * P
    neg_w = n * 5.0 * pi[:, None] * pi[None, :]

    def run_flow(eta_pen):
        rng_init = np.random.default_rng(777)
        x0 = np.zeros((2, n, d_emb))
        x0[0] = rng_init.uniform(-0.02, 0.02, (n, d_emb))
        x0[1] = rng_init.uniform(-0.005, 0.005, (n, d_emb))

        t_grid = np.concatenate([[0.0], np.geomspace(0.5, 250.0, 48)])

        def rhs(t, flat):
            X = flat.reshape(2, n, d_emb)
            U, V = X[0], X[1]
            S = np.clip(U @ V.T, -30.0, 30.0)
            sig = 1.0 / (1.0 + np.exp(-S))
            r = 1.0 - sig
            # Base SGNS gradient
            adj = (pos_w + neg_w) * sig - pos_w
            gU = adj @ V
            gV = adj.T @ U
            if eta_pen > 0.0:
                # Exact expected context-gradient squared norm term (dominant 99% term of Smith et al. penalty):
                # P_pen = (eta/4) * sum_i ||u_i||^2 * sum_j (pos_w_ij r_ij^2 + neg_w_ij sig_ij^2)
                err2 = pos_w * (r ** 2) + neg_w * (sig ** 2)
                # d/dS [err2] = (-2 pos_w r + 2 neg_w sig) * sig * r
                d_err2_dS = (-2.0 * pos_w * r + 2.0 * neg_w * sig) * (sig * r)
                u2 = np.sum(U ** 2, axis=1)
                gU += (eta_pen / 2.0) * err2.sum(axis=1)[:, None] * U
                adj_p = (eta_pen / 4.0) * u2[:, None] * d_err2_dS
                gU += adj_p @ V
                gV += adj_p.T @ U
            return -np.stack([gU, gV]).ravel()

        sol = solve_ivp(rhs, (0.0, t_grid[-1]), x0.ravel(), method="RK45", t_eval=t_grid, rtol=1e-4, atol=1e-6)
        assert sol.success, sol.message

        # Project every frame onto its canonical 2D community plane (stabilized by aligning sign to final frame)
        frames = []
        for idx, t_val in enumerate(sol.t):
            X = sol.y[:, idx].reshape(2, n, d_emb)
            # Use balanced factors of X[0] @ X[1].T so gauge is strictly canonical
            Ub = balanced_from_scores(X[0] @ X[1].T)
            if idx == 0:
                # Near-zero init: project onto final basis? Wait: use canonical_2d_basis on each frame for t>0
                # For t=0, project onto the t=t_grid[1] basis so points start near (0,0) smoothly!
                coords = np.zeros((n, 2))
                mu_coords = np.zeros((3, 2))
                c_norms = np.linalg.norm(Ub - Ub.mean(axis=0), axis=1)
            else:
                coords, mu_coords, origin, _ = canonical_2d_basis(Ub, groups)
                c_norms = np.linalg.norm(Ub - origin[None, :], axis=1)
            role_means = {
                rname: round(float(c_norms[role == rname].mean()), 4)
                for rname in ("rare", "typical", "provincial_hub", "connector_hub")
            }
            frames.append({
                "t": round(float(t_val), 3),
                "xy": [[round(float(c[0]), 3), round(float(c[1]), 3)] for c in coords],
                "mu_xy": [[round(float(m[0]), 3), round(float(m[1]), 3)] for m in mu_coords],
                "norms": [round(float(v), 3) for v in c_norms],
                "role_means": role_means,
            })
        return frames

    frames_plain = run_flow(0.0)
    frames_sgd = run_flow(0.15)  # visible large-step SGD penalty regime for clear comparison

    print("\nScene 2 built (45 frames each, plain vs SGD penalty):")
    for label, frs in [("plain", frames_plain), ("sgd_pen", frames_sgd)]:
        print(f"  [{label}]")
        for idx in (4, 14, 24, 34, 48):
            f = frs[idx]
            print(f"    t={f['t']:6.2f}: {f['role_means']}")
    opt_role_means = {
        rname: round(float(opt_norms[role == rname].mean()), 4)
        for rname in ("rare", "typical", "provincial_hub", "connector_hub")
    }
    print(f"  [exact objective] {opt_role_means}")

    return {
        "n": n,
        "groups": [int(g) for g in groups],
        "roles": list(role),
        "degrees": [int(d) for d in deg],
        "opt_norms": [round(float(v), 3) for v in opt_norms],
        "opt_role_means": opt_role_means,
        "frames_plain": frames_plain,
        "frames_sgd": frames_sgd,
    }


def main():
    s1 = build_scene1()
    s2 = build_scene2()
    data = {"scene1": s1, "scene2": s2}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data))
    print(f"\nSaved animation data to {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
