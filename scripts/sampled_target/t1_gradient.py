"""T1: is the objective part a rest point of Gensim's average update?

The objective part U*, V* minimizes E[L] built from Gensim's *loss* table. Gensim moves vectors with
its *update* rule (exp-table sigmoid, |x| >= 6 skipped), which is not exactly the gradient of that
loss. T1 measures Gensim's own average update at U*, V*.

Average update per corpus (step size a, first order in a), from the expected counts J, N:
  S_ij = [|x_ij| < 6] (J_ij (1 - s~(x_ij)) - N_ij s~(x_ij)),  s~ = Gensim's exp table, x in float32
  dU = a S V,   dV = a S^T U
Points: P* = opt_s0 (objective part), Pg = normal_s0 (a trained Gensim endpoint, not a rest point), both in
seed0/ (BLOG_SEED=0): the tables of seed 0's own corpus (walk_starts_uniform_spec.md, Part 3).

Pass rules (written 2026-12-02, before any run):
  R1 (the formula is Gensim's average update): at Pg, Gensim's measured mean update over corpora
     (step a = 1e-5, vectors reset before each corpus) vs S V, S^T U per coordinate:
     mean z^2 <= 1.2, z = (measured - formula) / s.e.  Cosine reported.
  R2 (P* is a rest point of Gensim's average update, to the precision the figures need): the norm
     change Gensim's mean update would make over a whole run if the vectors sat at P*,
     delta_i = (u_i . dU_i / |u_i|) * sum of step sizes (epochs x mean of 0.025 -> 0.0001, per corpus),
     has |bin mean of delta| <= 0.05 in every degree bin (training parts read off fig_split are 0.1-1.2).
     Also checked by measurement: Gensim's measured mean update at P* gives the same delta (R1's z rule).
Also reported: |grad E[L]| at P* (should be ~0) and |S V| at P* relative to at Pg.

Stages:
  mc SETTING WORKER WORKERS   .venv      Gensim's per-corpus update at P*, Pg: sums  t1_mc_wW.npz
  report SETTING              .venv-toy  formula, comparison, pass rules            t1.json
Run: scripts/sampled_target/run_t1.sh (on the GPU server)
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402

STEP = 1e-5
N_CORPORA = 20
POINTS = {"opt": "opt_s0", "gensim": "normal_s0"}


def stage_mc(setting: str, worker: int, workers: int) -> None:
    from gensim.models import Word2Vec
    from gensim.models.word2vec_inner import train_batch_sg

    blog.blas_ok()
    A = blog.graph()
    n, cfg = A.shape[0], blog.SETTINGS[setting]
    m = Word2Vec(sg=1, hs=0, negative=blog.NEG, workers=1, seed=1000 + worker, **cfg)
    m.build_vocab(blog.keys(n)[blog.walks(A, np.random.default_rng([blog.SEED, 0]))].tolist())
    order = np.array([int(k) for k in m.wv.index_to_key])
    work = np.zeros(cfg["vector_size"], dtype=np.float32)
    acc = {}
    for c in range(worker, N_CORPORA, workers):
        sent = blog.keys(n)[blog.walks(A, np.random.default_rng([777, c]))]
        for tag, f in POINTS.items():
            r = np.load(blog.out(setting) / f"{f}.npz")
            U0, V0 = r["U"][order].astype(np.float32), r["V"][order].astype(np.float32)
            m.wv.vectors[:], m.syn1neg[:] = U0, V0
            for b in range(0, len(sent), 100):
                train_batch_sg(m, sent[b:b + 100].tolist(), STEP, work, False)
            for side, new, old in (("U", m.wv.vectors, U0), ("V", m.syn1neg, V0)):
                d = np.zeros((n, cfg["vector_size"]))
                d[order] = (new.astype(np.float64) - old) / STEP
                acc[f"{tag}_{side}_sum"] = acc.get(f"{tag}_{side}_sum", 0) + d
                acc[f"{tag}_{side}_sq"] = acc.get(f"{tag}_{side}_sq", 0) + d**2
        acc["count"] = acc.get("count", 0) + 1
        print(f"[t1 mc {setting} w{worker}] corpus {c}", flush=True)
    np.savez(blog.out(setting) / f"t1_mc_w{worker}.npz", **acc)


def formula(J, Nn, U, V, clamp: bool) -> tuple[np.ndarray, ...]:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    exp_tab = torch.sigmoid((torch.arange(1000, dtype=torch.float64) / 1000 * 2 - 1) * 6).to(dev)
    U64, V64 = torch.tensor(U, device=dev), torch.tensor(V, device=dev)
    V32 = V64.float()
    dU, dV, gU, gV = (torch.zeros_like(U64) for _ in range(4))
    for i in range(0, U.shape[0], 2000):
        x32 = U64[i:i + 2000].float() @ V32.T
        Jc, Nc = torch.tensor(J[i:i + 2000], device=dev), torch.tensor(Nn[i:i + 2000], device=dev)
        st = exp_tab[((x32 + 6) * 83).long().clamp(0, 999)]
        S = torch.where(x32.abs() < 6, Jc * (1 - st) - Nc * st, 0)
        dU[i:i + 2000] = S @ V64
        dV += S.T @ U64[i:i + 2000]
        x = U64[i:i + 2000] @ V64.T
        xt = blog.A_EFF * (x.clamp(-6, 6) if clamp else x) + blog.B_EFF
        G = blog.A_EFF * (Jc * torch.sigmoid(-xt) - Nc * torch.sigmoid(xt))  # minus dE[L]/dx
        if clamp:
            G = torch.where(x.abs() < 6, G, 0)
        gU[i:i + 2000] = G @ V64
        gV += G.T @ U64[i:i + 2000]
    return tuple(t.cpu().numpy() for t in (dU, dV, gU, gV))


def stage_report(setting: str) -> None:
    o, z = blog.out(setting), np.load(blog.out(setting) / "setup.npz")
    live, deg, cfg = z["kappa"] > 0, z["degree"], blog.SETTINGS[setting]
    J, Nn = blog.load_target(setting)
    parts = [np.load(f) for f in sorted(o.glob("t1_mc_w*.npz"))]
    cnt = sum(int(p["count"]) for p in parts)
    lr_total = cfg["epochs"] * (0.025 + 0.0001) / 2
    res = dict(setting=setting, corpora=cnt, step=STEP)
    for tag, f in POINTS.items():
        r = np.load(o / f"{f}.npz")
        U, V = r["U"], r["V"]
        dU, dV, gU, gV = formula(J, Nn, U, V, setting in blog.CLAMP6)
        out = dict(formula_update_norm=float(np.sqrt((dU[live]**2).sum() + (dV[live]**2).sum())),
                   grad_EL_norm=float(np.sqrt((gU[live]**2).sum() + (gV[live]**2).sum())))
        zz, cos = [], []
        for side, fo in (("U", dU), ("V", dV)):
            mean = sum(p[f"{tag}_{side}_sum"] for p in parts) / cnt
            var = (sum(p[f"{tag}_{side}_sq"] for p in parts) / cnt - mean**2) * cnt / (cnt - 1)
            se = np.sqrt(var / cnt)[live]
            ok = se > 0  # coordinates Gensim never moved in any corpus (zero variance) carry no test
            zz.append(((mean[live] - fo[live])[ok] / se[ok]).ravel())
            cos.append(float((mean[live] * fo[live]).sum() / np.linalg.norm(mean[live]) / np.linalg.norm(fo[live])))
            if side == "U":
                mU = mean
        zz = np.concatenate(zz)
        out |= dict(mean_z2=float(np.mean(zz**2)), mean_z=float(zz.mean()), cosine_U=cos[0], cosine_V=cos[1],
                    R1_pass=bool(np.mean(zz**2) <= 1.2))
        if tag == "opt":
            nrm = np.linalg.norm(U, axis=1)
            for name, d in (("formula", dU), ("measured", mU)):
                delta = (U * d).sum(1) / np.where(nrm > 0, nrm, 1) * lr_total
                x, mb, _, _ = blog.bin_means(deg[live], delta[live])
                out[f"delta_{name}"] = dict(bin_degree=x.round(2).tolist(), bin_mean=mb.round(4).tolist(),
                                            max_abs=float(np.abs(mb).max()))
            out["R2_pass"] = bool(out["delta_formula"]["max_abs"] <= 0.05)
        res[tag] = out
    res["update_norm_opt_over_gensim"] = res["opt"]["formula_update_norm"] / res["gensim"]["formula_update_norm"]
    (o / "t1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    st, a = sys.argv[1], sys.argv[2:]
    {"mc": lambda: stage_mc(a[0], int(a[1]), int(a[2])), "report": lambda: stage_report(a[0])}[st]()
