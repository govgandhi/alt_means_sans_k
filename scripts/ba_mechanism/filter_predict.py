"""Non-circular prediction: derived logistic filter on a NEW corpus and untried setting, written before training.

For seed s, (alpha, E, W): rebuild the toy's corpus (toy_sgns), the noise modes, targets t_k, and
g_k = ||P_k^T U0||^2 from the toy's init (torch Generator(seed)), then
f_k = 1/(1 + (4 t_k / g_k) e^{-2 s_k tau_final}), tau_final = E (alpha + 1e-4)/2, and node
o_i^2 = sum_k |f_k t_k| P_ik^2. Reports the number of modes with f > 0.05 (validity: <= 99).
Usage: .venv-toy/bin/python scripts/ba_mechanism/filter_predict.py SEED ALPHA E W [--check]
Output (prediction): results/ba_mechanism/prediction_s{SEED}_a{ALPHA}_E{E}_W{W}.npz
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_sgns import K, MIN_ALPHA, OUT, counts, degrees, optimum_scores, walks  # noqa: E402

N, D = 2000, 100


def predict(seed, alpha, E, W):
    deg = degrees(N, seed)
    C, tok = counts(walks(deg, W, np.random.default_rng(9000 + seed)), N)
    q = tok**0.75 / (tok**0.75).sum()
    a = optimum_scores(tok, collision=False)
    Neg = K * np.outer(C.sum(1), q)
    A = C * expit(-a)[None, :] - Neg * expit(a)[None, :]
    h = (C + Neg) * (expit(a) * expit(-a))[None, :]
    P, S, Qt = np.linalg.svd(A)
    t = np.einsum("ik,ij,kj->k", P, A / h, Qt)
    U0 = ((torch.rand(N, D, generator=torch.Generator().manual_seed(seed)) - 0.5) / D).double().numpy()
    g = ((P.T @ U0) ** 2).sum(1)
    tau = E * (alpha + MIN_ALPHA) / 2
    f = 1 / (1 + (4 * np.abs(t) / g) * np.exp(-2 * S * tau))
    o2 = (np.abs(f * t)[None, :] * P**2).sum(1)
    return deg, o2, int((f > 0.05).sum()), tau


if __name__ == "__main__":
    seed, alpha, E, W = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    deg, o2, on, tau = predict(seed, alpha, E, W)
    print(f"seed {seed} alpha {alpha} E {E} W {W}: tau_final {tau:.4f}, modes on {on}, median o2 {np.median(o2):.4f}")
    if "--check" not in sys.argv:
        out = OUT.parent / f"prediction_s{seed}_a{alpha:g}_E{E}_W{W}.npz"
        np.savez_compressed(out, degree=deg, o2_pred=o2, modes_on=on, tau=tau)
        print("wrote", out)
