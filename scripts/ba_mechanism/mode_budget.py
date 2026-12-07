"""Exact per-mode force budget along the toy trajectory (analysis/mode_interaction_protocol.md).

Inputs: a toy run saved with --save-vectors --save-snap-vectors (snapU, snapV, U0, opt, tokens) and
its summary npz (epochs, o2_sv, degree); the corpus is rebuilt from the same seed.
For each snapshot: Y = U V^T - 1 a^T, G = C sig(-X) - Neg sig(X), mode coordinates in A = P S Q^T:
c_k = P_k^T Y Q_k and the identity dc_k/dtau = sum_j T_kj, T_kj = Gt_kj (Vt Vt^T)_jk + (Ut Ut^T)_kj Gt_jk,
split into drive (s_k w_k), self-reaction ((Gt_kk - s_k) w_k), cross (rest), w_k = |Ut_k|^2 + |Vt_k|^2.
Group flows (H, B1, B2 rows x columns) are stored per snapshot.
Run: .venv-toy/bin/python -I scripts/ba_mechanism/mode_budget.py TAG N W E ALPHA
Output: results/ba_mechanism/modes/budget_<TAG>.npz
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_sgns import K, MIN_ALPHA, OUT, counts, degrees, walks  # noqa: E402

DEST = OUT.parent / "modes"
TOP = 400


def main() -> None:
    tag, n, W, E, alpha = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    vec, run = np.load(OUT / f"{tag}_vectors.npz"), np.load(OUT / f"{tag}.npz")
    a, tok = vec["opt"], vec["tokens"]
    C, _ = counts(walks(degrees(n, 0), W, np.random.default_rng(9000)), n)
    q = tok**0.75 / (tok**0.75).sum()
    Neg = K * np.outer(C.sum(1), q)
    A = C * expit(-a)[None, :] - Neg * expit(a)[None, :]
    print("svd", flush=True)
    P, S, Qt = np.linalg.svd(A)
    Q = Qt.T
    ipr_max = (P[:, :100] ** 2).max(0)
    H = np.flatnonzero(ipr_max >= 0.1)
    grp = np.full(n, 2)
    grp[:TOP] = 1
    grp[H] = 0
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    f32 = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)  # noqa: E731
    Pt, Qt_, Ct, Nt, St = f32(P), f32(Q), f32(C), f32(Neg), f32(S)
    at = f32(a)
    gt = torch.tensor(grp, device=dev)
    frac = run["epochs"] / E
    tau = E * (alpha * frac - (alpha - MIN_ALPHA) * frac**2 / 2)
    out = {k: [] for k in ("c", "drive", "self", "cross", "flow", "diag_share", "out_top_share")}
    for U, V in zip(vec["snapU"], vec["snapV"]):
        U, V = f32(U), f32(V)
        X = U @ V.T
        G = Ct * torch.sigmoid(-X) - Nt * torch.sigmoid(X)
        Y = X - at[None, :]
        Ut, Vt = Pt.T @ U, Qt_.T @ V
        Gt = Pt.T @ G @ Qt_
        Yt = Pt.T @ Y @ Qt_
        c = torch.diagonal(Yt)
        w = (Ut**2).sum(1) + (Vt**2).sum(1)
        MU, MV = Ut @ Ut.T, Vt @ Vt.T
        T = Gt * MV.T + MU * Gt.T
        gkk = torch.diagonal(Gt)
        total = T.sum(1)
        drive, self_ = St * w, (gkk - St) * w
        cross = total - gkk * w
        oh = torch.nn.functional.one_hot(gt, 3).float()
        Tc = T - torch.diag(torch.diagonal(T))
        flow = oh.T @ Tc @ oh
        y2 = (Yt**2).sum()
        out["c"].append(c[:TOP].cpu().numpy())
        out["drive"].append(drive[:TOP].cpu().numpy())
        out["self"].append(self_[:TOP].cpu().numpy())
        out["cross"].append(cross[:TOP].cpu().numpy())
        out["flow"].append(flow.cpu().numpy())
        out["diag_share"].append(float((c**2).sum() / y2))
        out["out_top_share"].append(float((Yt[TOP:, :] ** 2).sum() + (Yt[:TOP, TOP:] ** 2).sum()) / float(y2))
    DEST.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEST / f"budget_{tag}.npz", tau=tau, S=S[:TOP], H=H, ipr_max=ipr_max, hub_node=P[:, H].__abs__().argmax(0),
                        degree=run["degree"], o2=run["o2_sv"], **{k: np.array(v) for k, v in out.items()})
    print("saved", tag, "H modes:", len(H), flush=True)


if __name__ == "__main__":
    main()
