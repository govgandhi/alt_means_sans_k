"""Post hoc diagnostic (2026-12-04, owner's direction): a node's training counted through its partners.

Every update to node i pulls it toward a partner's vector, so each unit of node i's nudging (step size x
updates, from epoch 0) is weighted by how formed that partner is at that moment:
  positive pairs  weight a_i(t) = sum_j J_ij f_j(t) L*_j / sum_j J_ij L*_j    (J = expected positive pair counts)
  negative hits   weight g(t)   = sum_j q_j f_j(t) L*_j / sum_j q_j L*_j        (negatives are drawn from q)
with f_j = fraction of length reached ('size') or part along the optimal vector ('along'), 5-seed medians.
Negative hits per positive pair as in figure_clock_negatives.py (5 q_i P / m_i).
Input (server): SETTING/reduced.npz, target.npy, setup.npz. Output: SETTING/coupled.npz with, per E and version,
the coupled clock at every record point (zero before epoch 1, where points are not judged).
Run (ash): BLOG_OUT=... python -I scripts/overnight/coupled.py SETTING
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampled_target"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402
from train_run import A0, A1  # noqa: E402


def full_clock(c: np.ndarray, t: np.ndarray, E: int) -> np.ndarray:
    """Clock from epoch 0, rebuilt from the frozen clock (from 0.5): within epoch 0 pairs are equal per chunk."""
    k1 = int(np.argmin(np.abs(t - 1.0)))
    ma = lambda a, b: A0 - (A0 - A1) * (a + b) / 2 / E  # noqa: E731
    first_half = c[k1] * ma(0, 0.5) / ma(0.5, 1)
    return np.where((t <= 0.5)[:, None], (t / 0.5)[:, None] * first_half[None, :], c + first_half[None, :])


def main(setting: str) -> None:
    o = blog.out(setting)
    z = np.load(o / "reduced.npz")
    J, _ = blog.load_target(setting)
    q = np.load(o / "setup.npz")["q"]
    Ls = z["E5_opt_length"].astype(np.float64)
    m = z["E5_clock"][-1].astype(np.float64)
    neg = np.where(m > 0, 5 * q * m.sum() / 2 / np.where(m > 0, m, 1), 0.0)
    out = {}
    for E in (5, 10, 15, 20):
        t = z[f"E{E}_t"]
        c = full_clock(z[f"E{E}_clock"].astype(np.float64), t, E)
        dc = np.diff(c, axis=0, prepend=np.zeros((1, c.shape[1])))
        for ver, F in (("size", z[f"E{E}_r"]), ("along", z[f"E{E}_par"])):
            FL = F.astype(np.float64) * Ls[None, :]
            a = (J @ FL.T).T / (J @ Ls)[None, :]
            g = (FL @ q) / (q @ Ls)
            mid = lambda x: np.concatenate([x[:1], (x[1:] + x[:-1]) / 2])  # noqa: E731
            cc = np.cumsum(dc * (mid(a) + neg[None, :] * mid(g)[:, None]), 0)
            out[f"E{E}_{ver}"] = np.where((t >= 1)[:, None], cc, 0).astype(np.float32)
        out[f"E{E}_plain"] = np.where((t >= 1)[:, None], c * (1 + neg)[None, :], 0).astype(np.float32)
    np.savez(o / "coupled.npz", **out)
    print(f"[coupled {setting}] written", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
