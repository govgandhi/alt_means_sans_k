"""Exact expected pair counts of Gensim's skip-gram corpus for walks on a fixed graph.

Derivation (gensim 4.4.0, word2vec_inner.pyx, train_batch_sg and w2v_fast_sentence_sg_neg):
- R n walks of L tokens each, first token drawn from s_0 (default uniform, i.e. R walks start at
  every node; pass s0 for other starts, e.g. in proportion to degree); s_t = s_0 P^t, P = D^-1 A.
- Subsampling: each token of node i is kept independently with probability
  kappa_i = (sample_int_i + 1) / 2^32 (skipped when sample_int < random_int32, which is uniform on
  [0, 2^32)); deleted tokens are removed before windows are formed.
- Shrinking window: each kept center draws b uniform on {0..W-1} and uses window W - b, so a
  context at kept distance r is used with probability rho_r = (W + 1 - r) / W (rho_r = 1 if fixed).
- Two kept tokens g positions apart in the walk are at kept distance m + 1 when exactly m of the
  g - 1 tokens between them are kept. With T_k = P diag(kappa) and T_d = P diag(1 - kappa),
  E_m^(g) = paths of g steps with m kept tokens: E_m^(g) = E_m^(g-1) T_d + E_{m-1}^(g-1) T_k,
  E_0^(0) = I, and the pair weight is diag(kappa) E_m^(g-1) T_k.
- Each kept pair is trained once with each token as center (input vector = context token), so
  J = J' + J'^T with J'_ij = sum_g (sum_{a <= L-1-g} s_a)_i kappa_i sum_m rho_{m+1} (E_m^(g-1) T_k)_ij.
- Negatives: k per positive pair from Gensim's table q, skipping a draw equal to the center:
  N_ij = k q_j (M_i - J_ij), M_i = sum_j J_ij (row i = input node).
With kappa = 1 this reduces to J = R N sum_r rho_r sum_t [(s_t)_i (P^r)_ij + transpose].
The g loop stops once the remaining path mass is below 1e-14 of N (exactly zero when kappa = 1).
"""

import numpy as np
import scipy.sparse as sp

SETTINGS = {
    "stage0": dict(shrink_windows=False, ns_exponent=1.0, sample=0.0, min_count=1),
    "defaults": dict(shrink_windows=True, ns_exponent=0.75, sample=1e-3, min_count=5),
    # diagnostics: one ingredient at a time (loss check only)
    "shrink_only": dict(shrink_windows=True, ns_exponent=1.0, sample=0.0, min_count=1),
    "sample_only": dict(shrink_windows=False, ns_exponent=1.0, sample=1e-3, min_count=1),
}


def expected_counts(A: sp.csr_array, q: np.ndarray, kappa: np.ndarray, R: int, L: int, W: int,
                    k: int, shrink: bool, s0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    n = A.shape[0]
    P = sp.csr_array(sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A)
    rho = np.array([(W + 1 - r) / W if shrink else 1.0 for r in range(1, W + 1)])
    s = [np.full(n, 1 / n) if s0 is None else np.asarray(s0, float) / np.sum(s0)]
    for _ in range(L - 1):
        s.append(P.T @ s[-1])
    cum = np.cumsum(np.array(s), axis=0)  # cum[t] = sum_{a <= t} s_a
    Tk = sp.csr_array(P @ sp.diags(kappa))
    Td = sp.csr_array(P @ sp.diags(1 - kappa))
    has_deletion = Td.nnz > 0 and np.abs(Td.data).max() > 0
    E: list[np.ndarray | None] = [np.eye(n)] + [None] * (W - 1)  # None = all zeros
    Jp = np.zeros((n, n))
    for g in range(1, L):
        X = [None if e is None else (Tk.T @ e.T).T for e in E]  # E_m^(g-1) T_k
        w = cum[L - 1 - g] * kappa
        for m, x in enumerate(X):
            if x is not None:
                Jp += rho[m] * w[:, None] * x
        Y = [None if e is None or not has_deletion else (Td.T @ e.T).T for e in E]
        new = [Y[0]]
        for m in range(1, W):
            parts = [z for z in (Y[m], X[m - 1]) if z is not None]
            new.append(None if not parts else parts[0] if len(parts) == 1 else parts[0] + parts[1])
        E = new
        del X, Y
        if sum(float(e.sum()) for e in E if e is not None) < 1e-14 * n:
            break
    J = (Jp + Jp.T) * (R * n)
    Nn = k * q[None, :] * (J.sum(1, keepdims=True) - J)
    return J, Nn


def expected_counts_torch(A: sp.csr_array, q: np.ndarray, kappa: np.ndarray, R: int, L: int, W: int,
                          k: int, shrink: bool, device: str = "cuda", s0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Same computation as expected_counts on a GPU (float64): sparse transition times dense paths."""
    import torch

    n = A.shape[0]
    P = sp.csr_array(sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A)
    rho = [(W + 1 - r) / W if shrink else 1.0 for r in range(1, W + 1)]
    s = [np.full(n, 1 / n) if s0 is None else np.asarray(s0, float) / np.sum(s0)]
    for _ in range(L - 1):
        s.append(P.T @ s[-1])
    cum = torch.tensor(np.cumsum(np.array(s), axis=0), dtype=torch.float64, device=device)
    kap = torch.tensor(kappa, dtype=torch.float64, device=device)

    def sparse_t(M: sp.csr_array):  # returns M^T as a torch CSR tensor, so that e @ M = (M^T @ e^T)^T
        Mt = sp.csr_array(M.T)
        return torch.sparse_csr_tensor(torch.tensor(Mt.indptr, dtype=torch.int64), torch.tensor(Mt.indices, dtype=torch.int64),
                                       torch.tensor(Mt.data, dtype=torch.float64), size=Mt.shape, device=device)

    TkT, TdT = sparse_t(sp.csr_array(P @ sp.diags(kappa))), sparse_t(sp.csr_array(P @ sp.diags(1 - kappa)))
    has_deletion = bool((kappa < 1).any())
    E: list = [torch.eye(n, dtype=torch.float64, device=device)] + [None] * (W - 1)
    Jp = torch.zeros((n, n), dtype=torch.float64, device=device)
    for g in range(1, L):
        w = cum[L - 1 - g] * kap
        new: list = [None] * W
        for m in range(W):
            if E[m] is None:
                continue
            x = (TkT @ E[m].T).T
            Jp += rho[m] * w[:, None] * x
            if m + 1 < W:
                new[m + 1] = x if new[m + 1] is None else new[m + 1] + x
            del x
            if has_deletion:
                y = (TdT @ E[m].T).T
                new[m] = y if new[m] is None else new[m] + y
                del y
        E = new
        if sum(float(e.sum()) for e in E if e is not None) < 1e-14 * n:
            break
    J = ((Jp + Jp.T) * (R * n)).cpu().numpy()
    del Jp, E
    Nn = k * q[None, :] * (J.sum(1, keepdims=True) - J)
    return J, Nn


def expected_counts_rank1(pi: np.ndarray, q: np.ndarray, kappa: np.ndarray, R: int, L: int, W: int,
                          k: int, shrink: bool, s0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """expected_counts on an expected graph, A_ij = k_i k_j / 2E, whose step P = 1 pi^T does not depend on the
    current node (pi = degree share). Then s_t = pi for t >= 1, every path matrix E_m in the recursion is
    e_m 1 v^T with row sums e_m, and J reduces to a rank-two matrix built from scalars e_m. Same s0 default
    (uniform: R walks start at every node) and same output as expected_counts with the dense A."""
    n = len(pi)
    pi = np.asarray(pi, float) / np.sum(pi)
    s0 = np.full(n, 1 / n) if s0 is None else np.asarray(s0, float) / np.sum(s0)
    rho = np.array([(W + 1 - r) / W if shrink else 1.0 for r in range(1, W + 1)])
    keep = float((pi * kappa).sum())  # row sum of P diag(kappa)
    e = np.zeros(W)
    e[0] = 1.0
    a = np.zeros(n)
    for g in range(1, L):
        a += float((rho * e).sum()) * (s0 + (L - 1 - g) * pi) * kappa  # cum[L-1-g] = s0 + (L-1-g) pi
        e = np.concatenate([[0.0], e[:-1] * keep]) + e * (1 - keep)
        if e.sum() < 1e-14:
            break
    Jp = np.outer(a, pi * kappa)
    J = (Jp + Jp.T) * (R * n)
    Nn = k * q[None, :] * (J.sum(1, keepdims=True) - J)
    return J, Nn


def gensim_tables(model, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Negative-sampling probabilities q and keep probabilities kappa, by node id, read from a
    Gensim model after build_vocab (bisect_left slot widths; sample_int / 2^32 rule). Nodes dropped
    by min_count are never in a window and never drawn: kappa = q = 0."""
    cum = model.cum_table.astype(np.int64)
    slots = np.diff(np.concatenate([[-1], cum[:-1], [cum[-1] - 1]]))
    order = np.array([int(key) for key in model.wv.index_to_key])
    q, kappa = np.zeros(n), np.zeros(n)
    q[order] = slots / cum[-1]
    kappa[order] = [(int(model.wv.get_vecattr(key, "sample_int")) + 1) / 2**32 for key in model.wv.index_to_key]
    return q, np.minimum(kappa, 1.0)
