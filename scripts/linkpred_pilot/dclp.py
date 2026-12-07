"""Train/test edge split and degree-corrected negatives of Aiyappa et al. (ICML 2025), copied from their package.

Source: github.com/skojaku/degree-corrected-link-prediction-benchmark, commit 5ecd308d5504240619650fe7cddd48696e69a3c9,
libs/dclinkpred/dclinkpred/{dataset.py,node_samplers.py} (MIT licence, Sadamori Kojaku). Copied, not installed, so the
pinned Gensim environment gets no new dependencies (the package imports numba, networkx and pandas, which these
functions do not use). Logic unchanged; removed only: networkx/ndarray input conversion, uniform sampler, docstrings.
Behaviour (read from the source): test edges are drawn uniformly from the edges outside a minimum spanning tree, so
the training graph stays connected; negatives draw both endpoints in proportion to training-graph degree and reject
self-pairs, training edges, test edges and repeats, for at most 30 rounds, after which missing negatives are filled by
resampling accepted ones with replacement. All randomness is NumPy's global legacy RNG (seed it with np.random.seed).
"""

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph


def pairing(r, c):
    return np.minimum(r, c) + 1j * np.maximum(r, c)


def depairing(v):
    return np.real(v).astype(int), np.imag(v).astype(int)


class TrainTestEdgeSplitter:
    def __init__(self, fraction=0.25):
        self.fraction = fraction

    def fit(self, A):
        r, c, _ = sparse.find(A)
        edges = np.unique(pairing(r, c))
        MST = csgraph.minimum_spanning_tree(A)
        r, c, _ = sparse.find(MST)
        mst_edges = np.unique(pairing(r, c))
        remained_edge_set = np.array(list(set(list(edges)).difference(set(list(mst_edges)))))
        n_edge_removal = int(len(edges) * self.fraction)
        if len(remained_edge_set) < n_edge_removal:
            raise Exception("Cannot remove edges by keeping the connectedness. Decrease the `fraction` parameter")
        test_edge_set = np.random.choice(remained_edge_set, n_edge_removal, replace=False)
        train_edge_set = np.array(list(set(list(edges)).difference(set(list(test_edge_set)))))
        self.test_edges_ = depairing(test_edge_set)
        self.train_edges_ = depairing(train_edge_set)
        self.n = A.shape[0]


class DegreeBiasedNodeSampler:
    def fit(self, A):
        self.deg = np.array(A.sum(axis=1)).reshape(-1)
        self.p = self.deg / self.deg.sum()
        self.n_nodes = A.shape[0]

    def sampling(self, size, src_nodes=None, edge_sampling=True):
        if src_nodes is None:
            src_nodes = np.random.choice(self.n_nodes, size=size, p=self.p, replace=True)
        if edge_sampling is False:
            return src_nodes.astype(np.int64)
        trg_nodes = np.random.choice(self.n_nodes, size, p=self.p, replace=True)
        return src_nodes.astype(np.int64), trg_nodes.astype(np.int64)


class NegativeEdgeSampler:
    def __init__(self, allow_duplicated_negatives=False):
        self.allow_duplicated_negatives = allow_duplicated_negatives

    def fit(self, net):
        self.sampler = DegreeBiasedNodeSampler()
        src, trg, _ = sparse.find(sparse.triu(net))
        self.edge_indices = pairing(src, trg)
        self.sampler.fit(net)

    def sampling(self, size=None, test_edges=None):
        source_nodes = self.sampler.sampling(size=size, edge_sampling=False)
        sampled_neg_edge_indices = []
        n_sampled, n_iters, max_iters = 0, 0, 30
        if test_edges is not None:
            test_edges = pairing(*test_edges)
        while (n_sampled < size) and (n_iters < max_iters):
            _neg_src, _neg_trg = self.sampler.sampling(size=len(source_nodes))
            _neg_edge_indices = pairing(_neg_src, _neg_trg)
            reject = np.full(len(_neg_src), False)
            reject[np.isin(_neg_edge_indices, self.edge_indices)] = True
            if test_edges is not None:
                reject[np.isin(_neg_edge_indices, test_edges)] = True
            reject[_neg_src == _neg_trg] = True
            if not self.allow_duplicated_negatives:
                isUnique = np.full(len(_neg_src), False)
                isUnique[np.unique(_neg_edge_indices, return_index=True)[1]] = True
                reject[~isUnique] = True
                reject[np.isin(_neg_edge_indices, sampled_neg_edge_indices)] = True
            sampled_neg_edge_indices += _neg_edge_indices[~reject].tolist()
            source_nodes = source_nodes[reject]
            n_sampled = len(sampled_neg_edge_indices)
            n_iters += 1
        neg_src, neg_trg = depairing(np.array(sampled_neg_edge_indices))
        self.n_filled_ = max(size - len(neg_src), 0)
        if len(neg_src) < size:
            ids = np.random.choice(len(neg_src), size=size - len(neg_src), replace=True)
            neg_src = np.concatenate([neg_src, neg_src[ids]])
            neg_trg = np.concatenate([neg_trg, neg_trg[ids]])
        return neg_src, neg_trg


def link_prediction_dataset(net, test_fraction=0.25):
    """LinkPredictionDataset(test_fraction, degree_correction=True, negatives_per_positive=1).fit(net).transform()."""
    net = sparse.csr_matrix(net)
    n = net.shape[0]
    splitter = TrainTestEdgeSplitter(fraction=test_fraction)
    splitter.fit(net)
    train_src, train_trg = splitter.train_edges_
    train_net = sparse.csr_matrix((np.ones_like(train_src), (train_src, train_trg)), shape=(n, n))
    train_net = sparse.csr_matrix(train_net + train_net.T)
    train_net.data = train_net.data * 0 + 1
    sampler = NegativeEdgeSampler()
    sampler.fit(train_net)
    test_src, test_trg = splitter.test_edges_
    neg_src, neg_trg = sampler.sampling(size=int(len(test_src)), test_edges=(test_src, test_trg))
    src = np.concatenate([test_src, neg_src])
    trg = np.concatenate([test_trg, neg_trg])
    y = np.concatenate([np.ones_like(test_src), np.zeros_like(neg_trg)])
    order = np.random.permutation(len(src))
    return train_net, src[order], trg[order], y[order], sampler.n_filled_
