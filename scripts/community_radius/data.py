"""Planted graphs, random walks and positive/negative pair tapes."""

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from fit import pack


@dataclass(frozen=True)
class Cell:
    n: int
    degree: int
    signal: float
    hubs: bool = False

    @property
    def name(self):
        return f"n{self.n}_c{self.degree}_z{self.signal:g}" + ("_hubs" if self.hubs else "")

    def rng(self, seed, stream):
        return np.random.default_rng([20261126, self.n, self.degree, round(100*self.signal),
                                      int(self.hubs), seed, stream])


CELLS = (Cell(1024, 5, 1.25), Cell(2048, 5, 1.25), Cell(1024, 5, 0.8),
         Cell(1024, 5, 1.8), Cell(1024, 10, 1.25), Cell(1024, 50, 1.25),
         Cell(1024, 5, 1.25, True))


def digest(*parts):
    h = hashlib.sha256()
    for part in parts:
        h.update(np.ascontiguousarray(part).tobytes())
    return h.hexdigest()


def graph(cell, seed):
    rng = cell.rng(seed, 0)
    groups = rng.permutation(np.repeat([0, 1], cell.n//2))
    theta = np.ones(cell.n)
    if cell.hubs:
        for g in (0, 1):
            nodes = np.flatnonzero(groups == g)
            hubs = rng.choice(nodes, size=round(0.1*len(nodes)), replace=False)
            theta[nodes] = (len(nodes)-3*len(hubs)) / (len(nodes)-len(hubs))
            theta[hubs] = 3
    i, j = np.triu_indices(cell.n, 1)
    diff = cell.signal * np.sqrt(cell.degree)
    prob = theta[i]*theta[j]*(cell.degree + np.where(groups[i] == groups[j], diff, -diff))/cell.n
    assert np.min(prob) >= 0 and np.max(prob) <= 1
    keep = rng.random(len(i)) < prob
    i, j = i[keep], j[keep]
    adj = sparse.csr_matrix((np.ones(2*len(i)), (np.r_[i,j], np.r_[j,i])),
                            shape=(cell.n,cell.n))
    _, comp = connected_components(adj, directed=False)
    ids = np.flatnonzero(comp == np.bincount(comp).argmax())
    return adj[ids][:,ids], groups[ids], theta[ids], ids


def walks(adj, rng, repeats, length):
    n = adj.shape[0]
    starts = rng.permutation(np.tile(np.arange(n), repeats))
    result = np.empty((len(starts), length), np.int32)
    result[:,0] = starts
    degrees = np.diff(adj.indptr)
    for j in range(1, length):
        previous = result[:,j-1]
        ix = adj.indptr[previous] + rng.integers(degrees[previous])
        result[:,j] = adj.indices[ix]
    return result


def tape(sentences, n, window, rng):
    counts = np.bincount(sentences.ravel(), minlength=n)
    q = counts.astype(float) ** (1 if window == 1 else 0.75)
    q /= q.sum()
    if window == 1:
        left, right = sentences[:,:-1].ravel(), sentences[:,1:].ravel()
        centers, positive = np.r_[left,right], np.r_[right,left]
    else:
        freq = counts/counts.sum()
        keep = np.minimum(1, np.sqrt(0.001/freq) + 0.001/freq)
        retained = rng.random(sentences.shape) < keep[sentences]
        # Pack each retained sentence separately; discarded words close the gap.
        row, col = np.nonzero(retained)
        pos = np.cumsum(retained, axis=1)[row,col] - 1
        kept = np.full_like(sentences, -1)
        kept[row,pos] = sentences[row,col]
        radius = rng.integers(1, window+1, size=kept.shape)
        inputs, outputs = [], []
        for d in range(1, window+1):
            a, b = kept[:,:-d], kept[:,d:]
            left = (b >= 0) & (radius[:,:-d] >= d)
            right = (b >= 0) & (radius[:,d:] >= d)
            # In Gensim's skip-gram loop the neighbor is the input word.
            inputs.extend([b[left], a[right]])
            outputs.extend([a[left], b[right]])
        centers, positive = np.concatenate(inputs), np.concatenate(outputs)
    ix = rng.choice(len(centers), 32*n, replace=False)
    centers, positive = centers[ix], positive[ix]
    proposed = rng.choice(n, (len(ix),5), p=q)
    pairs, weights = pack(centers, positive, proposed)
    return pairs, weights, q
