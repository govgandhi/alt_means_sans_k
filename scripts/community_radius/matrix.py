"""Fit a rank-matched matrix approximation on the actual Gensim positive counts."""

import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, svd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from bridge import TracedGensim, noise_law
from data import CELLS, digest, graph, walks
from gensim_training import set_negative_table, train_checked
from readout import compare, representations, starts, two_means
from run import OUT


def matrix_inputs(count, noise, rank):
    negative = 5 * noise[None, :] * (count.sum(axis=1, keepdims=True) - count)
    if (negative <= 0).any():
        raise ValueError("A context has no expected negative support on this graph")
    # Zero positives have optimal score -infinity, hence positive part zero.
    mat = np.log(np.maximum(1.0, count / negative))
    u, s, _ = svd(mat, full_matrices=False)
    return u[:, :rank] * np.sqrt(s[:rank])


def linearized_inputs(adj, degree, rank, window=10):
    """Kojaku et al., Eq. (5), for ordinary random walks on the realized graph."""
    transition = adj.multiply(1.0/degree[:, None]).tocsr()
    power = np.eye(len(degree))
    kernel = np.zeros_like(power)
    for _ in range(window):
        power = transition @ power
        kernel += power
    pi = degree/degree.sum()
    kernel = kernel / (window*pi[None, :]) - 1
    np.testing.assert_allclose(kernel, kernel.T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(kernel @ pi, 0, atol=1e-11)
    values, vectors = eigh(kernel)
    top = np.argsort(np.abs(values))[-rank:]
    return vectors[:, top] * np.sqrt(np.abs(values[top]))


def compare_one(seed):
    cell = CELLS[0]
    with threadpool_limits(limits=1):
        adj, y, _, ids = graph(cell, seed)
        corpus = walks(adj, cell.rng(seed, 81), 10, 80)
        sentences = corpus.tolist()
        model = TracedGensim(vector_size=64, negative=5, sg=1, min_count=0, window=10,
                             sample=.001, ns_exponent=.75, workers=1, epochs=1,
                             alpha=.025, min_alpha=.0001, seed=7000+seed)
        model.build_vocab(sentences)
        set_negative_table(model)
        model.prepare_trace()
        ix = np.argsort(model.wv.index_to_key)
        q = noise_law(model.cum_table, ix)
        train_checked(model, sentences)
        native = np.array([model.wv.vectors[ix], model.syn1neg[ix]], dtype=float)
        left = matrix_inputs(model.positive, q, native.shape[-1])
        right = representations(native)
        degree = np.diff(adj.indptr)
        anchors = starts(len(y), seed+650)
        output = {
            "seed": seed, "graph_hash": digest(adj.indptr, adj.indices, ids, y),
            "walk_hash": digest(corpus), "positive_hash": digest(model.positive),
            "noise_hash": digest(q), "native_hash": digest(native),
            "code_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "geometry": {}, "linearized": {}, "descriptive": {},
        }
        linearized = linearized_inputs(adj, degree, native.shape[-1])
        for tag, base in (("geometry", left), ("linearized", linearized)):
            for name, embedding in right.items():
                for centered in (False, True):
                    key = name + ("_centered" if centered else "")
                    output[tag][key] = compare(base, embedding, y, degree, anchors, centered)
            output[tag]["native50"] = compare(base, right["native"], y, degree, starts(len(y), seed+650, 50))
        for tag, embedding in (("clipped", left), ("linearized", linearized), ("gensim", native[0])):
            small = two_means(embedding, anchors).astype(bool)
            if small.mean() > .5:
                small = ~small
            lengths = np.linalg.norm(embedding, axis=1)
            output["descriptive"].update({
                tag+"_minority": small.mean(), tag+"_minority_degree": degree[small].mean(),
                tag+"_other_degree": degree[~small].mean(),
                tag+"_minority_degree_le2": (degree[small] <= 2).mean(),
                tag+"_other_degree_le2": (degree[~small] <= 2).mean(),
                tag+"_q99_over_median": np.quantile(lengths, .99)/np.median(lengths),
                tag+"_degree_rho": spearmanr(degree, lengths).statistic,
            })
        dest = OUT / "matrix" / f"{cell.name}_s{seed:02d}.json.gz"
        if dest.exists():
            previous = json.loads(gzip.decompress(dest.read_bytes()))
            assert previous["geometry"] == output["geometry"]
            if "linearized" in previous:
                assert previous["linearized"] == output["linearized"]
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(json.dumps(output, allow_nan=False).encode(), mtime=0))
        tmp.replace(dest)


if __name__ == "__main__":
    (OUT/"matrix").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(compare_one, range(20)))
