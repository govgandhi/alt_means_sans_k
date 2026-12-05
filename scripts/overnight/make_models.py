"""Model graphs for the "where" tests (analysis/overnight_spec.md, Part 2). N = 5000, seed 2026.

rrg         random regular graph, degree 20: degree identical, specificity nearly identical.
block       regular block model: 4 blocks of 250 and 2 of 2000; each node has 16 edges inside its block
            (random 16-regular graph per block) and about 4 to other blocks (configuration pairing of 4 stubs
            per node, same-block and repeated pairs rejected): degree ~20 everywhere, specificity by block size.
assort / neutral / disassort
            one sampled Barabasi-Albert graph (m = 4: degrees 4 to ~200, so a low-degree end exists) rewired by
            degree-preserving double-edge swaps: neutral = random swaps; assort / disassort = Xulvi-Brunet &
            Sokolov swaps (with probability P_ORDERED the four end nodes are re-paired by degree, highest with
            highest for assort, highest with lowest for disassort; otherwise at random), 10 swaps per edge.
            Degrees are identical across the three before taking the largest connected component.
All graphs: simple, undirected, largest connected component kept (sizes and lost nodes reported).
Output: results/sampled_target/models/{name}/graph.npz (scipy sparse), nodes.npz (degree; block for 'block')
Run: python -I scripts/overnight/make_models.py
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sampled_target/models"
SEED, N, P_ORDERED = 2026, 5000, 0.9


def lcc(G: nx.Graph) -> nx.Graph:
    return nx.convert_node_labels_to_integers(G.subgraph(max(nx.connected_components(G), key=len)).copy())


def block_model(rng: np.random.Generator) -> tuple[nx.Graph, np.ndarray]:
    sizes = [250] * 4 + [2000] * 2
    block = np.repeat(np.arange(len(sizes)), sizes)
    G, start = nx.Graph(), 0
    G.add_nodes_from(range(len(block)))
    for s in sizes:
        H = nx.random_regular_graph(16, s, seed=int(rng.integers(1 << 31)))
        G.add_edges_from((start + a, start + b) for a, b in H.edges())
        start += s
    stubs = np.repeat(np.arange(len(block)), 4)
    for _ in range(200):
        if len(stubs) < 2:
            break
        rng.shuffle(stubs)
        a, b = stubs[0::2][: len(stubs) // 2], stubs[1::2][: len(stubs) // 2]
        ok = (block[a] != block[b])
        keep = []
        for x, y, good in zip(a, b, ok):
            if good and not G.has_edge(x, y):
                G.add_edge(int(x), int(y))
            else:
                keep += [x, y]
        stubs = np.array(keep + ([stubs[-1]] if len(stubs) % 2 else []), dtype=int)
    return G, block


def rewire(G: nx.Graph, mode: str, rng: np.random.Generator) -> nx.Graph:
    G = G.copy()
    edges = list(G.edges())
    deg = dict(G.degree())
    for _ in range(10 * len(edges)):
        i, j = rng.integers(len(edges), size=2)
        (a, b), (c, d) = edges[i], edges[j]
        if len({a, b, c, d}) < 4:
            continue
        if mode != "neutral" and rng.random() < P_ORDERED:
            n = sorted((a, b, c, d), key=lambda v: deg[v])
            e1, e2 = ((n[3], n[2]), (n[1], n[0])) if mode == "assort" else ((n[3], n[0]), (n[2], n[1]))
        else:
            e1, e2 = ((a, c), (b, d)) if rng.random() < 0.5 else ((a, d), (b, c))
        if G.has_edge(*e1) or G.has_edge(*e2) or {tuple(sorted(e1)), tuple(sorted(e2))} == {tuple(sorted((a, b))), tuple(sorted((c, d)))}:
            continue
        G.remove_edges_from([(a, b), (c, d)])
        G.add_edges_from([e1, e2])
        edges[i], edges[j] = e1, e2
    return G


def save(name: str, G: nx.Graph, **attrs) -> dict:
    (OUT / name).mkdir(parents=True, exist_ok=True)
    A = nx.to_scipy_sparse_array(G, nodelist=range(G.number_of_nodes()), format="csr", dtype=np.float64)
    sp.save_npz(OUT / name / "graph.npz", sp.csr_matrix(A))
    d = np.asarray(A.sum(1)).ravel()
    np.savez(OUT / name / "nodes.npz", degree=d, **attrs)
    info = dict(nodes=int(G.number_of_nodes()), edges=int(G.number_of_edges()), degree_min=float(d.min()),
                degree_median=float(np.median(d)), degree_max=float(d.max()),
                assortativity=float(nx.degree_assortativity_coefficient(G)) if d.std() > 0 else None)
    print(name, info, flush=True)
    return info


def main() -> None:
    rng = np.random.default_rng(SEED)
    info = {"rrg": save("rrg", lcc(nx.random_regular_graph(20, N, seed=int(rng.integers(1 << 31)))))}
    G, block = block_model(rng)
    keep = max(nx.connected_components(G), key=len)
    order = sorted(keep)
    info["block"] = save("block", lcc(G), block=block[order], block_size=np.array([250] * 4 + [2000] * 2)[block[order]])
    base = nx.barabasi_albert_graph(N, 4, seed=int(rng.integers(1 << 31)))
    for mode in ("neutral", "assort", "disassort"):
        info[mode] = save(mode, lcc(rewire(base, mode, np.random.default_rng([SEED, ["neutral", "assort", "disassort"].index(mode)]))))
    (OUT / "graphs.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
