# Independent review of degree and community structure in graph embeddings

What is the strongest general claim this paper can defend about what an embedding's length and direction encode? Our working hypothesis is that direction carries community information and length reflects degree. Two observations complicate that picture. Length can fall again for high-degree nodes, and changing lengths can change which communities K-means recovers. Examine both explanations and identify what is new relative to Kojaku et al. [Published paper and Eq. (5)](https://arxiv.org/html/2306.13400v2)

## Check out the review copy

On YY's machine, clone the local `research/embedding-geometry` branch into a fresh directory. The clone includes the graph-level results, fitted examples, figures, and manuscript insert.

```sh
review_dir=$(mktemp -d)
git clone --single-branch --branch research/embedding-geometry "$HOME/git/alt_means_sans_k" "$review_dir/alt_means_sans_k"
cd "$review_dir/alt_means_sans_k"
git status --short --branch
```

Start with the [candidate discussion](../paper/current/norms_community_discussion.tex) and the [explainer](why_embedding_norms_peak.html). Treat the [prior analyst's walkthrough](../results/norm_synthesis/sources/walkthrough.html) as a source of claims to check. The two original training tables from revision `a6e6ad3` are included alongside it. Use scratch space for reruns and return the review in chat.

## Questions to examine

1. **Where does a norm peak come from?** Trace the prediction from the positive-context and negative-sampling laws to the optimal SGNS scores, then to a norm under a specified factorization and origin. Compare the imposed neighbor/uniform mixture with genuine walk paths on the same graphs. Check what happens when every node's degree changes across a graph family versus when a single hub gains edges. Determine which results support scaling with network size or community size, and which depend on finite training. Check the completed ordinary-walk calculations against the earlier report. [Saturation study](sgns_saturation_findings.md) · [Numerical audit](../results/norm_synthesis/verified.json)
2. **Does shortening hubs explain sparse community recovery?** Reconstruct the four combinations of direction donor and length donor from the individual graph files. Check them separately for penalized versus plain full-gradient SGNS, native Gensim versus plain SGNS, and native Gensim versus the rank-64 factorization of the published linearized matrix. Verify what each pair shares in its corpus, negative draws or their expectation, initialization, and learning schedule. Recompute the two reciprocal length effects and their paired graph-level intervals. Check unit vectors, centering, the direct hub-halving intervention, and its random-node control. Does a change in K-means recovery establish a training mechanism, or can the decoder alone account for it? [Results and derivation](community_radius_findings.md) · [Graph-level files](../results/community_radius/) · [Reproduction commands](../scripts/community_radius/README.md)
3. **Try to overturn the conclusion.** Independently derive the two-ray K-means example and reproduce one matched-graph swap from saved factors before comparing with the summary. Check whether spectral truncation, localized low-degree nodes, or the choice of origin could change the interpretation. Distinguish the population theorem about community rays from observations about fitted SGNS vectors, and finite-size recovery from an asymptotic detectability threshold. Identify which comparisons were specified before seeing outcomes. [Population theory](../paper/current/main.tex) · [Saved factors](../results/community_radius/bridge/n1024_c5_z1.25_example.npz) · [Primary protocol](community_radius_protocol.md)

Lead the memo with the one sentence you would put in the paper. Give the strongest evidence for it and the strongest counterexample or limitation. For each material discrepancy, cite the exact file, computation, and numerical consequence. End with the single experiment most likely to change your verdict and what outcome would change it.
