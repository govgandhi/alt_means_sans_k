# 03 — Theory of skip-gram / random-walk network embeddings: where degree (and community, role, metric) ends up

Lineage owner: SGNS-on-graphs theory (DeepWalk, LINE, node2vec, NetMF, residual2vec, consistency/asymptotics, identifiability, degree effects).
Review date: 2026-11-14. Word-vector norm/frequency papers (Schakel–Wilson, Arora, Mimno–Thompson, Oyama, Murray et al.) belong to a parallel review and appear here only where a graph paper builds on them.

Conventions used throughout:
- W = centre ("input", gensim `wv`) factor, C = context ("output", gensim `syn1neg`) factor. Score matrix S = W Cᵀ.
- Gauge: for an untied bilinear objective, (W, C) and (W R, C R⁻ᵀ) give the same S for any invertible R (GL(d)). Balanced gauge: WᵀW = CᵀC (leaves only O(d)). Tied: W = C (only O(d)). Every norm/cosine statement below names its gauge, or says that the source does not.
- α = negative-sampling (unigram) exponent, P_n(j) ∝ d_jᵅ (word2vec/gensim/LINE default α = 3/4; NetMF analysis α = 1).
- "Population" = expected graph / graphon limit; "sampled" = one realized graph, exact optimum; "trained" = SGD/Gensim output.
- Claim types: **T** = theorem with proof; **D** = derivation/heuristic (no formal proof, or "observation"); **E** = empirical; **C** = conjecture/interpretation.
- Read depth: **full** = main text plus the theorem/appendix passages cited; **targeted** = abstract plus specific sections cited; **abstract-only**.

---

## A. Search log

All searches run 2026-11-14. OpenAlex via `api.openalex.org/works` (no mailto). arXiv via `export.arxiv.org/api/query`. Web search through the assistant's search tool. Semantic Scholar not used (prior HTTP 429 reports; OpenAlex sufficed for seeds). Raw JSON/XML saved under the scratchpad `litreview/oa_sgns/` directory; PDFs under `litreview/downloads/sgns_graph/<n>/`.

**Operational note.** OpenAlex list/search/filter queries started returning HTTP 429 after the seed-resolution batch (response headers showed a daily credit pool exhausted, reset at 00:00 UTC; the pool is presumably shared with the three parallel reviewers on the same host). Singleton lookups (`/works/doi:…`) stayed free and were used for metadata checks. The forward-citation batch was re-run after the reset (§A.3). Text extraction used `pdftotext`; where it dropped math symbols (radicals, minus signs in exponents) the page was rendered to an image and read directly — this changed two readings (NetMF returns U√Σ, not UΣ; Kojaku et al. 2024 Eq. 9 has exponent +1/2 — see cards).

### A.1 Seed and candidate resolution (OpenAlex `search=`, per-page 3; arXiv `id_list`)

| Tag | Query | Raw hits | Resolved to |
|---|---|---|---|
| seed_mikolov | "Distributed representations of words and phrases and their compositionality" | 67,856 | W2153579005, arXiv 1310.4546 |
| seed_lg | "Neural word embedding as implicit matrix factorization" | 10,392 | W2125031621 (NeurIPS 2014; no DOI) |
| seed_deepwalk | "DeepWalk online learning of social representations" | 6,168 | W2154851992, 10.1145/2623330.2623732 |
| seed_line | "LINE large-scale information network embedding" | 1,118,741 | W1888005072, 10.1145/2736277.2741093 |
| seed_n2v | "node2vec scalable feature learning for networks" | 8,480 | W2962756421, 10.1145/2939672.2939754 |
| seed_netmf | (returned in deepwalk/n2v queries) | — | W4291474301, 10.1145/3159652.3159706; arXiv 1710.02971 |
| seed_hash | "Word embeddings as metric recovery in semantic spaces" | 14,731 | W2510403706, 10.1162/tacl_a_00098 (TACL 4:273–286) |
| seed_r2v | "Residual2Vec debiasing graph embedding with random graphs" | 25 | W3205249126 (arXiv record), arXiv 2110.07654 (NeurIPS 2021) |
| seed_davaus | "Asymptotics of network embeddings learned via subsampling" | 1,188 | W3181738625 (arXiv record); JMLR 24(138):1–120 (2023), arXiv 2107.02363v4 |
| seed_davmw | "Community detection guarantees using embeddings learned by node2vec" | 879 | W4415799256, 10.52202/079017-0022 (NeurIPS 2024), arXiv 2310.17712v3 |
| c_li2015 | "Word embedding revisited explicit matrix factorization perspective" | 2,070 | W2294865516 (IJCAI 2015, pp. 3650–3656) |
| c_landgraf | "word2vec skip-gram with negative sampling is a weighted logistic PCA" | 387 | W2618727614, arXiv 1705.09755 |
| c_zhangtang | "Exact recovery of community structures using DeepWalk and node2vec" | 128 | W4387950539, 10.1109/TPAMI.2023.3327631 (TPAMI 46(2):1065–1078) |
| c_zhangtang2 | "consistency of random-walk based network embedding algorithms" | 29,786 | no direct hit; resolved via arXiv abs page (v1 title) |
| c_barot | "Community detection using low-dimensional network embedding algorithms" | 144,707 | W3212606252, arXiv 2111.05267 |
| c_kojaku24 | "Network community detection via neural embeddings" | 199,100 | W4403965075, 10.1038/s41467-024-52355-w; arXiv 2306.13400v2 |
| c_carrington | "Invariance and identifiability issues for word embeddings" | 2,474 | W2970692083, arXiv 1911.02656 (NeurIPS 2019) |
| c_seshadhri | "The impossibility of low-rank representations for triangle-rich complex networks" | 3,923 | W3010495784, 10.1073/pnas.1911030117; arXiv 2003.12635 |
| c_chanpuriya | "Node embeddings and exact low-rank representations of complex networks" | 26,576 | W3104122171, arXiv 2006.05592 (NeurIPS 2020) |
| c_netsmf | "NetSMF large-scale network embedding as sparse matrix factorization" | 109 | W2914833637, 10.1145/3308558.3313446 |
| c_harker | (long free-text query) | 26 | no hit; resolved via arXiv 2410.20248 (journal_ref: ICML 2024, PMLR 235:17636–17656) |
| c_fairwalk | "Fairwalk towards fair graph embedding" | 187 | W2966133050, 10.24963/ijcai.2019/456 |
| c_verse | "VERSE versatile graph embeddings from similarity measures" | 1,924 | W2788614083, 10.1145/3178876.3186120; also surfaced Huang–Silva–Singh 2021 (W3172698735) |

arXiv `id_list` / `ti:` lookups (counts = arXiv totalResults): 14-id batch (14; four guessed ids resolved to unrelated papers and were discarded: 1905.12726, 1908.10108, 1601.00670, 1105.5379); `ti:"Invariance and identifiability issues for word embeddings"` (1); `ti:"Network community detection via neural embeddings"` (1); `ti:"impossibility of low-rank representations"` (1); `ti:"metric recovery from directed unweighted graphs"` (1); `ti:"Understanding Negative Sampling in Graph Representation Learning"` (1); `ti:"word embeddings as metric recovery"` (0 — TACL paper's arXiv preprint has a different title, found by `au:Hashimoto AND au:Jaakkola` (3): 1509.05808); `ti:"equivalence between positional node embeddings and structural graph representations"` (1); `ti:"metadata-orthogonal"` (1); `ti:"broader picture of random-walk based graph embedding"` (1); `ti:"DeepWalking backwards"` (1); `ti:"Empirical risk minimization and stochastic gradient descent for relational data"` (1); `ti:"Word embedding revisited"` (0); `ti:fairwalk` (0).

### A.2 Keyword sweeps for work that need not cite the seeds

| Database | Query | Raw hits | Screened in |
|---|---|---|---|
| arXiv | `abs:"embedding norm" AND abs:degree AND (abs:graph OR abs:network)` | 1 | 1 (GAE; adjacent, GNN — noted only) |
| arXiv | `abs:norm AND abs:degree AND (abs:node2vec OR abs:DeepWalk OR abs:"skip-gram")` | 1 | 0 |
| arXiv | `(abs:node2vec OR abs:DeepWalk) AND (abs:consistency OR abs:asymptotic OR abs:theorem)` | 31 | 4 (Davison 2022; Davison–Morgan–Ward; Davison–Austern; Avena et al. 2026 — the rest applied/unrelated) |
| arXiv | `abs:"negative sampling" AND abs:degree AND (abs:"network embedding" OR …)` | 3 | 0 (Free-energy SGNS generalization noted, not degree geometry) |
| arXiv | `abs:"degree bias" AND (abs:"random walk" OR abs:node2vec OR abs:DeepWalk)` | 4 | 0 |
| arXiv | `abs:"skip-gram" AND abs:"block model"` | 0 | 0 |
| arXiv | author sweeps: `au:Kojaku AND abs:embedding` (7), `au:Davison_A AND …` (0, author-format miss), `au:Harker_C AND au:Bhaskara` (0, same), `au:Tang_Minh AND (…)` (1) | — | Murray et al. DOI confirmed; no new theory |
| Web | `node2vec embedding norm node degree correlation` | 10 results | 4 (Zhang–Lu–Shai CIKM 2018; Gao et al. 2018; Barros et al. 2021; Liu et al. KDD 2025) |
| Web | `DeepWalk embedding vector length high-degree nodes skip-gram negative sampling analysis` | 10 | 1 (Kutzkov AISTATS 2025) |
| Web | `arxiv 2025 theory node2vec embeddings degree-corrected stochastic block model negative sampling exponent` | 10 | 0 new |
| Web | `"inverted U" OR "non-monotonic" embedding norm node degree graph embedding skip-gram` | 10 | 0 new (re-found Zhang–Lu–Shai) |
| Web | `node embedding "context vectors" versus "center" OR "input" vectors …` | 10 | 0 (blogs/tutorials only) |
| Web | `recommendation embedding norm popularity spectral perspective …` | 10 | 1 adjacent (Lin et al., arXiv 2404.12008; bipartite MF, abstract-only) |
| Web | `"Word embedding revisited…" IJCAI 2015 pdf` | 10 | PDF located |

### A.3 Forward citation (OpenAlex `filter=cites:W…`) — see bottom of this section for results

(Filled in after the OpenAlex credit reset; see §A.3 results table.)

### A.4 Backward (reference lists read in full text)

Reference lists of residual2vec, Davison–Austern, Davison–Morgan–Ward, Zhang–Tang, Harker–Bhaskara, Kojaku 2024 and Huang–Silva–Singh were scanned for foundations. Additions found this way: Veitch et al. 2019 (sampling-as-model; cited by Davison–Austern), Davison 2022 (ℓ2-regularized; cited by Davison–Morgan–Ward), Harker–Bhaskara 2023 (2-block global-minimum analysis; cited by Harker–Bhaskara 2024 — not located/read, UNVERIFIED content), Qin–Rohe 2013 and the spectral lineage (cited by Kojaku 2024; owned by the spectral reviewer), Hashimoto–Sun–Jaakkola 2015 graph metric-recovery papers (cited by Hashimoto 2016), Seshadhri/Chanpuriya (cited by Davison–Austern Remark 18).

### A.5 Implementation checks (primary code, read as data)

- node2vec reference implementation, `aditya-grover/node2vec/src/main.py`: `Word2Vec(walks, size=…, window=…, min_count=0, sg=1, workers=…, iter=…)` then `save_word2vec_format` — i.e., gensim skip-gram with all other gensim defaults; saved vectors are the **centre/input** factor.
- gensim 4.3.3 `word2vec.py` defaults: `alpha=0.025` linearly decayed to `min_alpha=0.0001`, `negative=5`, `ns_exponent=0.75`, `sample=1e-3`, `epochs=5`; `syn1neg` (context) initialised to **zeros** (line 869); `keyedvectors.prep_vectors` initialises centre vectors uniform in [−1/d, 1/d). So the default trained node2vec embedding is (i) untied, (ii) not balanced at initialisation, (iii) subsampled by frequency (high-degree nodes are down-sampled by `sample=1e-3`), (iv) trained with a decaying step size for a fixed small number of epochs.

---

## B. Genealogy

Legend: `→` builds on; `⟂` fork/contradiction; `!` misstatement or internal inconsistency found.

```
Mikolov et al. 2013 (SGNS; U^{3/4} noise chosen empirically; frequent-word subsampling)
 └─ Levy & Goldberg 2014 — unconstrained SGNS optimum = PMI − log k (cells independent, d large); SGNS = weighted MF; notes SGNS factors look "symmetric" vs SVD
     ├─ Li et al. 2015 — SGNS ≡ explicit MF / representation-learning loss (word domain)
     ├─ Hashimoto, Alvarez-Melis & Jaakkola 2016 — random walks on a manifold: −log C_ij − a_i − b_j → ‖x_i−x_j‖²; SGNS/SVD are consistent metric recovery IF norms absorb log-frequency  [! appendix Lemma 7 states the norm condition without log/square, main text with]
     │    └─ (graph versions) Hashimoto–Sun–Jaakkola 2015 AISTATS / NIPS — metric & density recovery from kNN-graph random walks
     ├─ Landgraf & Bellay 2017 — SGNS = weighted logistic PCA; weights n_wc + k n_w P_D(c) (exposure weighting explicit)
     ├─ Carrington, Bharath & Preston 2019 — GL(d) non-identifiability of bilinear embeddings vs cO(d) invariance of cosine; Σ^α choices are arbitrary gauge picks
     └─ (graphs) DeepWalk 2014 (hierarchical softmax) · LINE 2015 (NS with d^{3/4}; degree-weighted 2nd-order KL) · node2vec 2016 (NS; paper assumes tied "symmetry in feature space", code is untied gensim)
          └─ Qiu et al. 2018 NetMF — closed-form DeepWalk/LINE/node2vec targets at α=1; LINE = DeepWalk with T=1; returns U√Σ; footnote: "similar" for α=3/4 (not derived)
               ├─ Qiu et al. 2019 NetSMF (scaling; no geometry)
               ├─ Huang, Silva & Singh 2021 — PMI vs autocovariance: ‖u‖² = PMI_uu ≈ const in degree (heuristic, tied, full-rank); autocovariance norms ∝ degree; Fig. 7 empirical
               ├─ Chanpuriya et al. 2021 (DeepWalking backwards) — degrees recoverable from the (un-logged, T→∞) matrix by a linear solve; low-rank inversion loses edges/triangles
               ├─ Zhang & Tang 2021→2022→TPAMI 2023/24 — truncated eigen-factorization of the elementwise-log matrix; exact recovery in SBM/DCSBM (θ ratio O(1)), α=1 empirical unigram; population M0 = Z Ξ Zᵀ (degree-free)
               ├─ Barot, Bhamidi & Dhara 2021 — window length vs sparsity for almost-exact recovery; node2vec low-backtracking helps; eigenvectors of M (SBM, α=1)
               ├─ Kojaku, Yoon, Constantino & Ahn 2021 (residual2vec) — SGNS ≈ NCE with baseline p0: S_ij = log P(j|i) − log p0(j); γ=1 "negates" degree bias; node2vec γ=0.75 ≡ config-model baseline with degrees d^γ; dcSBM baseline formula (Eq. 11)
               │    └─ Kojaku, Radicchi, Ahn & Fortunato 2024 — linearized node2vec matrix ≈ D^{-1/2}Γφ(Λ)ΓᵀD^{-1/2}; detectability limit = normalized-Laplacian limit (dense regime)  [! Eq. 9 writes D^{+1/2}Γ, inconsistent with its Eq. 7; "u_i ∥ v_i" claimed from symmetry]
               └─ Seshadhri et al. 2020 PNAS — tied/PSD (TDP) low-rank models cannot have many triangles on low-degree nodes
                    ⟂ Chanpuriya et al. 2020 — untied (XYᵀ, LPCA) low-rank models can; bounded-degree graphs have exact embeddings of dim 2c+1

Statistical/asymptotic lineage (graphon; minimizers, not SGD trajectories)
 Veitch, Austern, Zhou, Blei & Orbanz 2019 — subsampling scheme is part of the model (relational ERM)
  └─ Davison & Austern 2023 JMLR — tied embeddings (and Krein products): averaged gram convergence (1/n²)Σ|⟨ω_i,ω_j⟩ − K(λ_i,λ_j)| → 0; K depends on the sampler; node2vec+unigram α kernel has symmetric log-sum degree term W(λ_i,·)W(λ_j,·)^α + W(λ_i,·)^α W(λ_j,·); PSD inner product not Fisher consistent
       ├─ Davison 2022 NeurIPS — ℓ2-penalized: limit = degree-weighted trace (nuclear-type) penalty; random-walk samplers shrink high-degree vertices' ‖ω‖ more; per-node ℓ2 convergence when d = rank
       └─ Davison, Morgan & Ward 2024 NeurIPS — untied (U,V), balanced gauge assumed; per-node averaged ℓ2 convergence to community vectors (up to O(d)); DCSBM only at α=1 with θ bounded; tied ⇒ recovery iff p>q
            ⟂ [ordered vs symmetric negatives] Appendix F (α≠1) imports the symmetric (tied-model) negative-sampling kernel into the untied, ordered loss; the ordered computation (Levy–Goldberg Eq. 6 with p^{α}, or residual2vec Eq. 13 with γ) gives instead a context-only additive (1−α)log θ_j term (rank +1, centre rows block-constant). See card and §D.
 MCNS (Yang et al. 2020 KDD) — optimal score log p_d/(k p_n); asymptotic variance of learned scores ∝ 1/p_d + 1/(k p_n) (finite samples, full-rank); proposes p_n ∝ p_d^{α}, 0<α<1

Optimization/trained-solution lineage (sparse)
 Gao, Zhang, Peng & Parameswaran 2018 (arXiv) — generalization controlled by norms; SGD norms grow each epoch; early stopping keeps them small
 Zhang, Lu & Shai 2018 CIKM — BlogCatalog, constant LR, 50 epochs: high-degree norms larger early, plateau; low-degree norms keep growing and overtake (both input and output vectors)  ← closest prior to a time-dependent norm–degree crossover
 Harker & Bhaskara 2024 ICML — full-softmax DeepWalk, untied, small-init GD, stopped when ‖w‖ reaches εΔ: linearized/spectral regime recovers clusters in symmetric SBM (degree-homogeneous)
 Liu, Seshadri, Eliassi-Rad & Ugander 2025 KDD — NS repulsion ≈ re-centering/dimension regularizer near collapse; small-init GD without negatives collapses
 Kutzkov 2025 AISTATS — positive-pair frequencies highly skewed; smoothing pair frequencies helps low-degree nodes (empirical)

Adjacent empirical (graph-generated contexts, word2vec)
 Murray et al. 2023 PNAS (SI S16) — inverted-U norm vs size for organizations; reproduced on configuration-model, BA and nested networks with random-walk trajectories; absent on regular trees; explanation exposure (rise) + context diversity (fall, via Schakel–Wilson)
 Barros et al. 2021 (arXiv) — DynamicNode2Vec on mobility networks: avg vector norm vs avg degree ρ≈0.33 (weak)
```

---

## C. Paper cards

### C1. Mikolov, Sutskever, Chen, Corrado & Dean (2013). Distributed representations of words and phrases and their compositionality. NeurIPS. arXiv:1310.4546.
- **Objective:** SGNS; untied input/output vectors.
- **Claim type:** E (design choices).
- **Geometric statement:** none. Relevant facts: Sec. 2.2 chooses noise U(w)^{3/4}/Z because it "outperformed significantly" unigram and uniform (empirical); Sec. 2.3 frequent-word subsampling.
- **Read depth:** targeted (Secs. 2.2–2.3).
- **Critique:** the 3/4 exponent is an empirical tuning on text, imported unchanged into LINE/node2vec; subsampling (gensim default `sample=1e-3`) silently changes exposure of high-degree nodes in node2vec runs.

### C2. Levy & Goldberg (2014). Neural word embedding as implicit matrix factorization. NeurIPS. OpenAlex W2125031621 (no DOI).
- **Objective:** SGNS, untied W, C, unigram negatives P_D (footnote: p^{3/4} substitution).
- **Claim type:** D (stationary-point calculation; Sec. 3.1 assumes d large enough that each w·c is a free variable).
- **Statement:** optimum w·c = PMI(w,c) − log k (Eqs. 6–7); with weighted fit when d is limited (Sec. 3.2: loss weight #(w,c) + k#(w)#(c)/|D|). Sec. 4.2 notes the SVD factorization is asymmetric (C orthonormal) while SGNS's learned factors are "more symmetric", motivating W = UΣ^{1/2}, C = VΣ^{1/2} (Eq. 13) — an empirical remark about the gauge SGD reaches.
- **Population/sampled/trained:** sampled corpus statistics; optimum, not trained.
- **Where is frequency?** Only in the score target and weights; nothing about norms.
- **Read depth:** full (Secs. 2–4).
- **Critique:** the "cells independent" assumption is the root of every downstream "the optimum is X" claim; it says nothing about which factor carries what. The "SGNS is more symmetric" remark is the earliest note that trained factors are approximately balanced, never tested on graphs here.

### C3. Li, Xu, Tian, Jiang, Zhong & Chen (2015). Word embedding revisited: a new representation learning and explicit matrix factorization perspective. IJCAI, 3650–3656. OpenAlex W2294865516.
- **Objective:** SGNS rewritten as explicit MF of the co-occurrence matrix under a representation loss (Theorem 1 with Q_{w,c} = k#(w)#(c)/|D|).
- **Claim type:** T (Theorem 1).
- **Geometric statement:** none about norms/factors.
- **Read depth:** targeted (abstract, Sec. 2, Theorem 1 statement). A web search surfaced a later author note clarifying one proof (etali.github.io/papers/EMF-IJCAI2015/note.pdf) — not opened; status of the correction UNVERIFIED.
- **Critique:** word domain; no graph or degree content. Placed only as a fork of the implicit-MF view.

### C4. Perozzi, Al-Rfou & Skiena (2014). DeepWalk. KDD. DOI 10.1145/2623330.2623732. arXiv:1403.6652.
- **Objective:** truncated random walks + skip-gram with **hierarchical softmax** (Sec. 4.2.2), not negative sampling.
- **Claim type:** E.
- **Read depth:** targeted (Sec. 4).
- **Critique:** theory papers that "analyze DeepWalk" (NetMF, Zhang–Tang, Davison) analyze DeepWalk-with-negative-sampling, a variant; residual2vec notes original DeepWalk (hierarchical softmax, an unbiased estimator) corresponds to a uniform (Erdős–Rényi) baseline. Results transfer to the original algorithm only via that argument.

### C5. Tang, Qu, Wang, Zhang, Yan & Mei (2015). LINE. WWW. DOI 10.1145/2736277.2741093. arXiv:1503.03578.
- **Objective:** 1st-order (tied) and 2nd-order (untied vertex/context) proximity; negatives P_n(v) ∝ d_v^{3/4}; 2nd-order objective weights each vertex's KL by prestige λ_i = d_i.
- **Claim type:** E; Sec. 4.3 "Low degree vertices" discusses that low-degree nodes are hard to embed (heuristic fix by neighbor expansion).
- **Read depth:** targeted (Secs. 4.1–4.3).
- **Critique:** degree enters twice (λ_i = d_i weights and d^{3/4} noise); no geometric claim.

### C6. Grover & Leskovec (2016). node2vec. KDD. DOI 10.1145/2939672.2939754. arXiv:1607.00653.
- **Objective:** 2nd-order (p, q) walks + SGNS. The paper states a "Symmetry in feature space" assumption with a single map f (tied), Pr(n_i|f(u)) ∝ exp(f(n_i)·f(u)).
- **Implementation (checked):** reference code calls gensim `Word2Vec(sg=1, …)` with defaults and saves the input (centre) vectors — i.e., **untied**, α = 0.75, frequency subsampling on.
- **Claim type:** E.
- **Read depth:** targeted (Sec. 3.1 + code).
- **Critique:** paper-vs-code discrepancy on tying. Davison & Austern 2023 (Sec. 1.3) analyze the tied version "as in the original node2vec paper" — true of the paper's notation, not of the code everyone runs. Any result proved for tied embeddings (PSD kernel, only positive eigen-directions representable) does not directly describe standard node2vec output.

### C7. Qiu, Dong, Ma, Li, Wang & Tang (2018). Network embedding as matrix factorization (NetMF). WSDM. DOI 10.1145/3159652.3159706. arXiv:1710.02971.
- **Objective:** DeepWalk/LINE/PTE/node2vec with negative sampling; the analysis assumes P_N(j) ∝ d_j (α=1) "because the normalization factor has a closed form"; footnote 2: "A similar result could be achieved" with d_j^{3/4} (not derived).
- **Claim type:** T (Theorems 2.1–2.3: co-occurrence counts converge as walk length L → ∞ on a fixed connected non-bipartite graph; Table 1 closed forms) + D (Sec. 3 spectral filtering heuristics; Theorem 3.5 error bound for the sparse approximation).
- **Statement:** DeepWalk target log(vol(G)/(bT) Σ_{r=1}^T P^r D⁻¹) (Eq. 7 / Table 1); LINE = DeepWalk with T=1 (Corollary 2.4). Algorithm 3 returns **U_d √Σ_d** (radical dropped by pdftotext; confirmed by rendering) — the balanced centre factor.
- **Population/sampled/trained:** sampled graph, exact optimum (L → ∞, d unconstrained); factorization by SVD, not SGD.
- **Where is degree?** In the target the column factor D⁻¹ cancels the stationary degree of the context node at α=1 (this is what later "degree-free at α=1" results exploit). No norm statement.
- **Read depth:** full (Secs. 2–3, Algorithms).
- **Critique:** (i) α=1 is an analytic convenience; the "similar result" footnote for 3/4 is unsupported and, as worked out in §D, the 3/4 case adds a column (context-side) log-degree term rather than being "similar". (ii) Truncation max(M,1) (log of max(M,1)) discards negative PMI — an additional change of target relative to SGNS.

### C8. Hashimoto, Alvarez-Melis & Jaakkola (2016). Word embeddings as metric recovery in semantic spaces. TACL 4:273–286. DOI 10.1162/tacl_a_00098. Preprint arXiv:1509.05808 ("Word, graph and manifold embedding from Markov processes").
- **Objective:** random walk on a latent manifold / kNN graph generates co-occurrences; analyzes GloVe, softmax/word2vec, and SVD-of-PMI as metric recovery.
- **Claim type:** T (Lemma 1 / Corollary 6 via Varadhan's formula on graphs; Theorem 8 softmax consistency; Lemma 7 SVD consistency) + assumption-laden reductions.
- **Statement (core):** there exist normalizers a_i, b_j with −log C_ij − a_i − b_j → ‖x_i − x_j‖² (Lemma 1). Because −‖x_i−x_j‖² = 2x_i·x_j − ‖x_i‖² − ‖x_j‖², the latent metric sits in **pairwise distances**, and the frequency/stationary-density information sits in the **additive normalizers**. For bias-free SGNS, the true embedding is a global optimum only under the *additional assumption* ‖x_i‖²(2/σ²) = log(Σ_j C_ij/√Σ_ij C_ij) (Sec. 5.1) — i.e., squared norm ∝ log frequency (log degree for graph walks). Same for SVD of PMI (σ⁻¹‖x_i‖² = log(C_i/√Σ_j C_j)); centering before SVD removes the need (classical MDS).
- **Population/sampled/trained:** population/large-corpus limit; optimum.
- **Read depth:** full (Secs. 3–5, Appendix Lemma 7 / Theorem 8 statements).
- **Critique:** (i) The norm condition is assumed, not derived: the paper shows when metric recovery and bias-free SGNS coincide, not that trained norms obey it. (ii) **Internal inconsistency:** Appendix Lemma 7 states the condition as ‖x_i‖/σ² = C_i/(Σ_j C_j)^{1/2} (no log, no square), while the main text has the log/squared form; the main text is the algebraically required one. (iii) This is the clearest statement in the lineage that, if a latent geometry exists, a degree/frequency term must be *carried by norms* when the objective has no bias terms — the opposite conclusion to the DCSBM α=1 "degree cancels" results, because the generative model differs (metric kernel vs multiplicative degree kernel). This is a genuine fork, not a contradiction.

### C9. Landgraf & Bellay (2017). word2vec skip-gram with negative sampling is a weighted logistic PCA. arXiv:1705.09755.
- **Claim type:** D (exact rewriting).
- **Statement:** SGNS ≡ logistic PCA with responses x_wc = n_wc/(n_wc + k n_w P_D(c)) and weights n_wc + k n_w P_D(c).
- **Read depth:** full (4 pp.).
- **Critique:** makes the exposure weighting explicit: frequent (high-degree) rows dominate the low-rank fit. This is the weighted-MF route by which degree can re-enter a *rank-limited* optimum even when the unconstrained optimum is degree-free. No norm analysis.

### C10. Carrington, Bharath & Preston (2019). Invariance and identifiability issues for word embeddings. NeurIPS. arXiv:1911.02656.
- **Claim type:** T (Propositions 1–2).
- **Statement:** the training objective f of any bilinear (UV) embedding is invariant to GL(d); cosine-based evaluation g only to cO(d) (Prop. 1); the unidentifiable part is indexed by upper-triangular matrices with positive diagonal (Prop. 2). The Σ^α family (Levy–Goldberg–Dagan, Turney) is a one-parameter subgroup inside this set; α = 1/2 is one way to fix it.
- **Read depth:** full (Secs. 1–4).
- **Critique:** word domain but directly applicable to SGNS on graphs: **raw Euclidean norms and cosines of W are not determined by the objective**; any claim about "the norm of the node2vec embedding" is a claim about the gauge the optimizer happened to reach. Applies to untied models only; tied models leave only O(d), where norms are identifiable.

### C11. Seshadhri, Sharma, Stolman & Goel (2020). The impossibility of low-rank representations for triangle-rich complex networks. PNAS 117(11):5631–5637. DOI 10.1073/pnas.1911030117. arXiv:2003.12635.
- **Claim type:** T (Theorem 1.2) + E.
- **Statement:** for tied truncated-dot-product models A = σ(XXᵀ), many triangles on low-degree vertices force rank ≥ min(1, poly(Δ/c)) n/lg² n. Empirically DeepWalk/node2vec embeddings fail to reproduce low-degree triangle structure.
- **Read depth:** targeted (Theorem 1.2, Fig. 1).
- **Critique:** degree enters as *which vertices* are hard to represent (low-degree, triangle-rich), not via norms. Relies on PSD/tied structure (see C12).

### C12. Chanpuriya, Musco, Sotiropoulos & Tsourakakis (2020). Node embeddings and exact low-rank representations of complex networks. NeurIPS. arXiv:2006.05592.
- **Claim type:** T (Theorems 5–6) + E.
- **Statement:** with untied factors A = σ(XYᵀ) (LPCA), dimension 3 suffices for a sparse triangle-dense graph (Thm 5); bounded max-degree c graphs have exact embeddings of dimension 2c+1 (Thm 6).
- **Read depth:** targeted.
- **Critique:** establishes that the tied/untied (PSD vs indefinite) distinction changes what geometry can carry; complements Davison–Morgan–Ward Cor. 5. Says nothing about norms or SGNS training.

### C13. Huang, Silva & Singh (2021). A broader picture of random-walk based graph embedding. KDD, 685–695. DOI 10.1145/3447548.3467300. arXiv:2110.12344.
- **Objective:** framework {walk process, similarity (PMI vs autocovariance), embedding algorithm (tied symmetric MF U = Q_d√Λ_d, or sampling/SGD)}.
- **Claim type:** T (Thm 2.1, sampling ↔ factorization equivalence for d = Ω(n)); D (Observations 1–3 in Sec. 4); E (Fig. 7).
- **Geometric statement:** for tied full-rank factorization ‖u‖² = R_uu. PMI: ‖u‖² = log(2m[M^τ]_uu/deg(u)) → approximately constant when [M^τ]_uu ≈ deg(u)/m, so "norms for PMI embeddings are not directly related with node degrees"; autocovariance: ‖u‖² = (deg(u)/2m)([M^τ]_uu − deg(u)/2m), roughly ∝ degree. Fig. 7 (BlogCatalog, Airport): degree–norm correlation much stronger for autocovariance than for PMI.
- **Population/sampled/trained:** heuristic population (2-block SBM, near within-community stationarity); empirical on sampled graphs; factorization (and sampling variants).
- **Read depth:** targeted (Secs. 2.3, 4, Fig. 7).
- **Critique:** (i) The PMI "constant norm" relies on [M^τ]_uu ≈ deg(u)/m; on a realized sparse graph at short lag the return probability is degree-dependent (e.g., at τ = 2 it scales like 1/deg(u) times a neighbor average), so PMI_uu and hence ‖u‖² can depend strongly on degree — a sampled-graph effect the heuristic sets aside. (ii) Tied symmetric factorization; not the untied gensim objective. (iii) Single time scale τ, not DeepWalk's window average. Still: the only paper found that explicitly derives a norm–degree relation for a random-walk PMI embedding.

### C14. Zhang & Tang. arXiv:2101.07354 — v1 (2021-01-18) "Consistency of random-walk based network embedding algorithms"; v2 (2022-10-24) "Exact recovery of community structures using DeepWalk and node2vec"; published as "A theoretical analysis of DeepWalk and node2vec for exact recovery of community structures in stochastic blockmodels", IEEE TPAMI 46(2):1065–1078 (online 2023). DOI 10.1109/TPAMI.2023.3327631. (= the user's `zhang2022exact`.)
- **Objective:** untied F, F′ (no F = F′ constraint, Sec. 2.1), empirical unigram negatives (α = 1), p = q = 1 (Remark 1), window offsets t ∈ [t_L, t_U] with t_L ≥ 2 (Remark 5; original node2vec has t_L = 1). Embedding obtained by **matrix factorization**, not SGD: F̂ = leading eigenvectors Û_d of M̃0 (Theorem 4) — orthonormal gauge, eigenvalues not applied.
- **Claim type:** T (Theorems 2–4).
- **Statement:** entrywise concentration of Ŵ^t; ‖M̃0 − M0‖ bounds (Thm 3); 2→∞ eigenvector bounds ⇒ exact recovery by K-means/medians (Thm 4). DCSBM extension (Remark 7; supplement): population M0 = ZΞZᵀ — **degree-free, block-constant** — provided max θ/min θ = O(1).
- **Read depth:** full main text; DCSBM supplement derivation (the passage showing D_P⁻¹ΘZ = ZΘ̃ and M0 = ZΞZᵀ).
- **Critique:** the result is about a spectral surrogate of node2vec at α = 1 with t_L ≥ 2; says nothing about SGD solutions, α = 0.75, or norms (eigenvector rows have norm ~1/√n_k by construction). Bounded θ ratio excludes heavy-tailed degrees — exactly the regime where norm–degree curves are interesting. Bib note: `zhang2022exact` cites v2; the published TPAMI version has a different title and should probably be cited instead.

### C15. Barot, Bhamidi & Dhara (2021). Community detection using low-dimensional network embedding algorithms. arXiv:2111.05267.
- **Objective:** DeepWalk/node2vec co-occurrence (r → ∞), unigram β = 1, symmetrized; top-K eigenvectors of the M-matrix.
- **Claim type:** T (Theorems 3.1, 3.3, path-counting propositions).
- **Statement:** window length needed for almost-exact recovery as a function of sparsity; node2vec with low backtracking succeeds on sparser graphs than DeepWalk; evidence of failure at low sparsity.
- **Read depth:** targeted (abstract, Sec. 2–3 statements).
- **Critique:** SBM (no degree correction in the main theorems as read); eigenvector gauge; no norms.

### C16. Kojaku, Yoon, Constantino & Ahn (2021). Residual2Vec: debiasing graph embedding with random graphs. NeurIPS. arXiv:2110.07654.
- **Objective:** SGNS viewed via NCE: SGNS is an asymptotically unbiased estimator of P(j|i) = p0(j)exp(u_iᵀv_j)/Z′_i (Eq. 9); residual2vec replaces p0 with a null-model baseline P0(j|i) (Eq. 10); dcSBM baseline P0(j|i) = (d_j/D_{g_j}) (1/T)Σ_t (P_SBM^t)_{g_i g_j} (Eq. 11, Table 1); factorizes R_ij = ln P_d(j|i) − ln P0(j|i) (Eq. 13) by truncated SVD with u = σ^{1/2}φ_left, v = σ^{1/2}φ_right (balanced gauge).
- **Claim type:** D (the NCE-equivalence argument is informal; the K = N exact fit with row constants c_i set to 1 is a choice) + E.
- **Statement about degree:** with γ = 1 the baseline equals the walk's node frequency (∝ degree) and "negates the bias due to degree"; node2vec's γ = 0.75 corresponds to a configuration-model baseline with degrees d^γ and "does not exactly fit" the degree bias.
- **Where is the bias, geometrically?** Measured only through the dependence of **cosine similarity** on endpoint degree (regression R², Fig. 4D) and through downstream tasks — i.e., at the angle/inner-product level. No norm analysis; no centre-vs-context analysis.
- **Read depth:** full main text (Secs. 2–4), Table 1, Supplementary derivation headings.
- **Critique:** (i) The row constant c_i (Eq. 12–13) is a per-row gauge of the softmax that SGNS itself does not have (SGNS fixes it, Levy–Goldberg) — harmless for debiasing but means R is not literally the SGNS optimum. (ii) By Eq. 13, with p0 ∝ d^γ and a DCSBM walk, R_ij = block term + (1−γ)ln θ_j: the residual degree term is a **column (context-side) additive term**. This is the ordered answer and conflicts with the symmetric kernel used by Davison–Morgan–Ward App. F (C22). The paper does not state this consequence. (iii) Attributes the α = 0.5 SVD split to [30, 32] (Levy–Goldberg–Dagan; NetMF) — consistent with NetMF's U√Σ.

### C17. Kojaku, Radicchi, Ahn & Fortunato (2024). Network community detection via neural embeddings. Nat. Commun. 15:9446. DOI 10.1038/s41467-024-52355-w. arXiv:2306.13400v2.
- **Objective:** node2vec with negative sampling at α = 1 (P0 ∝ walk frequency; SI Sec. 3), linearized: R ≈ R̂ = (2m/T)Σ_τ (D⁻¹A)^τ D⁻¹ − 1 (Eqs. 4–5) for large window T.
- **Claim type:** D (Taylor linearization + citation of known detectability limits) + E.
- **Statement:** R̂ = D^{-1/2} Γ φ(Λ) Γᵀ D^{-1/2} (Eq. 7) with φ the window kernel (Eq. 8; φ ≤ 0 for 1 < λ ≤ 2, Fig. 4) ⇒ node2vec's detectability limit = normalized-Laplacian spectral limit (dense regime); sims on sparse PPM and LFR.
- **Geometric details checked:** Eq. 9 writes "U := D^{1/2}Γ" in both arXiv v2 and the published PDF (rendered); Eq. 7 implies D^{−1/2}Γ. Also Methods state "u_i and v_i … are parallel to each other because R^{n2v} is symmetric".
- **Read depth:** full Methods (Secs. 4.1–4.2), limitations paragraph.
- **Critique:** (i) **Eq. 9 exponent sign is inconsistent with Eq. 7.** It matters for norms: rows of D^{−1/2}Γ are block-constant on an expected DCSBM (Γ_i ∝ √d_i × block vector), i.e., degree-free; rows of D^{+1/2}Γ would scale like d_i. (ii) Eq. 7 is a congruence, not an eigendecomposition: D^{−1/2}Γ is not orthogonal, so "eigenvectors U of R̂" is imprecise; the top-K truncation of R̂ need not equal keeping the top-K φ(λ) in that basis. (iii) "u ∥ v because R is symmetric" holds only in a chosen gauge and only on the positive part of the spectrum; with φ < 0 eigen-directions (which Fig. 4 shows exist), a symmetric factorization has v = u·sign(φ) on those coordinates, and SGD solutions (untied, zero-initialized context) need not be parallel at all. (iv) Large-T linearization and large average degree; not a statement about α = 0.75 or about trained norms.

### C18. Veitch, Austern, Zhou, Blei & Orbanz (2019). Empirical risk minimization and stochastic gradient descent for relational data. AISTATS. arXiv:1806.10701.
- **Claim type:** T (basic properties) + E. **Statement:** the subsampling scheme defines the population risk; SGD gradients are unbiased for that risk.
- **Read depth:** abstract + intro.
- **Critique:** foundation for "the sampler is part of the model" — the reason exposure/negative-sampling choices change the target, not just the optimizer.

### C19. Davison & Austern (2023). Asymptotics of network embeddings learned via subsampling. JMLR 24(138):1–120. arXiv:2107.02363v4.
- **Objective:** **tied** embeddings ω_u (B(ω,ω′) = ⟨ω,ω′⟩, or Krein ⟨ω, diag(I,−I) ω′⟩); exchangeable (graphon) graphs, sparsified; samplers: uniform vertex, random walk + unigram α (Algorithm 4).
- **Claim type:** T (Theorems 7, 10, 12, 14–16, 19; Props. 20, 23–29).
- **Statement:** any sequence of minimizers satisfies (1/n²)Σ_{ij}|⟨ω̂_i,ω̂_j⟩ − K(λ_i,λ_j)| → 0 (Eq. 5) with K determined by the sampler and loss. For node2vec + unigram α (Thm 16 / Prop. 26):
  K*(λ_i,λ_j) = log{2W(λ_i,λ_j)E_W(α)(1+k⁻¹)⁻¹ / [l(1−ρ_nW)(W(λ_i,·)W(λ_j,·)^α + W(λ_i,·)^α W(λ_j,·))]}.
  For a multiplicative degree kernel W = θ_iθ_jB this is log B − log(θ_j^{α−1}+θ_i^{α−1}) + const: degree-free at α = 1, a symmetric log-sum degree term otherwise. Thm 3 / Prop. 20: the PSD inner product is not Fisher consistent (e.g., SBM with p < q collapses); Krein products fix it. Sec. 4.1: walk length mainly reduces gradient variance.
- **Population/sampled/trained:** sampled graph, minimizers over a box [−A, A]^d; experiments use constant-step SGD (40 "epochs").
- **Read depth:** full for Secs. 1–4 statements; proofs not checked.
- **Critique:** (i) Averaged L1 gram convergence controls neither the diagonal (norms) nor individual embeddings (Davison–Morgan–Ward say the same). (ii) Tied model; the paper's claim to cover node2vec "as in the original node2vec paper" (Sec. 1.3) matches the paper's notation, not the code (C6). (iii) The symmetric log-sum kernel is correct *for the tied model*, where (i,j) and (j,i) feed the same score.

### C20. Davison (2022). Asymptotics of ℓ2 regularized network embeddings. NeurIPS 35:24960–24974. arXiv:2201.01689v3.
- **Objective:** tied embeddings + ξ_n Σ_i (sampling-weighted) ‖ω_i‖² penalty.
- **Claim type:** T (Theorems 1–6; Lemmas 1–3 give sampler-specific weights).
- **Statement:** the population problem is I_n[K] + ξ_n ∫ K(l,l) g̃_n(l) dl — a weighted trace / nuclear-norm-type penalty (Eqs. 12–13; Thm 2 unique minimizer; Thm 3 per-node (1/n)Σ‖ω̂_i − Qφ(λ_i)‖² → 0 when d = rank). For random-walk samplers g̃_n(λ) grows with the degree function W(λ,·) (Lemma 3), and the text after Lemma 3 reads this as "shrinkage … greater for vertices with larger degrees", forcing ‖η(λ)‖² closer to zero.
- **Read depth:** targeted (Secs. 2–3.2, Theorems 1–3, 6).
- **Critique:** the only theorem-backed mechanism in this lineage that couples **degree to norm** directly — but only under an explicit per-occurrence ℓ2 penalty, which standard node2vec/gensim does not use. It is a candidate "falling branch" mechanism for regularized variants (e.g., Zhang–Lu–Shai's fix, C30) and a confound to rule out, not an explanation of default node2vec. Tied model; nobody has evaluated Thm 3's φ(λ) on a DCSBM to get a norm–θ curve.

### C21. Yang, Ding, Zhou, Yang, Zhou & Tang (2020). Understanding negative sampling in graph representation learning (MCNS). KDD, 1666–1676. DOI 10.1145/3394486.3403218. arXiv:2005.09863.
- **Claim type:** T (Theorem 1: optimum uᵀv = −log(k p_n(u|v)/p_d(u|v)); Theorem 2: √T(θ_T − θ*) asymptotically normal with covariance diag(m)⁻¹ − (1+1/k)11ᵀ, m_u = k p_d p_n/(p_d + k p_n)).
- **Statement:** score error variance scales like 1/p_d + 1/(k p_n): rare positive pairs and rarely negative-sampled nodes are estimated noisily; proposes p_n ∝ p_d^α (0 < α < 1) as a trade-off.
- **Read depth:** targeted (Sec. 3).
- **Critique:** a finite-*sample* (not finite-*optimization*) result with full-rank, per-node independent scores; no factor or norm content. Relevant to Q2/Q6 as the only formal "why sub-linear exponents" argument in graphs; the 0.75 default is still not derived.

### C22. Davison, Morgan & Ward (2024). Community detection guarantees using embeddings learned by node2vec. NeurIPS. DOI 10.52202/079017-0022. arXiv:2310.17712v3.
- **Objective:** **untied** U (centre), V (context), loss L_n(U,V) (Eq. 12) from node2vec Eq. 11 (centre v_j, context v_i, negatives drawn to replace the context); unigram α. Scenarios (Sec. 3): (i) DeepWalk, SBM, ρ_n ≫ log n/n; (ii) node2vec, SBM, ρ_n = n^{−α′}; (iii) DeepWalk with **α = 1**, DCSBM, θ ∈ [C⁻¹, C].
- **Claim type:** T (Theorems 2–4, Cor. 5; Lemma S9) + E + informal Appendix F.
- **Statement:** Thm 2: minimizers in an ℓ∞/ℓ2,∞ box satisfy (1/n²)Σ(⟨u_i,v_j⟩ − M*_{c(i)c(j)})² → 0. Thm 3 (assuming **balanced** UᵀU = VᵀV and d = rank M*): (1/n)Σ‖u_i − ũ_{c(i)}Q‖² → 0 — centre embeddings concentrate on community vectors; at α = 1 in the DCSBM the limit carries **no degree** (Lemma S9: M* = Π M̃ Πᵀ). Cor. 5: tied U = V recovers communities iff p̃ > q̃. Experiments: α ∈ {−1, 0, 0.25, 0.5, 0.75, 1} give similar k-means accuracy on a DCSBM with θ = |Z|+1−(2π)^{−1/2}, Z ~ N(0, 0.25) (mild heterogeneity); p, q matter little at large n.
- **Gauge:** explicit — balanced via regularization or balanced initialization ("remain balanced during the gradient descent", citing Ma et al. 2021).
- **Read depth:** full main text; Appendix Lemma S9, Theorem S3 (sampling formulas), Appendix F.
- **Critique:**
  1. **Possible misapplication at α ≠ 1.** Theorem S3 (Eq. S9) takes f_N(λ_i,λ_j) ∝ W(λ_i,·)W(λ_j,·)^α + W(λ_i,·)^α W(λ_j,·) — symmetric in (i, j) — from Davison–Austern Prop. 26, which was derived for *tied* embeddings. In the untied loss of their own Eq. 11–12, the ordered negative pair (centre i, context j) has probability ∝ (centre frequency of i) × d_j^α ∝ θ_iθ_j^α; the reverse orientation updates a different score ⟨u_j, v_i⟩. The symmetric kernel therefore appears inconsistent with the stated untied loss whenever α ≠ 1 (it coincides at α = 1 and for constant θ). Consequences: (a) Eq. S49–S50/S209 and the Appendix F "rank obstruction" (entrywise log of θ_i^{α−1}P̃^{α−1} + θ_j^{α−1}P̃^{α−1}) describe the tied/symmetrized problem; (b) for the ordered problem, M*_ij = log F_{c(i)c(j)} + (1−α)log θ_j + const, which has rank ≤ κ + 1 and column space inside span(Π), so the centre rows stay block-constant (degree-free in any gauge for an exact minimal factorization) and degree goes to the context factor. Main theorems (α = 1) are unaffected. I have not checked the authors' code; this is an inference from the displayed equations and should be confirmed (e.g., by computing the ordered sampling probabilities on a small DCSBM).
  2. Balanced-gauge assumption vs practice: gensim initializes context vectors at zero and centre vectors uniformly (§A.5), so the default run starts unbalanced; discrete SGD with sampled negatives does not exactly conserve UᵀU − VᵀV. Thm 3's per-node statement thus does not directly describe default node2vec output.
  3. The empirical α sweep tests clustering accuracy, not geometry, under mild θ heterogeneity; it cannot distinguish "degree in norms but not directions" from "no degree".

### C23. Harker & Bhaskara (2024). Convergence guarantees for the DeepWalk embedding on block models. ICML, PMLR 235:17636–17656. arXiv:2410.20248.
- **Objective:** full-softmax DeepWalk on the expected-ish co-occurrence matrix C (Eq. 2), **untied** X, Y ("to remain faithful to the original formulation"; footnote notes some implementations tie them), full-batch GD (Algorithm 1), init ‖w(0)‖ = ε, **stopped once ‖w‖ ≥ εΔ**.
- **Claim type:** T (Theorems 3.8, 3.10, 3.11; Lemmas 3.4–3.6).
- **Statement:** in the small-norm regime the softmax Q ≈ J/n, the update is a linearized (power-iteration-like) map; within-cluster spread is bounded and between-cluster separation grows, even for d = 1; Lemma 3.6 bounds the iteration count by ~log(n/Δ)/η.
- **Population/sampled/trained:** trained (GD) — early-time regime only; symmetric SBM (homogeneous degrees); assumes closeness of empirical and expected co-occurrences (Assumption 3.2).
- **Read depth:** targeted (Secs. 1–3 statements, Algorithm 1).
- **Critique:** the one convergence-of-training result on network-generated contexts, but by design it never leaves the small-norm linear regime, uses softmax (not NS), and has no degree heterogeneity — so it is silent on norm–degree. It does establish the template "early GD ≈ spectral method on a degree-normalized matrix", which predicts that early-time norms track the leading-eigenvector loadings.

### C24. Gao, Zhang, Peng & Parameswaran (2018). The importance of norm regularization in linear graph embedding. arXiv:1802.03560 (venue not established).
- **Claim type:** T (Theorem 1: generalization bound in terms of Σ‖x‖² and ‖A_σ‖₂, independent of d) + E.
- **Statement:** SGD-trained norms grow every epoch with diminishing rate (Fig. 1); vanishing gradients (Fig. 2); early stopping implicitly limits norms; norms read as "confidence".
- **Read depth:** targeted.
- **Critique:** establishes that trained graph-embedding norms are a function of training time, not an optimum property; no per-degree analysis.

### C25. Zhang, Lu & Shai (2018). Improve network embeddings with regularization. CIKM, 1643–1646. DOI 10.1145/3269206.3269320.
- **Objective:** LINE, DeepWalk, node2vec (SGNS), constant LR 0.025 (decay disabled "for better observation"), up to 50 iterations; then proposes ℓ2 regularization on input and output vectors.
- **Claim type:** E.
- **Statement:** on BlogCatalog, classification F1 peaks after ~5 iterations then declines (Fig. 1). Fig. 2 (input "embeddings" and output vectors; 4 degree bins, 25 nodes each): high-degree nodes have larger norms in the first iterations; their norms plateau; low-degree norms keep growing and **overtake** them ("cross-point"), after which performance degrades. From the rendered figure (my reading): at 50 iterations DeepWalk/node2vec norms are monotone *decreasing* in degree for both factors (output vectors larger, ~38 vs ~25 for degree ≤ 4); LINE at 50 iterations is non-monotone (2²–2⁴ bin highest, top bin lowest).
- **Read depth:** full (4 pp.) + figure inspection.
- **Critique:** the closest prior observation of a **training-time-dependent sign change** of the norm–degree relation, in both W and C, for standard SGNS graph embeddings. Weaknesses: one dataset for the norm figure, 25 nodes per bin, 4 bins (cannot resolve a peak location), constant LR (not gensim's decay), no seeds/variance shown, no theory. Directly relevant to "rising branch = exposure, falling branch = long-run target".

### C26. Murray, Yoon, Kojaku, Costas, Jung, Milojević & Ahn (2023). Unsupervised embedding of trajectories captures the latent structure of scientific migration. PNAS 120(52):e2305414120. DOI 10.1073/pnas.2305414120. arXiv:2012.02785v3. (Word-vector lineage owns it; graph parts only.)
- **Claim type:** E + C (mechanism).
- **Statement (SI S16):** concave (inverted-U) norm vs organization size; reproduced with word2vec on random-walk trajectories from a configuration model (size = degree), a BA network and a perfectly nested network, not on a regular tree; uniform walker starts flatten the rising branch. Explanation: rising = update frequency (exposure), falling = context diversity (citing Schakel–Wilson).
- **Read depth:** targeted (SI S16).
- **Critique:** the only graph-generated-context report of an inverted-U found in this lineage; mechanism is qualitative. SI text uses "Fig. S32a/b" for two different experiments (walker-start manipulation and network models) — figure labels should be checked against the figures. No factor/gauge stated (gensim default ⇒ centre vectors, untied).

### C27. Kutzkov (2025). Learning graph node embeddings by smooth pair sampling. AISTATS. arXiv:2501.12884.
- **Claim type:** E (+ regularization proposal). **Statement:** skip-gram pair frequencies on walks are highly skewed; sampling pairs by smoothed frequency improves low-degree-node representations.
- **Read depth:** targeted (abstract, Sec. 2, Appendix D summary).
- **Critique:** manipulates exposure directly (positive-pair frequency) — an intervention of the kind needed to separate exposure from target, but no geometry measured.

### C28. Liu, Seshadri, Eliassi-Rad & Ugander (2025). Bypassing skip-gram negative sampling: dimension regularization. KDD. arXiv:2405.00172v2.
- **Objective:** tied X; P_SG (attraction) + N_SG (repulsion).
- **Claim type:** T (Props. 3.2–3.4; informal limits).
- **Statement:** without negatives, small-init small-LR GD collapses (constriction grows, via implicit nuclear-norm bias of matrix completion); near collapse, SGNS repulsion ≈ a re-centering/dimension regularizer; with degree^α negatives the repulsion on node i is ∝ degree^α.
- **Read depth:** targeted (Sec. 3).
- **Critique:** dynamics-flavoured but tied and asymptotic; no norm–degree prediction. Offers a lens (repulsion strength ∝ d^α) for why α changes radial dynamics.

### C29. Srinivasan & Ribeiro (2020). On the equivalence between positional node embeddings and structural graph representations. ICLR. arXiv:1910.00452.
- **Claim type:** T (Theorem 2; Corollaries 1–5).
- **Statement:** node embeddings (as random variables from permutation-equivariant procedures incl. MF) relate to structural representations as samples to a distribution; any task solvable by one is solvable by the other.
- **Read depth:** targeted (Secs. 3–4 statements).
- **Critique:** implies structural quantities (degree, role) are recoverable only through gauge-invariant functions (e.g., norms under O(d) for tied models, scores for untied); says nothing about which function. Context for "structural role" in the core question.

### C30. Chanpuriya, Musco, Sotiropoulos & Tsourakakis (2021). DeepWalking backwards: from embeddings back to graphs. ICML. arXiv:2102.08532.
- **Claim type:** T (Theorem 1 limiting invertibility; App. A.1) + E.
- **Statement:** from the T → ∞ (un-logged) PMI matrix and vol(G), degrees are recovered exactly by solving (M∞ − J)x = −1 (App. A.1); low-rank embeddings can be inverted to graphs that keep communities but lose edges/triangles.
- **Read depth:** targeted.
- **Critique:** degree is *information-theoretically present* in the full matrix (as a linear-system solution, i.e., distributed), not localized in a geometric feature. Variant of DeepWalk (NetMF-type), not trained SGNS.

### C31. Rahman, Surma, Backes & Zhang (2019). Fairwalk. IJCAI, 3289–3295. DOI 10.24963/ijcai.2019/456.
- **Claim type:** E. Re-weights walk transitions by a sensitive attribute group. No degree geometry (the PDF contains no degree-specific analysis).
- **Read depth:** targeted.

### C32. Palowitch & Perozzi (2020). MONET: debiasing graph embeddings via the metadata-orthogonal training unit. arXiv:1909.11793.
- **Claim type:** T (Theorems 1–2: linear leakage bounds; zero linear metadata correlation by orthogonal projection) + E.
- **Statement:** bias modelled as a *linear subspace* aligned with metadata; training on its orthogonal complement removes linear leakage. Does not treat degree.
- **Read depth:** targeted. **Critique:** the only debiasing method found that commits to a geometric location for a bias (a subspace), but for metadata, not degree.

### C33. Hashimoto, Sun & Jaakkola (2015). Metric recovery from directed unweighted graphs (AISTATS; arXiv:1411.5720) and From random walks to distances on unweighted graphs (NIPS; arXiv:1511.00573).
- **Claim type:** T. **Statement:** from kNN-type graphs, the underlying metric and density are consistently recoverable from random-walk statistics when degree ≥ ω(n^{2/(2+d)} log(n)^{d/(d+2)}) (1411.5720 abstract).
- **Read depth:** abstract-only. **Critique:** graph foundation of C8; density ↔ degree is the analogue of frequency.

### C34. Qiu et al. (2019). NetSMF. WWW. DOI 10.1145/3308558.3313446. Tsitsulin et al. (2018). VERSE. WWW. DOI 10.1145/3178876.3186120. Çelikkanat & Malliaros (2020). Exponential family graph embeddings. AAAI. arXiv:1911.09007. Zhu, Swami & Segarra (2021/22). Free energy node embedding via generalized SGNS. arXiv:2105.09182.
- **Claim type:** E/algorithmic. **Read depth:** abstract-only. No geometric degree content found; listed for completeness of the factorization lineage.

### C35. Barros et al. (2021). Understanding mobility in networks: a node embedding approach. arXiv:2111.06161.
- **Claim type:** E. **Statement:** DynamicNode2Vec on vehicular mobility networks; average vector norm correlates weakly (≈0.33) with average degree, more with betweenness. **Read depth:** targeted (Sec. 4.2, Table 2).
- **Critique:** applied; norm interpreted as importance; gauge unspecified.

### C36. Avena, Bet, Schroeder & Stegehuis (2026). node2vec or triangle-biased random walks: stationarity, regularity & recurrence. arXiv:2604.13681.
- **Claim type:** T (per abstract). **Statement:** lifts the node2vec walk to directed-edge and directed-wedge state spaces to study its stationary behaviour on arbitrary graphs.
- **Read depth:** abstract-only. **Critique:** relevant to the "p/q ≠ 1 norms should track the biased stationary measure" idea: the node2vec stationary node measure is not ∝ degree in general, so α = 1 degree cancellation (which uses π ∝ d) need not hold for p, q ≠ 1.

### C37. Adjacent, outside lineage (noted, not used for conclusions)
- Karkada, Simon, Bahri & DeWeese (2025). Closed-form training dynamics reveal learned features and linear structure in word2vec-like models. NeurIPS. arXiv:2502.09863 (abstract verified here; quartic approximation, gradient flow from small init, rank-incremental learning). Word domain; the earlier novelty review notes tied factors and symmetric reweighting. Owned by the word-vector reviewer.
- Lin et al. How do recommendation models amplify popularity bias? An analysis from the spectral perspective. arXiv:2404.12008 — top singular vector of predicted scores aligns with item popularity in MF/LightGCN (abstract-only; bipartite graphs, BPR-type losses).
- Liu et al. (2025). Norm augmented graph autoencoders for link prediction. ICASSP. arXiv:2502.05868 — GAE embeddings' norms vary with degree (abstract-only; GNN).

---

## D. Current understanding

### D.1 Established (with conditions)

1. **The SGNS optimum constrains scores, not factors.** With independent cells (d large), the optimum is w_i·c_j = log[P(i,j)/(P(i)·P_n(j))] − log k for the ordered pair counts (Levy–Goldberg Eqs. 6–7; NetMF Thm 2.3/Table 1 for graphs at α = 1; MCNS Thm 1). Norms and cosines of W are not determined by the objective in untied models: the solution set is GL(d)-invariant, cosine is only cO(d)-invariant (Carrington et al. Props. 1–2). Conditions: untied, unconstrained ranks; any norm statement needs a gauge (balanced, eigen, tied).
2. **At α = 1 on an expected DCSBM, degree cancels from the optimum.** The population score matrix is block-constant: Zhang–Tang (DCSBM supplement, M0 = ZΞZᵀ, θ ratio O(1), t_L ≥ 2, spectral surrogate); Davison–Morgan–Ward Lemma S9 (minimizers, θ ∈ [C⁻¹, C], DeepWalk); residual2vec Eq. 9–13 (heuristic). Consequently any minimal exact factorization has block-constant rows in both factors, in every gauge (col(W) = col(S) ⊆ span(Π)); under the balanced gauge the centre embeddings converge on average to community vectors (DMW Thm 3). Degree is then in **neither norm nor direction** of the population optimum. Conditions: α = 1, stationary walk start, bounded θ, exact rank, minimizers (not SGD), multiplicative degree kernel.
3. **The ordered optimum at α ≠ 1 has a context-side additive log-degree term** — derivable directly from Levy–Goldberg Eq. 6 with P_n ∝ d^α, and implied by residual2vec Eq. 13 with p0 ∝ d^γ: S_ij = log F_{c(i)c(j)} + (1−α)log θ_j + const (rank ≤ κ+1; centre rows block-constant; context rows carry log θ_j). This is an elementary consequence, not a stated theorem in any paper found; it is the user's draft corollary. The tied/symmetrized treatment gives instead a symmetric log-sum kernel (Davison–Austern Thm 16, correct for tied embeddings).
4. **Tied vs untied is not cosmetic.** Tied (PSD) models represent only the positive part of the target and lose Fisher consistency (Davison–Austern Thm 3, Prop. 20; DMW Cor. 5: recovery iff p > q; Seshadhri Thm 1.2 vs Chanpuriya Thm 5–6). In tied models norms are identifiable (‖ω_i‖² = K_ii), in untied ones they are not.
5. **The sampler is part of the model.** The population target depends on the walk and the negative distribution (Veitch et al.; Davison–Austern Thms 1–2 give different K for different samplers).
6. **With an explicit per-occurrence ℓ2 penalty, high-degree nodes are shrunk more** (Davison 2022, Thms 1–3 with Lemma 3's g̃_n(λ) increasing in degree; tied; minimizers).
7. **In the metric-recovery model, frequency/degree must sit in the norms for bias-free SGNS to recover the metric** (Hashimoto et al. 2016 Sec. 5.1 — as an assumption under which the true embedding is optimal). Different generative model from (2); a fork, not a contradiction.
8. **Trained norms are time-dependent.** Average SGD norms grow each epoch (Gao et al. Fig. 1); the norm–degree ordering reverses during training for LINE/DeepWalk/node2vec on BlogCatalog in both input and output factors (Zhang–Lu–Shai Fig. 2, constant LR). Early small-norm GD ≈ a spectral/linearized method (Harker–Bhaskara, softmax, SBM). These are E (and one T for the early regime), each with narrow coverage.

### D.2 Contested or inconsistent

1. **Where degree goes at α ≠ 1 (untied).** Davison–Morgan–Ward App. F (symmetric kernel, rank obstruction, degree in both factors) vs the ordered computation / residual2vec Eq. 13 (context-only additive term, rank +1). The difference traces to Theorem S3's use of a tied-model negative-sampling function in an untied loss. Needs a direct check.
2. **"u ∥ v" and the D^{±1/2} factor in Kojaku et al. 2024.** Eq. 9 (D^{1/2}Γ) contradicts Eq. 7 (D^{−1/2}Γ); "parallel because symmetric" ignores gauge and negative φ. The sign choice flips the predicted norm–degree relation (degree-free vs ∝ d_i).
3. **"PMI norms are unrelated to degree"** (Huang–Silva–Singh Obs. 3) vs the realized-graph return-probability dependence of PMI_uu at short lags, and vs Zhang–Lu–Shai's strong degree dependence of trained norms. The heuristic is population-level and tied; the empirical evidence is on trained, untied SGNS.
4. **Whether α matters.** DMW's experiments find α ∈ [−1, 1] barely affects clustering on a mildly heterogeneous DCSBM; residual2vec reports γ = 1 (with MF) beats node2vec's 0.75 (with SGD) on link prediction — but confounds exponent with optimizer. MCNS argues sub-linear exponents trade bias against variance. No study isolates α's effect on geometry.
5. **NetMF's "similar result" for d^{3/4}** (footnote 2) — not derived; the ordered calculation shows a qualitatively different (degree-dependent) target.

### D.3 Unknown

1. Any theorem for SGNS **trained** by SGD with negative sampling beyond the small-norm regime, for degree-heterogeneous graphs.
2. Whether trained W and C approach the balanced gauge, and how their norms split degree between them (no graph study measures W vs C norms against degree except Zhang–Lu–Shai's four bins).
3. The norm–degree curve of the balanced (or any) optimum on a **sampled sparse** DCSBM, where neighborhoods are realized (not averaged) and context KL is nonzero even in one block.
4. The rank-limited, exposure-weighted optimum (Landgraf–Bellay weighting) on heterogeneous graphs: does weighting reinsert degree into W at d < rank?
5. Effects of gensim defaults (frequency subsampling `sample=1e-3`, zero-initialized context, linear LR decay, 5 epochs) on degree geometry — none analyzed in graph papers.
6. Whether degree leaks into **directions** (anisotropy, a "degree direction") rather than norms — no graph paper measures this for SGNS; MONET assumes linear subspaces for metadata only.
7. For p, q ≠ 1, the stationary node measure is not ∝ degree (Avena et al. 2026, abstract), so α = 1 cancellation is not guaranteed; no paper computes the resulting geometry.

---

## E. Gaps this lineage cannot currently answer (and why)

1. **Optimum vs trained solution.** All consistency theorems (Zhang–Tang, Barot, Davison–Austern, Davison 2022, DMW) are about global minimizers or spectral surrogates; the single dynamics result (Harker–Bhaskara) stops at small norms. Why: non-convexity; analyses avoid the nonlinear regime where norms grow.
2. **Gauge reached by SGD.** Results either assume balance (DMW), fix eigenvectors (Zhang–Tang, Barot), or tie factors (Davison–Austern, Huang). Why: the gauge is not identified by the loss; only the optimizer selects it, and default initialization is unbalanced.
3. **Heavy-tailed degrees.** Every DCSBM theorem bounds θ_max/θ_min. Why: entrywise concentration arguments break for small-degree nodes; yet norm–degree curves are defined over orders of magnitude of degree.
4. **α = 0.75 for untied models.** Only informal treatment (DMW App. F, symmetric — possibly the wrong kernel). Why: α = 1 makes the stationary distribution cancel; analysts chose it for tractability (NetMF states this explicitly).
5. **Norms as a statistic.** Averaged gram convergence (L1/L2 over n² pairs) does not control diagonals or individual norms; only DMW Thm 3 and Davison 2022 Thm 3 give per-node (averaged) control, under d = rank. Why: norm questions were never the target; community recovery was.
6. **Directions vs norms.** No graph SGNS paper decomposes degree dependence into radial and angular parts with a stated gauge. Why: downstream tasks (clustering, link prediction) are evaluated with cosine/k-means, which sidestep the question.
7. **Debiasing geometry.** residual2vec measures bias via cosine–degree regression; Fairwalk/MONET address attributes. Why: debiasing is evaluated by task performance, not by locating the bias.

---

## F. Answers to the project-adjacent checks

**1. Has anyone derived or measured how degree appears in SGNS/DeepWalk/node2vec norms vs directions?**
- Population (expected graph, DCSBM): **PARTIAL.** Degree-freeness of the α = 1 score matrix (hence of any minimal exact factorization, norms and directions alike) is established (Zhang–Tang TPAMI 2023, DCSBM supplement; DMW 2024 Lemma S9/Thm 3, balanced gauge; residual2vec 2021 heuristic). No paper states the α ≠ 1 untied (ordered) factor-level result; DMW App. F treats a symmetric kernel informally. Huang–Silva–Singh 2021 (Obs. 3) heuristically derive tied PMI norms ≈ degree-independent. Hashimoto 2016 shows norms must carry log-frequency in a metric model (assumption).
- Sampled graph: **NO-FOUND** for a derived norm–degree law. Searched: arXiv `abs:"embedding norm" AND abs:degree …` (1 hit, GNN), `abs:norm AND abs:degree AND (node2vec|DeepWalk|skip-gram)` (1, irrelevant), web queries listed in §A.2, forward citations of NetMF/node2vec/DeepWalk with norm/degree terms (§A.3). Huang–Silva–Singh Fig. 7 is the only measurement on real graphs of factorization-based PMI norms vs degree (weak relation).
- Trained: **YES (empirical only).** Zhang, Lu & Shai, CIKM 2018, DOI 10.1145/3269206.3269320 (Fig. 2; input and output vectors; time-dependent crossing). Murray et al., PNAS 2023, SI S16 (inverted-U on synthetic networks). Barros et al. 2021 (weak positive ρ ≈ 0.33). Gao et al. 2018 (average norms only). No paper separates norm from direction.

**2. Any result separating the optimum from what finite training reaches?**
**PARTIAL.** Harker–Bhaskara 2024 (ICML; early-stopped small-init GD on softmax DeepWalk, SBM) proves what the *early* trajectory reaches (linearized/spectral), explicitly not the optimum. Gao et al. 2018 (norms limited by early stopping; generalization bound). Zhang–Lu–Shai 2018 (empirical: optimum-ward drift after ~5 epochs degrades performance and reverses norm–degree order). MCNS 2020 (finite *samples*, not finite optimization). Liu et al. 2025 (small-init collapse without negatives). Zhang–Tang explicitly avoid SGD (Sec. 2.3) and DMW analyze minimizers. Nothing on Gensim defaults (decay, epochs, subsampling, zero-init context) for graphs. Word-side dynamics (Karkada et al. 2025) are tied/symmetric and not graph-specific.

**3. Who treats W/C asymmetry and the gauge, and what do they conclude?**
- Carrington et al. 2019: GL(d) gauge; cosines/norms not identified; α = 1/2 split as a convention.
- Levy–Goldberg 2014 (Sec. 4.2): SGNS factors empirically "more symmetric" than SVD's.
- NetMF (U√Σ), residual2vec (σ^{1/2} both sides): balanced convention, unargued.
- Zhang–Tang: untied loss but eigenvector (orthonormal) embedding.
- DMW 2024: assumes balanced (UᵀU = VᵀV), uses centre U; tied ⇒ PSD restriction (Cor. 5); notes tying "avoids interpretability issues about which embedding vector should be used".
- Davison–Austern / Davison 2022 / Huang et al. / Liu et al.: tied.
- Harker–Bhaskara: untied, notes the W/C distinction is unclear for graphs.
- Kojaku 2024: claims u ∥ v from symmetry (gauge-dependent; see C17).
- Chanpuriya 2020 vs Seshadhri 2020: untied (indefinite) factors are strictly more expressive.
- Which factor carries degree: **no paper states it.** The α ≠ 1 ordered calculation (from Levy–Goldberg / residual2vec Eq. 13) puts it in C; DMW App. F's symmetric kernel would put it in both. Empirically, Zhang–Lu–Shai show both trained factors' norms depend on degree, with output vectors larger. Conclusion in the literature on meaningfulness: norms/cosines of untied factors are only meaningful after fixing a gauge (Carrington; DMW).

**4. Inverted-U norm–degree for node embeddings?**
**YES (empirical, limited).** Murray et al., PNAS 2023, DOI 10.1073/pnas.2305414120, SI S16: concave norm vs degree for word2vec on random walks over configuration-model, BA and nested networks (absent for regular trees); explanation exposure (rise) + context diversity (fall), qualitative. Zhang–Lu–Shai 2018 (Fig. 2): LINE at 50 iterations non-monotone across 4 degree bins (my reading of the figure), and for all three methods a time-dependent reversal; explanation offered: "norm convergence problem" (no mechanism). No theorem predicts the peak.

**5. Do degree-debiasing methods locate the bias geometrically?**
**NO-FOUND (for location).** residual2vec quantifies bias as dependence of **cosine similarity** on endpoint degree (Fig. 4D regression R²) and removes it by changing the baseline (target-level), without saying whether it lived in norms or directions. Fairwalk (attribute groups) and MONET (linear metadata subspace, not degree) do not address degree geometry. Kutzkov 2025 smooths pair exposure (task metrics only). Searched: forward citations of residual2vec (§A.3), web and arXiv degree-bias queries (§A.2).

**6. Negative-sampling exponent and degree in the optimum.**
- α = 1: degree cancels for stationary-start walks on multiplicative-degree graphs (NetMF analysis choice; residual2vec "negates" degree bias; Zhang–Tang; DMW scenario iii).
- α ≠ 1, tied/symmetric: symmetric log-sum degree kernel (Davison–Austern Thm 16; DMW Eq. S49–S50/S209–S211, with a rank obstruction for the entrywise log).
- α ≠ 1, untied ordered: additive (1−α)log θ_j on the context side (elementary; implied by residual2vec Table 1/Eq. 13; not stated as a theorem anywhere found). NetMF's footnote calling the 3/4 case "similar" is unsupported.
- Statistical trade-off: MCNS (Thm 2) — sub-linear exponents balance target bias and score variance (∝ 1/p_d + 1/(k p_n)).
- Empirical: α ∈ [−1, 1] barely changes clustering on mild DCSBMs (DMW Fig. 2); residual2vec γ = 1 vs node2vec 0.75 confounded with MF vs SGD.
- Mikolov's 0.75 is an empirical choice on text; no graph paper derives it.
