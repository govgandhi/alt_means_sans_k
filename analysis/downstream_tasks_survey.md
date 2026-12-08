# Downstream tasks where the norm matters (literature survey, 2026-12-06)

Serves PLAN.md 5.3 step 1. Goal: tasks whose result depends on vector norm as well as direction,
so that the optimal and trained vectors could give different results.

**Verification level** (by the survey agent; re-check before citing in the paper): *opened* = the
passage was read in the source; *abstract* = abstract or metadata only; *not opened* = from
memory. Section numbers for Huang et al. and Gao et al. are inferred from extracted text.

## Candidate tasks

| # | Task | How norm enters | Evidence that norm matters | Ground truth on a synthetic graph |
|---|---|---|---|---|
| T1 | Link prediction, dot vs cosine, by degree bin, uniform vs degree-matched negatives | Dot score scales with both norms; with dot scoring, norm acts as predicted degree | Huang, Silva & Singh KDD 2021 (arXiv 2110.12344; opened): Obs. 1 norm ≈ predicted degree; Obs. 3 for PMI targets ‖u‖² = log(2m[M^τ]_uu/deg u), roughly degree-free; Fig. 7 BlogCatalog. Aiyappa et al. ICML 2025 (arXiv 2405.14985; abstract): degree-only scores win under uniform negatives. Gurukar et al. (arXiv 1905.00987; opened) Fig. 10: L2 normalization helps node2vec in dot-product link prediction. Liu et al. 2025 (arXiv 2502.05868; opened): low-degree nodes worse (Hits@20) | Held-out edges of a DC-SBM/LFR graph with known θ; degree-matched negatives |
| T2 | Reading degree or popularity from the norm | Norm itself | Huang Fig. 7; Liu Fig. 3 (norm grows with degree in GAEs); recommender analogue: Kim, Park & Kim CIKM 2023 (arXiv 2308.11288; abstract), Loveland et al. KDD 2025 (arXiv 2505.11318; abstract) | Degree / θ known by construction |
| T3 | Reading specificity (information gain) from the norm | Norm itself | Oyama et al. EMNLP 2023 (arXiv 2212.09663) norm² ≈ 2·KL, used for keyword extraction and hypernym discrimination; App. G rare-word norms change with epochs. Schakel & Wilson; Murray et al. (repo ledger) | Exact KL of each node's contexts from the expected counts |
| T4 | Community detection: k-means on raw vs L2-normalized vectors | Raw k-means distances include norm differences | Kojaku, Radicchi, Ahn & Fortunato, Nat. Commun. 2024 (arXiv 2306.13400; opened): k-means without stated normalization; Discussion: DeepWalk learns degree as a main dimension, adding noise. YY's synthesis (`embedding_geometry_synthesis.md`): low-degree length outliers can hijack centroids | Planted communities (PPM, LFR, DC-SBM) |
| T5 | Node classification, logistic regression on raw vs normalized vectors | Linear classifier on raw coordinates | Gurukar et al. Fig. 19: normalization hurts DeepWalk Micro-F1, helps NetMF. Grover & Leskovec KDD 2016 (arXiv 1607.00653; opened): standard protocol, normalization not mentioned | Block labels; BlogCatalog's 39 groups on the real graph |
| T6 | Generalization vs norm size (does the remainder regularize?) | Norms set the sigmoid's confidence | Gao, Zhang, Peng & Parameswaran (arXiv 1802.03560; opened, venue unverified): generalization error bounded by norm; early stopping helps on BlogCatalog (Fig. 3). Direct prior for "trained may beat optimum" | Held-out edges / fresh-corpus loss |
| T7 | kNN retrieval hubness (k-occurrence skew), dot vs cosine | Large-norm nodes become hubs under dot product | Radovanović et al. JMLR 2010 (opened); Dinu et al. 2015, Conneau et al. 2018 (opened). These use cosine, so the link to norm is weak; no node2vec hubness study found | Community purity of neighbours, by degree |

## Notes for design (not decisions)
- Huang Obs. 3 is about the full-rank PMI target; our rank-d optimum at Gensim defaults on
  BlogCatalog falls with degree (E14). Do not equate the two.
- Steck, Ekanadham & Kallus 2024 (arXiv 2403.05440; opened): cosine of factorized embeddings depends
  on the rescaling gauge. Any raw-vs-normalized comparison must name the gauge (balanced vs
  Gensim's raw U).
- Hierarchy-from-norm (Nickel & Kiela 2017; HyperVec; LEAR) imposes the norm order by specialised
  training and disagrees on its sign; it is not evidence about plain SGNS. Left out.
- Not found: norm-based anomaly detection on graph embeddings; hubness in node2vec; any study of
  normalization effects by degree or at the SGNS optimum.
- Not verified: SIF (Arora et al. 2017), mutual proximity (Schnitzer et al. 2012), Ren et al. ICDM 2022,
  Residual2Vec details, Yokoi et al. 2020 (abstracts only).
