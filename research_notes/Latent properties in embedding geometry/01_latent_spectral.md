# 01 — Statistical latent-space and spectral network geometry

Lineage owner: researcher 1 of 4. Compiled 2026-11-14.
Core question for every paper: where does a latent node property (degree / popularity / degree-correction
parameter; community / block; other latent position) end up in the embedding geometry (row norm, direction,
subspace, nowhere), under which generative model, which embedding operator, and which identifiability
convention?

Conventions in these notes:
- **Claim type**: THM (proved result; theorem/lemma number given), EMP (simulation or real-data observation),
  HEUR (derivation or argument without a full proof), CONJ (stated conjecture).
- **Read depth**: FULL (whole paper read), PART (the cited sections read in the full text; section, theorem and
  equation numbers checked against the PDF), ABS (abstract only), TITLE (seen only in a citation list; not read).
- **[RD]** marks a step I derived myself as reviewer (algebra on a paper's stated model). These are not claims
  of the cited paper and should be checked before use.
- Notation: DCSBM P = ΘZBZᵀΘ with θ_i the degree-correction parameter; ASE = adjacency spectral embedding
  U|S|^{1/2}; LSE = Laplacian spectral embedding of D^{-1/2}AD^{-1/2}; L_τ = regularised Laplacian;
  RW = random-walk Laplacian D^{-1}A.

---

## A. Search log and methods

### A.1 Sources and tools
- **OpenAlex API** (api.openalex.org), 2026-11-14. I used it to resolve the seeds, to pull forward citations
  (`filter=cites:W…`, `sort=cited_by_count:desc`, `per-page=200`) and for keyword sweeps (`search=`). From
  about mid-session OpenAlex returned HTTP 429 on every call (the IP is shared with the other researchers). Two
  sweeps failed and are logged as FAILED below. No OpenAlex call succeeded after that point.
- **arXiv API** (export.arxiv.org): title lookups to find arXiv ids, `abs:` phrase sweeps, and PDF downloads.
  Every PDF was saved to its own new directory under
  `scratchpad/litreview/downloads/latent_spectral/<n>/` and converted with `pdftotext -layout`. Parsing scripts
  live in a separate directory (`scratchpad/litreview/scripts_latent/`) and ran with `python3 -I`.
- **Crossref API**: used only to check DOIs and venues of papers read via arXiv (22 lookups).
- **Web search** (US index): used to find legitimate full-text copies (Hoff 2002; Krivitsky 2009), to check the
  JMLR record of Ma–Ma–Yuan, and for two broad sweeps about non-monotone norm–degree curves.
- **Semantic Scholar**: not used (the coordinator reported HTTP 429).
- I did not use unofficial mirrors. For example, a university-proxy copy of Young & Scheinerman 2007 turned up
  and was not used, so that seed is ABS.

### A.2 Seed resolution (OpenAlex, 2026-11-14)
| Seed | OpenAlex | DOI / arXiv | Status |
|---|---|---|---|
| Hoff, Raftery & Handcock 2002, JASA | W2066459332 (1939 cites) | 10.1198/016214502388618906 | verified; PART read |
| Young & Scheinerman 2007, WAW (LNCS 4863) | W1848620603 (252) | 10.1007/978-3-540-77004-6_11 | verified; ABS only |
| Karrer & Newman 2011, PRE | W2119998616 (2109) | 10.1103/PhysRevE.83.016107; arXiv:1008.3926 | verified; PART |
| Rohe, Chatterjee & Yu 2011, Ann. Stat. | W1967184357 (822) | 10.1214/11-AOS887; arXiv:1007.1684 | verified; PART |
| Qin & Rohe 2013 (NeurIPS per seed list) | W2102158416 (216; OpenAlex indexes only the arXiv version) | arXiv:1309.4111 | verified; FULL |
| Jin, SCORE, Ann. Stat. | W2027966435 (315) | 10.1214/14-AOS1265; arXiv:1211.5803 | verified. **Correction:** the journal issue is Ann. Stat. 43(1), 2015 (PDF header); OpenAlex dates it 2014. PART |
| Athreya et al. 2018, JMLR (survey) | W2963512140 (JMLR, 112); W2754251575 (arXiv, 127) | arXiv:1709.05454; JMLR 18(226) | verified. **Note:** OpenAlex's author lists are truncated and differ between the two records; the arXiv PDF lists Athreya, Fishkind, Levin, Lyzinski, Park, Qin, Sussman, Tang, Vogelstein, Priebe. PART |
| Rubin-Delanchy, Cape, Tang & Priebe 2022, JRSSB (GRDPG) | W2884607871 (152) | 10.1111/rssb.12509; arXiv:1709.05506 | verified; PART (most of the main text plus App. A) |

All eight seeds exist and are described correctly in the brief, except the SCORE year noted above.

### A.3 Forward-citation screens (OpenAlex, 2026-11-14)
Procedure: pull up to 200 citing works, sorted by citation count. Flag a work as "strong" if
title+abstract matches a strong regex (degree-corrected, degree heterogeneity, row-normali*, spherical,
angle/angular, "norm of", node2vec, DeepWalk, skip-gram, popularity, identifiab*, mixed membership, ratio,
core-periphery, two truths, random walk Laplacian, regulariz*) **and** the title matches a broad regex
(degree, norm, spectral, embedding, latent, Laplacian, eigenvector, geometry, …). I then screened the flagged
titles by hand, and abstracts where needed. A second pass restricted to `publication_year:>2021` was run where
the quota allowed.

| Seed (pass) | total citing | pulled | strong-flagged |
|---|---|---|---|
| Qin–Rohe (all) | 218 | 200 | 61 |
| Qin–Rohe (>2021) | 55 | 55 | 16 |
| GRDPG (all) | 148 | 148 | 41 |
| GRDPG (>2021) | 103 | 103 | 28 |
| Karrer–Newman, `search=spectral` | 920 | 200 | 22 |
| Karrer–Newman, `search=embedding` | 629 | 100 | 10 |
| Karrer–Newman, `search=embedding`, >2021 | 293 | 100 | 16 |
| SCORE (all) | 314 | 200 | 50 |
| SCORE (>2021) | 141 | 141 | 27 |
| Rohe–Chatterjee–Yu (all) | 817 | 200 | 34 |
| Rohe–Chatterjee–Yu (>2021) | 261 | 200 | 27 |
| Athreya survey, JMLR record | 114 | 114 | 21 |
| Athreya survey, arXiv record | 124 | 124 | 23 |
| Young–Scheinerman (all) | 249 | 200 | 23 |
| Hoff 2002, `search=degree heterogeneity` | 379 | 100 | 7 |
| Hoff 2002, `search=random effects sociality` | 631 | 100 | 6 |
| Hoff 2002, `search=identifiability` | 328 | 100 | 8 |
| Hoff 2002, unfiltered top 100 (screened by hand, no regex) | 1909 | 100 | — |

Union across the regex screens: **1297 unique works pulled and 185 unique strong-flagged**, plus 100 Hoff
citers screened by hand. **Screened in: 55 works with a card in §C.** 53 were read at ABS depth or more;
2 are TITLE-level pointers (Sengupta–Chen 2018; Krioukov et al. 2010). About 40 more were judged
off-question: application papers, multilayer, hypergraph, dynamic, privacy and covariate variants that add
nothing on the norm/angle question.

Known gaps in the forward search: no >2021 pass for Hoff 2002, Young–Scheinerman or unfiltered Karrer–Newman,
because of the 429 rate limit. Karrer–Newman has 2109 citers, and only the `search=`-filtered subsets were
screened. The regex screen misses papers whose titles carry no geometric keyword. Example: Mixed-SCORE ("Mixed
membership estimation for social networks") was found by direct search, not by the screen.

### A.4 Backward search
I followed the reference lists of the GRDPG paper, Modell & Rubin-Delanchy, Lei & Rinaldo, Qin & Rohe,
Ke & Jin and Zhang & Tang. This added Hoff 2008 (eigenmodel), Lyzinski et al. 2014, Tang & Priebe 2018,
Gulikers et al. 2017, Cape et al. 2019, Sanna Passino et al., Agterberg et al. 2020, Gao et al. 2018,
Chaudhuri et al. 2012 and Zhao–Levina–Zhu 2012. The last three were TITLE only and are not carded.

### A.5 Keyword sweeps
OpenAlex `search=` (2026-11-14; raw hit count; the top 12–20 titles screened for each):
| # | query | hits | notes |
|---|---|---|---|
| K1 | degree-corrected stochastic block model spectral embedding norm | 10,156 | Lei–Rinaldo, Qin–Rohe, de Lara–Bonald 2019, Park thesis 2025 |
| K2 | row normalization spectral clustering degree heterogeneity | 12,661 | Modell–RD 2021, Ke–Wang 2024, "Revisiting degree-corrected spectral clustering" (2026, not read) |
| K3 | spherical coordinates spectral embedding degree | 25,345 | Sanna Passino et al.; **Park & Hao 2026 (degree-α Laplacians)** |
| K4 | embedding norm node degree | 114,520 | Lin–Sussman–Ishwar 2022; "Uncovering and correcting the norm-degree correlation…" (2026, GNN, not on arXiv, not read) |
| K5 | latent space model degree heterogeneity identifiability | 16,149 | Matias–Robin 2014 review; Ma–Ma 2017; Lubold et al. curvature |
| K6 | random walk Laplacian degree heterogeneity embedding | 1,667 | Modell–RD; Park & Hao |
| K7 | node2vec stochastic block model consistency | 523 | Zhang–Tang; Davison–Morgan–Ward; Harker–Bhaskara; Kojaku et al. 2024 |
| K8 | DeepWalk matrix factorization degree | 2,305 | Qiu et al. 2018 |
| K9 | eigenvector localization high degree nodes adjacency | 11,476 | Pastor-Satorras–Castellano; Kawamoto–Kabashima |
| K10 | core periphery spectral embedding degree | 8,199 | Cape–Tang–Priebe 2019 |
| K11 | popularity similarity hyperbolic radial coordinate degree | 596 | Papadopoulos et al. 2012 (cross-lineage pointer) |
| K12 | entrywise eigenvector perturbation degree heterogeneity | 194 | Ke–Wang; Fan et al. ATE-GL; **Liu–Wang–Wang 2026** |
| K13 | non-monotonic relationship degree embedding norm | 25,293 | nothing relevant |
| K14 | inverted U embedding norm frequency | 32,038 | nothing relevant in the top 12 |
| K15 | embedding vector length degree spectral | 120,241 | Cheng & Mishne (spectral embedding norm) |
| K16 | norm-degree correlation graph embedding | 68,495 | Cheng & Mishne; the 2026 GNN paper |
| K17 | low degree nodes spectral embedding bias norm | FAILED (429) | — |
| K18 | degree leaks into angle embedding anisotropy | FAILED (429) | — |

arXiv `abs:` phrase sweeps (AND of quoted phrases; 2026-11-14):
| # | phrases | hits | relevant |
|---|---|---|---|
| A1 | "embedding norm" · "degree" · "graph" | 1 | 2502.05868 (GNN autoencoder norms, cross-lineage) |
| A2 | "non-monotonic" · "degree" · "embedding" · "norm" | 0 | — |
| A3 | "degree-corrected" · "embedding" · "norm" | 2 | 2606.11263 (Liu–Wang–Wang); 2509.05722 (dimension selection, off-question) |
| A4 | "spectral embedding" · "low-degree" | 0 | — |
| A5 | "norm" · "degree" · "node embeddings" | 3 | 2109.04526 (Lin et al.); 2406.07642 (explanations, off-question) |
| A6 | "vector length" · "degree" · "embedding" | 0 | — |
| A7 | "node2vec" · "degree-corrected" | 2 | 2101.07354, 2310.17712 |
| A8 | "random walk" · "embedding" · "degree heterogeneity" | 0 | — |
| A9 | "latent position" · "degree heterogeneity" · "identifiability" | 0 | — |
| A10 | "hump" · "degree" · "norm" | 0 | — |
| A11 | "inverted-U" · "embedding" | 4 | all off-domain |

Web sweeps (2026-11-14):
- W1 "spectral embedding row norm non-monotonic degree "inverted U" network embedding norm degree"
  (extended mode): 9 links, none reporting an inverted-U.
- W2 "node embedding norm versus degree non-monotonic hump … skip-gram network embedding vector length"
  (extended mode): 9 links. Found **Huang, Silva & Singh, KDD 2021** (PMI vs autocovariance norms); no inverted-U.

### A.6 Full-text acquisition
I read 41 PDFs: 38 from arxiv.org, Hoff 2002 (JSTOR copy hosted on handcock.github.io; the UW copy is an image
scan with no text layer), Krivitsky 2009 (UW Raftery-group copy) and Huang et al. 2021 (author copy on
rice.edu). Reading was targeted: grep for theorem, lemma, definition, norm, degree and identifiability, then
the surrounding sections. Theorem numbers are as printed in the arXiv versions read, which can differ from the
journal versions.

---

## B. Genealogy (seed → descendants)

Notation: `[S]` seed; `→` builds on; `⚡` contradiction or tension; `⑂` fork. The year is the first public version.

```
ROOT 1 — Latent-position (distance / projection / bilinear) models
[S] Hoff, Raftery, Handcock 2002 — distance model (a star's hub sits in the middle) and projection model
    where activity = vector LENGTH and characteristics = DIRECTION (Sec 2.2). Identifiability: distance
    model up to rotation/reflection/translation; projection model up to rotation/reflection.
 ├─ Hoff 2005 (JASA) — additive sender/receiver random effects + multiplicative u_iᵀv_j: degree pulled
 │   out of position into scalar effects (ABS)
 │   └─ Hoff 2021 AME (Stat Sci) — additive row/column (sociability/popularity) vs multiplicative effects
 ├─ Hoff 2008 eigenmodel (NIPS 20) — u_iᵀΛu_j, Λ diagonal of either sign → forerunner of the GRDPG's I_{p,q}
 ├─ (Handcock, Raftery, Tantrum 2007, latent position cluster model — TITLE)
 │   └─ Krivitsky, Handcock, Raftery, Hoff 2009 — sociality δ_i + δ_j; WITHOUT δ, degree goes into POSITION
 │       (hub-and-spokes: hubs central, low-degree nodes on a ring) [EMP]; WITH δ, positions are degree-adjusted
 ├─ Ma, Ma (+Yuan) 2017/2020 — logit P = α_i + α_j + βX + z_iᵀz_j with centring JZ = Z; distance model =
 │   inner-product model after α̃_i = α_i − ½‖z_i‖²  ⑂ how degree is split between α and ‖z‖ is a convention
 └─ Smith, Asta, Calder 2019 (Stat Sci review of latent geometries) (ABS)
   ⚡ Distance models encode high degree as SMALL distance to the configuration centre; inner-product and
     projection models encode it as LARGE norm. Opposite radial signatures for the same latent property;
     Ma–Ma's reparametrisation links them.

ROOT 2 — Random dot product graphs → generalised RDPG
[S] Young & Scheinerman 2007 — RDPG P_ij = x_iᵀx_j (ABS). [RD] expected degree = n·x_iᵀx̄, i.e. degree is
    the projection on the MEAN direction, not the norm itself.
 ├─ Sussman et al. 2012 (JASA) consistent ASE (ABS) → Athreya et al. 2016 (Sankhya) ASE CLT (ABS)
 ├─ Lyzinski et al. 2014 (EJS) — DCSBM as RDPG X_i = c_i y_k (rays); cluster the PROJECTION onto the sphere;
 │   Lemma 4.2: angular (projected) error ≤ 2β/c_min → low-norm (low-degree) nodes have the worst directions
 ├─ [S] Athreya et al. 2018 survey — Def 9 (DCSBM = rays); Remark 1 (O(d) nonidentifiability); two-sample
 │   tests "up to scaling" and "up to projection" (projection = test that ignores the degree distribution)
 ├─ Tang & Priebe 2016/2018 (Ann Stat) — LSE estimand X_i/√(expected degree); Thm 3.1 expansion has a
 │   RADIAL term ½(I − D T⁻¹)X̃ driven by observed-vs-expected degree
 │   ├─ Priebe et al. 2019 (PNAS) "Two Truths": LSE ↔ affinity, ASE ↔ core-periphery (Chernoff, 2-block SBM)
 │   └─ Cape, Tang, Priebe 2019 (Network Science) — ASE vs LSE Chernoff comparison (ABS)
 ├─ [S] Rubin-Delanchy, Cape, Tang, Priebe 2017/2022 GRDPG — DCSBM: X_i = w_i v_{Z_i} on K rays, ‖X_i‖ ∝ w_i;
 │   identifiable only up to O(p,q) (indefinite orthogonal), which changes norms and Euclidean angles;
 │   App. A.2: EUCLIDEAN angle between community rays depends on the DEGREE DISTRIBUTION when B is
 │   indefinite; the hyperbolic angle does not
 │   ├─ Agterberg, Tang, Priebe 2020 — subspace vs model-based nonidentifiability; limit of Q_X
 │   ├─ Modell & Rubin-Delanchy 2021 — RW Laplacian: estimand X_i/t_i is degree-FREE (DCSBM → K points);
 │   │   variance ∝ 1/degree (Cor 4.3)
 │   ├─ Sanna Passino, Heard, Rubin-Delanchy 2020/2022 — cluster on spherical coordinates (angles); CLT for
 │   │   angles (d = 2, App A)
 │   ├─ Koo, Tang, Trosset 2021/2023 — PABM = GRDPG with communities on mutually ORTHOGONAL SUBSPACES
 │   │   (community → subspace; community-specific popularity → coordinates within it)
 │   ├─ Du & Tang 2021/2023 — tests whether two nodes have equal latent positions "up to scaling"
 │   │   (= same ray)
 │   ├─ Rubin-Delanchy 2020 manifold; Whiteley, Gray, Rubin-Delanchy 2021, 2022/25 — embeddings live near
 │   │   low-dimensional manifolds; DCSBM rays are 1-d instances (ABS)
 │   ├─ Park & Hao 2026 (arXiv) — continuum D^{-α}AD^{-α}: population centre ∝ θ^{1-α}ν_k/γ_k^α (α = 0 ASE,
 │   │   ½ LSE, 1 degree-free); spherical normalisation makes first-order directions α-independent; the
 │   │   second-order noise is not
 │   └─ Liu, Wang, Wang 2026 (arXiv) — heterogeneous (degree-driven) noise variance plus truncation k < r →
 │       deterministic "geometric bias" in the retained coordinates
 └─ (Agterberg & Cape 2023/2026 overview of asymptotic normality — ABS)

ROOT 3 — SBM / DCSBM spectral clustering (statistics)
[S] Karrer & Newman 2011 — DCSBM; θ fixed up to scale by Σ_{i∈r}θ_i = 1 (eq 15); MLE θ̂_i = k_i/κ_{g_i} (eq 18)
[S] Rohe, Chatterjee, Yu 2011 — normalised Laplacian under the SBM: population eigenvector rows are
    block-constant (Lemma 3.1)
 ├─ [S] Qin & Rohe 2013 — L_τ under the DCSBM: X_τ = Θ_τ^{1/2}Z(ZᵀΘ_τZ)^{-1/2}U (Lemma 3.3); rows in a block
 │   share a DIRECTION, length² = θ^τ_i/Σ_block θ^τ with θ^τ_i = θ_i²/(θ_i + τ/W); blocks are ORTHOGONAL
 │   (needs B ≻ 0); bound has the min squared row length m² in the denominator (Thm 4.4); trim
 │   low-leverage nodes (Cor 4.5)
 │   ├─ Zhang & Rohe 2018 (NeurIPS) — sparse graphs: "dangling sets" (low-degree trees) capture eigenvectors;
 │   │   regularisation fixes this (ABS)
 │   └─ (Joseph & Yu 2016; Le, Levina, Vershynin 2017 — regularisation; TITLE)
 ├─ Lei & Rinaldo 2014/2015 — ASE eigenvectors of P: U_i = ψ̃_i H_k (Lemma 4.1); spherical k-median;
 │   heterogeneity penalty ν_k = n_k^{-2}Σ ψ̃_i^{-2} (Thm 4.2)
 ├─ Gulikers, Lelarge, Massoulié 2015/2017 — D^{-1}AD^{-1} ("normalized adjacency") under the DCSBM, min
 │   degree ~ log n (ABS + definition read)  ⑂ an early degree-free operator (≈ Park–Hao α = 1)
 └─ (Gao, Ma, Zhang, Zhou 2018 — ℓ1 row normalisation, per Ke & Jin 2023)
[S] Jin 2012/2015 SCORE — entrywise ratios η_{k+1}(i)/η_1(i) cancel θ (Lemma 1.1, eq 1.2; Lemma 2.1)
 ├─ Jin, Ke, Luo 2017/2024 Mixed-SCORE — simplex structure after the ratio map (ABS)
 ├─ Ke & Jin 2022/2023 — SCORE "converts a simplicial cone to a simplex"; SCORE vs SCORE_q (ℓq row
 │   normalisation, q = 2 = Lei–Rinaldo)
 └─ Ke & Wang 2022/2024 — pre-PCA normalisation D^{-b}AD^{-b}, b = ½ "universally favorable"; node-wise
     error decreasing in θ_i
   ⚡ Normalisation choice: Ke–Wang (b = ½ best, for an upper-bound rate under the DCMM) vs Park–Hao
     (no α uniformly best; Bayes error after spherical normalisation) vs Two Truths (depends on affinity vs
     core-periphery). Different criteria; not a direct contradiction.

ROOT 4 — Statistical-physics / network-science spectral geometry
 ├─ Martin, Zhang, Newman 2014 (PRE) — the adjacency leading eigenvector localises on a hub once the hub
 │   degree is roughly ≥ (mean degree)² [HEUR/EMP]
 ├─ Kawamoto & Kabashima 2015 (PRE) — detectability and eigenvector localisation for (un)normalised
 │   Laplacians in sparse graphs (ABS)
 ├─ Zhang & Newman 2015 (PRE) — modularity-matrix vertex vectors: cluster by DIRECTION; SMALL magnitude =
 │   weak membership; unequal group sizes put the largest group nearest the origin
 └─ Dall'Amico, Couillet, Tremblay 2019 (NeurIPS) — Bethe-Hessian at r = ζ: informative eigenvector
     "not tainted" by θ [HEUR + EMP]

ROOT 5 — Low-rank representability (does a low-dimensional dot product even allow degree + clustering?)
 ├─ Seshadhri, Sharma, Stolman, Goel 2020 (PNAS) — truncated SYMMETRIC dot product: many triangles among
 │   low-degree vertices force rank ≳ n/lg² n (Thm 1.2); the proof turns on vector LENGTHS
 └─ Chanpuriya, Musco, Sotiropoulos, Tsourakakis 2020 (NeurIPS) — ⚡ a two-factor model σ(XYᵀ) gives exact
     low-rank (2c+1) embeddings of graphs with max degree c (Thm 6); refutes the generality of Seshadhri

ROOT 6 — Bridges to random-walk / skip-gram embeddings (Q5)
 ├─ Qiu et al. 2018 (WSDM) NetMF — DeepWalk (SGNS) ≈ log(vol/(bT) Σ_r (D⁻¹A)^r D⁻¹) (Thm 2.3);
 │   = D^{-1/2}[U f(Λ) Uᵀ]D^{-1/2} (eq 9)
 │   ├─ Zhang & Tang 2021/2023 (TPAMI) — DCSBM, unigram negatives: the population M0 = ZΞZᵀ is block-constant
 │   │   (θ cancels; App A.4); finite-sample 2→∞ bounds need max θ/min θ = O(1)
 │   ├─ Davison & Austern 2021/2023 (JMLR) — graphon limit kernel; unigram exponent α enters eq (13);
 │   │   α = 1 gives a PMI-type kernel (eq 17)
 │   │   └─ Davison, Morgan, Ward 2023/2024 (NeurIPS) — DCSBM + DeepWalk + α = 1: Gram → community-only
 │   │       M*_{c(i)c(j)} (Thm 2 (iii)); α ≠ 1 only simulated
 │   ├─ Lin, Sussman, Ishwar 2021/2023 (IEEE TNSE) — SBM only (no degree correction) (ABS)
 │   ├─ Harker & Bhaskara 2024 (arXiv) — DeepWalk convergence on the SBM (ABS)
 │   ├─ Huang, Silva, Singh 2021 (KDD) — tied factorisation: ‖u‖² = log(2m[M^τ]_uu/deg u) for PMI
 │   │   (≈ constant); autocovariance norms ∝ degree [HEUR + EMP correlation]
 │   └─ Kojaku, Radicchi, Ahn, Fortunato 2024 (Nat Comms) — node2vec matrix ↔ normalised Laplacian;
 │       ⚡ terminology: their "DeepWalk" (hierarchical softmax / uniform-context matrix) "learns degree", while
 │       Zhang–Tang's and Davison's "DeepWalk" (SGNS with unigram negatives) is degree-free under the DCSBM
 └─ None of the eight seeds mentions node2vec or DeepWalk (grep of the full texts; Modell–RD cites node2vec
    only as the source of a dataset)

CROSS-LINEAGE POINTERS (owned elsewhere; not reviewed in depth)
 ├─ Krioukov et al. 2010 (PRE) hyperbolic geometry: radial coordinate = popularity BY CONSTRUCTION (TITLE)
 └─ Liu et al. 2025 (arXiv 2502.05868) GNN autoencoders: embedding norm varies with degree (ABS)
```

---
## C. Paper cards

Card fields: **Cite** · **Model / operator** · **Claim type** · **Geometric statement** · **Assumptions** ·
**Evidence** · **Read** · **Critique**.

### C.1 Seeds

**[S1] Hoff, Raftery & Handcock (2002)**, "Latent space approaches to social network analysis", JASA.
DOI 10.1198/016214502388618906.
- Model: logit P(y_ij=1) = α + βx_ij − |z_i − z_j| (distance model); asymmetric projection model
  α + βx_ij + z_iᵀz_j/|z_j|.
- Claim type: modelling statements, plus representability examples (HEUR).
- Geometry: Sec 2.2 states that adding a per-node activity parameter "is equivalent to having latent vectors
  of various lengths". It writes z_i = a_i v_i, with v_i a unit vector of characteristics and a_i > 0 the
  activity level. So **degree (activity) → norm, similarity → direction**, written into the model. Sec 2.1
  represents an n-star by placing the hub at the centre and the leaves on either side of it, so in the
  distance model degree ↔ centrality. Sec 3: the distance-model likelihood is invariant to rotation,
  reflection and translation (handled by Procrustes); the projection model is invariant to rotation and
  reflection but not translation.
- Assumptions: conditional independence of dyads given positions; low dimension k.
- Evidence: model definitions and three small real datasets.
- Read: PART (Secs 2–3, data examples skimmed).
- Critique: this is the earliest explicit "length = activity, angle = similarity" statement I found in the
  lineage. It is a modelling choice, not a derived property. The distance model gives the opposite radial
  signature (hubs central). Anyone citing "latent space models put degree in the norm" should say which of the
  two models they mean.

**[S2] Young & Scheinerman (2007)**, "Random dot product graph models for social networks", WAW 2007,
LNCS 4863. DOI 10.1007/978-3-540-77004-6_11.
- Model: RDPG, P_ij = f(x_iᵀx_j) (the dot product in the simplest case).
- Claim type: THM about clustering, diameter and degree distribution (per the abstract; not verified).
- Geometry: the paper itself was not read. [RD] From the definition, E[d_i] = x_iᵀΣ_j x_j = n·x_iᵀx̄. Expected
  degree is the projection of the latent position on the mean position, so it equals the norm only up to the
  cosine with x̄. Under the DCSBM (x_i = θ_i v_k), degree ∝ θ_i·(v_kᵀx̄): norm ∝ degree within a community,
  with a community-specific constant.
- Read: ABS. No legitimate free full text found.
- Critique: the community-specific constant matters for any pooled norm–degree curve. Mixing communities
  mixes slopes.

**[S3] Karrer & Newman (2011)**, "Stochastic blockmodels and community structure in networks", PRE 83,
016107. DOI 10.1103/PhysRevE.83.016107; arXiv:1008.3926.
- Model: Poisson DCSBM, E[A_ij] = θ_iθ_jω_{g_i g_j}.
- Claim type: model plus MLE derivation.
- Geometry: no embedding. Identifiability: θ is fixed up to a scale that is absorbed by the constraint
  Σ_i θ_iδ_{g_i,r} = 1 (eq 15). The MLE is θ̂_i = k_i/κ_{g_i} (eq 18), the node's degree divided by the total
  degree of its group.
- Read: PART (Sec II–III equations).
- Critique: the degree parameter is a deterministic function of observed degree and group. Any statement
  that "norm tracks θ" is, at the MLE, a statement about degree relative to the group's total degree.

**[S4] Rohe, Chatterjee & Yu (2011)**, "Spectral clustering and the high-dimensional stochastic blockmodel",
Ann. Stat. 39(4). DOI 10.1214/11-AOS887; arXiv:1007.1684.
- Operator: normalised Laplacian D^{-1/2}AD^{-1/2}. Model: SBM (no degree correction).
- Claim type: THM (Thm 2.1/2.2 convergence; Lemma 3.1, population eigenvectors have block-constant rows).
- Geometry: rows are identical within a block at population level. Degree is not a free node parameter here.
- Assumptions: early theory needs the minimum expected degree to grow almost linearly (their Sec 2
  discussion; τ_n condition).
- Read: PART.
- Critique: this is the base case Qin–Rohe extend. It says nothing about within-block degree variation.

**[S5] Qin & Rohe (2013)**, "Regularized spectral clustering under the degree-corrected stochastic
blockmodel", NeurIPS 2013 (venue per seed list; arXiv:1309.4111 read).
- Operator: L_τ = D_τ^{-1/2}AD_τ^{-1/2}, D_τ = D + τI. Model: DCSBM with Σ_{block}θ = 1 and B ≻ 0 (used in the
  proof of Lemma 3.3).
- Claim type: THM (Lemma 3.2, 3.3; Thm 4.2, 4.4; Cor 4.5).
- Geometry (population, Lemma 3.3): X_τ = Θ_τ^{1/2}Z(ZᵀΘ_τZ)^{-1/2}U, where θ^τ_i = θ_i²/(θ_i + τ/W_{z_i}) =
  θ_i·D_ii/(D_ii + τ) (Lemma 3.2).
  1. Same block → same direction, with ‖X_τi‖² = θ^τ_i/Σ_{j∈block}θ^τ_j. **Norm is monotone increasing in θ**,
     ∝ θ for τ = 0 and ∝ θ² for θ ≪ τ.
  2. Different blocks → orthogonal rows.
  3. After row normalisation, rows equal U_{z_i}.
  The authors attribute the "star shape" seen in empirical eigenvector plots to degree heterogeneity.
- Finite sample: the misclustering bound (Thm 4.4, eq 4) has m² in the denominator, the minimum squared row
  length ("leverage score"). Remark 2: projecting a low-leverage row onto the sphere "amplifies a noisy
  measurement". Cor 4.5 restricts the bound to nodes with row length ≥ γ/√N.
- Read: FULL.
- Critique: this is the cleanest population statement of degree → norm, community → (orthogonal) direction.
  Orthogonality between blocks relies on B ≻ 0 and would fail for indefinite B (see S8). Thm 4.2 controls
  Frobenius error only, so there are no per-node norm guarantees.

**[S6] Jin (2015)**, "Fast community detection by SCORE", Ann. Stat. 43(1):57–89. DOI 10.1214/14-AOS1265;
arXiv:1211.5803.
- Operator: the K leading eigenvectors of A, followed by entrywise ratios R(i,k) = η̂_{k+1}(i)/η̂_1(i),
  truncated at ±T_n.
- Claim type: THM (Lemma 1.1, eq 1.2 for K = 2; Lemma 2.1 population eigenvectors η_k = Σ_l [a_k(l)/‖θ^{(l)}‖]θ^{(l)};
  Thms 2.1–2.2 Hamming error).
- Geometry: population eigenvector entries are θ(i) times a community constant. The ratio removes θ
  entirely, so degree goes **nowhere** after SCORE. Community → a point in ratio space; the ratio vector still
  depends on overall degree intensities (Sec 1).
- Assumptions: identifiability max{a,b,c} = 1 and θ_max ≤ g_0; (log n·θ_max‖θ‖₁)/‖θ‖⁴ → 0 (eq 2.9);
  η_1 > 0 entrywise (Perron–Frobenius).
- Read: PART (Sec 1, 2.1–2.4; proofs not read).
- Critique: the ratio is a projective normalisation onto the hyperplane x(1) = 1. Ke & Jin (2023) make this
  explicit, and it is the same geometric move as Modell–RD's hyperplane (see C.4).

**[S7] Athreya et al. (2018)**, "Statistical inference on random dot product graphs: a survey", JMLR
18(226). arXiv:1709.05454.
- Claim type: survey; THMs restated from the primary papers.
- Geometry: Def 9 defines the DCSBM as an RDPG with X_i = c_i y_k (unit y_k, c_i ∈ (0,1)), i.e. **degree →
  position along a ray, community → ray direction**. Remark 1: X and XW (W orthogonal) give the same graph
  law, so norms and angles are identified because O(d) preserves them. The two-sample section (around the
  Theorem 18 analogue) tests equality "up to projection" π(x) = x/‖x‖, i.e. comparing DCSBMs modulo their
  degree distributions, provided F({0}) = 0.
- Read: PART.
- Critique: the q = 0 (PSD) case. The norm/angle reading is convention-free here, unlike in S8.

**[S8] Rubin-Delanchy, Cape, Tang & Priebe (2022)**, "A statistical interpretation of spectral embedding:
the generalised random dot product graph", JRSSB. DOI 10.1111/rssb.12509; arXiv:1709.05506.
- Model: GRDPG, P_ij = X_iᵀI_{p,q}X_j. Operators: ASE and LSE.
- Claim type: THM (Thm 3 uniform ASE consistency; Thm 4 ASE CLT; Lemma 5 bounded ‖Q_X‖; Thm 6/7 LSE
  consistency and CLT); EMP (App. A.2, Fig 12).
- Geometry:
  - Sec 2.1.3: the DCSBM is the GRDPG with X_i = w_i v_{Z_i}, on K rays; Sec 1 says "‖X_i‖₂ ∝ w_i".
  - Sec 2.2: positions are identifiable only up to O(p,q), which includes hyperbolic rotations that **change
    inter-point distances** (Fig 4).
  - Sec 3.3: the LSE estimand is X_i/√(Σ_j X_iᵀI_{p,q}X_j), a degree-normalised position.
  - **App. A.2 / Fig 12**: two DCSBMs with the same B (one positive, one negative eigenvalue) and different
    weight distributions (uniform vs community-specific Beta) give ray configurations whose **Euclidean angle
    differs** while the hyperbolic angle arcosh(v_1ᵀI_{1,1}v_2) agrees.
  So the degree DISTRIBUTION leaks into Euclidean inter-community angles when B is indefinite. Individual
  degrees still do not leave the ray.
- Assumptions: nρ_n growth conditions (Thm 3); fixed d.
- Read: PART (Secs 1–3, 4 intro, App A.2).
- Critique: a key paper for the core question. Under indefinite B, "the angle encodes community" is only true
  up to a degree-distribution-dependent linear map. Euclidean norms and angles of ASE rows are not intrinsic.
  Rays, and hyperbolic angles for p = 1, are intrinsic. The authors treat the A.2 angle effect as an
  identifiability artefact. They give no theorem for the size of the effect; Fig 12 is a demonstration.

### C.2 Latent-position-model descendants

**[D1] Hoff (2005)**, "Bilinear mixed-effects models for dyadic data", JASA. DOI 10.1198/016214504000001015.
Additive sender/receiver random effects plus multiplicative u_iᵀv_j. Degree heterogeneity goes into scalar
effects, separate from latent vectors. Read: ABS (content as described by Krivitsky 2009 and Hoff 2021).
Claim type: model.

**[D2] Hoff (2008)**, "Modeling homophily and stochastic equivalence in symmetric relational data", NIPS 20.
arXiv:0711.1146. Eigenmodel α(u_i,u_j) = u_iᵀΛu_j with Λ diagonal of either sign; it weakly generalises the
latent class and distance models (Sec 2). It is the indefinite-inner-product ancestor of the GRDPG. No
degree-specific geometry. Read: PART. Claim type: THM (representation results, Sec 2).

**[D3] Krivitsky, Handcock, Raftery & Hoff (2009)**, "Representing degree distributions, clustering, and
homophily in social networks with latent cluster random effects models", Social Networks 31(3):204–213.
DOI 10.1016/j.socnet.2009.04.001.
- Model: η_ij = Σβx − |Z_i − Z_j| + δ_i + δ_j (eq 3), with Z from a Gaussian mixture.
- Claim type: EMP (simulations and data); modelling.
- Geometry: with the same skewed degree sequence, fitting **without** sociality effects gives a
  "hub-and-spokes" layout: high-degree nodes in the middle of each cluster, low-degree nodes on a surrounding
  ring (Sec 4.2). **Degree is pushed into position (closeness to the cluster centre).** Adding δ_i absorbs
  degree, and positions reflect "structure adjusted for degree". Sec 3.2: position and δ are updated as a block
  because "a jump that moves an actor away from others would be associated with an increase in its random
  effect", i.e. a strong posterior trade-off (near non-identifiability) between position and degree effect.
- Read: PART (Secs 2–4).
- Critique: empirical, one fitted model per scenario, MCMC posterior summaries. Still, it is direct evidence
  that the geometric home of degree depends on whether the model gives it a dedicated parameter.

**[D4] Hoff (2021)**, "Additive and multiplicative effects network models", Stat. Sci.
DOI 10.1214/19-STS757; arXiv:1807.08038. Row/column (sociability/popularity) heterogeneity is modelled by
additive effects a_i, b_j; third-order dependence by multiplicative effects. The overall scale of y is not
identifiable in the ordinal case (Sec 6). Read: PART (Secs 1–2). Claim type: model/review.

**[D5] Ma, Ma & Yuan (2020)**, "Universal latent space model fitting for large networks with edge
covariates", JMLR 21(4):1–67 (arXiv:1705.02372v2 read, authors Zhuang Ma and Zongming Ma; the JMLR version
adds Hongsong Yuan).
- Model: logit P_ij = α_i + α_j + βX_ij + z_iᵀz_j (eq 1).
- Claim type: THM (convergence rates, not checked); modelling identity (Sec 2.1).
- Geometry: identifiability by centring, JZ = Z with J = I − 11ᵀ/n (eq 3). Z is then identified up to a
  common orthogonal transform, and G = ZZᵀ is identified. Sec 2.1 shows the distance model is a
  reparametrisation: −½‖z_i − z_j‖² = −½‖z_i‖² − ½‖z_j‖² + z_iᵀz_j, so α̃_i = α_i − ½‖z_i‖².
  **The split of a node's degree propensity between the scalar α_i and the squared norm ‖z_i‖² is a
  convention.** The centring constraint removes only the common (mean) component.
- Read: PART (Sec 2).
- Critique: this is the cleanest statement that "norm carries degree" is gauge-dependent in inner-product
  latent models. Under the distance parametrisation a large ‖z_i‖ lowers degree; under the inner-product
  parametrisation with α held fixed, a large ‖z_i‖ raises affinity with aligned nodes.

**[D6] Smith, Asta & Calder (2019)**, "The geometry of continuous latent space models for network data",
Stat. Sci. (arXiv:1712.08641; DOI not verified). A review of Euclidean, spherical and hyperbolic latent
geometries; spectral-graph-theory tools to infer the geometry; ends with conjectures. Read: ABS.

### C.3 RDPG / GRDPG line

**[D7] Sussman, Tang, Fishkind & Priebe (2012)**, "A consistent adjacency spectral embedding for stochastic
blockmodel graphs", JASA. DOI 10.1080/01621459.2012.699795. ASE consistency under the SBM. Read: ABS.

**[D8] Athreya, Priebe, Tang, Lyzinski, Marchette & Sussman (2016)**, "A limit theorem for scaled
eigenvectors of random dot product graphs", Sankhyā A. DOI 10.1007/s13171-015-0071-x. ASE row CLT; the
covariance depends on the latent position. Read: ABS (the CLT is restated in S7, S8, D17).

**[D9] Lyzinski, Sussman, Tang, Athreya & Priebe (2014)**, "Perfect clustering for stochastic blockmodel
graphs via adjacency spectral embedding", EJS. DOI 10.1214/14-EJS978; arXiv:1310.0532.
- Claim type: THM (Lemma 2.5, 2→∞ bound; Thm 2.6 SBM; Sec 4 DCSBM, Def 4.1, Lemma 4.2).
- Geometry: for the DCSBM, cluster Ŷ = diag(X̂X̂ᵀ)^{-1/2}X̂ (projection onto the unit sphere).
  **Lemma 4.2: ‖Ŷ − Ỹ‖_{2→∞} ≤ 2β/c_min**, where β bounds ‖X̂ − X‖_{2→∞} and c_min = min_i‖X_i‖.
- Read: PART.
- Critique: a direct finite-sample statement that angular error scales inversely with the smallest norm,
  i.e. the lowest-degree node. It is an upper bound, uniform over nodes. It does not show that the norm itself
  is biased.

**[D10] Tang & Priebe (2018)**, "Limit theorems for eigenvectors of the normalized Laplacian for random
graphs", Ann. Stat. 46. DOI 10.1214/17-AOS1623; arXiv:1607.08601.
- Operator: LSE. Model: RDPG with sparsity ρ_n.
- Claim type: THM (Thm 3.1 expansion; Thm 3.2 CLT; Cor 3.3 SBM).
- Geometry: estimand X̃ = diag(XXᵀ1)^{-1/2}X, the position divided by √(expected degree). Under the DCSBM
  [RD] this is ∝ √θ along the ray. **Thm 3.1:** X̆W − X̃ = T^{-1/2}(A−P)T^{-1/2}X̃(X̃ᵀX̃)^{-1} +
  ½(I − DT^{-1})X̃ + R. The second term is **radial**: it rescales row i along X̃_i by ½(1 − d_i/t_i). So
  sampling noise in a node's degree enters its LSE row as a norm perturbation along the row direction.
- Read: PART (Secs 2–3 statements).
- Critique: the radial term is mean-zero to first order (E d_i = t_i). It is a variance term, not a bias.
  There is no second-order bias analysis per node.

**[D11] Priebe et al. (2019)**, "On a 'two truths' phenomenon in spectral graph clustering", PNAS 116.
DOI 10.1073/pnas.1814462116; arXiv:1808.07801.
- Claim type: THM-backed (Chernoff information comparison, from refs 7 and 11 of the paper), plus EMP
  (connectome).
- Geometry: in 2-block SBMs, LSE is preferred for affinity structure and ASE for core-periphery. On
  diffusion-MRI connectomes, LSE recovers left/right hemisphere and ASE recovers gray/white matter.
- Read: PART.
- Critique: "in general" rests on 2-block SBM Chernoff analysis. Degree-normalising operators erase exactly
  the degree-defined (core-periphery) structure, which is a useful caution for degree-free embeddings.

**[D12] Cape, Tang & Priebe (2019)**, "On spectral embedding performance and elucidating network structure
in stochastic blockmodel graphs", Network Science. DOI 10.1017/nws.2019.23. ASE vs LSE via Chernoff
information. Read: ABS (cited by D11 and D25).

**[D13] Agterberg, Tang & Priebe (2020)**, "On two distinct sources of nonidentifiability in latent position
random graph models", arXiv:2003.14250.
- Claim type: THM (Thm 2: limit of the indefinite orthogonal Q_X; Cor 1–2 on its form).
- Geometry: subspace nonidentifiability (basis choice for repeated eigenvalues) vs model-based
  nonidentifiability (O(p,q)). The limit Q̃ is a fixed indefinite orthogonal matrix, so the ASE's Euclidean
  norms differ from those of any chosen X by a fixed, F-dependent map.
- Read: PART (abstract, Sec 3 statements). Journal version not verified.

**[D14] Modell & Rubin-Delanchy (2021)**, "Spectral clustering under degree heterogeneity: a case for the
random walk Laplacian", arXiv:2105.00987 (venue UNVERIFIED).
- Operator: eigenvectors of D^{-1}A, scaled by |λ|^{1/2}, dropping the trivial vector (Def 2.1).
- Claim type: THM (Thm 4.1 uniform consistency; Thm 4.2 CLT; Cor 4.3 DCSBM).
- Geometry: estimand X̃_i = X_i/t_i, with t_i the expected degree. For the DCSBM every node in community k maps
  to ṽ_k = ρ_n^{-1/2}v_k/Σ_j w_jB_{kz_j}. **Degree removed from location** (K points, no rays, no spherical
  projection needed). Cor 4.3: the covariance has w_i in the denominator (sparse regime), so **degree goes into
  the noise magnitude**: "higher degree nodes are embedded more accurately".
- Assumptions: nρ_n = ω(log^{4c} n); GRDPG.
- Read: PART (Secs 1–4).
- Critique: "completely corrected for node degree" holds for the estimand, not the estimate. Degree still
  shapes the point cloud through heteroskedastic spread. The paper proposes a weighted GMM to handle this.

**[D15] Sanna Passino, Heard & Rubin-Delanchy (2022)**, "Spectral clustering on spherical coordinates under
the degree-corrected stochastic blockmodel", Technometrics. DOI 10.1080/00401706.2021.2008503;
arXiv:2011.04558.
- Claim type: THM (App A: CLT for spherical coordinates, d = 2); EMP (cyber-security networks).
- Geometry: within a DCSBM community, true positions share spherical coordinates (angles). ASE estimates
  scatter around the ray. Clustering is done on angles.
- Read: PART (Sec 2, App A).
- Critique: the angle CLT is proved only for d = 2. It inherits the ASE-CLT covariance, so angular noise
  depends on degree.

**[D16] Koo, Tang & Trosset (2023)**, "Popularity adjusted block models are generalized random dot product
graphs", JCGS. DOI 10.1080/10618600.2022.2081576; arXiv:2109.04010.
- Claim type: THM (Thm 1, latent configuration).
- Geometry: the PABM (community-specific popularity λ_{ik}) is a GRDPG whose communities lie on **mutually
  orthogonal subspaces**. Community → subspace; community-specific popularities → coordinates within it.
- Read: PART (abstract, Thm 1).
- Critique: the geometric home of "degree" becomes a vector, not a scalar norm, once popularity varies by
  target community.

**[D17] Sengupta & Chen (2018)**, "A block model for node popularity in networks with community structure",
JRSSB. DOI 10.1111/rssb.12245. The PABM definition. Read: TITLE (known only via D16).

**[D18] Du & Tang (2023)**, "Hypothesis testing for equality of latent positions in random graphs",
Bernoulli. DOI 10.3150/22-BEJ1581; arXiv:2105.10838. Tests H0: X_i = X_j, or equality "up to scaling" (same
ray), using Mahalanobis distances of ASE or LSE rows. Gives limiting χ² laws, and SBM-vs-DCSBM model
selection. Read: ABS + intro. Operationalises "degree in norm, community in direction" as a testable
hypothesis.

**[D19] Rubin-Delanchy (2020)**, "Manifold structure in graph embeddings", NeurIPS 2020 (per seed list);
arXiv:2006.05168. Spectral embeddings of latent position models concentrate near a low-dimensional manifold.
Finite-rank examples include the DCSBM (Sec 4 list). Read: ABS + Sec 4 list. No degree–norm law.

**[D20] Whiteley, Gray & Rubin-Delanchy (2021)**, "Matrix factorisation and the interpretation of geodesic
distance", NeurIPS 2021 (venue per OpenAlex citing list, not verified); arXiv:2106.01260. And **Whiteley,
Gray & Rubin-Delanchy**, "Statistical exploration of the Manifold Hypothesis", JRSSB discussion paper
(arXiv:2208.11665; a 2026 discussion with an authors' reply is indexed in OpenAlex). Latent distance becomes
geodesic distance on the embedded manifold. Read: ABS. Off the norm question.

**[D21] Park & Hao (2026)**, "Spectral embeddings of degree-α Laplacians in random dot product graphs",
arXiv:2608.10845 (preprint, Aug 2026).
- Operator: L̂_α = D^{-α}AD^{-α}, α ∈ [0,1] (Def 1); α = 0 is ASE, α = ½ is the symmetric Laplacian.
- Claim type: THM (Thm 1 row-wise CLT, Cor 1–2 DCSBM); EMP (Bayes-error comparisons).
- Geometry: the DCSBM population centre is m_α(ϑ,k) = ϑ^{1−α}ν_k/γ_k^α. **Norm ∝ θ^{1−α}**, a monotone power,
  vanishing at α = 1, where all centres lie on the hyperplane μᵀx = 1 (Cor 2). After spherical
  normalisation the first-order directions are identical across α. The second-order covariances (size,
  shape, orientation; elongation along the line joining community centres) depend on α.
- Read: PART (Secs 1–4 statements).
- Critique: a preprint, not peer reviewed. It is the most direct statistical-spectral analogue of an
  "exponent dials degree out of the norm" story. Note the naming clash: their α is a degree-normalisation
  exponent, not the skip-gram unigram exponent.

**[D22] Liu, Wang & Wang (2026)**, "Geometric bias in eigenspace perturbation under random heterogeneous
noise", arXiv:2606.11263 (preprint).
- Claim type: THM (Thm 1 perturbation bounds; Thm 2 DCSBM strong consistency; Thm 3 and Prop 2.1 GRDPG).
- Geometry: with a heterogeneous noise variance profile R = diag(R_i), as in networks where row variance
  tracks degree, the empirical eigenvectors carry a deterministic "geometric bias". Under truncation
  (k < r) it couples retained and omitted signal directions (Prop 2.1). The bias vanishes when R = cI or the
  spectrum is well separated.
- Read: PART (abstract, Secs 2.2, 3.1).
- Critique: a preprint. It is the only result found that gives a **deterministic, degree-profile-driven
  distortion of embedding coordinates** at finite rank. The direction of the effect on norms vs angles for
  the DCSBM is not worked out.

**[D23] Agterberg & Cape (2023/2026)**, "An overview of asymptotic normality in stochastic blockmodels",
Stat. Sci. (per OpenAlex 2026 record; DOI not verified); arXiv:2305.06353. Read: ABS.

**[D24] Fan, Fan, Lv, Yang & Yu (2025)**, "Asymptotic theory of eigenvectors for latent embeddings with
generalized Laplacian matrices", arXiv:2503.00640. Spiked-eigenvector asymptotics for generalised and
regularised Laplacians. Read: ABS. Possibly relevant to second-order (bias) terms; not checked.

### C.4 SBM/DCSBM spectral-clustering line

**[D25] Lei & Rinaldo (2015)**, "Consistency of spectral clustering in stochastic block models", Ann. Stat.
43(1):215–237. DOI 10.1214/14-AOS1274; arXiv:1312.2050.
- Operator: the K leading eigenvectors of A, row-normalised, then spherical k-median (Algorithm 2).
- Claim type: THM (Lemma 4.1; Thm 4.2; Cor 4.3).
- Geometry: Lemma 4.1 gives U_{i*} = ψ̃_iH_{k*}, where ψ̃ is ψ normalised within the community.
  **Degree → norm, community → one of K directions.** "Some form of normalization must be employed in order to
  filter out the nuisance parameter ψ" (Sec 4). The error bound scales with √(Σn_k²ν_k), where
  ν_k = n_k^{-2}Σ_{i∈G_k}ψ̃_i^{-2} ≥ 1, so low-ψ nodes inflate the bound. Zero rows are handled separately.
- Assumptions: identifiability max_{i∈G_k}ψ_i = 1; rank-K P; α_n ≥ log n/n.
- Read: PART.

**[D26] Gulikers, Lelarge & Massoulié (2017)**, "A spectral method for community detection in
moderately-sparse degree-corrected stochastic block models", Adv. Appl. Probab. DOI 10.1017/apr.2017.18;
arXiv:1506.08621.
- Operator: Ĥ_uv = A_uv/(D̂_uD̂_v), i.e. D^{-1}AD^{-1} (Sec 1).
- Claim type: THM (consistency for all but a vanishing fraction of nodes when the minimum degree is ≳ log n).
- Geometry [RD]: E-version Θ-free under the DCSBM (it equals the Park–Hao α = 1 operator).
- Read: PART (abstract, Sec 1 definition).

**[D27] Ke & Jin (2023)**, "The SCORE normalization, especially for heterogeneous network and text data",
Stat (special invited paper). DOI 10.1002/sta4.545; arXiv:2204.11097.
- Claim type: review + THM restatements.
- Geometry: under the DCMM, rows of the eigenvector matrix lie in a simplicial cone (degree = radial position,
  membership = position in the cross-section). SCORE maps the cone to a simplex. Sec 2.4 compares SCORE with
  SCORE_q (ℓq row normalisation; q = 2 is Lei–Rinaldo, q = 1 is like Gao et al. 2018). SCORE is argued less
  noisy, because the ℓq norm mixes in noisier eigenvectors.
- Read: PART.
- Critique: the SNR argument is qualitative.

**[D28] Jin, Ke & Luo (2024)**, "Mixed membership estimation for social networks", J. Econometrics.
DOI 10.1016/j.jeconom.2022.12.003; arXiv:1708.07852. Mixed-SCORE: simplex in ratio space under the DCMM;
rate-optimal. Read: ABS.

**[D29] Ke & Wang (2024)**, "Optimal network membership estimation under severe degree heterogeneity",
JASA. DOI 10.1080/01621459.2024.2388903; arXiv:2204.12087.
- Operator: pre-PCA D^{-b}AD^{-b} plus SCORE plus vertex hunting (Mixed-SCORE-Laplacian).
- Claim type: THM (Thm 2.1 θ-dependent lower bound; Thm 4.1 row-wise large deviation; Thm 4.2 node-wise errors).
- Geometry: the node-wise membership error (a direction-type quantity) has per-node contribution
  ≍ min{K√K/(β_n√(nθ̄(θ̄ ∧ θ_i))), 1}, decreasing in θ_i and saturating once θ_i ≳ θ̄. **Low-degree nodes have
  noisier memberships.** b = ½ is called "universally" best because a degree-heterogeneity inflation factor
  δ(b, F_n) ≥ 1 equals 1 exactly at b = ½ (Sec 3).
- Read: PART.
- Critique: "universally favorable" compares upper-bound factors, not lower bounds per b. Contrast Park–Hao
  (D21), who find no uniformly best α under a Bayes-error criterion.

**[D30] Zhang & Rohe (2018)**, "Understanding regularized spectral clustering via graph conductance",
NeurIPS 2018. arXiv:1806.01468. Sparse graphs create small "dangling" trees; conductance and unregularised
spectral clustering are attracted to them; regularisation fixes this. Read: ABS. A finite-sample route by
which very low-degree structures, not communities, take over eigenvectors.

### C.5 Statistical-physics / network-science spectral line

**[D31] Martin, Zhang & Newman (2014)**, "Localization and centrality in networks", PRE 90, 052808.
DOI 10.1103/PhysRevE.90.052808; arXiv:1401.5093. Random graph plus one hub: the leading adjacency eigenvector
localises on the hub and its neighbours once the hub degree exceeds about c(c+1), with c the mean degree
(Sec II). The non-backtracking matrix avoids this. Claim type: HEUR/analytic (random-matrix resolvent
argument) + EMP. Read: PART. Shows that in heavy-tailed graphs the first ASE coordinate stops reflecting θ
smoothly and concentrates on hubs.

**[D32] Kawamoto & Kabashima (2015)**, "Limitations in the spectral method for graph partitioning:
detectability threshold and localization of eigenvectors", PRE 91, 062803. DOI 10.1103/PhysRevE.91.062803;
arXiv:1502.06775. Replica analysis of the (un)normalised Laplacian in sparse graphs: a gap to the Bayes
threshold even without localisation. Read: ABS.

**[D33] Zhang & Newman (2015)**, "Multiway spectral community detection in networks", PRE 92, 052808.
DOI 10.1103/PhysRevE.92.052808; arXiv:1507.05108.
- Operator: modularity-matrix eigenvectors scaled to vertex vectors r_i; vector partitioning.
- Claim type: derivation + EMP.
- Geometry: communities = directions; the method is "sensitive only to the direction and not the magnitude".
  Vertex vectors sum to zero (eq 16), so with unequal group sizes the largest group sits closest to the
  origin. Small-magnitude vectors = weak membership, and their directions are fragile (Sec IV).
- Read: PART.
- Critique: here magnitude also reflects group size and centring, not only degree. That is a confound for any
  norm–degree reading of centred operators.

**[D34] Dall'Amico, Couillet & Tremblay (2019)**, "Revisiting the Bethe-Hessian: improved community detection
in sparse heterogeneous graphs", NeurIPS 2019. arXiv:1901.09715.
- Operator: H_r = (r² − 1)I + D − rA at r = ζ. Model: sparse 2-class DCSBM, E θ = 1.
- Claim type: HEUR (a Bayesian / belief-propagation-motivated argument; "This claim is supported…") + EMP.
- Geometry: the informative eigenvector of H_ζ is claimed to align with the labels irrespective of θ.
- Read: PART.
- Critique: not a theorem. It is listed among the operators that remove degree, with lower evidential weight.

### C.6 Low-rank representability

**[D35] Seshadhri, Sharma, Stolman & Goel (2020)**, "The impossibility of low-rank representations for
triangle-rich complex networks", PNAS 117. DOI 10.1073/pnas.1911030117; arXiv:2003.12635.
- Model: edge probability max(0, min(v_i·v_j, 1)), with the same vector on both sides.
- Claim type: THM (Thm 1.2): if the expected number of triangles among vertices of expected degree ≤ c is
  ≥ Δn, then rank(V) ≥ min(1, poly(Δ/c))·n/lg²n. EMP: node2vec and others fail on low-degree triangles.
- Geometry: the proof sketch (Sec 2) uses vector lengths. Low-degree triangles need vectors of length about
  ≳ Δ/c, which conflicts with low degree; lengths are binned (Sec 3).
- Read: PART.
- Critique: shows that in symmetric dot-product models, norm, degree and local clustering are tightly
  coupled. Exact only for the truncated-linear link.

**[D36] Chanpuriya, Musco, Sotiropoulos & Tsourakakis (2020)**, "Node embeddings and exact low-rank
representations of complex networks", NeurIPS 2020. arXiv:2006.05592.
- Model: σ(XYᵀ) with X ≠ Y (logistic PCA).
- Claim type: THM (Thm 5: sparse graphs with Ω(c²n) triangles at low rank; Thm 6: any max-degree-c graph has
  an exact embedding in dimension 2c+1; Cor 7: preferential attachment) + EMP.
- Read: PART.
- Critique: a direct counterpoint to D35. The impossibility depends on tying the two factors, which bears on
  any norm argument for two-table (center/context) skip-gram embeddings.

### C.7 Bridges to random-walk / skip-gram embeddings

**[B1] Qiu, Dong, Ma, Li, Wang & Tang (2018)**, "Network embedding as matrix factorization: unifying
DeepWalk, LINE, PTE, and node2vec", WSDM. DOI 10.1145/3159652.3159706; arXiv:1710.02971.
- Claim type: THM (Thm 2.1–2.3 limits as walk length L → ∞; Cor 2.4).
- Geometry: DeepWalk with SGNS and unigram (degree-proportional) negatives implicitly factorises
  log(vol(G)/(bT)·Σ_{r=1}^T(D^{-1}A)^rD^{-1}). Eq 9 rewrites the inner matrix as D^{-1/2}U(T^{-1}ΣΛ^r)UᵀD^{-1/2}.
- Read: PART.
- Critique: the bridge from SGNS to the normalised-Laplacian/RW spectral family. It assumes the factorisation
  is exact (full rank, convergence); no geometry is derived.

**[B2] Zhang & Tang (2023)**, "A theoretical analysis of DeepWalk and node2vec for exact recovery of community
structures in stochastic blockmodels", IEEE TPAMI. DOI 10.1109/TPAMI.2023.3327631; arXiv:2101.07354 (titled
"Exact recovery of community structures using DeepWalk and node2vec").
- Operator: truncated SVD of M̃ = log(C_ij ΣC/(κΣ_iC_ij Σ_jC_ij)) (eq 2.7), the shifted PMI of walk
  co-occurrences with empirical unigram negatives. Theory for p = q = 1.
- Claim type: THM (Thm 1, convergence to M̃0; Thms 3–4, 2→∞ bounds and exact recovery for the SBM;
  Remark 7 and App A.4 for the DCSBM).
- Geometry: **App A.4: under the DCSBM, θ_i/p_i is constant within a community (p_i the expected degree), so
  D_P^{-1}ΘZ = ZΘ̃ and the population M0 = ZΞZᵀ is block-constant. Embedding rows converge to
  community-only values; degree goes nowhere.** This holds as long as max θ/min θ = O(1).
- Read: PART (Sec 2, Thm 1, Remark 7, App A.4).
- Critique: **this pre-empts the project's "degree-free optimum at unigram negative sampling" claim** for
  the matrix-factorisation surrogate. Two limits apply: the SVD surrogate rather than SGD, and bounded degree
  heterogeneity in the finite-sample statements.

**[B3] Davison & Austern (2023)**, "Asymptotics of network embeddings learned via subsampling", JMLR 24
(PDF header 2023, pp. 1–120). arXiv:2107.02363.
- Claim type: THM (Thm 3 SBM; Thm 10, convergence of averaged inner products to K*; Thm 16 for random walk
  plus unigram(α) sampling).
- Geometry: the random-walk plus unigram-α negative-sampling weight is
  f̃(λ,λ′,0) ∝ W(λ,·)W(λ′,·)^α + W(λ,·)^αW(λ′,·) (eq 13). For α = 1 the limit kernel is
  K* = log[W(λ_i,λ_j)E_W(1+k^{-1})/((1 − ρW)W(λ_i,·)W(λ_j,·))] (eq 17). [RD] With a degree-corrected graphon
  W = θθ′B, the θ's cancel in eq 17. For α ≠ 1 the symmetrised denominator θ_iθ_j^α + θ_i^αθ_j does not cancel.
- Read: PART.
- Critique: convergence is in averaged (1/n²)Σ|⟨ω_i,ω_j⟩ − K*| form. The authors' later paper notes this is
  "not sufficient to give guarantees on the individual embeddings", so **per-node norms are not
  controlled**. The negative-sampling term is symmetrised, which is not the same as a center-only vs
  context-only asymmetry.

**[B4] Davison, Morgan & Ward (2024)**, "Community detection guarantees using embeddings learned by
Node2Vec", NeurIPS 2024. DOI 10.52202/079017-0022 (per OpenAlex); arXiv:2310.17712.
- Claim type: THM (Thm 2 Gram convergence under scenarios (i)–(iii); Thm 3–4 and Cor 5, k-means
  consistency); EMP (α sweep; p, q sweep).
- Geometry: scenario (iii), DeepWalk with α = 1 on a DCSBM with θ ∈ [C^{-1}, C]: the minimisers' Gram
  ⟨u_i,v_j⟩ → M*_{c(i)c(j)}. **Community-only, degree-free.** It assumes balanced factors
  (UᵀU = VᵀV) and norm-bounded optimisation sets. The authors state that the results "require α = 1" for the
  DCSBM; other α (−1…1) only show similar empirical recovery.
- Read: PART.
- Critique: the second independent proof of the degree-free optimum. The balanced-factor assumption is a
  gauge choice. Norm bounds Ã_{2,∞} restrict the class. Guarantees are averaged, not per node.

**[B5] Lin, Sussman & Ishwar (2023)**, "Ergodic limits, relaxations, and geometric properties of random walk
node embeddings", IEEE TNSE. DOI 10.1109/TNSE.2022.3208520; arXiv:2109.04526. Expected two-community SBM: the
optimal Grammian of a nuclear-norm-relaxed objective has rank 1 (Thm 3). Empirically, embeddings are
Gaussian-like around the expected-graph embedding. No degree correction. Read: ABS + Thm 3 statement.

**[B6] Harker & Bhaskara (2024)**, "Convergence guarantees for the DeepWalk embedding on block models",
arXiv:2410.20248. SBM; even 1-d DeepWalk embeddings recover clusters. Read: ABS.

**[B7] Kojaku, Radicchi, Ahn & Fortunato (2024)**, "Network community detection via neural embeddings",
Nat. Commun. DOI 10.1038/s41467-024-52355-w; arXiv:2306.13400.
- Claim type: HEUR/analytic (spectral detectability of the linearised node2vec matrix) + EMP (LFR).
- Geometry: R̂_n2v = (2m/T)[Σ(D^{-1}A)^τ]D^{-1} − 1 (eq 5) is related to the normalised Laplacian.
  Discussion: "node2vec learns degree-agnostic embeddings", while "DeepWalk tends to learn node degree as the
  primary dimension" (citing Residual2Vec). Their DeepWalk matrix (eq 10) normalises by P(i)·(1/n), i.e. uses
  a uniform context base rate.
- Read: PART.
- Critique: **terminology clash.** "DeepWalk" here means the hierarchical-softmax / uniform-context
  objective. In B1, B2 and B4, "DeepWalk" means SGNS with unigram negatives, which is degree-free. These are
  not contradictory results, but citing across them without the definition misleads.

**[B8] Huang, Silva & Singh (2021)**, "A broader picture of random-walk based graph embedding", KDD '21.
DOI 10.1145/3447548.3467300; arXiv:2110.12344.
- Claim type: HEUR (Observations 1–3, assuming exact symmetric factorisation and an SBM-like picture) + EMP
  (Fig 7: degree–norm correlation on BlogCatalog and Airport).
- Geometry: with tied factors, PMI similarity gives ‖u‖² = log(2m[M^τ]_uu/deg(u)), the log self-return
  probability relative to stationarity, which approaches a constant as within-community mixing completes.
  "Norms for PMI embeddings are not directly related with node degrees." For autocovariance,
  ‖u‖² = (deg u/2m)([M^τ]_uu − deg u/2m), so norms track degree.
- Read: PART.
- Critique: heuristic, and correlation only. No curve shape is reported, so it cannot speak to an inverted-U.
  Relevant to the project because, under the tied gauge, the PMI norm² is a self-context-specificity
  quantity.

### C.8 Cross-lineage pointers (not reviewed)
- **Krioukov, Papadopoulos, Kitsak, Vahdat & Boguñá (2010)**, "Hyperbolic geometry of complex networks", PRE 82,
  036106. DOI 10.1103/PhysRevE.82.036106. Radial coordinate ↔ degree by model construction. TITLE.
- **Cheng & Mishne (2020)**, "Spectral embedding norm: looking deep into the spectrum of the graph Laplacian",
  SIAM J. Imaging Sci. DOI 10.1137/18M1283160; arXiv:1810.10695. The sum of squared normalised eigenvector
  entries over many eigenvectors separates small clusters from background. Here the norm carries
  cluster-vs-background membership, not degree. ABS.
- **Liu et al. (2025)**, "Norm augmented graph autoencoders for link prediction", arXiv:2502.05868. GNN
  autoencoder embedding norms vary with degree (low-degree nodes have smaller norms). Monotone as described,
  no inverted-U. ABS.

---
## D. Current understanding

### D.1 Established (with conditions)

1. **Population DCSBM geometry is exact and operator-indexed.** For P = ΘZBZᵀΘ of rank K, the eigenvector
   rows of P are θ̃_i·(community direction) (Lei–Rinaldo Lemma 4.1; Jin Lemma 2.1; GRDPG Sec 2.1.3;
   Athreya Def 9). Each operator then sets a monotone radial law along fixed community rays:

   | Operator | Radial law (population) | Source |
   |---|---|---|
   | ASE | norm ∝ θ_i | GRDPG Sec 1; Lyzinski Def 4.1 |
   | D^{-1/2}AD^{-1/2} (LSE) | norm ∝ √θ_i | Tang–Priebe estimand; GRDPG Sec 3.3; Qin–Rohe τ = 0 |
   | L_τ | norm² ∝ θ_i²/(θ_i + τ/W) | Qin–Rohe Lemma 3.2–3.3 |
   | D^{-α}AD^{-α} | norm ∝ θ^{1−α} | Park–Hao Cor 1 (preprint) |
   | D^{-1}A, D^{-1}AD^{-1}, SCORE ratios, row/ℓq normalisation | degree removed | Modell–RD Thm 4.1 / Cor 4.3; Gulikers; Jin; Qin–Rohe; Lei–Rinaldo; Lyzinski |

   Every law in the table is **monotone in θ**. Conditions: B of full rank K. The orthogonality of community
   directions (Qin–Rohe) needs B ≻ 0.
2. **Community → direction (ray) is exact at population level. The Euclidean angle between rays is intrinsic
   only when B ⪰ 0.** When B is indefinite, positions are identified only up to O(p,q). The ASE's Euclidean
   angles between community rays then depend on the degree distribution, while the hyperbolic angle does not
   (GRDPG Sec 2.2 + App A.2, demonstrated by simulation). Rays themselves are invariant under any linear map.
3. **Within-community vs pooled.** [RD, from the RDPG definition] Expected degree = n·x_iᵀx̄, so norm ∝ degree
   holds within a community, with a community-specific slope. Pooled norm–degree curves mix slopes.
4. **Finite-sample: degree goes into the noise, mostly the angular noise.**
   - Uniform 2→∞ consistency and row CLTs exist for ASE (GRDPG Thm 3–4), LSE (Tang–Priebe Thm 3.1–3.2;
     GRDPG Thm 6–7), RW (Modell–RD Thm 4.1–4.2) and D^{-α}AD^{-α} (Park–Hao Thm 1).
   - Angular/membership error worsens as degree falls: Lyzinski Lemma 4.2 (≤ 2β/c_min); Qin–Rohe Thm 4.4
     (m² in the denominator) and Remark 2; Modell–RD Cor 4.3 (variance ∝ 1/w_i, sparse regime); Ke–Wang
     Thm 2.1 / 4.2 (node-wise error decreasing in θ_i, saturating at θ̄).
   - In the LSE the first-order expansion contains an explicitly radial term ½(1 − d_i/t_i)X̃_i (Tang–Priebe
     Thm 3.1). The observed-vs-expected degree fluctuation moves the norm, not the direction.
5. **Identifiability of degree vs position is a convention, fixed differently in each sub-lineage.**
   - DCSBM: per-block scale (Karrer–Newman Σθ = 1; Lei–Rinaldo max ψ = 1; Jin θ_max ≤ g_0).
   - RDPG: O(d), which preserves norms and angles. GRDPG: O(p,q), which does not.
   - Latent-space models with additive effects: centring JZ = Z (Ma–Ma–Yuan). The distance ↔ inner-product
     reparametrisation α̃_i = α_i − ½‖z_i‖² shows that the degree/norm split is not intrinsic.
   - Without a dedicated degree parameter, degree is absorbed by geometry: length in the projection model
     (Hoff 2002 Sec 2.2); centrality, i.e. a hub-and-spokes layout, in the distance model (Krivitsky 2009,
     empirical).
6. **Bridge to SGNS (Q5): at population level, with unigram (α = 1) negatives, the DeepWalk/node2vec objective
   is degree-free under the DCSBM.**
   - Zhang–Tang: App A.4, SVD surrogate.
   - Davison–Morgan–Ward: Thm 2 scenario (iii), loss minimisers with balanced factors.
   - Davison–Austern: eq 17, graphon kernel.
   - This parallels the RW-Laplacian results through Qiu et al.'s D^{-1}(·)D^{-1} structure.
   - Conditions: bounded degree heterogeneity (max θ/min θ = O(1) or θ ∈ [C^{-1}, C]); averaged (not
     per-node) control in B3/B4; no SGD dynamics.

### D.2 Contested or condition-dependent

1. **Which normalisation is "best"?** Two Truths (D11: LSE for affinity, ASE for core-periphery; Chernoff,
   2-block SBM), Ke–Wang (b = ½ "universally favorable", upper-bound factor, DCMM) and Park–Hao (no uniform
   winner; Bayes error after spherical normalisation) use different criteria and models. There is no single
   ranking.
2. **Can low-rank dot-product embeddings carry degree heterogeneity and local clustering at once?** Seshadhri
   et al. (symmetric truncated dot product: no) vs Chanpuriya et al. (asymmetric logistic: yes, rank 2c+1).
   The answer depends on tied vs untied factors and on the link function.
3. **Bethe-Hessian degree insensitivity** (Dall'Amico et al.) rests on a heuristic plus simulations, not a
   theorem.
4. **"DeepWalk learns degree"** (Kojaku et al. 2024, via Residual2Vec) vs **"DeepWalk is degree-free under the
   DCSBM"** (Zhang–Tang; Davison et al.). This is a terminology conflict over different objectives that share
   a name, not an empirical contradiction. A citation that does not say which objective it means will be
   misread.
5. **Radial signature of degree**: inner-product and projection models put degree in a large norm; distance
   models put it in centrality, a small distance to the centre. Both are "latent space models".

### D.3 Unknown (no result found in this lineage)

1. A finite-sample **bias** of row norms as a function of degree for any operator. Existing CLTs centre on the
   population value and give degree-dependent variance only. The Tang–Priebe radial term is mean-zero at first
   order. Liu–Wang–Wang's truncation bias (preprint) is the only deterministic distortion result, and it has
   not been specialised to norms vs angles.
2. **Any non-monotone (inverted-U) norm–degree relation** in a statistical or spectral embedding (see F3).
3. The population geometry of the **unnormalised Laplacian D − A** under the DCSBM. Not found. [RD] Its
   population matrix diag(θ_i c_{z_i}) − ΘZBZᵀΘ does not factor as Θ(·)Θ, so a ray structure is not expected.
   This is unverified.
4. **Unigram exponent α ≠ 1** under the DCSBM. Davison–Austern give the kernel formula (eq 13). No paper
   derives its geometry (norm vs angle); Davison–Morgan–Ward only simulate.
5. **Heavy-tailed, sparse regimes** (bounded mean degree, power-law θ). The theorems above mostly exclude them.
   Only localisation results exist (Martin–Zhang–Newman; Zhang–Rohe; Kawamoto–Kabashima).

---

## E. Gaps (what this lineage cannot currently answer, and why)

| # | Question | Why unanswered |
|---|---|---|
| G1 | How does E‖X̂_i‖ − ‖X_i‖ depend on θ_i (sign and size) for ASE/LSE/RW at finite n? | **Missing theory.** CLTs give first-order variance only; second-order per-row bias terms are not derived (eigenvalue-bias results exist in RMT but are not translated into per-node norm vs degree). |
| G2 | Does degree leak into the direction of an individual node (not just the degree distribution into inter-ray angles)? | **Missing theory.** At population level it cannot happen in the DCSBM (rays). Finite-sample angular bias, as opposed to variance, is uncharacterised; Liu–Wang–Wang suggest a truncation mechanism but give no DCSBM norm/angle decomposition. |
| G3 | What is the norm law for **two-factor** (center/context) embeddings under a free GL(d) gauge? | **Missing theory.** The statistical lineage fixes gauge via symmetric factorisation (O(d) or O(p,q)); the skip-gram bridges assume balanced factors (B4) or tied factors (B8). No paper studies how the gauge choice changes the norm–degree curve. |
| G4 | Norm–degree laws when max θ/min θ → ∞ (power-law degrees). | **Missing theory, plus excluded by assumption.** B2 and B4 require bounded θ ratios; Lei–Rinaldo pay ν_k; localisation sets in for hub degree ≳ (mean degree)². |
| G5 | Geometry of SGD-trained skip-gram (not the optimum). | **Out of scope for this lineage.** Every result concerns population matrices, SVD surrogates, or exact minimisers of losses. None models optimisation (the project's "exposure" branch has no counterpart here). |
| G6 | Empirical norm–degree **curves** (not correlations) for ASE/LSE/RW on real graphs with controls (degree-preserving null, within-community conditioning). | **Never measured** in the papers found. Huang et al. report correlations only; Qin–Rohe and the GRDPG paper show scatter plots of rays. |
| G7 | node2vec p, q effects on norms. | **Never theorised.** B2 theory is p = q = 1; B4 simulates p, q ∈ {0.5, 1, 2} for clustering accuracy only. |
| G8 | Unnormalised Laplacian under the DCSBM. | **Missing theory** (D.3.3). |

---

## F. Project-adjacent checks

**F1. Which operators provably put degree in the norm and community in the direction, which remove degree, and
which mix degree into directions?** — **YES (population), PARTIAL (finite sample).**
- *Degree → norm, community → direction (population, exact):*
  - ASE (Lei–Rinaldo Lemma 4.1; GRDPG Sec 2.1.3; Lyzinski Def 4.1; Athreya Def 9).
  - LSE (Tang–Priebe estimand, Thm 3.1; GRDPG Sec 3.3).
  - Regularised L_τ (Qin–Rohe Lemma 3.3: norm² = θ^τ/Σθ^τ; blocks orthogonal if B ≻ 0).
  - D^{-α}AD^{-α} for α < 1 (Park–Hao Cor 1; preprint).
- *Remove degree:*
  - RW Laplacian D^{-1}A (Modell–RD Thm 4.1, Cor 4.3; estimand X/t).
  - D^{-1}AD^{-1} (Gulikers et al.; Park–Hao α = 1).
  - SCORE ratios (Jin Lemma 1.1 / 2.1; Ke–Jin: cone → simplex).
  - Row normalisation / spherical projection (Qin–Rohe; Lei–Rinaldo; Lyzinski).
  - Spherical coordinates (Sanna Passino et al.).
  - Bethe-Hessian at r = ζ (heuristic only).
  - All of these remove degree from the location only. **Degree stays in the variance** (Modell–RD Cor 4.3;
    Ke–Wang; Lyzinski Lemma 4.2).
- *Mix degree into directions:*
  - (a) The **degree distribution** enters Euclidean inter-community angles of the ASE when B is indefinite
    (GRDPG App A.2, Fig 12; mechanism Sec 2.2 / Agterberg et al. Thm 2). It does not enter hyperbolic angles.
  - (b) Finite-sample truncation bias from a degree-heterogeneous variance profile (Liu–Wang–Wang Prop 2.1;
    preprint).
  - (c) Sparse heavy-tailed graphs: eigenvectors localise on hubs (Martin–Zhang–Newman) or dangling trees
    (Zhang–Rohe), so coordinates track degree extremes rather than communities.
  - (d) Unnormalised Laplacian: NO-FOUND.
  - No result shows an individual node's population direction depending on its own θ in the DCSBM. It cannot,
    by the ray structure.

**F2. Results quantifying finite-sample departures of row norms from population values?** — **PARTIAL.**
- Variance results exist; bias results were not found.
- Tang–Priebe Thm 3.1: a radial perturbation ½(1 − d_i/t_i)X̃_i in the LSE.
- Degree-dependent CLT covariances: Modell–RD Cor 4.3 (∝ 1/w_i, sparse regime); Park–Hao Thm 1 (α-dependent
  shape, preprint); GRDPG Thm 4/7.
- Angular error bounds ∝ 1/min norm: Lyzinski Lemma 4.2; Qin–Rohe Thm 4.4 / Remark 2.
- Node-wise membership error decreasing in θ_i: Ke–Wang Thm 2.1, 4.2.
- Deterministic truncation bias: Liu–Wang–Wang (preprint).
- **No paper found that gives a biased mean norm for low-degree nodes**, i.e. a systematic inflation or
  deflation of ‖X̂_i‖ relative to ‖X_i‖ as a function of θ_i. Searched: OpenAlex K1, K2, K12, K15, K16 (K17
  failed with 429); arXiv A3, A4; forward screens of Qin–Rohe, GRDPG, SCORE and the Athreya survey.

**F3. A non-monotone (inverted-U) degree–norm relation reported in any statistical/spectral embedding?** —
**NO-FOUND.**
- Searched: OpenAlex K4, K13, K14, K15, K16; arXiv A1, A2, A5, A6, A10, A11; web W1, W2; manual screening of
  the 185 regex-flagged forward-citation titles plus 100 Hoff-2002 citers.
- Every population law found is monotone in θ (table in D.1.1).
- Closest items:
  - Huang et al. 2021, PMI norm² = log self-return probability relative to stationarity: claimed roughly
    degree-independent; only a correlation is reported.
  - Krivitsky 2009 / Hoff 2002 distance models: degree ↔ small radius about the centre, monotone with the
    opposite sign.
  - Zhang & Newman 2015: magnitude reflects membership strength and group size, not a degree curve.
- Caveat: the regex screen and sweeps may miss a curve shown in a figure without being mentioned in a title
  or abstract.

**F4. Is degree identifiable separately from position in latent-space models with explicit degree parameters?
How is rotation/scale fixed, and does the convention change which part of the geometry carries degree?** —
**YES (conditionally), and YES the convention matters.**
- Ma–Ma–Yuan: identifiable under centring JZ = Z; Z is then unique up to a common orthogonal transform. The
  distance ↔ inner-product map α̃_i = α_i − ½‖z_i‖² moves degree between α and ‖z‖.
- Krivitsky 2009: δ_i separates degree from Z, but the posterior shows strong position–δ trade-offs (block
  MCMC updates, Sec 3.2). Without δ, degree is carried by position.
- Hoff 2002: the projection model writes activity as vector length (Sec 2.2). The distance model is
  identified up to rotation/reflection/translation, the projection model up to rotation/reflection.
- DCSBM: θ is identified only after a per-block normalisation (Karrer–Newman eq 15; Lei–Rinaldo
  max ψ = 1; Jin θ_max ≤ g_0). Changing it rescales norms per community.
- RDPG: O(d), so norms and angles are intrinsic.
- GRDPG: O(p,q), so norms and Euclidean angles are not intrinsic. Degree distribution changes the Euclidean
  ray angles; rays and hyperbolic angles are invariant (GRDPG Sec 2.2, App A.2; Agterberg et al. 2020).
- For two-factor embeddings, Davison–Morgan–Ward assume balanced UᵀU = VᵀV (a gauge choice), and Chanpuriya
  et al. show untying the factors changes what low rank can represent.

**F5. Which of these results have been explicitly connected by later papers to random-walk / skip-gram
embeddings?** — **YES (several), with gaps.**
- Qiu et al. 2018: DeepWalk/node2vec ↔ D^{-1}-normalised random-walk matrices and the normalised Laplacian
  (Thm 2.3, eq 9).
- Zhang & Tang 2023: SBM/DCSBM + RDPG-style 2→∞ perturbation theory applied to node2vec MF; degree cancels
  under the DCSBM (App A.4). The authors include Minh Tang of the GRDPG line.
- Davison & Austern 2023: graphon / latent-position framework; Krein inner products mirror the GRDPG's
  I_{p,q}.
- Davison, Morgan & Ward 2024: DCSBM, α = 1.
- Lin, Sussman & Ishwar 2023 (Sussman of the ASE line): SBM, expected-graph Grammian.
- Harker & Bhaskara 2024: SBM.
- Kojaku et al. 2024: node2vec matrix ↔ normalised Laplacian, detectability.
- Huang et al. 2021: PMI vs autocovariance norms.
- Seshadhri et al. 2020 and Chanpuriya et al. 2020 test node2vec / DeepWalk-type embeddings empirically
  against their low-rank results.
- **Not connected:**
  - None of the eight seeds mentions node2vec or DeepWalk (full-text grep; Modell–RD cite node2vec only for a
    dataset).
  - No paper connects the RW-Laplacian degree removal (Modell–RD) or the D^{-α} continuum (Park–Hao)
    explicitly to the unigram exponent of skip-gram negative sampling.
  - The GRDPG O(p,q) angle-distortion result has not been carried over to SGNS embeddings, even though SGNS
    PMI matrices are generally indefinite. Davison–Austern's Krein inner product is the nearest point of
    contact.

---

## Appendix: file locations
- Downloaded full texts (untrusted data): `/private/tmp/claude-502/-Users-fjb5wj--claude-spares-spare-kfiD7W/48f38424-b2f2-4926-b6b7-e83dc3ae4bf2/scratchpad/litreview/downloads/latent_spectral/<n>/paper.{pdf,txt}`
  (101 Qin–Rohe; 102 Lei–Rinaldo; 103 SCORE; 104 GRDPG; 105 Modell–RD; 106 Sanna Passino; 107 Two Truths;
  108 Tang–Priebe; 109 Athreya survey; 110 Ma–Ma; 121 Hoff 2002; 122 Krivitsky 2009; 131 Hoff 2008;
  132 Hoff AME; 133 Koo et al.; 134 Agterberg et al.; 135 Seshadhri; 136 Chanpuriya; 137 Zhang–Tang;
  138 Davison–Austern; 139 Davison–Morgan–Ward; 140 Qiu NetMF; 151 Ke–Wang; 152 Ke–Jin; 153 Park–Hao;
  154 Dall'Amico; 155 Lin–Sussman–Ishwar; 156 Kojaku 2024; 157 Cheng–Mishne; 158 Liu–Wang–Wang;
  161 Karrer–Newman; 162 Rohe–Chatterjee–Yu; 163 Lyzinski; 170 Huang KDD21; 172 Zhang–Rohe;
  173 Martin–Zhang–Newman; 174 Kawamoto–Kabashima; 175 Du–Tang; 180 Gulikers; 181 Rubin-Delanchy 2020;
  182 Zhang–Newman). OpenAlex JSON in dirs 1–60.
- Scripts: `/private/tmp/claude-502/-Users-fjb5wj--claude-spares-spare-kfiD7W/48f38424-b2f2-4926-b6b7-e83dc3ae4bf2/scratchpad/litreview/scripts_latent/` (oa.py, screen.py, arx.py, arxabs.py, arxsum.py, xref.py, count_union.py).
