# Theory check for rewrite plan v2, Step 2 (2026-12-18)

Sources downloaded to `research/theory/dl/` (pdftotext). Numerics: `research/theory/check.py`, output `research/theory/check_out.txt` (uses repo `scripts/sampled_target/target.py::expected_counts`, repo .venv, read-only).
Toy: n=120, K=3 DCSBM, theta ~ Pareto(2)+0.3, W=5 shrinking, k=5, L=40 unless stated. Expected BA: A = k k^T / sum(k), k ~ Pareto(1.5)+1.

## 1. Levy & Goldberg 2014 — correct with conditions
Source: NeurIPS 2014, Sec. 3.1, Eqs. (3)-(6), opened. They derive, per pair, w·c = log(#(w,c)|D| / (#w #c)) − log k, assuming each dot product can be set independently ("sufficiently large dimension", i.e. full rank) and negatives from the **empirical unigram** P_D(c) = #c/|D| (exponent 1). They note word2vec uses the ^0.75 smoothed distribution and that PMI can be modified accordingly, but Eq. (6) is for exponent 1. Derivation also ignores the possibility of drawing the positive as a negative (no exclusion) and uses expected negative counts.
Safe wording: "For unigram (α=1) negatives and unconstrained dot products, the minimizer of the expected SGNS loss is the shifted PMI log(#(w,c)|D|/(#w #c)) − log k [Levy–Goldberg 2014, Sec. 3.1]."

## 2. Qiu et al. 2018 (NetMF, WSDM) — correct with conditions
Source: arXiv 1710.02971, Theorem 2.3 (DeepWalk), built on Thms 2.1–2.2; proof in appendix via Bernstein LLN (Lemma 6.1). Opened. Conditions stated in text: graph undirected, connected, non-bipartite (unique stationary π = d/vol(G)); walk length L → ∞ (convergence in probability of sample co-occurrence counts — walks converge to stationarity, so the start law drops out only in the limit); **fixed** window T (pairs at every distance r ≤ T weighted equally; no shrinking-window weights); negatives from P_N(j) = d_j/vol(G), i.e. degree = unigram with α=1; no subsampling; full-rank (Levy–Goldberg) step. Closed form: log( vol(G)/(bT) Σ_{r=1}^T (D^{-1}A)^r D^{-1} ), b = #negatives.
Safe wording: "In the limit L→∞, with a fixed window T, b negatives drawn ∝ degree and no subsampling, DeepWalk's full-rank optimum is log(vol(G)/(bT) Σ_r (D^{-1}A)^r D^{-1}) [Qiu et al. 2018, Thm 2.3]."

## 3. Davison et al. 2024 Lemma S9 — correct with conditions; plan's BA statement is a fair extension, not a citation
Paper: A. Davison, S. C. Morgan, O. G. Ward, "Community Detection Guarantees Using Embeddings Learned by Node2Vec" (arXiv 2310.17712; NeurIPS 2024 per plan, venue not verified in the PDF text I read). Lemma S9 (supplement, near Eq. S51), opened: under Scenario (i) (DeepWalk, SBM, θ constant) or (iii) (DeepWalk, **α = 1**, DCSBM with θ ∈ [C^{-1}, C], ρ_n ≫ log n/n), the minimizer of their (asymptotic, sampled-graph) population risk is M* = Π_C M̃*_α Π_C^T, i.e. a **block-constant** K×K matrix lifted to nodes; θ cancels. For d ≥ rank(M̃*), (U,V) minimizes iff UV^T = M*. Their walks start from a uniformly chosen edge (degree-proportional start; text near line 302). α ≠ 1 in DCSBM is deferred to their Appendix F (not read). Note: they state the result for the row and column sides together (M* block constant), so at α=1 degree cancels from **both** sides, not just the centre side.
"Identical optimal rows on expected BA = one-community case": at α=1 and degree starts, K=1 gives M* constant, so yes as a corollary. But Lemma S9 is for random graphs (asymptotic), not the expected graph with finite L, shrinking window, α≠1, subsampling, or Gensim's exclusion; the extension to those is ours (see 6). Safe wording: "At α=1 Lemma S9 of Davison et al. gives a block-constant optimum for DeepWalk on a DCSBM; the expected BA graph is its one-block case. We show the row equality holds also for α≠1, shrinking windows, finite L and subsampling (degree-proportional starts)."

## 4. Qin & Rohe 2013; Jin 2015 — correct
Qin–Rohe (arXiv 1309.4111, NeurIPS 2013), Lemma 3.3, opened: population regularized Laplacian L_τ under DCSBM has rank K, X_τ = Θ_τ^{1/2} Z (Z^TΘ_τZ)^{-1/2} U; same-block rows "point in the same direction, but with different lengths", ||X_τi|| ∝ sqrt(θ_τi); row-normalized X*_τ = ZU. Explains the "star shape".
Jin (SCORE, arXiv 1211.5803, Ann. Stat. 2015), abstract and Sec. 1 opened: entrywise ratios η_{k+1}(i)/η_1(i) of leading eigenvectors of A remove degree heterogeneity ("largely ancillary"); ratios depend on community only (up to overall intensities).
Safe wording: "In population spectral embeddings of the DCSBM, a node's row has direction fixed by its block and length set by its degree parameter [Qin–Rohe 2013, Lemma 3.3]; SCORE removes θ by eigenvector ratios [Jin 2015]."

## 5. Expected DCSBM: log(J/N) = log G_{b_i b_j} + (1−α) log θ_j + const — approximately; exact only for the version without the −J term
Derivation. A = ΘZBZ^TΘ (diagonal kept). d_i = θ_i c_{b_i}, P_ij = θ_j B_{b_ib_j}/c_{b_i}, so for r ≥ 1, P^r_ij = θ_j F^{(r)}_{b_ib_j}. Stationary π_i = θ_i c_{b_i}/vol. With s_t = π for all t: J_ij = RN Σ_r ρ_r (L−r)[π_iP^r_ij + π_jP^r_ji] = θ_iθ_j H_{b_ib_j} — exact at any finite L and any window weights ρ_r (L enters only via block-independent (L−r)). Token counts ∝ π, so q_j ∝ (θ_j c_{b_j})^α. M_i = Σ_j J_ij = θ_i h_{b_i}. Gensim exclusion: N_ij = k q_j (M_i − J_ij). Hence
  log J_ij/N_ij = log H_{b_ib_j} − α log c_{b_j} + (1−α) log θ_j − log h_{b_i} − log(1 − θ_j H_{b_ib_j}/h_{b_i}) + const.
All terms are block-level except the last, which is −log(1 − J_ij/M_i): it depends on θ_j, is O(θ_j/Σ_l θ_l) and largest for hubs. So the claim is **exact for log(J/(N + k q J))** (i.e. without exclusion), approximate for Gensim's N.
Subsampling: Σ_l P_il(1−κ_l)P_lj is still θ_j × (block function), so J_ij = θ_iκ_iθ_jκ_j H'. Gensim's table q uses raw (pre-subsampling) counts, so the formula gains **+ log κ_j**, which depends on θ_j: the stated form breaks unless κ ≡ 1 (stated form holds with (1−α)log θ_j + log κ_j).
Numerics (max residual after removing block means, α=0.75; α=1 same):
| case | stated form | without −J term |
|---|---|---|
| stationary starts, self-loops kept, κ=1 | 0.249 | 1.3e-15 (exact) |
| self-loops removed (A_ii=0) | 0.578 | 0.592 |
| uniform starts, L=40 / L=400 | 0.255 / 0.249 | 0.0167 / 0.0018 (∝ 1/L) |
| subsampling, no log κ term | 1.51 | 1.53 |
| subsampling, with + log κ_j | 0.050 | 2.9e-15 (exact) |
(n=120, so the −J and self-loop effects are large; both shrink like θ/vol as n grows — not checked at larger n.)
What breaks it: (a) the −J exclusion term (O(J_ij/M_i)); (b) removing self-loops (A no longer exactly ΘZBZ^TΘ); (c) uniform starts (s_0 not ∝ θ; relative error decays ~1/L); (d) subsampling unless log κ_j is added; finite L alone does **not** break it under stationary starts.
Safe wording: "For the expected DCSBM with self-loops, walks started from the stationary law and no subsampling, log J_ij − log(k q_j M_i) = log G_{b_ib_j} + (1−α) log θ_j + (row constant), exactly, at any L and window. Gensim's exclusion of the positive from negatives adds −log(1 − J_ij/M_i), of order θ_j/Σθ."

## 6. Expected BA: all optimal rows equal — correct (degree starts); uniform-start differences small and ∝ 1/L
One block, θ = k: by 5, J_ij/(k q_j M_i) depends on j only, and J_ij/M_i = θ_jH/h is independent of i, so S_ij := log(J_ij/N_ij) = φ_j + const (independent of i) **including** the −J term and subsampling, any α, any window, any L. Full-rank optimum S = 1φ^T is rank 1; its balanced factors have identical rows u_i (norm flat). Numerics: max_ij |S_ij − S_0j| = 9e-16 (κ=1), 4e-15 (subsampling), α=1 and 0.75.
Uniform starts: row spread of S = 0.011 (L=10), 4.9e-4 (L=40), 4.5e-6 (L=400) at n=120 (≈0.015 / 4.8e-4 / 3.8e-6 with subsampling). These are spreads of the score matrix, not of norms; the paper's "degree-bin medians differ ≤0.6%" was not re-derived here (not checked: depends on its n, L, and on the rank-d optimum).
Safe wording: "On the expected BA graph with walks started in proportion to degree, every row of the expected score matrix is identical for any window, α, L and subsampling rate (exact); uniform starts add row differences that vanish as L grows."

## 7. Corpus optimum O_C
(a) Correct. Pair loss J log σ(x) + N log σ(−x) with J=0, N>0 is strictly decreasing in −x, infimum at x→−∞; the full-rank minimizer does not exist. At rank d a minimizer may also fail to exist (scores can diverge along a direction) — not checked; do not claim rank-d existence.
(b) Correct for the objective: scaling (J,N) by E scales the loss by E, minimizer unchanged. Caveat: true only if each epoch reproduces the same counts; Gensim redraws shrinking-window widths, subsampling and negatives each epoch, so realized per-epoch counts differ — the statement is exact for expected-over-draws counts given the token sequence, not for realized ones.
(c) Correct about Gensim, but misattributed. word2vec_inner.pyx (Gensim 4.4.0 in .venv), `w2v_fast_sentence_sg_neg` (~lines 213–240): `if f_dot <= -MAX_EXP or f_dot >= MAX_EXP: continue`, MAX_EXP = 6 — the update is skipped for **both** labels, including a positive pair at x ≤ −6 or a negative at x ≥ +6 (wrong side, gradient silently zero). Also σ is a 1000-entry lookup table. This makes Gensim's update field zero there, so training can stall at points that are not minimizers. It does **not** change the loss or its minimizer; if O_C is defined as the minimizer of the expected loss it is unaffected; if O_C is defined via Gensim's effective dynamics, its fixed points are non-unique. Non-uniqueness of the loss minimizer itself comes from the gauge (UV^T only identified) and from (a), not from the ±6 skip.
Safe wording: "Gensim skips any update with |u·v| ≥ 6 (word2vec_inner.pyx, MAX_EXP=6), for positive and negative pairs alike; its stationary points therefore include non-minimizers of the loss."

## 8. Balanced gauge — correct; not node-local
For M = UV^T with SVD M = PΣQ^T (rank d), balanced factors U = PΣ^{1/2}R, V = QΣ^{1/2}R (R orthogonal) satisfy U^TU = V^TV = R^TΣR. Then ||u_i||^2 = (PΣP^T)_ii = ((MM^T)^{1/2})_ii, ||v_j||^2 = ((M^TM)^{1/2})_jj. Numeric: U^TU − V^TV = 4e-14; norm formula error 2e-7 (eigh sqrt of zero eigenvalues); rotation invariance 5e-15. Not node-local: the matrix square root mixes all rows, so ||u_i|| depends on the whole score matrix, not on row i alone. (Balanced factors are unique up to R only when singular values are distinct; norms are R-invariant regardless.)
Safe wording: "In the balanced gauge U^TU = V^TV, the norms are ||u_i||^2 = [(MM^T)^{1/2}]_ii, a function of the whole score matrix M, not of row i alone."
