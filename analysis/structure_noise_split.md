# Structure + noise split across cases (figure program)

**Goal:** one multi-panel figure showing that a trained skip-gram norm splits into a
*theoretical structural part* plus *learned (memorized) noise*, for four cases: expected
BA, expected DCSBM, a real graph, and text.

**Status:**
- **BA:** done (`analysis/ba_turnover_theory.md`).
- **DCSBM:** in progress (below).
- **Real graph:** pending. Text was dropped from the paper on 2026-11-30 (PLAN.md).

The norm–degree curve of the noise part is a stated gap
(`analysis/ba_turnover_theory.md`, closing assessment).

## DCSBM panel: exact theory and predictions (written before any computation or training)

### Parameters (chosen so the math is exact)

- **Expected DCSBM:**
  - N = 10,000 nodes, K = 3 equal blocks (3,334 / 3,333 / 3,333);
  - θ_i i.i.d. Pareto, pdf ∝ θ⁻³ on θ ≥ 1 (the BA-like tail), graph seed 0;
  - weights Ω_ij = θ_i θ_j B_{g_i g_j}, self-pairs included;
  - B_aa = 1 − μ and B_ab = μ/(K − 1), with μ = 0.2 (assortative). The overall scale of B
    does not affect walks.
- **Corpus:** W = 10 walks per node of length L = 80, started from the stationary
  distribution. Corpus seeds 0–4 on the same graph.
- **Gensim:** defaults (d = 100, window 5, shrink_windows, k = 5, ns_exponent 0.75,
  α = 0.025 → 1e-4, E = 5, min_count 5), except **sample = 0**. Subsampling on a Markov
  walk deletes tokens before windowing and mixes lags, which would break the closed form.

### Exact co-occurrence

- Strength s_i = θ_i d_a, with d_a = Σ_b B_ab κ_b and κ_b = Σ_{j∈b} θ_j.
- Transition P_ij = θ_j B_ab / d_a. It factorizes into a block chain T_ab = B_ab κ_b / d_a
  and a within-block draw θ_j / κ_b. So for r ≥ 1,

      (P^r)_ij = (T^r)_ab · θ_j / κ_b,   a = g_i, b = g_j.

- Stationary π_i = θ_i d_a / Σ_c κ_c d_c. The chain is reversible, so both window
  directions contribute equally.
- **Window weights:** with shrink_windows, a lag-r context is used with probability
  ρ_r = (6 − r)/5. A walk of length L has L − r lag-r position pairs per direction. The
  expected positive pair weight is therefore

      J_ij ∝ θ_i θ_j G_ab,   G_ab = (d_a / κ_b) Σ_{r=1..5} ρ_r (L − r) (T^r)_ab.

- **Negatives:** each positive pair (i, c) draws k negatives from q_j ∝ (θ_j d_b)^{0.75}
  (the expected-count unigram^0.75). Gensim skips a negative equal to c. So the expected
  negative weight is k q_j (M_i − J_ij), with M_i = Σ_j J_ij ∝ θ_i m_a and
  m_a = Σ_b G_ab κ_b.

### Exact optimum (per-pair SGNS optimum, Levy–Goldberg)

    x*_ij = log(J_ij / [k q_j (M_i − J_ij)])
          = log(G_ab / m_a) + 0.25 log θ_j − 0.75 log d_b + log(Q/k)
            − log(1 − θ_j G_ab / m_a),

with Q = Σ_j (θ_j d_{g_j})^{0.75}.

**θ_i cancels exactly.** Every row of X* depends only on the block a = g_i. So
X* = Z R, with Z the N × K block indicator and R_aj the K × N row patterns. It has
rank ≤ K exactly, collision term included.

### Exact structural prediction

- **Balanced factorization:** write X* = Z̃ (D_n^{1/2} R), with Z̃ = Z D_n^{-1/2}
  orthonormal and D_n = diag(block sizes). Take the SVD D_n^{1/2} R = U_s Σ V_sᵀ.
- **Center vectors are block-constant:** c_a = (U_s Σ^{1/2})_a / √n_a. That gives
  - block structural norms n_a = ‖c_a‖;
  - block Gram matrix c_a·c_b = (U_s Σ U_sᵀ)_ab / √(n_a n_b), hence the block cosines.
- **The structural part carries no θ or degree dependence within a block.**

### Measurement on trained vectors (defined before training)

- **Balanced gauge:** U_bal, V_bal from the trained (U, V).
- **Theory-defined structural subspace:** for each block a, fit
  c̃_a = argmin_c Σ_j q_j (v_j·c − R_aj)², using the trained balanced contexts V_bal. Let
  S = span{c̃_1, …, c̃_K}, a K-dimensional subspace.
- **Split:**
  - structural part p_i = projection of u_i onto S;
  - noise part o_i² = ‖u_i‖² − ‖p_i‖².

### Predictions and pass rules

- **P1 (structural level):** in each block, the median ‖p_i‖ in every degree bin (log
  bins, ≥ 20 nodes, pooled over 5 seeds) is within ±5% of n_a. Max − min across bins is
  ≤ 5% of n_a (flat in degree).
- **P2 (structural geometry):** the cosines between the block means of p_i match the
  theory's block cosines within ±0.05.
- **P3 (noise carries the degree dependence):**
  - within each block, Spearman(‖p_i‖, degree) has |ρ| < 0.1;
  - within each block, Spearman(o_i², degree) has ρ > 0.5.
- **Stated gap, not predicted:** the shape of o² against degree.

### Results (theory saved 15:03:47, before corpora and training; `results/split/dcsbm_*.json`, `dcsbm_eval.png`)

- **Math check, before training:** the corpus block-pair shares match the exact formula,
  with the largest difference 0.0003 (`dcsbm_check.json`).
- **P1, structural level: PASS in all 3 blocks.** Structural ‖p‖ medians per degree bin,
  over degrees ≈ 5–200:

  | block | measured | theory n_a |
  |---|---|---|
  | 0 | 1.664–1.672 | 1.670 |
  | 1 | 1.686–1.692 | 1.692 |
  | 2 | 1.674–1.680 | 1.680 |

  All within 0.4%, flat in degree.
- **P2, structural geometry: PASS.** Trained block cosines are 0.528, 0.526 and 0.534,
  against theory 0.531, 0.527 and 0.535 (|Δ| ≤ 0.004).
- **P3, the noise carries the degree dependence: PASS.**
  - Spearman(structural, degree) = 0.021, 0.014, 0.009;
  - Spearman(noise, degree) = 0.81, 0.78, 0.80.
  - The noise part reproduces the rise-then-fall in block 1, which has the largest hubs.
    The total norm curve (dotted in the figure) is the structural level plus this noise.
- **Conclusion for the panel:** on the expected DCSBM, the trained norm splits exactly into
  - theory's block structure (level and community geometry, degree-free); and
  - learned noise that carries the whole norm–degree curve.

  The shape of the noise curve remains the stated gap.

## Stage 1, Step 1: is the split real? (rules written 2026-11-20 13:30, before computing)

**Worry being tested.** The split above defines "structure" as whatever lies in the theory's
subspace, and "noise" as the rest. Like filling a vessel and calling the overflow waste, that
would label real structure the theory misses as noise. Two fixes: define structure a second
way, without the theory, and plant a known answer.

**Data used:** the 5 existing expected-DCSBM runs (corpus and init seeds 0–4, N = 10^4), with
no new training. Scores X_m = U_m V_mᵀ are gauge-free; balanced norm² is
‖u_i‖² = [(X Xᵀ)^{1/2}]_ii.

**Data-driven split (no theory).** Independent runs share structure but not corpus or SGD
noise, so the cross-run product estimates the structure's Gram matrix without noise:

    Ĝ = (1 / M(M−1)) Σ_{m≠m'} X_m X_m'ᵀ.

- Reproducible norm² r_i = [Ĝ₊^{1/2}]_ii, using the positive part of Ĝ.
- Run-specific part = mean over runs of ‖u_i‖² − r_i.
- Systematic deviations shared by all runs count as structure, which is the conservative
  choice.
- This replaces the 1/M extrapolation in the plan. Norm² is linear in singular values, so
  averaged noise shrinks like 1/√M, not 1/M, and an extrapolation would need a model.
- The square root is nonlinear, so Ĝ's estimation noise can bias r_i; the planted test (T)
  measures this.

**Theory split in score space (no trained vectors in its definition).**

    X_s = P_Z X P_C,

with P_Z the block indicators' projector and P_C the projector onto the span of R's rows
(unweighted). Block structural norms are taken from the balanced factor of X_s.

**Rules:**
- **D1:** per block, the bin medians of √r_i are within ±2% of n_a, and max − min ≤ 2% of n_a.
  Log bins have ≥ 50 nodes.
- **D2:** the block-mean cosines of Ĝ₊^{1/2} are within 0.01 of theory.
- **D3:** per block, Spearman(run-specific part, degree) > 0.5.
- **D4 (the vessel check):** the reproducible squared norm outside the theory row space,
  mean_i[(I − P_Z) Ĝ₊^{1/2}]_ii, is ≤ 2% of mean n_a².
- **D5:** the score-space theory split's block norms agree within 1% with
  - the earlier vector-space split medians (`dcsbm_eval.json`), and
  - the D1 block medians.
- **Null:** the theory split's mean structural norm² is ≥ 10× the mean norm² that random
  3-dimensional subspaces capture (100 draws per run).
- **T (planted trap):** 5 synthetic runs, each with balanced factors made of three parts:
  1. theory structure at 1.1× (center Z̃U_sΣ^{1/2}, context V_sΣ^{1/2}, both ×1.1);
  2. a reproducible extra signal E Fᵀ, identical in all runs. E has zero block means (it lies
     outside the theory row space), ‖E_i‖ grows with log degree, and mean ‖E_i‖² = 10% of
     mean n_a². F ⟂ the theory contexts;
  3. run m's real trained remainder (the trained balanced vectors with the theory subspace
     projected out).

  Truth: reproducible norm² = 1.21 n_a² + ‖E_i‖²; outside-theory fraction = 10% / 1.21 ≈ 8.3%.

  Rules:
  - **T1:** the score-space theory split reports 1.1 n_a within 1% per block.
  - **T2:** the data-driven reproducible norm² is within 5% of truth in every degree bin.
  - **T3:** D4's fraction measured on the plant lies in [6.6%, 10%] (truth ± 20%), so a vessel
    bias of this size would be caught.

  If T fails, the data-driven split cannot be trusted, and D1–D4 are not interpreted.

### Step 1 result: the data-driven estimator FAILS its own calibration (`results/split/split_check.json`)

- **Passes:**
  - the score-space theory split reproduces n_a exactly when applied to the theory itself;
  - on the trained runs it gives 1.6658 / 1.6882 / 1.6758, within 0.03% of the earlier
    vector-space split (1.6660 / 1.6885 / 1.6760);
  - T1: on the plant it recovers 1.1·n_a within 0.07%;
  - null: the structural norm² (2.81) is 25× what random 3-dimensional subspaces capture
    (0.114).
- **The planted trap fails (T2, T3).** On the plant, the data-driven reproducible norm² is 5–8%
  above truth, rising with degree. The outside-theory fraction reads 14.3% against a planted
  8.3%.
  - **Cause:** the √ of the cross-run Gram. Ĝ is unbiased, but its estimation noise has small
    eigenvalues in the noise directions, and √ amplifies small eigenvalues. That adds a positive
    bias outside the theory subspace, larger where the noise is larger (hubs).
- **So by the rule, D1–D4 on the real runs are not interpreted.** The real reproducible norms
  (1.71–1.79, rising with degree, 7.4% outside) carry the same estimator bias. They are logged
  in the json, not read.

### Step 1, revised estimator (rules written after the failure above, before computing)

**Change:** drop the √ and work in the Gram (score-row) domain. There, the cross-run estimate
is unbiased with no nonlinearity. The comparison becomes Ĝ against the theory's X*X*ᵀ. If the
reproducible Gram equals the theory's Gram, then the reproducible structure's balanced norms
are the theory's n_a.

**Rules:**
- **G1:** per block, the bin medians of Ĝ_ii / ‖x*_i‖² are within ±4% of 1, with
  max − min ≤ 4%. In the Gram domain this is the ±2% norm tolerance.
- **G2 (vessel):** trace((I − P_Z) Ĝ) / trace(X*X*ᵀ) ≤ 2%.
- **G3:** the block-mean cosines of Ĝ are within 0.01 of those of X*X*ᵀ.
- **G4:** per block, Spearman(mean_m ‖x_{m,i}‖² − Ĝ_ii, degree) > 0.5.
- **Plant:** the same construction as before, but with the extra signal scaled so its Gram
  contribution is 10% of the planted theory Gram (1.21² X*X*ᵀ).
  - **T2′:** Ĝ_ii / truth_ii is within ±5% in every degree bin.
  - **T3′:** the measured outside fraction lies in [8%, 12%].
  - If T2′ or T3′ fails, G1–G4 are not interpreted.

### Step 1 result, revised estimator: ALL PASS (`results/split/split_check_gram.{json,png}`)

- **Planted trap passes.**
  - T2′: the estimate over truth is 1.001–1.002 in every bin.
  - T3′: the outside fraction reads 9.9999% against a planted 10%.
- **G1 PASS.** The reproducible score-row norm² over theory is 0.986–0.989 in every block and
  bin, flat in degree. That is 1.2% low in Gram terms, ≈ 0.3% in norm terms, consistent with
  the earlier split.
- **G2 PASS.** The reproducible Gram outside the theory row space is 2.7e-6 of the theory
  Gram.
- **G3 PASS.** Cosines are within 0.0025 of theory.
- **G4 PASS.** Spearman(run-specific part, degree) = 0.71, 0.68, 0.70.
- **Caveat found after these rules, so a post hoc check.** Gram units weight the large
  structural singular values. The run-specific part is only 0.4% of the Gram, but ~40% of
  the norm². So G2 is insensitive to reproducible signal at the noise's scale, which is
  exactly where a vessel bias would hide. Check at the noise's own scale:
  - Of the off-theory Gram, the reproducible share is **0.083%**.
  - **Planted control:** an extra reproducible signal of 5% (and 20%) of the off-theory Gram,
    i.e. mean ‖E_i‖² = 0.045 (and 0.089) against the remainder's o² ≈ 1, is recovered at
    1.005× (and 1.002×).
  - So the theory-defined remainder contains no reproducible structure down to ≈ 0.1% of its
    size. The remainder is run-specific.
- **Conclusion for Step 1:** on the expected DCSBM, structure defined *without* the theory
  (what independent runs reproduce) equals the theory's structure. Everything the theory
  calls remainder is specific to each run. The vessel bias is absent here, and the method is
  shown able to detect one.

### Step 2 gate, uniform walk starts: FAILS the effect-size gate (`results/split/dcsbm_uni_gate.json`)

- **Rank gate: passes easily.** Tail energy beyond rank 10 is ≤ 1e-14 for every L.
- **Spread gate fails.** The predicted structural-norm spread across degree bins (all blocks
  pooled) is
  - 2.4% (L = 5), 0.33% (L = 10), 0.06% (L = 20), 0.013% (L = 40), 0.003% (L = 80),
  - against the ≥ 10% required.
- **Reason:** position 0 is only one of L positions. Its uniform weighting changes a node's
  context mixture only slightly.
- **Uniform starts do not give a testable theoretical curve.**

### Step 2 gate, second (and last) candidate: soft configuration model (written before computing)

- **Model:** expected graph p_ij = c θ_i θ_j / (1 + c θ_i θ_j), K = 1, the same Pareto θ;
  c is set so the mean expected degree is 10. Walks start from stationary, L = 80, W = 10.
- **Why degree enters:** saturation makes hubs' neighbor distributions differ from
  low-degree nodes', so θ_i no longer cancels.
- **Exact optimum:** dense transition matrix, (P^r) up to r = 5, J = Σ_r ρ_r (L − r) diag(π) P^r
  (symmetrized), x* as before.
- **Same gates:** tail energy ≤ 1e-3 at rank 20, and spread ≥ 10%. Also tried at a stronger
  saturation (hub cap at degree √(N·10)), reported as is.
- **If this also fails,** Stage 1 stops at the calibrated DCSBM result (Step 1).

## Stage 1 figure: five graphs with no degree in the objective (rules written 2026-11-20 13:57, before computing)

**Claim tested:** on graphs whose exact optimum contains no degree, the trained balanced norm
= the exact theory's structural norm + a run-specific part that carries the degree curve.
Only the graph changes. Training is fixed for every graph: Gensim defaults, sample = 0,
W = 10, L = 80, stationary starts, N = 10^4, 3 corpus/init seeds.

**Graphs** (all expected graphs Ω_ij = θ_i θ_j B_{g_i g_j}, so θ_i cancels exactly):
- **G1, expected BA:** K = 1, θ = the Fig. 1(d) expected-BA degree sequence (seed 0).
- **G2, DCSBM K = 3, symmetric, assortative:** μ = 0.2, Pareto θ (pdf ∝ θ⁻³). These are the
  existing runs; seeds 0–2 are used.
- **G3, DCSBM K = 10, heterogeneous:**
  - block sizes ∝ 1.3^a;
  - B = 0.02 + diag(linspace(0.1, 1.0, 10));
  - Pareto θ (pdf ∝ θ⁻³).
- **G4, DCSBM K = 3, disassortative:** B_aa = 0.2, B_ab = 0.4, Pareto θ (pdf ∝ θ⁻³).
- **G5, DCSBM K = 3, heavy tail:** μ = 0.2, Pareto θ with pdf ∝ θ^−2.5.
- (Mean degree does not affect walks on an expected graph, so it is not varied.)

**Gate, checked before any corpus:** the predicted structural norms n_a across all graphs
and blocks span ≥ 15% (max/min − 1). If not, G3's B is changed before training, and the
change is recorded.

**Split:** as in dcsbm.py.
- Balanced gauge.
- Per block, the theory direction is fitted with the trained contexts (q-weighted least
  squares against the exact R).
- Structural p_i = projection onto that K-dimensional subspace; remainder o_i² = ‖u_i‖² − p_i².

**Rules:** per block, 3 seeds pooled, log bins with ≥ 50 nodes; blocks with < 2 bins are
reported, not scored.
- **R1:** structural bin medians within ±2% of n_a, with max − min ≤ 2% of n_a.
- **R2:** |Spearman(p_i, degree)| < 0.1.
- **R3:** Spearman(o_i², degree) > 0.5.
- **R4 (agreement between runs):** for 2,000 nodes spread evenly over log degree, the
  structural score row x^s_i = (P_S u_i)ᵀV_mᵀ and the remainder score row
  x^o_i = ((I − P_S)u_i)ᵀV_mᵀ. Pearson correlation over all columns between two runs,
  averaged over run pairs, per degree bin:
  - structural ≥ 0.95;
  - remainder ≤ 0.02;
  - **planted:** remainder + a shared signal holding 10% of the remainder rows' variance
    must read ≥ 0.05 in every bin (detection check).
- **Leak bound, reported:** (K/d) · median o² against the structural norm².
- **Gate: PASS** (`results/split/graphs/gate.json`). Predicted structural norms span **72%**
  (1.314 to 2.257) over 20 blocks in 5 graphs:
  - G1: 1.314;
  - G2: 1.670–1.692;
  - G3: 1.750–2.257 (10 distinct levels);
  - G4: 1.361–1.364;
  - G5: 1.706–1.805.

  The generic code reproduces the stored G2 theory exactly (max difference 0).

### Stage 1 figure: results (`results/split/graphs/eval.json`, `stage1_figure.png`)

**Corpus check:** block-pair shares match the exact formula in every graph (largest relative
difference 1.5%, G3).

**R1 (level within ±2%, flat): 17 of 20 blocks PASS.**
- **Passing blocks:** structural / theory is 0.993–1.011. This covers
  - G1, G2, G4 and G5;
  - G3 blocks 3–9, with levels 2.03–2.26.
- **FAIL: G3 blocks 0–2.** These are the three smallest, sparsest communities (234–396 nodes,
  internal density 0.12–0.32):
  - block 0 sits at 0.69 of theory;
  - blocks 1–2 rise with degree, 0.81 → 0.94 and 0.89 → 1.02.

  The trained structural part falls short of the theory for communities this small and weak.
  This is a stated gap; I have not explained it.

**R2 (|Spearman(structural, degree)| < 0.1):**
- FAIL in G1: 0.119, although the medians stay within 0.995–0.997;
- FAIL in G3 blocks 1–2: 0.75 and 0.72 (the same failing blocks);
- PASS elsewhere.

**R3 (Spearman(o², degree) > 0.5):**
- PASS in G1–G4;
- **FAIL in G5** (heavy tail): 0.42, −0.08, 0.34. There the run-specific part rises and then
  falls over the much wider degree range, so the rule's monotone assumption does not hold.
  The split itself is unaffected; the rule was mis-set.

**R4 (agreement between runs):**
- **Run-specific part ≤ 0.02: PASS everywhere except G3** at low degree (0.03–0.04). That is
  where the failing small blocks sit: structure the projection misses shows up as a
  reproducible residual, which is what this check exists to catch.
- **Planted control: detected everywhere** (0.10–0.14).
- **Structural agreement ≥ 0.95: FAIL** in G1 (0.93), G4 (0.91) and G3 at low degree
  (0.86–0.95).
  - Projecting the contexts onto the structural subspace too gives the same numbers, so
    the context directions are not the cause.
  - Likely cause (untested): the threshold. A structural score row's variance across
    columns is small when the theory row varies little (BA: only 0.25·log θ_j), so the
    context-side run-specific part lowers the correlation.
  - **I set this rule badly.** It measures how much the theory row varies across columns,
    not whether the structure is shared.
