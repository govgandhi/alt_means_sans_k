# Round 4 theory: rank-d optimum norms (2026-12-18)
Script: scratchpad/r4_round_theory/rankd.py (repo target.py::expected_counts, stage0: fixed window W=5, k=5, alpha=1, no subsampling, uniform starts, R=1). Toy: expected DCSBM n=240, K=4 equal blocks, theta~Pareto(2)+0.3, mixing 0.15. Rank-d optimum of the exact expected logistic loss by L-BFGS (all runs converged); balanced gauge via SVD of U V^T. One seed only (seed 0): treat the numbers as illustrations, not a sweep.

## R1. Row-scale cancellation (exact, any rank). Verdict: PROVED; can anchor Fig. 2
Statement. Fix V (n x d). The center vector u_i minimizes sum_j [J_ij log s(u.v_j) + N_ij log s(-u.v_j)], and this depends on row i only. If (J_i., N_i.) = c_i (a_., b_.) for some scalar c_i>0, then u_i does not depend on c_i. So **a center's own frequency drops out of its optimal vector at every rank d**, and on the bilinear problem too, not just at full rank. Frequency acts only through the shared context matrix V (column side) and through the *shape* of the row.
Derivation. Stationarity sum_j [(J_ij+N_ij) s(u.v_j) - J_ij] v_j = 0 is homogeneous of degree 1 in (J_i., N_i.). The row problem is strictly convex in u when V has full column rank and the row has nonzero weight on its support, so the minimizer is unique. At a joint optimum (U,V), each u_i is therefore a function of the normalized profile (J_i., N_i.)/M_i alone.
Corollary (DCSBM). In the L->inf, alpha=1 limit with no context exclusion, J_ij ∝ theta_i theta_j B_{b_i b_j}-type profiles, so rows in a block are proportional. Then u_i = u_{b_i} at any d (blocks collapse to a point; nodes of one degree class or one block are exchangeable), with ties broken by uniqueness of the row problem.
What breaks proportionality: (i) context exclusion N_ij = k q_j (M_i - J_ij), (ii) finite L / start law, (iii) alpha != 1 and subsampling, and in the general (non-block) case (iv) real heterogeneity of the context profile. The same terms already spread blocks at full rank.
Numerical check (rank d, within-block coefficient of variation (CV) of ||u||):
| case | CV ||u|| rank d | CV ||x*_i.|| full rank | Spearman(||u||, deg) per block |
|---|---|---|---|---|
| d=2 | 0.000-0.003 | 0.002-0.003 | -0.56,-0.96,-0.92,-0.50 |
| d=3 | 0.001-0.006 | 0.002-0.004 | ≈-0.99 |
| d=4 (=K) | 0.002-0.007 | 0.001-0.005 | -0.87..-1.00 |
| hetero B, d=2 | 0.000-0.003 | 0.001-0.002 | -0.50..-0.99 |
Spread at rank d is the same size as the full-rank residual spread (<1%), not larger.

## R2. "Rank limit spreads blocks by degree" (Fig. 2 col. 3). Verdict: FAILED in this toy
On the expected DCSBM the rank limit does not add a degree spread. The relative slope d||u||/d log deg is between -0.006 and +0.001 per block (all 8 runs). Its sign is mostly negative (higher degree, slightly *shorter*). At L=10 two blocks have positive Spearman correlations (+1.0, +1.0), but the slopes are about 0.001. So the direction is not even stable. The sentence in main.tex ("the rank limit fits the rows of frequent nodes more closely") is true of the loss weights but has no effect on u_i, by R1. Fig. 2's third column as hypothesized ("blocks spread along their direction with degree") should not be drawn. R1 predicts a collapsed column. Not tested: graphs whose rows are not proportional within a block (real graphs, LFR), where shape and frequency are correlated.

## R3. Second-order (weighted least squares) approximation. Verdict: SUPPORTED NUMERICALLY, conditionally
Statement. Expand the loss around x* = log(J/N): L ≈ const + ½ sum w_ij (x_ij - x*_ij)^2, with w_ij = s'(x*_ij)(J_ij+N_ij) = J_ij N_ij/(J_ij+N_ij). The rank-d optimum ≈ the weighted rank-d approximation of x* with weights w. By R1 the row scale of w cancels here too, which is the standard fact for weighted low-rank approximation with weights W = diag(c) W~.
Check (alternating least squares (ALS) from the logistic solution): corr(norm_logistic, norm_WLS) = 0.82 (d=2), 0.995 (d=3), 1.0000 (d=4=K, exact since residual 0); max relative difference 9.3%, 1.9%, 0.1%. In the L scan at d=2: 0.95/0.9999/0.97. The approximation is good when the rank-d residual x - x* is small in s'-units and degrades when d < K forces large residuals. Note that ALS started from the logistic solution may sit in a nearby local optimum. Not checked from random starts.
Use: a closed form for the norms is still unavailable for d < K (weighted low-rank has no eigen-solution in general). For d ≥ rank(x*), norms = those of the full-rank optimum (exact).

## R4. norm² ≈ a + b·KL(context‖marginal). Verdict: FAILED as a cross-block law; within-block not meaningful
Across all nodes corr(||u||², KL) = -0.66, -0.76, -0.90, -0.92..-0.996 (pure DCSBM, all d and L). The sign is opposite to the Oyama-type law in all pure-DCSBM runs. It is +0.97 only in the hetero-B run. Within-block correlations are 0.81-0.997, but they are fits to <1% variation driven by context exclusion and start effects. Relation to the literature (from memory, not re-read this session): Oyama et al.'s 2KL ≈ quadratic form is a statement about a *trained* model's norms near the origin of the mean. Arora et al.'s ||v||² ∝ log freq needs an isotropic generative prior. Neither follows from the expected loss at rank d on block graphs, and R1 shows no frequency dependence can come from the center's own count there.

## R5. Finite-size scaling in L, d. Verdict: SPECULATIVE / not found
Within-block CV does not decrease monotonically with L (L=10/40/160: max CV 0.005/0.007/0.005). That fits a mix of start-law and context-exclusion terms, both O(1/L)-ish and O(k q_j). I did not isolate them. In d, the WLS error drops sharply once d ≥ K (exact at d=K). No scaling law strong enough for a main figure. A clean exact candidate: the spread is first order in the exclusion term k q_j J_ij/M_i. Perturbing R1's stationarity in that term gives δu_i = -H_b^{-1} sum_j k q_j J_ij s(x_ij) v_j / M_i, i.e. ∝ (degree-weighted context mass)/M_i. Derived, not checked numerically.

## Bottom line
- Anchor-worthy: R1 (exact, one paragraph, any rank). It turns the open "no closed form at rank d" into an exact negative result: the rank limit cannot by itself make a center's length depend on its own frequency. Degree reaches the length only through row *shape* (exclusion, finite L, alpha, subsampling) or through V.
- Fig. 2 column 3 hypothesis is contradicted by the toy. Expect collapsed blocks with <1% spread, like column 2.
- Caveats: one seed, one graph family, stage0 settings only. Not tested with Gensim defaults (alpha=0.75, sample=1e-3), where q no longer ∝ row mass. R1 still holds row-wise; the corollary needs re-checking.
