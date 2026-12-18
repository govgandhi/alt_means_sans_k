# Core-periphery: what does the optimal probe norm match? (exploratory, 2026-12-10)

Status: exploratory. The predictors and pass rules were written in the script docstring before computing, but the owner did not
freeze them. No new solves were run; only saved arrays were used.

**Correction (owner, 2026-12-10):** predictors (b) and (c) use the optimal V, and (c) is the optimum's own
stationarity condition written as a regression. Its 0.97–1.00 agreement is an identity check, not a finding. The "weights are set by q"
remark below is read off that identity and is not evidence. Result: every V-free predictor (KL, community sum-of-squares, log M) failed
in all four constructions; what sets the optimal norm here is unknown.
Script: `scripts/core_periphery/pmi_check.py`. Output: `results/core_periphery/pmi_check.{png,json}`.

## Derivation (exact)
Loss per pair: -J log s(x) - N log s(-x), with x = A_EFF u_i.v_j + B_EFF.
- **Stationary point in x.** J s(-x) = N s(x), so x*_ij = log(J_ij/N_ij). This is a shifted-PMI-like target. It is finite only where J>0;
  at J=0 the target is -inf.
- **Rank d, V held fixed.** The loss in u_i is convex with curvature A_EFF^2 s(x)s(-x)(J+N). One Newton/WLS step around the optimum gives
  u_i ≈ argmin_u sum_j w_ij (A_EFF v_j.u + B_EFF - x*_ij)^2, with w = s s'(J+N).
- **How this differs from specificity.** KL = sum_j p_j log(p_j/q_j) is a p-weighted *mean* of a log ratio, a scalar.
  The norm is the length of a vector that solves a *weighted regression of the target row onto the context vectors*. It depends on
  (i) the target values, (ii) the weights, which are dominated by N, i.e. by q times M_i, and not by p, and (iii) the geometry of V.
  A single scalar summary of p cannot carry (ii) and (iii).

## Predictors (Spearman with the optimal norm over probes; does the group-median order in m match?)
| construction | a KL | b LS (uses V) | c WLS (uses V) | d V-free community sum of squares | e log M |
|---|---|---|---|---|---|
| first    | -0.40 n | 0.78 n | 1.00 Y | -0.48 n | -0.42 n |
| balanced | -0.77 n | 0.93 n | 1.00 Y | -0.78 n | constant |
| disjoint | +0.20 n | -0.18 n | 1.00 Y | +0.18 n | -0.06 n |
| four     | +0.52 n | 0.45 n | 0.97 Y | -0.82 n | +0.04 n |

Group medians (actual vs c, the WLS predictor):
- first: 4.42/4.52/4.64/4.77 vs 4.52/4.59/4.71/4.84
- balanced: 4.71/4.94/5.29/5.20 vs 4.82/5.07/5.41/5.30 (the dip at m=6 is reproduced)
- disjoint: 6.70/5.71/6.12/6.36 vs 7.02/5.82/6.28/6.57 (the dip at m=2 is reproduced)
- four: 4.24/4.57/3.54 vs 4.33/4.88/3.87

All other predictors' medians are in `pmi_check.json`.

## What failed
- **c passes, but it is near-tautological.** It reuses the optimal V and the optimal x in its weights, so passing only confirms that the
  norm is what a weighted regression of the PMI-like target onto the optimal context vectors gives. It does not explain the norm.
- **The unweighted LS predictor b fails**, especially on the disjoint graph (rho -0.18). The weights matter: they are set by the negative
  counts N, i.e. by q.
- **My "m orthogonal community directions, sum of squares" idea (d) fails everywhere** (order never matches, rho down to -0.82).
  Its premise is also false: community-mean context vectors are *not* orthogonal (cosine 0.34-0.40 in every construction, a shared
  common component).
- **KL and log M fail** as before.
- **Gauge.** The saved U is balanced: `solve()` ends with `rebalance()`. The optimum fixes only UV^T, so it has no "raw" gauge. A gauge
  check is only meaningful for trained vectors, and was not done here.

## What the norm most plausibly matches
The norm matches the length of the curvature-weighted regression of the target row log(J_ij/N_ij) onto the context vectors. This is exact
at the optimum, but it is circular, because V is itself solved jointly. What drives it beyond KL is (i) which contexts carry weight,
which is set by N and therefore q, not p, and (ii) the shared, non-orthogonal geometry of the community context vectors.
**A V-free closed-form predictor is unknown.** None of the V-free candidates tried here works.

## Prior art (from memory, not read this session; verify before citing)
- **Levy & Goldberg 2014:** the full-rank SGNS optimum gives u.v = PMI - log k. This is the same stationarity as above, unweighted, and it
  says nothing about norms at rank d.
- **Arora et al. 2016 (RAND-WALK):** ‖v‖^2 grows with log frequency under a generative model with isotropic context vectors. The
  isotropy assumption fails here (cosine 0.34-0.40).
- **Oyama et al. 2022:** norm^2 ≈ 2 KL. As I recall, this uses an exponential-family / log-linear approximation that assumes context
  vectors are roughly centred and isotropic, with a second-order expansion. Our non-isotropic V is outside that.
- **Weighted low-rank PMI** (e.g. GloVe's weighting, Srebro & Jaakkola weighted low-rank): the weights change the solution. I know of no
  stated result for the row norm.
