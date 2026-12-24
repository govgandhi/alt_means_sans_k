# Round 5 — theory/numerics check of PLAN_smooth.md ladder

Code: scratchpad/r5_theory/{r5,item1..item5}.py (exact counts from scripts/sampled_target/target.py; repo .venv). Graphs: BA n=200–300 m=2 (all pairs co-occur at W=8), BA+30-node chain (diameter > W, 26% J=0 at W=5), expected DCSBM n=240 K=3, sampled DCSBM. Toy sizes; magnitudes will differ on BlogCatalog. Not checked on real graphs.

## 1. Full-rank balanced norm [(MMᵀ)^{1/2}]_ii — verdict: dominated by level and tail; not comparable to rank d as is
- Expected DCSBM: x has rank 3 exactly (s = 389, 32, 31, 0…); the top (near-constant) direction carries a median 86% of ‖u_i‖². Curve flat (ratio 1.000–1.001), as theory says.
- BA (W=10, stationary starts, n=300): median share of ‖u_i‖² from the top direction 31%; from directions beyond 10, **41%**; singular-value mass beyond 10 = 40%. At n = 10⁴ the tail share will be larger (n − d directions), so the full-rank norm is mostly a sum over directions a rank-100 model cannot hold.
- Adding a constant to x (x±1) changes the BA curve (quintile ratios 1.083/1.041/1.103/0.975 → 1.072/…/0.979 and 1.097/…/0.969): the readout depends on the absolute level of x, which is set by log k and the N normalisation, not by the graph.
- Comparison rung 1/2 → rung 3 then mixes two changes: rank truncation and the weighted (J+N) loss. The ladder step "full rank → rank d" is not a single change.
**Fix (goal kept).** Report at full rank the balanced norm of the rank-d SVD truncation of the full-rank x, with d equal to the rung-3 d (d=100), and also the double-centred version (x − row mean − column mean + grand mean) in the supplement. Then rung 2 → 3 isolates the *weighting* (loss weights J+N vs unweighted SVD), and the rank effect is visible as full vs rank-d truncation. In BA toy: full-rank vs rank-10 truncation curves differ by up to 1.1 points (1.083 vs 1.091; 0.975 vs 0.986); double-centring changes sampled-DCSBM curves strongly (0.18 → 0.07 relative to lowest quintile). State the gauge (balanced) and the level dependence.

## 2. Rung-2 toggles commute? — verdict: no; order changes effect sizes by ~20–25%
BA n=300, W=8, L=40, quintile means of full-rank balanced norm (base 2.87…2.72). Effect of each toggle: from idealized | removed from full | Shapley | PLAN fixed order:
- shrink window: +0.354 | +0.280 | +0.317 | +0.354 (low-degree quintile)
- subsampling (1e-3): −0.367 | −0.444 | −0.405 | −0.442
- α=0.75: +0.021 | +0.016 | +0.018 | +0.016
- exclusion: +0.007 | +0.011 | +0.009 | +0.011
- uniform starts: −0.002 everywhere (commutes, negligible at L=40)
Shrink-then-sample: +0.354, −0.442; sample-then-shrink: −0.367, +0.279. Shrink and subsampling interact (both act on effective distance). Note most effects are near-uniform level shifts across degree bins (shape change only for subsampling: −0.37 low vs −0.26 high degree) — consistent with item 1 (readout tracks the level of x).
**Fix.** Report the PLAN fixed order (pre-registered) as the main strip, plus "one at a time removed from full settings" and the interaction (sum of fixed-order effects vs base→full residual = 0 by construction; report the order spread instead). Shapley over 6 toggles = 64 exact full-rank runs; affordable at 10k if each run is minutes, otherwise just the two one-at-a-time sets. Report the per-bin change minus its mean (shape) separately from the level.

## 3. Rank-d existence with J=0 — verdict: minimizer does not exist (infimum not attained)
BA+chain (26% J=0, W=5), Adam full-batch, exact sigmoid:
- d=8: min x on J=0 pairs −37 → −74 → −207 → −307 at steps 1k/5k/20k/40k; median −13 → −33; max balanced norm 7.3 → 29.2; loss still changing.
- d=32: min x −20 → −50, max norm 6.5 → 12.4, still drifting at 40k.
- Control (BA W=8, no J=0): converges by 5k steps, max norm 3.05 (d=8), 2.97 (d=32), stable.
On J=0 pairs the loss term is N·softplus(x), decreasing in x with no floor, and with rank-d freedom it can be lowered without cost on J>0 pairs, so norms grow with iteration count. "Accepted" norms then depend on stopping rule and start — exactly the ≥3-start/0.5% acceptance failure expected on Cora (58% J=0) and AS (4.4%). Rung 3 on those graphs is not a defined object.
**Fix.** Either restrict rung 3 to graphs/windows with no J=0 pairs (same domain as rung 1), or define rung 3 with Gensim's ±6 skip (loss with zero gradient beyond |x|=6) and state it is a set of stationary points, not a minimizer. Report the J=0 share next to every acceptance result. Paper statement as a stated gap/boundary, not a numerical failure.

## 4. "Own frequency never enters its optimal center vector at any rank" — verdict: true only in the weak (same-profile) sense
- Holds exactly: two nodes with identical context profiles and 7× different frequency get identical score rows (max diff 2.5e-7) under subsampling, α=0.75, shrinking window, exclusion and read-out σ(0.996x − 0.030) (n=120, d=6, L-BFGS). Read-out sigmoid is affine in x, exclusion N_i· = k q (M_i − J_i·) scales with row i, so the row-i loss is c·f(u_i;V). Min count removes nodes: fine. Full rank: x_ij independent of the row scale, exact.
- Fails in the strong sense at rank d < n: scaling node i's centre counts by c with the profile fixed changes its own score row through V: c=5, relative change 0.7%, balanced norm 1.183→1.187; c=50, 6.8%, norm 1.183→1.228 (other rows up to 11%).
- Subsampling caveat: κ_i is the same factor on row i and column i of J, and q_i depends on raw count; node i's frequency enters its context vector and others' rows.
**Fix.** State: "the optimal centre vector depends on a node's counts only through its context profile J_i·/M_i, given the context vectors; two nodes with the same profile get the same vector at any rank." Do not write "never enters" without the "given V / same profile" qualifier.

## 5. "±6 clamp at full rank" — verdict: well-defined as a convention, not as Gensim's object
- Gensim skips updates for |x| ≥ 6 for both labels, so any x ≤ −6 on a J=0 pair is a fixed point: Gensim's full-rank object is a set, not x = −6. Clipping at −6 is a choice.
- The norms depend on the constant (BA+chain, W=5): quintile curve 3.26/3.45/3.74/3.25/3.03 at c=5, 3.36/3.61/4.02/3.31/3.08 at c=6, 3.68/4.18/4.95/3.56/3.33 at c=10; chain (far) nodes 4.24 → 4.70 → 6.26. Ranks are stable (Spearman ≥ 0.986). 0.4% of J>0 pairs also have log(J/N) < −6 and get clipped.
**Fix.** If used, label it "full-rank scores clipped at ±6 (convention)", show the c=5/6/8 spread, and claim only ranks/shape, not levels. Preferred: omit full rank on the five sparse networks (PLAN decision 1, option "omit"), consistent with item 3.
