# Norm–degree curve near the flat optimum: the bowl approximation

Drafted 2026-11-14. Companion to `archive/analysis_superseded/ba_turnover_mechanism_protocol.md`.

## Setting

On the expected graph, every token is an independent draw from π (degree share). With
k negatives and noise π, the expected loss has the flat optimum: every score is
s0 = −log k, and every node has the same center vector u0. A finite corpus gives
node i m_i positive (center, context) pairs, with empirical context shares p̂_ij.

## Derivation (context vectors V held fixed)

The loss terms involving u_i, with s_ij = u_i·v_j, are

    L_i(u) = Σ_j  w+_ij softplus(−s_ij) + w−_ij softplus(s_ij),
    w+_ij = c_i p̂_ij,   w−_ij = k c_i π_j,   c_i ∝ m_i (node i's share of updates).

Expand to second order around u0, where σ(s0) = 1/(1+k):

- **Gradient at u0:** g_i = −(k/(1+k)) c_i Δ_i, with Δ_i = Σ_j (p̂_ij − π_j) v_j.
  This is the gap between node i's sampled context mean and the global mean.
- **Hessian (the bowl):** H_i = (1+k) σ'(s0) c_i G = (k/(1+k)) c_i G, with
  G = Σ_j π_j v_j v_jᵀ.

The bottom of node i's bowl is therefore

    u_i* = u0 + G⁻¹ Δ_i.

c_i cancels: where the bowl's bottom sits does not depend on how often i is updated.

**Gradient descent in the bowl.** With step η and t steps, from a small start:

    u_i(t) = A_i(t) u_i*,   A_i(t) = I − (I − η c_i G)^t.

**Norm.** Sampling makes Δ_i zero-mean with covariance Σ_v / m_i, where
Σ_v = Σ_j π_j (v_j − v̄)(v_j − v̄)ᵀ. So

    E‖u_i(t)‖² = ‖A_i(t) u0‖²  +  tr(A_i G⁻¹ Σ_v G⁻¹ A_i) / m_i.
                 (rise term)        (fall term)

- **Rise term:** depends only on η c_i t ∝ degree × epochs (updates). It grows toward
  ‖u0‖² and is reached first by frequent nodes.
- **Fall term:** the fitted sampling noise. It is ∝ 1/m_i, with m_i ∝ degree × walks
  (samples), and it is gated by the same A_i.
- **Peak:** where the growing rise term meets the shrinking fall term.

## Parameter-free consequence used as the test

At a fixed number of updates, A_i(t) is the same whatever the corpus size. That holds
for plain gradient descent at fixed iterations, and for Gensim at fixed walks × epochs,
which gives the same tokens and the same learning-rate schedule per node. Only m_i
changes, in proportion to walks W. Writing n²_W for the mean squared norm in a degree
bin:

    (n²_W1 − n²_∞) / (n²_W2 − n²_∞) = (1/W1 − 1/W∞) / (1/W2 − 1/W∞).

No fitted constant enters.

## Assumptions (each can fail)

1. **Small deviations from the flat optimum.** This needs m_i well above the dimension d.
2. **V fixed.** In training, V also moves and also fits noise.
3. **Linear relaxation.** The escape from Gensim's zero-initialized V is not linear; the
   ratio test is insensitive to it only if that phase is the same across corpus sizes.
4. **Gensim mechanics outside the loss** (±6 score cutoff, subsampling) are ignored.

## Result of the first test, and the reworked theory (2026-11-14)

**Fixed-V test failed.** On plain gradient descent (`scripts/ba_mechanism/toy_ratio_check.py`,
3 seeds, `results/ba_mechanism/toy_ratio_check.json`) the excess ratio for 4× data was
5–6 early, about 3 mid-training and 2.2–2.5 late. The prediction was 4 at every time.
The excess also grew to about twice ‖u0‖², so the deviations were not small.

**Reworked: U and V fit the noise together.** Expand the loss per *entry* rather than per
row. Around s0, with Y = X − X0, the loss is a weighted least-squares fit

    ½ Σ_ij h_ij (Y_ij − T_ij)²,   T_ij = p̂_ij/π_j − 1,   h_ij ∝ c_i π_j.

After rescaling rows by √c_i and columns by √π_j, the target becomes the standardized
count residual Z_ij ∝ (C_ij − m_i π_j)/√(m_i π_j). Its entries are roughly i.i.d. noise
of size ∝ 1/√N. A rank-d factorization trained from a small start fits the top singular
directions of this noise matrix. Each grows at a rate set by its singular value, so the
noise is fitted faster when there is less data.

**Why the factorization matters (hypothesis 1).** A balanced factor's squared row norms
are [(XXᵀ)^{1/2}]_ii. They scale *linearly* with the singular values of the fitted
deviation, not quadratically. Once the noise part dominates, the excess squared balanced
norm scales as N^{-1/2}. For 4× data that gives a ratio of 2, not 4.

**Status.** Ratio 2 matches the late toy values (2.2–2.5), but it was derived *after*
seeing them, so it is post hoc. The fresh predictions below were written before running.

**Fresh predictions** (plain GD, late training, t = 100,000 iterations). Let E(N, d) be
the summed excess squared balanced norm over nodes, measured against the expected-loss
run with the same seed and d. The theory says E ≈ Σ_{k<d} s_k(T), the sum of the top
d−1 singular values of T, because one direction holds X0.

- **F1 (data):** E(N, 16) / E(4N, 16) matches the same ratio computed from T.
- **F2 (dimension):** E(N, 32) / E(N, 16) matches the same ratio computed from T.

Pass rule: the mean over 3 seeds is within ×[0.8, 1.25] of the predicted ratio.
Script: `scripts/ba_mechanism/toy_lowrank_check.py`.

**Fresh-test result** (`results/ba_mechanism/toy_lowrank_check.json`, 3 seeds):

| Prediction | Observed | Predicted | Verdict |
|---|---|---|---|
| F1 (data, N vs 4N) | 2.30 | 2.01 | pass (×1.15) |
| F2 (dimension, d = 32 vs 16) | 2.93 | 1.93 | **fail** (×1.52) |

The N^{-1/2} data scaling holds. The dimension scaling does not: added dimensions fit
more excess than the linearized target allows. The likely cause is that unseen pairs
have target −∞, not the linearized −1, so the fit is not small-deviation. This is open.

## Simplest theory: independent scores plus a rank cap (written before testing)

1. **Each score moves on its own.** In the factorized model, a score X_ij moves at rate
   lr·(‖u_i‖² + ‖v_j‖²). Mean-field: replace both norms by the theory's common squared
   norm ν (the balanced norm² of the flat optimum, computed exactly). Then every score
   follows its own 1-D gradient descent, dX_ij = −2ν·lr·R_ij(X_ij), starting from the
   flat optimum. Seen pairs settle at log(w+/w−). Unseen pairs creep toward −∞ like
   −log(t·w−_ij), with w− ∝ π_iπ_j.
2. **Rank cap.** The trained matrix is the rank-d SVD truncation of this per-score
   matrix. A node's norm is its balanced row norm.

No fitted constants. This covers the fall only, not the rise (the early formation of the
common vector from a small start).

**Test** (`scripts/ba_mechanism/toy_meanfield_check.py`): seeds 0–2; N, 4N; d = 16, 32;
t = 3k, 10k, 30k, 100k. Per condition, compare predicted vs trained balanced norm per
node. A condition passes if Spearman ≥ 0.9 and the median |pred/obs − 1| ≤ 0.15.
The theory passes if at least 80% of conditions pass.

**Result: fails.** 2 of 48 conditions pass (4%; `results/ba_mechanism/toy_meanfield_check.json`).
The mean norm is roughly right: predicted within about 0–20% of trained in every
condition, tracking growth with time and with d. The node-level ordering is wrong:
Spearman is −0.25 to 0.5 at the smaller corpus, and reaches 0.8–0.92 only at 4N and
late t. So independent scores plus a rank cap get the overall scale, but not *which*
nodes are long. That information comes from the coupling the mean-field step discards:
each score's speed depends on its own row's and column's norms, which grow unevenly.

## Version 3: scores coupled through their own nodes' norms (written before testing)

Exact identities for factorized GD (step lr, R_ij = ∂loss/∂X_ij):

    Δ‖u_i‖² ≈ −2·lr Σ_j R_ij X_ij,     Δ‖v_j‖² ≈ −2·lr Σ_i R_ij X_ij.

One approximation (diagonal closure): a score moves at the speed set by its own two nodes,

    ΔX_ij = −lr (a_i + b_j) R_ij,   a_i = ‖u_i‖²,  b_j = ‖v_j‖²,

dropping the push from other pairs through shared directions. That gives a closed system
in X, a and b. It starts from the toy's initial state: X = 0 and a_i = b_j = 0.01·d, the
expected squared norm of the N(0, 0.1²) start. The predicted norm is √a_i. Nothing is
fitted. This version covers the rise too.

**Test** (`scripts/ba_mechanism/toy_coupled_check.py`): the same conditions as version 2,
plus early snapshots t = 300 and 1,000. Compare √a_i with the trained raw norm, with
the same per-condition rule (Spearman ≥ 0.9, median |pred/obs − 1| ≤ 0.15) and the
theory passing if at least 80% of conditions pass.

**Result: fails.** 0 of 72 conditions pass (`results/ba_mechanism/toy_coupled_check.json`).
After t ≈ 1,000 the predicted norms are 3–5× too large. Ordering is Spearman 0.3–0.9:
better than version 2 late, worse early. Without a rank cap inside the dynamics, every
one of the n² scores can move freely, so the norms grow as if the embedding had full
rank.

**Lesson from versions 2 and 3.** The two closures fail in opposite ways.
- The rank cap is needed for the *size* of norms (version 2 got the size).
- Node-dependent speeds are needed for the *ordering* (version 3 orders better late).

Neither works alone, and the two act together *during* training, not only at the end.

## Peak theory (written before testing)

**Target:** only the degree k_peak where the norm curve peaks, not the curve itself.

**Simplest picture.** Near the optimum, node i relaxes toward it at a rate proportional
to its share of updates, ∝ k_i. So after t steps, node i has converged once
k_i · t ≥ L, for a constant L. Below the boundary k*(t) = L/t, nodes are still rising.
Above it, nodes are converged, and their remaining excess is fitted sampling noise,
which falls with degree. The peak is the boundary:

    k_peak ∝ 1/t      (training length; for Gensim, t is the accumulated learning rate),

and k_peak does not depend on corpus size at fixed t.

**What is left out:** where the fall starts, and the log factor from the small start
(which shifts L, not the slope).

**Test** (`scripts/ba_mechanism/toy_peak_check.py`): plain GD toy with n = 600, d = 16,
corpus sizes N and 4N (N = 300,000), seeds 0–2, t doubling from 500 to 32,000.
Curve = mean balanced norm in log-spaced degree bins (keeping bins with ≥ 8 nodes).
k_peak = vertex of a parabola in log-degree through the top bin and its neighbours.
Only interior peaks count.
- **Q1:** the slope of log k_peak against log t, pooled over seeds and both N, lies in
  [−1.25, −0.75].
- **Q2:** at each t where both N have interior peaks, |log k_peak(N) − log k_peak(4N)|
  ≤ one bin width, in at least 80% of cases.

*Amendment before any result was seen:* the first run diverged numerically at
lr = 0.02 (n = 600 gives larger hub weights). Rerun with lr = 0.01 and t = 1,000 to
64,000, which is the same range of lr·t. Rules unchanged.
*Second amendment, still before any result:* the lr = 0.01 rerun also diverged. The
cause is the Pareto tail: at n = 600 a single hub can carry weight large enough to make
its updates unstable at any practical step. Degree weights are now capped at 60 (range
2–60, 1.5 decades), with lr = 0.02 and t = 500 to 32,000 as first planned. Rules unchanged.

**Peak-law result: fails** (`results/ba_mechanism/toy_peak_check.{json,png}`).
- Only 14 of 42 snapshots have an interior peak.
- Fitted slope −0.32 against the predicted −1 (Q1 fails).
- Only 3 matched N/4N pairs, 1 within a bin (Q2 fails).

What the plot shows instead: the curve does not carry a peak that slides. It stays
nearly flat (±3–8%) while rising, then *pivots* about a fixed degree (≈ 5) from rising
to falling. The pivot comes later with more data: around t ≈ 4–8k at N and 8–16k at 4N
(post hoc, not tested). In this toy the rise is weak, because both factors start small
and the common vector forms for all nodes together, so the "peak" is not a
well-defined moving feature.

## Reset: Gensim-based peak theory and grid (written before running)

**Why reset.** The plain-GD toy has a weak, short rise: both factors start small and
the common vector forms for all nodes together. So it has no clean peak to test.
Gensim, on the Fig. 1(d) graph, does have one. Under the defaults (A; 10 walks,
5 epochs; 5 seeds; 8 bins/decade) the seed-mean curve peaks at degree ≈ 57, broad over
43–76, at height 1.132 ± 0.002 normalized. So we test where the peak exists, at
N = 10,000 with 5 seeds, as in Fig. 1.

**Simplest theory.** Each occurrence of node i as a center applies an SGD step. Gensim's
learning rate depends only on the fraction of training done, so the average step size
is the same in every cell. Node i's rise is complete once its accumulated learning passes
a fixed threshold; that is ∝ its token count ∝ k_i · W · E. The fall applies only to
nodes past that point. So the peak is at the threshold:

    k_peak ∝ 1 / (W · E).

How W·E is split between walks and epochs changes how often each sampled pair repeats,
and so the size of the fall, but not where the peak sits.

**Grid** (Gensim defaults A, N = 10,000, m = 5, seeds 0–4, nested on-the-fly corpora):

| Axis | Cells (W, E) |
|---|---|
| Budget W·E = 50, 100, 200, 400 at E = 5 | (10, 5) [existing], (20, 5), (40, 5), (80, 5) |
| Split at W·E = 200 | (40, 5), (20, 10), (10, 20) |

Predicted peaks on the budget axis: 57 → 28 → 14 → 7.

**Peak measurement.** Seed-mean normalized balanced norm, log-degree bins of width
1/8 decade, keeping bins with ≥ 20 nodes in every seed. k_peak = vertex of a parabola
through the top bin and its two neighbours. Interior peaks only; a top bin at either edge
counts as "no peak".

**Pass rules.**
- **R1 (budget):** on the budget axis, the slope of log k_peak against log(W·E) lies in
  [−1.25, −0.75], with an interior peak in every cell.
- **R2 (split):** across the three split cells, max − min of log₁₀ k_peak ≤ 0.1 decade.

Scripts: `scripts/ba_mechanism/train_cell.py`, `run_grid.sh`, `peak_analysis.py`.

## N = 10^5 pilot prediction (written 2026-11-14 23:07 EST; pilot running, no output yet)

**Pilot:** Gensim defaults A, W = 10, E = 5, seeds 0–4, BA degrees at N = 100,000, m = 5
(`scripts/ba_mechanism/train_cell.py 10 5 SEED 100000`). Peak located by
`scripts/ba_mechanism/peak_fit.py` (degree-4 fit to the whole binned curve).

**Free prediction of the threshold theory.** A node of degree k gets about 8·k·W tokens
whatever N is, so its accumulated learning, and therefore the peak, does not depend on N.
The peak should stay near the N = 10^4 value, degree ≈ 57.

**Rival.** Each node's contexts now spread over 10× more partners, giving more
never-seen pairs and a larger fall. That could pull the peak to lower degree.

**Pass rule:** the seed-mean pilot peak is interior and lies within ±0.1 decade of
log10(57), i.e. between degrees 45 and 72.
- Lower than 45 favours the rival.
- Higher than 72 is unexplained by either.

**Changes for the grid** (from a side review; adopted before the pilot result):
1. The N = 10^4 rules R1/R2 are retired. The N = 10^5 budget axis will be centred on the
   pilot peak, choosing W·E so that every predicted peak is at least 0.3 decade from both
   degree edges.
2. R2 (split invariance) is **exploratory only**. The threshold argument does not imply
   it: more epochs repeat pairs more often, which can enlarge the fall and move the peak.

**Pilot result (2026-11-15 00:09): FAIL by the written rule.**
(`results/ba_mechanism/peak_fit_N100000_W10E5.{json,png}`, `peak_plot_pilot.png`)
- **N = 10^4 reference:** the whole-curve peak is at degree 58 (interior).
- **N = 10^5:** there is no interior peak.
  - The curve rises from 0.97 (degree 5) to about 1.07 by degree ≈ 25.
  - It stays flat or dips slightly through degrees ≈ 25–100. The shoulder sits where
    the N = 10^4 peak was.
  - It then rises again to 1.11 at the top bin (degree ≈ 240).
  - Seed s.e. is ≤ 0.002, so the shape is not noise.
- **Implication:** the curve is not N-invariant at fixed tokens per node. The rival (more
  never-seen pairs giving a larger fall) predicted a *lower* peak, which did not happen
  either. The high-degree rise at N = 10^5 is unexplained.
- **Consequence:** the budget grid is not launched, because there is no peak to centre
  it on and no theory prediction that covers this shape.

## Diagnosis of the pilot (post hoc; `scripts/ba_mechanism/coverage_diagnosis.py`)

- **The rise lines up on absolute degree.** N = 10^4 and 10^5 coincide for degrees 5–12.
- **Coverage does not index the fall.** Coverage is the expected fraction of the network
  seen as context, and it saturates at 1 by degree ≈ 60 at N = 10^4.
- **The fall sits at high relative degree.** At N = 10^4 the strong drop is in hubs with
  degree ≥ 150–450 (k/N ≈ 0.015–0.045). At N = 10^5, individual hubs fall only beyond
  degree ≈ 600–1,600 (k/N ≈ 0.006–0.016). The binned N = 10^5 curve stops at degree 240,
  because a bin needs ≥ 20 nodes, so it misses that fall.
- **Confound:** Gensim's subsampling (sample = 1e-3) thins tokens with corpus share above
  2.62e-3, i.e. degree > 0.0262·N: 262 at N = 10^4 and 2,620 at N = 10^5, which is above
  every node there.

**Check (written before running).** Rerun N = 10^4, W = 10, E = 5 with sample = 0,
seeds 0–4.
- **Subsampling drives the steep hub drop** if the mean normalized norm of nodes with
  degree > 262 is no longer below the mean for degrees 100–262 by more than 0.02.
- **Otherwise** the drop survives without subsampling, and the relative-degree effect
  stands.

**Check result.** Hub drop (degree > 262 minus degrees 100–262), seed mean ± s.e.:
- **sample = 1e-3:** −0.121 ± 0.005.
- **sample = 0:** −0.083 ± 0.005.

By the written rule, subsampling does *not* drive the drop. It accounts for about a third
of it; the rest survives without subsampling, so the high-relative-degree fall stands.

**Post-hoc reading (untested).** In k/N coordinates, the N = 10^5 "second rise"
(degrees 100–400, k/N ≈ 0.001–0.004) overlaps the N = 10^4 rise toward its peak
(k/N ≈ 0.006). Both fall beyond k/N ≈ 0.006–0.01. A possible picture is two scalings:
- an early rise on absolute degree (tokens per node);
- a second rise and fall on relative degree k/N.

At N = 10^4 the two overlap and merge into one peak. At N = 10^5 they separate, which
leaves the plateau at degrees 25–100.

**Unbinned view** (`scripts/ba_mechanism/unbinned_view.py`; every node, 5 seeds; running
median over 100-node windows): this corrects the pilot description.
- **N = 10^5 does have a peak.** The median rises from degree 5 to ≈ 20, matching N = 10^4
  up to ≈ 15, then plateaus near 1.07 over degrees ≈ 20–150. It rises again to ≈ 1.13 at
  degrees ≈ 350–400, then declines. The "no interior peak" result came from the binning
  rule (≥ 20 nodes per bin), which cut off the curve at degree 240.
- **The pilot still fails its written rule.** The peak is near 350–400, not 45–72.
- **The peak moves less in relative degree than in degree.** N = 10^4 peaks near degree
  60 (k/N ≈ 0.006); N = 10^5 near 350–400 (k/N ≈ 0.0035–0.004). That is a factor ~6 in
  degree but ~1.6 in k/N.
- **The spread at fixed degree is large.** The 10–90% band is ±0.05–0.1, comparable to
  the whole curve's variation.

## Two-feature picture at N = 10^5 (checks, then theory and predictions; nothing run yet)

**Checks on existing data:**
- **The second feature is real.** In every one of the 5 seeds, the median normalized
  norm is about 1.065–1.075 at degrees 20–150. It is 1.118–1.127 at 250–500 (26–51 hubs
  per seed), and 1.064–1.104 above 500 (9–17 hubs). The same holds in raw norms.
- **Subsampling does not set the N = 10^4 peak.** The running-median peak is at
  degree 64 with sample = 1e-3 and 56 with sample = 0.
- **Heights:** N = 10^4 peaks at ≈ 1.13–1.14. At N = 10^5, the plateau is 1.07 and the
  hub peak is ≈ 1.12, roughly plateau + 0.06.

**Theory: two additive pieces with different scalings.**
- **(A) Bulk exposure rise.** Indexed by tokens per node, 8·k·W/(⟨k⟩/10). It is
  identical across N and saturates at a plateau of ≈ 1.07 by degree ≈ 20 (W = 10, E = 5).
- **(B) Noise-fit bump.** Indexed by a node's expected repetitions per partner,
  μ_i = m_i/N with m_i ≈ 48·k·W·(10/⟨k⟩) contexts per epoch.
  - For μ ≪ 1 the node has seen almost every partner zero or one time, and too few
    updates per pair to fit that noise, so it carries little excess.
  - For μ ≫ 1 its context histogram converges to π: little noise to fit.
  - So the excess peaks at μ* = O(1).
  - **Estimate:** N = 10^4 peak at k ≈ 60 gives μ ≈ 2.9; N = 10^5 peak at k ≈ 375 gives
    μ ≈ 1.8. That mismatch (×1.6) is unexplained, and k* ∝ N is not yet established.
- **How the two combine:** at N = 10^4, (B) sits on top of (A)'s plateau and the two read
  as one peak. At N = 10^5 they separate into a dense plateau and a sparse hub peak.
- **Jaggedness:** under (B) each hub's norm follows its own realized sampling noise, so
  hub-to-hub scatter is real signal, not only small-sample noise.

**Predictions (pass rules fixed now):**
- **T1 (graph size; N = 3×10^4, W = 10, E = 5, 5 seeds).**
  - The low-degree rise matches N = 10^4 and 10^5 within 0.01 for degrees 5–12.
  - The running-median hub-peak degree k* lies in [112, 181] (μ* in [1.8, 2.9]).
  - Rival scalings: if k* < 112, √N (largest-hub) scaling is favoured; if > 181, the
    μ picture is wrong.
- **T2 (within-node, no new training; N = 10^5 pilot).** For each node of degree ≥ 150,
  compute its realized context histogram from the pilot corpus. Measure its deviation
  from π as the χ² statistic per partner, minus its expectation.
  - **Prediction:** a positive partial Spearman correlation between norm and that excess
    deviation, controlling for log degree, in all 5 seeds.
- **T3 (walks; N = 3×10^4, W = 20, E = 5).**
  - (B) moves: k* halves relative to T1, within ±0.1 decade.
  - (A)'s plateau onset moves to lower degree, but the plateau height stays within 0.02.
- **T4 (exponent; N = 3×10^4, expected power-law graphs with γ = 2.5 and 3.5, W = 10, E = 5).**
  - k* scales with ⟨k⟩ (×1.5 for γ = 2.5, ×0.83 for 3.5), within ±0.1 decade, *when
    nodes exist there*.
  - For γ = 3.5 the largest degree may fall below k*. Then the prediction is no hub peak
    at all, only the plateau.

**T2 result: PASS by the written rule, but weak** (`results/ba_mechanism/t2_within_node.{json,png}`).
- **Partial Spearman** (norm vs context deviation, controlling for log degree), with
  128–144 hubs per seed: +0.095, +0.005, +0.030, +0.263, +0.244.
- **How strong:** a single seed's null s.e. is ≈ 0.085, so three seeds are within noise.
  Pooled over seeds, z ≈ 3.3 (Fisher-z, post hoc). Under no effect, P(all 5 > 0) = 1/32.
- **Why it is weak:** the deviation statistic barely varies across hubs (0.727–0.750 per
  partner, a ~3% range), as expected for multinomial sampling. Total χ² is a blunt proxy;
  the theory points to the noise in the few directions the embedding can fit.

**T1 result** (`results/ba_mechanism/t1_eval.{json,png}`; N = 3×10^4, 5 seeds):
- **(a) PASS.** The low-degree rise matches across N = 10^4, 3×10^4 and 10^5: the largest
  gap in per-degree medians over degrees 5–12 is 0.004 (rule ≤ 0.01). The rise is set by
  absolute degree, now in three graph sizes.
- **(b) FAIL.** The running-median maximum (degree ≥ 20) is at 59, not in [112, 181].
  There is no separate hub peak in the predicted band. The curve is a broad bulge at
  ≈ 1.09–1.10 over degrees ≈ 30–120, which declines slowly to ≈ 1.06 by degree 300.
- **So the μ picture (k* ∝ N) is not supported.**
- **New pattern (post hoc):** the mid-degree level falls with N: ≈ 1.14 (10^4),
  ≈ 1.09–1.10 (3×10^4), ≈ 1.07 (10^5). The N = 10^5 hub peak at ≈ 375 remains unexplained.
- **Caveat:** these are norms divided by the mean over all nodes. That mean is dominated
  by low-degree nodes, so part of an N-dependence in levels may come from normalization.
  Absolute norms have not been compared yet.

**Absolute norms** (`scripts/ba_mechanism/absolute_norms.py`, `results/ba_mechanism/absolute_norms.{png,json}`):
- **The divisor changes with N.** Mean balanced norm is 1.673 / 1.706 / 1.724 for
  N = 10^4 / 3×10^4 / 10^5 (raw: 1.329 / 1.366 / 1.388).
- **Low degree.** Absolute norms *rise* with N: at degree 5, 1.593 / 1.629 / 1.653. The
  T1(a) match therefore holds for the *shape* of the rise, not its level. That level moves
  by about 3.5%, in step with the mean.
- **Mid degree (40–80).** Absolute norms fall with N: 1.892 / 1.866 / 1.839, about −3%.
  The normalized drop was about −6% (1.14 → 1.07), so roughly half of it came from the
  divisor and half is real.
- **Peak height is nearly constant in absolute terms:** ≈ 1.91 at N = 10^4 (degree ≈ 60),
  a broad ≈ 1.87–1.88 at 3×10^4 (degrees ≈ 40–120), ≈ 1.94 at 10^5 (degree ≈ 375). What
  changes with N is mainly where the curve flattens and where it turns down.
- **The curves cross near degree 20–25.** Below that, larger N gives longer vectors;
  above it, up to ≈ 150, larger N gives shorter ones.
- **The same holds for raw norms,** so this is not a gauge effect.

## Plateau + hump hypothesis (POST HOC, UNTESTED; criteria written before this evaluation)

**Hypothesis.** In absolute balanced norm, the curve is a common plateau plus a hump.
- **Plateau:** aligned on absolute degree, i.e. tokens per node. All three N share the
  rise from degree 5 to ≈ 20 and then level off.
- **Hump:** sits on top of the plateau and is aligned on k/N, i.e. corpus share.
  Beyond k/N ≈ 0.006–0.01, norms fall.

**Candidate mechanisms for a corpus-share effect** (none tested):
1. Hub context vectors are updated at rates set by corpus share (as contexts and as
   negatives), which changes the geometry the hub centers face.
2. Subsampling: it acts above degree 0.0262·N, which covers part of the N = 10^4 hub drop.
3. Self-co-occurrence, which is ∝ the node's own corpus share.
4. Negative collisions (Gensim skips negatives equal to the target), ∝ corpus share.
5. The ±6 score cutoff.

**What counts as "fixed"** (real and k/N-aligned), using existing runs only:
- **Data:** N = 10^4 from `results/step0/runs/ba_A_s*.npz`; N = 3×10^4 and 10^5 from
  `results/ba_mechanism/runs/ba_N*_W10_E5_s*.npz`; 5 seeds each; absolute balanced norm.
- **Bins:** log10-degree bins 1/8 decade wide, merged left to right until each bin has
  ≥ 20 nodes in every seed. Bin value = mean over seeds of the per-seed bin mean.
  Seed-level 95% CI = t(4) · sd over seeds / √5.
- **Plateau P_N:** the mean over nodes with degree 20–30, per seed.
- **Hump:** the bin with the largest mean among bins with degree ≥ 40.
  Height D = (hump bin mean − P_N), computed per seed. Location = that bin's mean k/N.
- **C1 (real):** the lower 95% CI bound of D is > 0, at both N = 10^4 and N = 10^5.
  Selecting the maximum bin biases D upward, so this is a lenient test.
- **C2 (k/N-aligned):** the hump locations at N = 10^4 and 10^5 agree within ±0.2 decade
  in k/N, and their spread is smaller in k/N than in k.
- **N = 3×10^4** is reported alongside but is not part of the pass rule.

**Evaluation on existing runs** (`scripts/ba_mechanism/hump_ci.py`, `results/ba_mechanism/hump_ci.{png,json}`):
- **Plateau (degrees 20–30) is common:** 1.844 / 1.845 / 1.842 for N = 10^4 / 3×10^4 /
  10^5. The rise *into* it is not identical in absolute terms: at degree 5 it is
  1.61 / 1.64 / 1.67.
- **C1 (real): PASS.**
  - N = 10^4: D = +0.049 ± 0.011, hump at k = 57 (k/N 0.0057).
  - N = 10^5: D = +0.076 ± 0.014, hump at k = 443 (k/N 0.0044).
  - N = 3×10^4: D = +0.027 ± 0.003, hump at k = 76 (k/N 0.0025).
  The ± values are seed-level 95% CIs. The test is biased upward by picking the maximum bin.
- **C2 (k/N-aligned): PASS as written.** Δlog(k/N) = 0.11 decade against Δlog k = 0.89
  between N = 10^4 and 10^5. Two caveats, both outside the written rule:
  1. **The N = 10^5 hump bin is the last bin.** It is the merged sparse tail (k ≈ 330–1,600,
     ≥ 32 nodes per seed), so its "location" is a tail average, not an interior maximum.
     The fall beyond k ≈ 500 seen in the unbinned view is inside that bin.
  2. **N = 3×10^4 does not line up.** Its hump is weaker and sits at k/N 0.0025, 0.36
     decade below N = 10^4 in k/N. In k it is 0.12 decade from N = 10^4.
- **Verdict:** a hump above a common plateau is real at all three N. Its alignment on
  k/N rests on two sizes, one of which is located only by a tail bin, and the third size
  disagrees. **Not fixed.**

## Plateau: SGD-equilibrium picture (derived and written before the run)

**Target.** The plateau (mean absolute balanced norm, degrees 20–30) is 1.844 at
N = 10^4, 3×10^4 and 10^5. The exact optimum is 1.313 (`results/step0/theory_ba.json`,
setting A). Excess: E² = 1.844² − 1.313² = 1.678 at N = 10^4 (5 seeds).

**Derivation.** Near the optimum, each SGD update for node i is u ← u − η[H(u − u*) + ξ].
Here H is the per-update curvature, ξ the per-update gradient noise (covariance Σ), and
there are T_i updates over training, spread evenly in the training fraction s.
Gensim's step is η(s) = α(1 − s), floored at min_alpha. The squared deviation V obeys

    dV/ds = −2 c α(1−s) T_i V + α²(1−s)² T_i σ²,   c ~ H,  σ² ~ tr Σ.

- **Early on V tracks equilibrium,** V ≈ α(1−s) σ²/(2c). That level is the same for every
  node: drift and noise both scale with T_i. This is the "flat plateau".
- **Late, V freezes.** It stops tracking once the relaxation rate drops below the rate
  at which η changes, (1 − s*)² ≈ 1/(2cαT_i). The frozen value is

      V_final ≈ (σ²/2c) · α(1 − s*) ∝ α^{1/2} T_i^{−1/2}.

- **The min_alpha floor is irrelevant here.** For degree ≈ 25, T_i ≈ 10^4 tokens and
  2cαT_i ~ 10^2–10^3, so freeze-out happens at η ≈ 10^-3 ≫ 1e-4.

**This picture is already in tension with existing data:**
1. It predicts the excess falls as T_i^{-1/2}, i.e. as k^{-1/2}. The N = 10^5 plateau is
   flat (1.84–1.85) from degree 20 to 150, where k^{-1/2} would drop the excess to about
   0.37×.
2. It predicts rarer nodes (smaller T_i) freeze earlier and so are *longer*, which is the
   opposite of the observed rise.
So equilibrium noise is unlikely to be the whole story. The test below is a cheap check
of its one clean scaling.

**Prediction for halving α** (0.025 → 0.0125; min_alpha, corpus and everything else
unchanged): E² scales by 2^{-1/2} = 0.707, so the predicted plateau is
√(1.313² + 0.707·1.678) = 1.706.

**Pass rule:** the ratio E²(α/2) / E²(α) lies in [0.60, 0.82]. 5 seeds, N = 10^4,
Gensim defaults A, Fig. 1(d) corpus.
- **Rivals:** ratio ≥ 0.9 (plateau does not move) rules out equilibrium noise; next
  single knob is epochs. Ratio ≈ 0.5 suggests the excess ∝ α (a deterministic overshoot
  scale), not freeze-out.

**Result: FAIL, and not by either rival** (`results/ba_mechanism/alpha_plateau.{png,json}`).
- **The plateau collapses.** At α = 0.0125 it is 1.378 ± 0.002, against 1.844 ± 0.004 at
  α = 0.025 and the optimum of 1.313.
- **Excess² ratio = 0.104** (per seed 0.100–0.106). Prediction band: 0.60–0.82. The
  "unchanged" rival needed ≥ 0.9; the excess-∝-α rival gives 0.5. Read as a power law,
  the excess scales like α^3.3. This is a steep, threshold-like dependence on step size.
- **The whole curve changes, not just the plateau.** At α/2:
  - Low-degree nodes sit essentially *at* the optimum (1.32 at degree 5).
  - The excess grows steeply with degree, to ≈ 1.91 at degree ≈ 110.
- **At the default α every node is above the optimum,** degree-5 nodes included (1.60).
  So the "rise" is not rare nodes falling short of the optimum. It is excess *above* the
  optimum that grows with degree. Frequent nodes overshoot more, and much more at larger α.
- **What this rules out:** SGD-equilibrium noise as derived (∝ α^{1/2}), and the
  under-trained-rare-nodes reading of the rise. What remains is a large-step-size
  inflation, increasing in step size and in the number of updates, through a mechanism
  not yet identified.

## Proposed per-node Ornstein–Uhlenbeck model: not computed, because existing data already exclude its class

The proposal: du_i = −η(t)π_i H(u_i − u*) dt + η(t)√π_i Σ^{1/2} dW, with Gensim's linear
decay, constants taken at the exact optimum, and E‖u_i‖² solved from the moment ODEs.

**Why it was not computed.** The α-halving test had already run before this proposal
arrived. Any linear OU model with these scalings makes the excess E‖u‖² − ‖u*‖² grow at
most linearly in the step-size scale α:
- equilibrium ∝ α;
- freeze-out under linear decay ∝ α^{1/2};
- unrestrained diffusion in directions with no restoring force ∝ α².

The measurement gives an excess² ratio of 0.104 for α/2, which is ≈ α^{3.3}. Each
regime predicts a ratio of 0.5, 0.71 or 0.25 respectively, so the class is excluded
whatever the constants.

**A second problem.** At the exact optimum the score matrix is rank one, so the
optimum's balanced context factors span a single direction. The prescribed H and Σ are
then rank one, and the model reduces to one dimension. It cannot represent the 99 other
directions in which the trained vectors actually carry norm.

**What the data require instead.** The excess turns on steeply with step size, and with
updates per node at fixed step size. At α/2 low-degree nodes sit at the optimum while
hubs inflate. That points to a nonlinear large-step effect, such as each update's
effective step exceeding a stability or overshoot threshold. No linear-response model
can produce it.

**Verified side-session check (post hoc):** median absolute balanced norm at N = 10^4,
5 seeds pooled, comparing α = 0.025 with α = 0.0125. "α/2 @ 2k" pairs each degree band
with the band at twice the degree (testing whether only α × k matters).

| degree band | α = 0.025 @ k (n) | α/2 @ 2k (n) | α/2 @ k (n) |
|---|---|---|---|
| 5–7 | 1.614 (29,100) | 1.337 (7,339) | 1.321 (29,100) |
| 20–28 | 1.839 (1,883) | 1.469 (459) | 1.374 (1,883) |
| 56–78 | 1.894 (233) | 2.061 (65) | 1.570 (233) |
| 110–154 | 1.823 (69) | 2.678 (22) | 2.034 (69) |

- **α × degree alone does not set the norm:** there is no collapse.
- **The learning rate acts with opposite sign at the two ends.** At the same degree, the
  larger α makes low- and mid-degree nodes *longer* (1.61 vs 1.32 at degree 5) but hubs
  *shorter* (1.82 vs 2.03 at degree 110–154).
- **So the default curve's fall may be large steps capping hub growth,** and its peak the
  crossover. A continuous-time (small-step) noise model has no such cap. A theory needs
  explicit discrete-step, finite-learning-rate effects, for example a stability limit on
  frequently updated nodes that scales as lr × update rate × curvature. It should state
  that as an assumption before computing anything.

## Flat-direction decomposition (written before the run)

**Question.** The exact optimum is rank one: every node has the same center vector
along one direction. Does the whole norm–degree curve live in the other 99 "flat"
directions, which the optimum leaves unconstrained?

**Definitions.**
- **Balanced factors** of the trained model: X = U Vᵀ; take QR of U and of V, then the
  SVD of R_U R_Vᵀ = A S Bᵀ. Then U_bal = Q_U A S^{1/2}, whose row norms are the balanced
  norms used throughout.
- **Optimum direction:** the leading singular direction of the trained X, i.e. the first
  column of U_bal.
- **Parallel component:** p_i = |U_bal[i, 0]|.
- **Orthogonal component:** o_i = ‖U_bal[i, 1:]‖, so that p_i² + o_i² = balanced norm².
- **Optimum level:** the exact rank-one balanced norm for that run's vocabulary and
  settings (`scripts/step0/theory.py`, 1.3134 for seed 0, setting A).

**Prediction.** p_i matches the optimum level for all nodes. All the degree dependence
(rise, plateau excess, hub cap) sits in o_i.

**Pass rule** (N = 10^4, Fig. 1(d) corpus, Gensim defaults A, seed 0, α = 0.025 and
α = 0.0125, applied to each α):
- Use log-degree bins 1/8 decade wide, merged until ≥ 20 nodes each.
- **(a)** Every bin's median p is within ±5% of the optimum level.
- **(b)** Across bins, max − min of median p is ≤ 0.05 × the optimum level (no degree trend).

Pass needs (a) and (b) at both α. Whatever the outcome, I report it and stop.

**Result: PASS at both α** (`scripts/ba_mechanism/flat_directions.py`,
`results/ba_mechanism/flat_directions.{png,json}`; seed 0 only). The α = 0.025 run
reproduces the Fig. 1(d) seed-0 norms exactly.
- **Parallel component:** bin medians 1.307–1.311 (α = 0.025) and 1.304–1.308
  (α = 0.0125), against an optimum of 1.313. Flat in degree, within 0.5% of the optimum.
- **Orthogonal component carries all the degree dependence:**
  - At α = 0.025 it rises from 0.94 (degree 5) to 1.41 (degree ≈ 55), then falls to 1.24
    (degree ≈ 150). It holds a median 38% of each node's squared norm.
  - At α = 0.0125 it rises monotonically from 0.20 to 1.57, with a median share of 3%.
- **Reading:** training puts every node exactly at the optimum along the one direction
  the objective constrains. The rise, plateau excess and hub cap all live in the 99
  directions the optimum leaves free. The learning rate sets how much norm accumulates
  there, and how that depends on degree.
- **Caveats:** one seed per α. The optimum direction is taken from the trained matrix,
  though its parallel value then independently matches the exact optimum.

## Iteration log (working rule: N = 10^4, ≤ 5 seeds, ~10 min per step; prediction written first)

- **It. 1, flat-direction decomposition: PASS.** Along the optimum's direction every node
  sits at the optimum value; the whole degree dependence lives in the 99 flat directions.

### It. 2: is the flat-direction norm the fit to the finite corpus's sampling noise?

- **H (corpus-noise fitting).** The corpus is a fixed finite sample, repeated every epoch.
  U and V jointly fit its sampling noise in the flat directions. A rank-d factorization
  grows those noise modes from small initial values at a rate ∝ step size × the noise's
  singular values. Without repetition there is no fixed noise matrix to fit.
- **Rival (SGD noise).** The flat-direction norm is per-update stochasticity (random
  negatives and window shrinking, redrawn every epoch), independent of whether the data
  repeat.
- **Test:** N = 10^4, Gensim defaults A, α = 0.025, seeds 0–4. Compare (W, E) = (10, 5)
  with (50, 1): the same tokens per node and the same learning-rate schedule. In (50, 1)
  every walk is seen once; the corpus is nested, so its first 10 walks are the Fig. 1(d)
  corpus.
- **Measure:** median o² (squared orthogonal component) per degree bin, as in It. 1,
  pooled over seeds. Bins with degree ≥ 10.
- **Pass (H):** median o²(50, 1) ≤ 0.5 × median o²(10, 5) in every bin, and the parallel
  component's median changes by < 1%.
- **Rival supported:** the o² ratio is within [0.8, 1.25] in every bin.
- **Anything else** is logged as inconclusive.
- **It. 2 verdict: PASS (corpus-noise fitting).** Without repetition, o² drops to
  0.15–0.25× in every bin with degree ≥ 10, and the parallel component changes by
  < 0.5% (`results/ba_mechanism/flat_repeat_test.{png,json}`, 5 seeds). Most of the
  flat-direction norm comes from fitting the repeated corpus.
  - **The residual without repetition still has a shape:** o² ≈ 0.33 → 0.39 (degree 27)
    → 0.23 (degree 150). It is smaller and flatter, but it rises and falls.
  - **Process note:** a stray `ln -sf` deleted the seed-0 vector file. I regenerated it
    deterministically and checked it against the Fig. 1(d) norms (identical).

### It. 3: do the trained flat-direction scores align with the corpus's count noise?

- **H:** the flat-direction score matrix X⊥ = U⊥V⊥ᵀ (balanced gauge, leading direction
  removed) is a fit to the corpus's standardized co-occurrence residual,
  z_ij = (C_ij − M_i q_j)/√(M_i q_j).
  - C is the window-weighted count, with weight (6 − distance)/5 for Gensim's shrinking
    windows, and no subsampling correction.
  - M_i = Σ_j C_ij, and q_j ∝ node j's token count.
- **Expected size:** a rank-99 fit to a 10^4 × 10^4 noise matrix can capture only ~4% of
  its variance, so even a perfect fit correlates at only ~0.2 with z.
- **Test:** seed 0. Take 1,000 rows (nodes) sampled evenly across log-degree. Per row,
  compute the Pearson correlation over all 10^4 columns between X⊥_i and z_i. Do this for
  (10, 5) against its 10-walk corpus, and for (50, 1) against its 50-walk corpus.
- **Pass:** the median row correlation is ≥ 0.10 for (10, 5), and ≥ 2× the (50, 1) median.
- **Fail:** a (10, 5) median < 0.05 means the flat directions are not a fit to this
  noise, despite It. 2.
- **It. 3 verdict: INCONCLUSIVE by the rule.** Median row correlation is 0.127 for
  (10, 5) against 0.071 for (50, 1): a ratio of 1.8, short of the 2× required
  (`results/ba_mechanism/noise_alignment.{png,json}`).
  - **The plot (post hoc) shows strong degree structure.** In (10, 5) the alignment rises
    with degree, from ≈ 0.11 at degree 5 to ≈ 0.45 for degree ≥ 100. In (50, 1) it stays
    ≈ 0.05–0.15 at all degrees.
  - **The median is dominated by low-degree rows,** and my "~0.2 ceiling" estimate
    (i.i.d. noise across the whole matrix) was wrong for high-degree rows.
  - **Suggestive reading, untested:** a node's flat-direction scores are a fit to its own
    count noise, and the quality of that fit grows with degree, i.e. with updates.

### It. 4: flat-direction norm = noise modes grown exponentially from the init (written before computing)

**Model.** At the flat optimum, Gensim's per-epoch gradient on the scores is the fixed
noise matrix

    A_ij = C_ij σ(−s0_j) − k M_i q_j σ(s0_j),

where:
- C_ij is the window-weighted count per epoch, with weight (6 − distance)/5;
- M_i = Σ_j C_ij;
- q_j ∝ count_j^0.75;
- s0_j is the exact optimum score for context j (`scripts/step0/theory.py`, setting A).

Its expectation is zero; its realization is the corpus's sampling noise. With Y = X⊥ small,
the updates per epoch are U⊥ += η A V⊥ and V⊥ += η Aᵀ U⊥. So each singular pair (s_k) of A
grows as exp(g_k) from the init, with

    g_k = s_k · Σ_epochs η ≈ s_k · α · E / 2      (linear decay; E = 5).

A mode saturates once its scores reach the noise they fit.
- **Init scale:** Gensim's center init has ‖u‖ ≈ 0.5/√(3d) ≈ 0.029 and contexts start at
  zero, so a mode needs e^{g_k} ≈ (scale of the fit)/0.029.
- **Threshold:** I take g* = ln(1/0.029) ≈ 3.5 as the order-of-magnitude point for reaching
  saturation.
- **Assumptions:** linearized at s0 (valid only while Y is small); the ±6 cutoff,
  subsampling of hubs above degree 262, and Gensim's negative-collision skipping ignored;
  all constants computed, none fitted.

**Predictions** (seed 0, N = 10^4, W = 10):
- **P4a (parameter-free, from counts only):** the top singular values of A put the growth
  exponents in the range where α matters. At α = 0.025, at least 50 of the top 99 modes
  have g_k > 3.5. At α = 0.0125, at most 20 do.
- **P4b (trained vectors):** in the balanced gauge, count the flat-direction modes with
  singular value > 10% of the largest flat-direction singular value.
  - Prediction: ≥ 50 at α = 0.025 and ≤ 20 at α = 0.0125.
  - The degree dependence then follows from which nodes load on the grown modes.

**Pass:** P4a and P4b both hold. If P4a fails, the exponential-growth mechanism is wrong
in magnitude, whatever P4b shows.
- **It. 4 verdict: FAIL (P4a and P4b)** (`results/ba_mechanism/noise_modes.{png,json}`).
  - The noise gradient's singular values are large: s_1 = 562, s_2..10 ≈ 240–300,
    s_99 = 144. So g_k = s_k α E/2 runs 9–35 at α = 0.025 and 4.5–18 at α = 0.0125.
  - All 99 modes exceed g* at *both* α, and the trained flat spectra are broad at both
    (99 and 92 modes > 10% of the top).
  - Yet the trained flat-direction scale differs: the top singular value is 155 at
    α = 0.025 and 28 at α = 0.0125.
  - So growth time does not limit the fit, and the linearized model is wrong in magnitude.
    Something sets an α-dependent saturation level.

### It. 5: does the excess depend on accumulated learning or on step size itself? (written before running)

- **H (accumulated learning):** the excess depends on α·E, i.e. Σ_epochs η. Then
  (α = 0.0125, E = 10) matches (α = 0.025, E = 5).
- **Rival (step size itself):** a discrete-step or saturation effect set by the size of
  each update. Then (α/2, E = 10) stays near (α/2, E = 5), whose plateau excess² ratio
  is 0.104.
- **Caveat:** E = 10 also repeats the corpus twice as often, which It. 2 says *increases*
  the fit. That biases toward H, so a rival result is the stronger one.
- **Test:** N = 10^4, Fig. 1(d) corpus (W = 10), Gensim defaults A, α = 0.0125, E = 10,
  seeds 0–4. Plateau = mean absolute balanced norm at degrees 20–30; excess² =
  plateau² − 1.313²; ratio against α = 0.025, E = 5.
- **H passes** if the ratio is in [0.8, 1.25]. **Rival passes** if the ratio is ≤ 0.35.
  Anything else is inconclusive.
- **It. 5 verdict: PASS (accumulated learning) for the plateau.** (α = 0.0125, E = 10)
  restores the plateau to 1.904 (excess² ratio 1.13), against 1.844 for (0.025, 5) and
  1.378 for (0.0125, 5) (`results/ba_mechanism/lr_vs_epochs.json`).
  - **Post-hoc whole-curve comparison** (medians, 5 seeds):

    | degree | (0.025, 5) | (0.0125, 10) | (0.0125, 5) |
    |---|---|---|---|
    | 5–7 | 1.614 | 1.613 | 1.321 |
    | 10–14 | 1.742 | 1.757 | 1.337 |
    | 20–28 | 1.839 | 1.897 | 1.374 |
    | 40–55 | 1.891 | 2.044 | 1.467 |
    | 56–78 | 1.894 | 2.158 | 1.570 |
    | 80–109 | 1.869 | 2.231 | 1.743 |
    | 110–154 | 1.823 | 2.237 | 2.034 |
    | 155–400 | 1.724 | 2.105 | 2.518 |

  - **The low end is set by α·E. The mid and high end are not:** at equal α·E, the
    smaller step with more epochs gives larger hubs and a later peak. That mixes up step
    size with how often the corpus repeats.

### It. 6: is the hub cap a step-size effect or a repetition effect? (written before running)

- **Design:** (α = 0.0125, W = 20, E = 5) has the same accumulated learning per node as
  (0.025, 10, 5), α·W·E, and the same number of repetitions (5 epochs), but half the
  step size. The corpus is nested: its first 10 walks are Fig. 1(d).
- **H (step-size cap):** large steps limit hub growth. Then hubs at degrees 80–154 are
  *larger* than the default's by ≥ 0.1 (median), while degrees 5–14 match within 0.03.
- **Rival (accumulated learning plus repetition):** the whole curve matches the default
  within 0.03 at every band listed in It. 5.
- **Anything else** is inconclusive.
- N = 10^4, Gensim defaults A, seeds 0–4.
- **It. 6 verdict: INCONCLUSIVE** (`results/ba_mechanism/step_vs_repetition.json`).
  - **Hubs are larger at half the step**, as the step-size cap predicts: +0.115 at
    degrees 80–109, +0.259 at 110–154, +0.337 at 155–400.
  - **But the low end does not match:** −0.24 to −0.31 at degrees 5–28.
  - **So equal per-node accumulated learning (α·W·E) does not reproduce the low end; equal
    α·E at fixed W did (It. 5).** That fits corpus-noise fitting: how far the fit gets is
    set by α·E, and the noise it fits shrinks with W.
  - **The hub cap is now seen twice** (It. 5 and It. 6: smaller steps give larger hubs at
    equal α·E and at equal α·W·E). It has not yet passed a written rule.

### It. 7: collapse test, no training (rule written before plotting)

**Hypothesis.** ‖u_i‖² = n0² + F(τ_i) · S_i, where:
- n0 is the exact optimum level (`theory.py`, from each run's settings and counts);
- S_i is the memorizable sampling noise, ∝ 1/(k·W);
- F is memorization progress, rising from 0 to 1 in τ_i ∝ α·E·k·W;
- a step-size cap lowers F for hubs at large α.

**Collapse variables:** y = (balanced norm² − n0²)·(k·W) against x = α·E·k·W.

**Conditions** (seeds pooled within each):
- N = 10^4, α = 0.025: (W, E) = (10, 5) [5 seeds], (20, 5) [seed 0], (50, 1) [5 seeds,
  from saved vectors].
- N = 10^4, α = 0.0125: (10, 5), (10, 10), (20, 5) [5 seeds each].
- N = 3×10^4 and 10^5, α = 0.025: (10, 5) [5 seeds each].
- **Excluded:** the sample = 0 runs, which use a different setting.

**Bins:** log10 x, 0.1 decade wide. A condition counts in a bin if it has ≥ 20 nodes
there. Its value is the median y of those nodes.

**Pass rule:**
- **(i) Collapse:** take every bin with ≥ 2 conditions, excluding α = 0.025 nodes with
  k ≥ 80. The spread (max − min)/mean of the condition medians must be ≤ 0.40 (±20%) in
  ≥ 80% of those bins.
- **(ii) Cap:** in bins where both are present, the α = 0.025 hub medians (k ≥ 80) lie
  below the mean of the non-excluded conditions in ≥ 80% of bins.

Pass needs both (i) and (ii). If it fails, I report how and stop, with no patching.
- **It. 7 verdict: FAIL** (`results/ba_mechanism/collapse_test.{png,json}`).
  - **(i) Collapse: 0 of 17 shared bins within ±20%** (spreads 0.58–2.06).
  - **(ii) Cap: PASS.** All α = 0.025 hub medians lie below the others.
  - **How it fails:** the α = 0.025 runs collapse among themselves — (10, 5), (50, 1),
    N = 3×10^4 and N = 10^5 — and so does (α = 0.0125, E = 10). Within that group,
    S ∝ 1/(kW) holds: (50, 1) matches (10, 5) once y is scaled by W.
  - **But (α = 0.0125, E = 5) and (α = 0.0125, W = 20, E = 5) do not.** They lie far
    below at small x and cross above at large x. So F is not a function of α·E·k·W alone.
  - Per instructions: no patching, and It. 9 (conditional on a pass) is skipped.

### It. 8: It. 1 flat-direction decomposition on all 5 seeds (rule as in It. 1)

N = 10^4, α = 0.025, (W, E) = (10, 5), seeds 0–4 (vectors already saved in It. 2; no
training).
- **(a)** Every degree bin's median parallel component is within ±5% of n0 = 1.3131.
- **(b)** Across bins, max − min ≤ 0.05·n0.

Both must hold in every seed.
- **It. 8 verdict: PASS.** In all 5 seeds the parallel-component bin medians lie in
  1.3056–1.3112 (n0 = 1.3131), flat in degree
  (`results/ba_mechanism/flat_directions_5seeds.json`).

### Correction: It. 7 is superseded

It. 7 is logged as run (FAIL) but superseded: its scalings S ∝ 1/(kW) and τ ∝ αEkW were
guesses, so its failure cannot separate "picture wrong" from "guess wrong". Nothing below
builds on it.

**Open tension from It. 4:** the noise modes would fully grow at both α (g_k = 4.5–35),
yet α/2 changes the curve hugely. Growth from the init is not the bottleneck.

### It. 7′: derive S_i, the fully memorized flat-direction norm, with no training (definition fixed before computing)

**Linearization.** Around each optimum score s0_j, each entry's loss is a weighted least
squares, ½ h_ij (Y_ij − T_ij)², with:
- **curvature** h_ij = (E[C_ij] + k M_i q_j) σ(s0_j) σ(−s0_j);
- **target** T_ij = A_ij / h_ij, where A_ij = C_ij σ(−s0_j) − k M_i q_j σ(s0_j) is the
  per-epoch noise gradient of It. 4.

At the optimum, E[C_ij] = k M_i q_j e^{s0_j}, so h_ij = r_i c_j is separable, with
r_i = M_i and c_j = k q_j (1 + e^{s0_j}) σ(s0_j) σ(−s0_j).

**Conversion to score units, explicitly:**
1. Z̃ = D_r^{-1/2} A D_c^{-1/2}, the standardized noise gradient.
2. Its best rank-99 approximation is [Z̃]_99.
3. The fully memorized flat scores are Y* = D_r^{-1/2} [Z̃]_99 D_c^{-1/2}.
4. S_i = squared row norm of the balanced left factor of Y*. That is the predicted
   o_i² at full memorization, in the balanced gauge, with no constants.

**Inputs:** window-weighted counts C as in It. 3/4; q ∝ count^0.75; s0 from `theory.py`.
Subsampling of hubs above degree 262 and Gensim's negative-collision skipping are ignored.

**Report:** S_i against degree for the seed-0 corpus at W = 10 and at W = 50 (50 walks).

### It. 8′: does o_i² track S_i? (rule fixed before running)

- **Saturated case:** α = 0.0125, E = 10, W = 10, seed 0, with vectors saved.
- **Measure:** o_i² = ‖U_bal[i, 1:]‖², the flat part of the trained model.
- **Pass:**
  - **(a)** Spearman(o_i², S_i) ≥ 0.7 across nodes.
  - **(b)** Bin nodes into 20 equal-count bins of S. The log–log slope of median o²
    against median S lies in [0.7, 1.3].
- **Also report** α = 0.025, E = 5 (same corpus) under the same rule.
- **If the saturated case fails,** memorization of corpus noise is not what sets the
  flat-direction length; report and stop.
- **It. 7′ result:** S_i (fully memorized flat norm) *falls* steadily with degree, roughly
  ∝ k^{-0.7}, from ≈ 6 at degree 5 to ≈ 0.3 at degree ≈ 150 (W = 10). It is about 2×
  lower at W = 50 (medians 3.52 vs 1.60) (`results/ba_mechanism/memorized_noise.{png,json}`).
- **It. 8′ verdict: FAIL, with the wrong sign.**
  - Spearman(o², S) = −0.78 for (α = 0.0125, E = 10) and −0.76 for (0.025, 5).
  - Binned log–log slopes are −0.51 and −0.41.
  - Trained o² *rises* with degree, while S falls.
  - Median o²/S = 0.29: rare nodes are far below full memorization, and hubs at or above
    it.
- **Reading, per the rule:** the length in the flat directions is not set by how much
  corpus noise each node could memorize. If it were, rare nodes would be longest.
  - **Caveat:** the "saturated" run is clearly not saturated for rare nodes (o² ≪ S). So
    an alternative reading is that progress, not capacity, sets the curve. That conflicts
    with It. 4's estimate that growth is fast.
  - Stopping here, as instructed.

## New loop: fit/look → derive → predict an untried setting → one test run

**Run ledger:**
- **Exploration** (may be fitted; never used as tests): every run so far. That includes
  the seed-0 vector runs (α, W, E) = (0.025, 10, 5), (0.0125, 10, 5), (0.0125, 10, 10),
  (0.025, 50, 1); all 5-seed norm runs; and N = 3×10^4 and 10^5.
- **Test:** none yet.

### It. 9, step 1 (exploration): F_i = o_i²/S_i against progress x_i = α·E·count_i
(`scripts/ba_mechanism/progress_explore.py`, `results/ba_mechanism/progress_explore.{png,json}`, seed 0)

- **No single form collapses the runs** (non-hubs, k < 80; log residuals):
  - saturating exponential: RMS 0.98, between-run spread 2.28;
  - Hill (A = 1.05, x0 = 101, a = 3.46): RMS 0.57, spread 0.87;
  - power law (F ∝ x^2.18): RMS 0.68, spread 1.44.
- **How the runs fan apart:**
  - (0.025, 10, 5) and (0.0125, 10, 10) coincide: same α·E, same W.
  - (0.0125, 10, 5) is steeper (log-log slope ≈ 2 against ≈ 1). At equal x it starts lower,
    then crosses above.
  - (0.025, 50, 1) grows more slowly and levels off near F ≈ 1.5.
  - So F depends on α·E and on count_i *separately*, not only on their product. It also
    depends on W beyond the count.
- **F exceeds 1 widely:** ≈ 5–8 for the top non-hub bins, and 10–60 for hubs. The
  linearized full-memorization S is not an upper bound. The trained flat scores go past
  the linearized target, consistent with unseen pairs (target −∞) being pushed beyond it.
- **What a derivation must explain:**
  1. F depends on α·E at fixed W and count.
  2. The low-x slope is steeper at smaller α·E.
  3. Without repetition (W = 50, E = 1) the fit levels off.
  4. F > 1, i.e. the nonlinear unseen-pair push.
  5. S ∝ k^{-0.7}.

### It. 9, step 2 (derive): o²_i ≈ G(αE) · k_i^β, written after fitting, before any new run

**Fits** (exploration runs only; `results/ba_mechanism/g_form_fit.json`):
- At (α = 0.0125, E = 5), the unsaturated regime, the seed-mean median o² over degrees
  5–80 follows o² = e^{−6.334} k^{1.439}.
- Between αE = 0.0625 and 0.125, the k = 5 band gives ln o² growing at λ = 62.7 per unit
  αE (o² 0.0161 → 0.812).

**Derivation from the It. 4 linear-mode picture, and how it compares:**
- **G:** modes grow as e^{g_k} with 2g_k = s_k·αE, so o² ∝ e^{s αE} and the predicted
  λ = s_eff. The top 99 singular values of the noise gradient are s_k = 144–562, so
  λ ≥ 144. The fitted λ = 63 is 2.3–9× smaller. **The derivation gets the functional form
  (exponential in αE) but not the rate.** No constant-free G yet.
- **Loading β:** row i of the noise gradient has size ∝ √M_i ∝ √count_i, so a node's
  squared loading on the grown modes is ∝ count_i. That predicts β = 1; the fit is 1.44.
  **The extra 0.44 is unexplained.** One candidate: high-count rows load
  disproportionately on the fastest-growing modes.

**So step 3 below tests the fitted form, not a derived theory.** It checks that o² grows
exponentially in αE at fixed degree (interpolation in αE) with loading ∝ k^1.44. Even a
pass would not establish the mechanism or the constants.

### It. 9, step 3: prediction for an untried setting (written before training)

- **Setting (test, never used for fitting):** N = 10^4, Fig. 1(d) corpus, W = 10, E = 5,
  α = 0.018 (αE = 0.09), Gensim defaults otherwise, seeds 0–4.
- **Prediction (unsaturated regime):** o²(k) = e^{−6.334} k^{1.439} e^{62.7·(0.09 − 0.0625)},
  i.e. median o² of

  | degree | 5 | 6 | 7 | 8–9 | 10–11 | 12–14 | 15–17 | 18–21 | 22–25 |
  |---|---|---|---|---|---|---|---|---|---|
  | o² | 0.101 | 0.131 | 0.164 | 0.216 | 0.293 | 0.398 | 0.537 | 0.713 | 0.933 |

  At higher degree saturation should bend the curve below the form. That is not
  predicted numerically.
- **Pass:** in ≥ 7 of these 9 bands, the seed-mean of the per-seed median o²
  (balanced norm² − 1.313²) is within ±25% of the prediction.
- **It. 9 step 4 (TEST) verdict: FAIL, 4 of 9 bands within ±25%**
  (`results/ba_mechanism/g_form_test.{png,json}`; the α = 0.018 runs are test runs).
  - **Observed/predicted** runs from 1.89 (degree 5) through 1.36 (10–11) and 1.01 (18–21)
    to 0.93 (22–25). Above the scored range it continues down to 0.57 at degrees 56–80.
  - **How it fails:** the degree exponent is not fixed. Over degrees 5–25 the log–log
    slope is ≈ 1.44 at αE = 0.0625, ≈ 0.9 at 0.09, and ≈ 0.3 at 0.125. Low-degree nodes
    gain far more as αE rises than k^1.44 × G(αE) allows.
  - The separable form G(αE)·k^β is rejected. Increasing αE flattens the curve
    progressively, from the low-degree end upward, not only by saturating hubs.

### Robustness of It. 1: the optimum direction defined from theory, not from the trained matrix (rule written first)

- **Direction:** take the exact optimum scores a_j for the run's vocabulary and settings
  (`theory.py` `scores`, setting A; x*_ij = a_j). With balanced context vectors v_j, solve
  the weighted least squares b = argmin Σ_j q_j (v_j·b − a_j)². The weights are q_j, the
  negative-sampling distribution ∝ count_j^0.75.
- Then b is the common center vector that reproduces the optimum scores from the trained
  contexts. The direction is e = b/‖b‖.
- **Split:** parallel p_i = u_i·e (balanced gauge); orthogonal o_i = ‖u_i − p_i e‖.
- **Pass:** in every degree bin (≥ 20 nodes), the median p_i is within ±5% of 1.3131, and
  max − min across bins is ≤ 5% of 1.3131. This must hold for α = 0.025 seeds 0–4 and
  α = 0.0125 seed 0 (W = 10, E = 5).
- **Also report:** ‖b‖, and the angle between e and the trained leading singular direction.
- **If it fails:** the It. 1 split may be partly built in by construction, and every
  downstream o² result is flagged for re-checking.
- **Robustness verdict: PASS in all 6 runs** (`results/ba_mechanism/theory_direction_split.json`).
  - **Parallel bin medians:** 1.3056–1.3109 (α = 0.025, seeds 0–4) and 1.2962–1.3046
    (α = 0.0125), all within 1.3% of 1.3131 and flat in degree.
  - **‖b‖** = 1.319–1.320 and 1.331.
  - **Angle to the trained leading direction:** 1.6–1.9° (α = 0.025) and 6.4°
    (α = 0.0125).
  - **Fit of v_j·b to a_j:** correlation 0.966–0.971.
  - **Conclusion:** the It. 1 split is not built in by construction. A direction defined
    from theory alone gives the same result, so the downstream o² results stand.

### Literature check and per-node-time exploration (exploration only)

**Karkada, Simon, Bahri & DeWeese, arXiv:2502.09863** ("Closed-Form Training Dynamics
Reveal Learned Features and Linear Structure in Word2Vec-like Models", v3, Oct 2025; arXiv
lists no venue, so the "NeurIPS 2025" attribution needs a source):
- They study a quartic Taylor approximation of word2vec with tied weights, under
  population gradient flow from vanishing init.
- Components are learned sequentially, each on a sigmoid with onset
  τ_k = (1/λ_k) ln(λ_k/s_k²(0)).
- They do **not** model finite-corpus sampling noise, norm vs frequency, finite steps or
  learning-rate decay.

This is prior art for how the structural (parallel) part is learned. Our flat-direction,
corpus-noise part is outside its scope.

**Is o² a shared function of per-node time t = α·E·k?** (W = 10; α = 0.0125, 0.018, 0.025
at E = 5, and α = 0.0125 at E = 10; 5 seeds each; `results/ba_mechanism/pernode_time_explore.{png,json}`.)

**No.** Interpolated o² at equal per-node time:

| t | α = 0.0125, E = 5 | 0.018, 5 | 0.025, 5 | 0.0125, 10 |
|---|---|---|---|---|
| 1 | 0.098 | 0.421 | 1.089 | 1.099 |
| 2 | 0.253 | 0.823 | 1.494 | 1.593 |

- Only runs with equal α·E coincide.
- At fixed per-node time, o² still rises about 11× from αE = 0.0625 to 0.125.
- So per-node timing alone does not produce the curve. A global α·E-dependent factor
  dominates, for example the build-up of the shared context field V⊥ that all nodes
  train together.
- This contradicts the central premise of the refined hypothesis (a shared sigmoid
  evaluated at t_i). The DCSBM testbed is deferred until there is a per-node law worth
  carrying over.

**Parked (later step, do not start):** the expected-DCSBM testbed with heavy-tailed θ.
It resumes only once a per-node law holds on the BA expected graph.

**Step 1 verdict (exploration):** a shared Saxe sigmoid in per-node time t = α·E·k
(fitted A = 1.28, τ = 0.43, u0 = 0.011) does **not** reproduce the runs
(`results/ba_mechanism/pernode_sigmoid_fit.json`).
- RMS log residual is 0.87.
- Per-run median residuals are −1.16 (α = 0.0125, E = 5), +0.07 (0.018, 5),
  +0.33 (0.025, 5) and +0.53 (0.0125, 10): a spread of 1.69 log units, i.e. ≈ 5.4×.
- Per-node time alone cannot give both the rise with count and the steep α·E dependence.
- Step 2 (deriving that sigmoid's constants) has no target until a form survives
  step 1, so it is not started.

## Theory testbed: full-batch toy of Gensim SGNS (`scripts/ba_mechanism/toy_sgns.py`, env `.venv-toy`)

**Model:** n = 2,000 BA degrees; W = 10 walks of length 80; iid tokens. The exact
finite-corpus SGNS loss, with window-weighted positive counts and expected negatives
(k = 5, q ∝ count^0.75). No subsampling (sample = 0) and no collision skipping.
- **Init:** Gensim's (centers uniform ±0.5/d, contexts 0).
- **Dynamics:** each epoch is full-batch gradient flow of the epoch-summed loss, run for
  time η with Gensim's linear decay 0.025 → 1e-4, and integrated in thousands of explicit
  sub-steps for stability. So per-row rates scale with counts, as in per-token SGD.
- **Gensim references:** trained on the identical corpus, also with sample = 0.

**Faithfulness criteria** (written before any toy result was seen). The toy reproduces the
established Gensim facts if:
- **F1:** at α = 0.025, the median parallel component in every degree bin is within ±5% of
  n0, flat in degree.
- **F2:** at both α, bin-median o² rises with degree over k = 5–50 (Spearman > 0.8).
- **F3:** the plateau (degrees 20–30) excess² ratio between α = 0.0125 and α = 0.025 is
  ≤ 0.35. Gensim at N = 10^4 gave 0.10.
- **F4:** a fresh corpus each epoch gives median o² ≤ 0.5× the repeated-corpus value at
  every bin with k ≥ 10.

If any criterion fails, I find the missing ingredient before doing any theory. Toy and
Gensim curves are also overlaid on the same corpus.
- **Toy faithfulness verdict: F1–F4 all PASS** (`results/ba_mechanism/toy_faithfulness.{png,json}`;
  n = 2,000, seed 0).
  - **F1:** parallel bin medians are 1.312–1.323 against n0 = 1.312.
  - **F2:** Spearman of o² against degree is 1.0 at both α.
  - **F3:** plateau excess² ratio is 0.049 (Gensim on the same corpus: 0.088).
  - **F4:** fresh/repeated o² is 0.19–0.29 at k ≥ 10.
  - **Toy against Gensim on the same corpus:** balanced norms match closely at α = 0.0125
    everywhere, and at α = 0.025 up to degree ≈ 12 (1.509 vs 1.515 at k = 5; 1.663 vs 1.662
    at k ≈ 12).
  - **Above that, the toy keeps rising** (2.14 vs 1.81 at k ≈ 33). The full-batch-flow toy
    lacks the hub cap. The cap therefore needs an ingredient the flow lacks, most likely
    Gensim's discrete per-token steps.
  - **Limitation:** at n = 2,000, bins with ≥ 15 nodes reach only k ≈ 33, below the
    N = 10^4 peak at ≈ 60.

## Step 0 (hygiene)

**0a. Why the theory-defined parallel part read 1.20 (Gensim, α = 0.0125, n = 2,000) and
1.24 (fresh-corpus toy), against n0 = 1.312.** Diagnosis from saved final vectors:
- **The structural part is trained.** Token-weighted mean reached scores vs optimum:
  −1.607 vs −1.631 (Gensim) and −1.6312 vs −1.6319 (toy). Their rank-one level is
  1.303 and 1.313 ≈ n0. The trained X is essentially rank one: s2/s1 ≈ 0.002.
- **So the low reading is an estimator artifact.** The least-squares b (v_j·b ≈ a_j) has
  ‖b‖ = 1.43 and 1.39, above n0. When V⊥ is small, the regression fits the small
  context-to-context variation of a_j using flat directions with large coefficients. That
  tilts e away from the common mode, and p_i = u_i·e reads low.
- **Formula/verdict:** the parallel level equals the rank-one level of the reached mean
  scores (≈ n0) whenever the mean-score gap ≈ 0. The theory-direction estimator is
  unreliable when V⊥ is small; there the leading singular direction (s2/s1 ≈ 0.002) is
  the right estimator. N = 10^4 at α = 0.025 is unaffected: there the two directions
  agree within 2°.
- **Collision factor:** the toy's optimum now omits Gensim's (1 − π) factor, which the
  toy does not implement. n0 changes from 1.3122 to 1.3124, i.e. negligible.

**0b. N = 10^4 toy on ember: blocked.** The session's permission classifier denied
creating the remote environment. It awaits the user's decision; nothing was installed on
ember.

**Compute note (overnight window):** ember stays blocked by this session's permission
classifier, and a relayed approval cannot override it, so all compute runs locally on the
Mac's GPU at n = 2,000. The user can grant ssh access to ember for N = 10^4 later.

## Step 1: linear regime of the flat dynamics (derivation written before the run)

**Toy dynamics** (exactly what `toy_sgns.py` implements): dU/dτ = −R V and dV/dτ = −Rᵀ U,
with R = Neg∘σ(X) − C∘σ(−X) and X = U Vᵀ. τ = ∫η dt is the cumulative learning rate,
τ(f) = E[α f − (α − 1e-4) f²/2] at training fraction f. There is no separate per-row rate:
the count scaling is inside C and Neg.

**Linearization around the optimum.** Write X = X0 + Y, with X0 = 1aᵀ and Y the flat part.
Then R ≈ −A + O(Y), where

    A_ij = C_ij σ(−a_j) − Neg_ij σ(a_j)

is the corpus noise matrix. Its expectation is zero, because E[C_ij] e^{−a_j} = Neg_ij at
the optimum. To first order in the flat components, with the common mode already formed:

    dU⊥/dτ = A V⊥,   dV⊥/dτ = Aᵀ U⊥.

**Exact solution,** with A = P S Qᵀ, Gensim's U(0) = U0 and V⊥(0) = 0:

    U⊥(τ) = P cosh(Sτ) Pᵀ U0,   V⊥(τ) = Q sinh(Sτ) Pᵀ U0,

so the predicted flat score matrix is Y(τ) = U⊥ V⊥ᵀ. The predicted o_i²(τ) is the squared
row norm of Y's balanced left factor. It is computed from the corpus (A) and the init (U0)
alone, with no constants.

**Assumptions:**
- the common mode forms much faster than the flat modes grow;
- Y is small, so the linear regime holds;
- the toy's dynamics run in continuous time.

**Test** (n = 2,000, seed 0, α = 0.025, W = 10, E = 5; 50 snapshots per epoch):
- Use snapshots where the predicted median o² lies in [1e-3, 0.1] (the linear regime).
- Compare toy against prediction node by node.
- **Pass:** Spearman(pred, toy) ≥ 0.7 and median toy/pred within [0.5, 2] in ≥ 80% of
  those snapshots.
- **If it fails:** name the broken assumption, make one derived fix, and re-test.
- **Step 1 verdict: FAIL** (32% of 47 linear-regime snapshots pass;
  `results/ba_mechanism/step1_linear.{png,json}`; n = 2,000; s_1 = 200, s_100 = 96).
  - **τ ≈ 0.026–0.030: agreement.** Node-by-node Spearman is 0.90–0.91, and toy/pred
    falls 1.6 → 0.65, so the medians cross in this window.
  - **τ < 0.02:** toy o² = 0.07–0.2 while the prediction is ≤ 1e-3 (ratio 60–3,500).
  - **τ > 0.03:** the prediction grows as e^{2sτ}; the toy grows slowly (saturation).
    Spearman stays 0.6–0.8.
  - **Broken assumption (early):** the toy's o² was measured with the regression-defined
    direction. Step 0a showed that direction mis-reads when V⊥ is small, which is the case
    at early τ, so the early toy o² is a measurement artifact.
  - **One derived fix (from Step 0a, not fitted):** measure o² as the squared balanced
    norm outside the leading singular direction, ‖U_bal[i, 1:]‖². The prediction and rule
    are unchanged; rerun and re-test.
  - **Late failure:** saturation is not part of the linear model. It is the next term
    (Step 2), not a fix here.
- **Step 1 re-test after the fix: FAIL by the written rule, 78.7% of 47 snapshots
  (threshold 80%)** (`results/ba_mechanism/step1_linear_o2_sv.{png,json}`).
  - **Substance:** the exact linear solution matches the toy node by node from the start
    of training up to τ ≈ 0.022 (median o² up to ≈ 0.003). Spearman is 0.98–0.99 and
    median toy/pred is 0.90–0.96, with no fitted constants.
  - The failing snapshots are all at τ ≳ 0.027, where the toy starts to saturate (ratio
    0.72 → 0.43 → …). The scoring window [1e-3, 0.1] reached past the onset of saturation.
  - **Per the brief, Step 1 failing twice is a hard stop.** I stop here rather than
    change the window after seeing the data.

## SUMMARY OF THE OVERNIGHT WINDOW (read this first)

- **Derived and verified (node by node, whole trajectory):**
  - the structural part is the exact optimum (5 seeds, two direction definitions);
  - the flat part's *onset* is the exact bilinear noise dynamics
    U⊥ = P cosh(Sτ) PᵀU0, V⊥ = Q sinh(Sτ) PᵀU0, with A the corpus noise matrix at the
    optimum. It holds with Spearman 0.98–0.99 and amplitude within 10% until o² ≈ 0.003.
- **Formally failed (hard stop):** Step 1's written rule (78.7% < 80%), because the
  window included the onset of saturation.
- **Not reached:** Step 2 (saturation: the toy grows ~ linearly in τ after τ ≈ 0.03
  while the linear solution explodes), Step 3 (hub cap; needs discrete steps) and
  Step 4 (fresh Gensim test).
- **Stated gaps:** what limits growth after onset. Known candidate: the cubic restoring
  term −(H∘Y)V⊥ of the per-entry curvature. Row-dependent rates in the weighted flow
  rule out an exact Saxe closed form.
- **Pending permission:** N = 10^4 confirmation on ember (blocked by the session
  classifier).
- **User decisions:**
  1. Accept the onset result and let Step 2 proceed. The rule failure is a window choice,
     not the dynamics.
  2. Grant ssh permission to ember for N = 10^4.

## Training as a spectral filter on the corpus noise (step-1 hard stop lifted by the user)

**Measurement** (`scripts/ba_mechanism/spectral_filter.py`, `results/ba_mechanism/spectral_filter.png`;
n = 2,000, seed 0; α = 0.025 and 0.0125; 10 snapshots per epoch; exploration).
- Project the flat scores Y onto the corpus noise modes (A = P S Qᵀ):
  c_k = P_kᵀ Y Q_k, with filter f_k = c_k / t_k and t_k = P_kᵀ T Q_k (T = A/h, the
  linearized target).
- **The filter collapses on s_k·τ** across modes 1–400, all snapshots and both α: one
  sharp sigmoid, ≈ 0 below s_k τ ≈ 4 and rising to ≈ 0.9 by s_k τ ≈ 12.
- **The diagonal captures much of Y, but not all:** 0.75 of ‖Y‖² at τ ≈ 0.025, falling to
  0.41 by the end at α = 0.025 (0.72 at the end of α = 0.0125). The rest is mode mixing.

**Derived filter (written before comparing).** Step 1's exact early solution gives
c_k = g_k cosh(s_kτ) sinh(s_kτ) ≈ (g_k/4) e^{2 s_k τ}, with g_k = ‖P_kᵀ U0‖² from Gensim's
init. A Saxe-type factorized mode then saturates logistically at its target t_k:

    f_k(τ) = 1 / (1 + (4 t_k / g_k) e^{−2 s_k τ}).

No fitted constants: s_k and t_k come from the corpus, g_k from the init. Each node's
flat norm follows as o_i² = Σ_k |f_k t_k| P_ik². That is the balanced norm of
P diag(f t) Qᵀ, ignoring mode mixing and the rank-(d−1) cap.

**Rules:**
- **(A) Filter:** for modes k ≤ 400 and snapshots with predicted f in [0.05, 0.95], the
  median |ln(f_measured / f_predicted)| ≤ 0.3, at each α.
- **(B) Norms:** at the final snapshot, predicted o_i² against the toy's o_i²
  (‖U_bal[i, 1:]‖²) gives Spearman ≥ 0.8 and median toy/pred in [0.67, 1.5], at each α.
- **Verdict** (`results/ba_mechanism/filter_theory.{png,json}`):

  | Rule | α = 0.025 | α = 0.0125 |
  |---|---|---|
  | (A) median abs ln deviation (rule ≤ 0.3) | 0.94, FAIL | 0.38, FAIL |
  | (B) node-norm Spearman (rule ≥ 0.8) | 0.91 | 0.97 |
  | (B) median toy/pred (rule [0.67, 1.5]) | 0.95, PASS | 0.86, PASS |

  - **How (A) fails:** the measured f lags the prediction. It saturates near 0.45–0.6
    instead of 1, and comes up later.
  - **How (B) passes, and its caveat:** the median sits within 5–15% (low-degree nodes
    dominate). But at α = 0.025 the theory over-predicts high-degree nodes, about 3.5× by
    degree ≈ 40 (12 vs 3.4). At α = 0.0125 it is 1.1–1.5× high across degrees.
  - **Broken assumption:** independent modes, each saturating at its own target t_k. The
    flat Y has rank ≤ d − 1 = 99, yet hundreds of modes pass threshold at α = 0.025 and
    share 99 directions (their init vectors P_kᵀU0 overlap). They compete, saturate below
    target, and leak off the diagonal (diagonal capture falls 0.75 → 0.41).
  - **Next (one derived fix):** a finite-width (rank-d) competition correction to the
    per-mode saturation.
  - **Not done yet:** the non-circular test on a new corpus.

### Capacity correction (derived; written before computing)

- **Classical result:** a width-limited factorized model learns target modes in onset
  order until its rank is full. Later modes get nothing.
- **Here:** the flat part has d − 1 = 99 dimensions. Order modes by onset time
  τ_k = ln(4 t_k/g_k) / (2 s_k), the point where the logistic reaches 1/2. Keep the logistic
  f_k(τ) for the first 99 and set f_k = 0 for the rest. Nothing is fitted.
- **Prediction:** o_i² = Σ_{k ∈ first 99} |f_k t_k| P_ik².
- **Rule (existing toy runs, n = 2,000):** at each α, node Spearman ≥ 0.8, and in every
  degree bin with ≥ 15 nodes the median predicted o² is within a factor 1.5 of the toy.
  This must remove the ≈ 3.5× high-degree over-prediction at α = 0.025.
- **Also report** how many modes the uncapped logistic would switch on (f > 0.05) at each α.
- **If it holds,** it is a candidate origin of Gensim's hub cap: more modes switch on at
  larger α, they compete harder for rank, and hubs, which load on the most modes, are
  squeezed most.
- **Capacity correction verdict** (`results/ba_mechanism/capacity_cap.{png,json}`):

  | | α = 0.025 | α = 0.0125 |
  |---|---|---|
  | modes switched on by the uncapped logistic | 234 | 27 |
  | capped prediction / toy, per degree bin | 0.46 at k = 5 → 3.13 at k ≈ 40 | 0.91–1.39 |
  | node Spearman | 0.91 | 0.96 |
  | verdict | FAIL | PASS |

  - **How α = 0.025 fails:** the hard cap removes modes for all nodes alike, but the toy
    needs a *degree tilt* (it is flatter in degree than the theory).
  - **Broken assumption:** competition for rank acts mode by mode. **Stated gap:** the
    high-degree excess when many modes are active.
  - **Step 2 premise (late onset) is contradicted by Step 1:** onset matches the toy within
    5%. The filter lag is at saturation, not onset, so no onset-delay derivation is
    attempted.
- **Validity domain (derived, not fitted):** the independent-mode logistic applies when
  the number of switched-on modes (f > 0.05 at the end) is ≤ d − 1 = 99. The
  non-circular test below is chosen inside it, using only the new corpus, before training.

### Non-circular test: new corpus, untried setting (prediction written to disk before training)

- **Setting:** seed 1 (new BA degrees and new corpus), α = 0.012, E = 6, W = 15, n = 2,000,
  d = 100. It has never been run, and no part of it was fitted.
- **Validity check from the corpus alone:** 93 modes switch on, ≤ 99.
- **Prediction file:** `results/ba_mechanism/prediction_s1_a0.012_E6_W15.npz` (per-node
  o_i², derived logistic filter, nothing refitted).
- **Pass:** node Spearman(pred, toy) ≥ 0.8, and in every degree bin with ≥ 15 nodes the
  median pred/toy is within [1/1.5, 1.5]. The toy measure is ‖U_bal[i, 1:]‖² at the end of
  training.
- **Non-circular test verdict: FAIL by the rule** (`results/ba_mechanism/noncircular_test.{png,json}`).
  - **Node Spearman 0.95:** the ordering is predicted correctly on a new corpus and setting.
  - **pred/toy by degree:** 0.92, 1.00, 1.11 (k = 5–8.5) → 1.22, 1.42, 1.57, 1.73, 1.97,
    2.18, 2.59 (k = 11–47).
  - **Exact at low degree; over-predicts increasingly with degree.** This happens even
    inside the validity domain (93 modes on), so the high-degree excess is *not* a
    capacity effect.
  - **Broken assumption (the same as filter rule A):** each mode saturates at its
    unweighted target t_k = P_kᵀ(A/h)Q_k. Measured modes saturate near 0.45–0.6 t_k.
    High-degree nodes load on the strongest modes, which are the ones that reach
    saturation, so they are over-predicted most.
  - **Candidate cause (not yet tested):** the entry curvature h_ij varies enormously
    between seen and unseen pairs. The factorized flow fits the h-weighted least-squares
    target, whose projection on the unweighted modes is smaller than t_k.

## SUMMARY (latest; read this first)

- **Derived and verified (node by node, no fitted constants, toy n = 2,000):**
  1. The structural part is the exact optimum.
  2. Flat-part onset is the exact bilinear noise growth (Step 1; Spearman 0.98–0.99,
     amplitude within 10% until saturation).
  3. Training acts as a spectral filter: the memorized fraction of each corpus noise mode
     collapses on s_k·τ across modes, times and α.
  4. The derived logistic filter predicts node flat norms with Spearman 0.91–0.97,
     including a new corpus and untried setting (0.95), and gets low-degree magnitudes
     within 10%.
- **Failed and stated gaps:**
  - Mode saturation level: measured ≈ 0.5 of the linearized target. This produces
    1.2–2.6× over-prediction for degree ≳ 10.
  - The hard rank-capacity cap does not fix the degree tilt.
  - The Gensim hub cap is not yet addressed (needs token-sized steps).
- **Not started:** Gensim test of the assembled theory; N = 10^4 (ember blocked); DCSBM
  and text (parked for the user's review).
- **Next decisions for the user:**
  1. Pursue the curvature-weighted (whitened) saturation target as the one derived fix for
     the saturation gap.
  2. Grant ember permission for N = 10^4.

### Curvature-weighted saturation (derived fix for the saturation gap; written before computing)

- **Growth:** follows the unweighted noise modes A = P S Qᵀ (verified in Step 1).
  Mode k is switched on at the end if the logistic f_k(τ_final) > 1/2.
- **Saturation:** with the cubic term, the factorized flow settles where
  (A − H∘Y) restricted to the active subspace is zero. That is the curvature-weighted
  least-squares fit Y* = argmin Σ_ij h_ij (Y_ij − T_ij)² over Y = P_on B Q_onᵀ, with the
  realized h_ij = (C_ij + Neg_ij) σ(a_j) σ(−a_j) and T = A/h. Solved for B by conjugate
  gradients.
- **Prediction:** o_i² = squared rows of Y*'s balanced left factor. Nothing is fitted.
- **Uncertainty and rule (stated before results):**
  - Per degree bin, pred/toy uses medians, with a 95% bootstrap CI over nodes (and over
    seeds where several are available).
  - Bins whose toy-median CI spans more than a factor 2 are excluded as too uncertain.
  - **Pass:** node Spearman ≥ 0.8 in every run, and every non-excluded bin's pred/toy
    within [1/1.5, 1.5].
- **Runs:**
  - exploration (formula derived, not fitted): seed 0, α = 0.025 and 0.0125, W = 10, E = 5;
  - non-circular test: seed 1 (already run, not fitted) plus new seeds 2, 3, 4 at
    α = 0.012, E = 6, W = 15. Their predictions are written before training.

### Network-level noise spectrum: first look (exploration, seed 0, n = 2,000; `results/ba_mechanism/noise_localization.json`)

- **Row noise norm scales as √k:** ‖A_i‖ ∝ k^{0.499}, as Poisson counts with mean ∝ count_i
  predict.
- **The strongest modes are hub-localized:** modes 1–10 have their largest single-node
  share at 17–39% (IPR 0.08–0.21), with s_k ≈ 1.1× the dominant node's row norm
  (Spearman 0.89 over the top 100).
- **Modes beyond ≈ 20 are delocalized:** IPR ≈ 0.002–0.006, so their strength is set by
  the bulk of the variance profile.
- **Reading (to be derived):** the outlier modes are individual hubs. Their strength,
  s ≈ √(Σ_j Var A_ij) ∝ √k_i, follows from the degree sequence. They switch on first
  (largest s τ), so the earliest memorization and the rise with degree are hub-led. The
  bulk edge then follows from the variance profile v_ij ∝ k_i k_j (random-matrix
  results for variance-profiled matrices).
- **Curvature-weighted saturation verdict: FAIL in all three groups**
  (`results/ba_mechanism/weighted_eval.{png,json}`; bootstrap CIs; no bins excluded).

  | group | node Spearman | pred/toy by degree |
  |---|---|---|
  | test, seeds 1–4 | 0.92 in each seed | 0.19 at k ≈ 5 → 0.35 at k ≈ 28 → 0.70–0.94 at k ≥ 47 |
  | exploration α = 0.025 | 0.90 | 0.30 at k = 5 → 1.86 at k ≈ 40 |
  | exploration α = 0.0125 | 0.81 | ≈ 0.07 throughout (only 7 modes switch on) |

  - **How it fails:** the hard switch (only modes with f > 1/2) discards the many
    partially grown modes. Those carry most of the low-degree norm, which the uncapped
    logistic had predicted within 10%.
  - **What it gets right:** in the test, hubs (k ≥ 47) come within the band (0.70–0.94,
    against 2.2–2.6× before). The weighted saturation is the right correction *for hubs*.
  - **Broken assumption:** a mode is either fully grown (weighted-saturated) or absent.
  - **Next candidate (not run; one fix per failure is used):** keep the logistic growth
    for every mode, and replace only its saturation ceiling t_k by the curvature-weighted
    ceiling. Low-degree nodes (partially grown modes) would then keep the logistic
    prediction, and hubs (saturated modes) would get the weighted ceiling.

## SUMMARY (latest; read this first)

- **Derived and verified, node by node, no fitted constants (toy, n = 2,000):**
  1. The structural part is the exact optimum.
  2. Flat-part onset is exact bilinear noise growth.
  3. Training is a spectral filter that collapses on s_k·τ.
  4. Low-degree flat norms are predicted within ~10% on a new corpus and setting.
  5. Node ordering: Spearman 0.92–0.95 across 4 test seeds.
- **Found:** the strongest noise modes are hub-localized, with s ≈ the hub's row noise
  norm ∝ √k (k^{0.499}). That links the mode spectrum to the degree sequence.
- **Open:**
  - The saturation ceiling. The unweighted target over-predicts hubs about 2×; the
    curvature-weighted target fixes hubs but only when used as a ceiling. The combined
    form above is the next derived step.
  - Gensim's hub cap (token-sized steps).
  - N = 10^4 (ember permission).
  - DCSBM and text (parked for review).
- **Decision for the user:** approve the combined form (logistic growth + weighted
  ceiling) as the next derived test on the same 4 test seeds plus 3 fresh seeds.

### Uniform rule: logistic growth toward the dynamics' own fixed point (written before computing)

- **Derivation:** project the flat dynamics with the cubic term onto growth mode
  (P_k, Q_k). Its amplitude follows dc_k/dτ = 2 s_k c_k (1 − c_k / c*_k), and early on
  c_k ≈ (g_k/4) e^{2 s_k τ} (Step 1).
- **The ceiling c*_k** is the projection on mode k of the flow's fixed point: the
  curvature-weighted least-squares fit (realized h) restricted to the subspace that
  grows. That subspace is the modes whose unweighted logistic exceeds f > 0.05, the same
  threshold as the validity domain.
- **One rule for every mode:** c_k(τ) = c*_k / (1 + (4 c*_k / g_k) e^{−2 s_k τ}).
  There is no low-degree/hub split, and nothing is fitted.
- **Prediction:** o_i² = Σ_k |c_k| P_ik².
- **Test hygiene:** the seed-1 setting (α = 0.012, E = 6, W = 15, seeds 1–4) has been used
  to diagnose three versions, so it is now exploration.
- **Fresh test** (never looked at): α = 0.014, E = 4, W = 20, new corpus seeds 10, 11, 12,
  n = 2,000. A seed-10 check gives 69 active modes, inside the validity domain.
  Predictions are written to disk before training.
- **Rule (as before):** bootstrap 95% CIs per degree bin. Bins whose toy-median CI spans
  more than 2× are excluded. Pass: Spearman ≥ 0.8 in each seed, and every remaining
  bin's pred/toy within [1/1.5, 1.5].
- **Scope note:** n = 2,000 reaches k ≈ 47, below the N = 10^4 peak, so this tests the
  rise only. The peak and fall need N = 10^4 (ember permission) and token-sized steps.

### Noise spectrum from the degree sequence alone (derived; checked against the corpus, exploration)

- **Derivation.** On the expected graph, tokens are drawn independently ∝ π. With window
  weights w_d = (6 − d)/5, the window-weighted counts have
  - mean μ_ij ≈ 6 tok_i π_j;
  - variance ≈ 2 Σ_d w_d² tok_i π_j = 4.4 tok_i π_j.

  So the noise matrix A has the rank-one variance profile

      v_ij = σ(−a_j)² · 4.4 · tok_i · π_j,   tok_i = W · 80 · n · π_i,   a_j from theory.

  It has the same mode statistics as a Gaussian matrix with that profile.
- **Check** (seed 0, n = 2,000; `results/ba_mechanism/noise_spectrum_surrogate.{png,json}`):
  a Gaussian surrogate built from the degree sequence alone, with no corpus, reproduces
  the corpus noise:

  | quantity | corpus | surrogate |
  |---|---|---|
  | s_1..10 | 212–170 | 214–173 |
  | s_100 | 96.3 | 97.7 |
  | s_500 | 52.2 | 52.8 |
  | hub localization, IPR of top 10 | 0.099 | 0.102 |
  | per-degree loading slope, top 100 modes | 1.747 | 1.755 |
  | per-degree loading slope, top 400 modes | 1.113 | 1.121 |

- **Consequence:** the mode strengths, loadings and number of active modes are
  functions of the degree distribution, W, α and E, not of one corpus. The empirical
  count^1.4 loading lies between these slopes, set by how many modes are active.
- **Uniform-rule verdict, fresh test (seeds 10–12, α = 0.014, E = 4, W = 20): FAIL**
  (`results/ba_mechanism/combined_eval.{png,json}`; bootstrap CIs; no bins excluded).
  - **Node Spearman** 0.95, 0.94, 0.94.
  - **pred/toy:** 0.41–0.66 for k = 5–20; 0.77–1.33 for k = 25–92, within the band.
  - **Pattern across all three versions:**
    - unweighted ceiling: low degree right (0.92–1.1), hubs 2–2.6× high;
    - hard-switched weighted fit: hubs right, low degree far too low;
    - uniform weighted ceiling: hubs right, low degree 0.4–0.7.
  - **Broken assumption:** one ceiling definition for all modes. Weak, delocalized
    (bulk) modes, which carry low-degree norm, behave as if their ceiling were the
    unweighted target. Strong, hub-localized modes saturate at the curvature-weighted one.
  - **Candidate (not run):** the "grown subspace" in the weighted fit (threshold
    f > 0.05) is too small. A fit over the full rank-(d−1) subspace would push bulk
    ceilings toward t_k while leaving the localized hub modes weighted. This is the next
    derived test, on new seeds.

## SUMMARY (latest; read this first)

- **Derived and verified (no fitted constants; toy n = 2,000; tests on unseen
  corpora/settings):**
  1. The structural part is the exact optimum.
  2. Flat-part onset is exact bilinear noise growth.
  3. Training acts as a spectral filter on the corpus noise, collapsing on s_k·τ.
  4. **The noise spectrum, hub localization and per-degree loadings follow from the
     degree sequence alone.** A Gaussian surrogate with v_ij = σ(−a_j)²·4.4·tok_i·π_j
     matches the corpus SVD within ≈ 1–3%.
  5. Node ordering is predicted with Spearman 0.94–0.95 on fresh corpora.
- **Half-solved:** magnitudes. Each saturation ceiling gets half the degree range right:
  unweighted → low degree, curvature-weighted → hubs. The best fresh-test result has
  k ≥ 25 within ±1.5× and k ≤ 20 at 0.4–0.7.
- **Open:**
  - one ceiling rule that interpolates (bulk vs localized modes);
  - Gensim's hub cap and the fall (need N = 10^4 via ember, and token-sized steps);
  - DCSBM and text (parked).
- **Decisions for the user:**
  1. Test the full-rank-subspace weighted ceiling on new seeds.
  2. Grant ember permission for N = 10^4.

## Gensim tracking through training (side session, logged here; N = 10^4, Fig. 1(d) corpus seed 0, setting A)

**Files:** `results/ba_mechanism/side_tracking/` (scripts `track2.py`, `track_norms.py`; runs
`tr_a*_E*.npz` with 10 snapshots per epoch, holding the balanced norm, the parallel part
|U_bal[:,0]|, the flat part ‖U_bal[:,1:]‖ and the context flat field).
- **Check:** chunked training with explicit per-chunk learning rates reproduces the
  standard Fig. 1(d) run (largest sorted difference 3e-15).
- **Runs (α, E):** (0.025, 5), (0.025, 10), (0.025, 20), (0.0125, 20); later (0.02, 7) and
  (0.035, 4).

**Side-session findings:**
- **The structural part reaches n0 at all degrees within the first 2–10% of training.**
  The whole curve is built by the memorized (flat) part.
- **Each node's memorized part rises, then peaks near ≈ 1.2–1.3.** Hubs then decline.
  Hubs at k ≈ 40, 100 and 250 turn around at about the same training fraction (a global
  timing), while the context field is still growing.
- **More epochs rotate the curve** from a rise into a pure fall.

**Exploration fit** (on the first 4 runs): flat² ≈ M(k) · P(k^β A), with A = αE(f − f²/2).
- M(k) is calibrated as the maximum reached, not derived.
- The rising branch collapses best at β ≈ 0.4 (spread ×1.06–1.23 at P = 0.2, 0.5, 0.8).
  That is close to the β = 0.5 implied by hub-localized modes with s ∝ √k.

**Prediction test** (saved before training in `prediction_P_M.json`): (0.02, 7) and
(0.035, 4), both αE = 0.14.
- **The written rule passed** (±5% per bin: 16/19 and 19/19).
- **But it failed in substance:** the predicted curve was flat and identical for both
  settings. Observed, (0.02, 7) rises monotonically to 1.91, while (0.035, 4) rises then
  falls (1.70 in the top bin).
- **Lesson:** the rule was too lenient on level. Future rules test *shape*: slope, and
  whether and where a fall occurs.

**Diagnosis:** αE sets the level, and the step size α itself shapes the high-degree end.
Larger α gives a lower hub peak and more decline.

### Step-size cap hypothesis: limit checks on the 6 tracked runs (rules written before computing)

**Hypothesis:** the memorization a node can hold is limited by α × its update rate. Let
D(bin) = final median flat² / peak (over training) median flat², per degree bin. Then:
- **L1 (no cap at small α):** at α = 0.0125, E = 20, the top bin (k ≥ 81) has D ≥ 0.95.
- **L2 (cap only at high k):** in the α = 0.025 runs, bins with k ≤ 14 have D ≥ 0.95, and
  the top bin has D < 0.9.
- **L3 (grows with training at fixed α):** at α = 0.025, top-bin D falls as E goes 5 → 10 → 20.
- **L4 (step size, not total):** at equal αE = 0.14, top-bin D is lower for α = 0.035
  than for α = 0.02.
- **Limit-check verdict** (`results/ba_mechanism/cap_limit_checks.{png,json}`):
  - **L1: FAIL.** At α = 0.0125, E = 20, hubs decline strongly (top bin D = 0.38). The
    decline is *not* confined to large α.
  - **L2: FAIL, narrowly.** At (0.025, 5) the top bin has D = 0.902 against the
    threshold 0.9. Low-degree bins show no decline in any run (D ≥ 0.999).
  - **L3: PASS.** At α = 0.025, top-bin D falls 0.90 → 0.33 → 0.18 for E = 5 → 10 → 20.
  - **L4: PASS.** At αE = 0.14, D is 0.50 at α = 0.035 against 0.85 at α = 0.02.
  - **So the pure step-size cap is rejected.** Two separate regularities appear
    (exploration):
    1. **The hub turnaround happens at a fixed accumulated learning rate.** The top bin
       peaks at τ* = αE(f − f²/2) = 0.053, 0.058, 0.057, 0.061, 0.054, 0.047 across all
       six runs (≈ 0.055 ± 10%), whatever α and E are.
    2. **The step size sets the hub peak height:** 2.63, 2.09, 1.55–1.75 and 1.36 at
       α = 0.0125, 0.02, 0.025 and 0.035 (≈ α^{−0.64}).
  - **Candidate derivation for τ* (not yet tested):** the turnaround could be the moment
    the free dimensions fill up. The (d−1)-th noise mode switches on when s_{d−1}·τ
    reaches the filter midpoint. At N = 10^4, s_99 ≈ 144 (It. 4), so s_99·τ* ≈ 7.9,
    inside the filter's rise (s τ ≈ 4–12).
  - **Sharp, shape-based prediction this implies:** τ* ∝ 1/s_{d−1}. So changing the
    dimension d moves the turnaround: earlier for d = 50, later for d = 200, by an amount
    computable from the noise spectrum (or from the degree sequence).

### Turnaround prediction from the spectral filter (no Gensim fitting; `results/ba_mechanism/turnaround_prediction.json`)

- **Inputs:**
  - the filter midpoint x_mid = 7.03 (median f = 1/2), computed from the n = 2,000
    **toy** filter data, not from Gensim;
  - the noise-mode strengths s_{d−1} of the N = 10^4 corpus noise matrix: 170.0, 143.7 and
    121.2 for d = 50, 100 and 200.
- **Prediction:** τ*(d) = x_mid / s_{d−1} = 0.0414 (d = 50), 0.0490 (d = 100), 0.0580 (d = 200).
  At α = 0.025, E = 10 that is a hub turnaround at training fraction 0.18, 0.22 and 0.27.
- **d = 100 is a postdiction, not a test.** The six tracked runs turn around at
  τ* = 0.047–0.061 (median ≈ 0.055). The prediction of 0.049 is ≈ 11% early. At
  (0.025, 10) the predicted turnaround fraction is 0.22 against 0.26 observed.
- **d = 50 and 200 are untried:** the out-of-sample test.

## Curve-level prediction test: fresh setting with an interior peak

- **Setting:** α = 0.025, E = 7, N = 10^4, Fig. 1(d) corpus, 5 seeds. It was never run
  before. The prediction was saved at 14:36:57, before training
  (`results/ba_mechanism/curve_prediction_a025_E7.json`).
- **Model:** o²(k) = P(s(k)·τ) · C0/k.
  - s(k) ≈ 1.1 × the row noise norm from the degree sequence (≈ 17√k);
  - P is the filter shape measured on the n = 2,000 toy;
  - C0 = 27.4, calibrated on the exploration run α = 0.025, E = 20 at degrees 20–28.
- **Prediction:** an interior peak at k ≈ 23, a fall slope of −0.84, and a peak norm of 1.58.
- **Observed** (`results/ba_mechanism/curve_prediction_test.{png,json}`): an interior peak
  at k ≈ 8 (norm 1.92), a fall slope of −0.32, and o² ≈ 1.8 already at k = 5.
- **Verdict: FAIL on all three criteria** (peak position, level, fall slope). The
  prediction is 2–75× too low; worst at low degree.
- **Broken assumptions:**
  1. *Each node is memorized through its own hub-localized mode, with s ∝ √k.* That holds
     only for the ~10–20 strongest modes (hubs). Low- and mid-degree nodes load on the
     many delocalized bulk modes, which switch on much earlier relative to their own
     degree. So their progress is near-complete by τ = 0.088, not ≈ 0.
  2. *The fall follows a settled 1/k ceiling.* At E = 7, hubs are still mid-decline after
     their overshoot. The 1/k-like fall seen at E = 20 is a long-training limit, not the
     shape at intermediate training.

## CLOSING ASSESSMENT (2026-11-15): the norm–degree curve is NOT predicted

**Finding the structural part does not solve the curve.** The structural part is a
constant (n0 = 1.313 for every node), so the whole curve-prediction problem has only moved
into the memorized noise. The latest fresh curve prediction (α = 0.025, E = 7) failed
on peak position, level and fall slope.

**Range of shapes observed:**
1. pure rise (α/2, E = 5; PNAS settings);
2. rise then fall (defaults, E = 5–7);
3. pure fall (E = 10–20; Schakel & Wilson);
4. N-dependence (plateau plus a second hub hump at N = 10^5);
5. hubs non-monotone *in time* (rise, overshoot, decline at a global τ ≈ 0.055 while
   low-degree nodes keep rising);
6. the step size α itself lowers hub peaks at equal αE.

**Can the current theory produce them?** The current theory is: constant structure +
spectral-filter growth of corpus noise modes + modes from the degree sequence + a per-node
ceiling.
- **Shapes 1–3:** only as a *static* crossover of rising progress and a falling sampling
  ceiling.
- **Shape 5: impossible.** Each mode grows monotonically toward a fixed ceiling, yet this
  overshoot-and-decline is what forms the fall at intermediate training.
- **Shape 6: impossible.** The theory is continuous-time; the full-batch toy also lacks
  the cap.
- **Shape 4: partial.** The sampling ceiling depends on N, but nothing produces the
  second hump.

**What holds** (tested predictions):
- the exact structural part;
- the free part is memorized repeated-corpus noise;
- the plateau is set by αE;
- exact onset dynamics;
- training acts as a spectral filter (rise ordering);
- the noise spectrum and loadings follow from the degree sequence.

**What a theory of the curve still needs:**
1. coupled dynamics of noise modes competing for the d − 1 shared dimensions over time
   (the shared context field), to produce hub overshoot and decline;
2. discrete-step (finite-α) effects for the hub height;
3. the sampling ceiling including unseen pairs, as a function of the degree distribution
   and N.

That is a research program (mean-field dynamics of a rank-d factorization fitting a
heavy-tailed variance-profile noise matrix with finite steps), not a further iteration.

### It. 2b: is the no-repetition residual still corpus noise, or an SGD floor? (written 2026-11-20, before running)

- **Question:** It. 2 left a residual in the (50, 1) run, o² ≈ 0.23–0.39 with a rise and fall.
  - **H (corpus noise all the way):** it is memorization of the still-finite 50-walk corpus.
  - **Rival (SGD floor):** it is per-update stochasticity (random negatives, shrinking
    windows), independent of corpus size.
- **Test:** N = 10^4, Gensim defaults A, α = 0.025, seeds 0–4, (W, E) = (250, 1) on the same
  nested corpora. It is compared with (50, 1) from It. 2.
  - **Caveat:** (250, 1) has 5× the updates of (50, 1), so it is not update-matched. Under H,
    each pair's count noise relative to its mean falls ≈ 5×. Under the rival, more fresh
    updates at the same step size leave a per-update floor unchanged.
- **Measure:** exactly as in It. 2 (`flat_repeat_test.py`): median o² per degree bin with
  degree ≥ 10, bins of ≥ 100 nodes pooled over 5 seeds; bins defined on (10, 5).
- **Rules,** applied to r = o²(250, 1) / o²(50, 1) per bin:
  - **PASS (H):** r ≤ 0.35 in every bin, and the parallel component's median changes by < 1%.
  - **FLOOR (rival):** r ≥ 0.5 in every bin.
  - **Anything else:** inconclusive, logged with the per-bin ratios.
- **Script:** `scripts/ba_mechanism/floor_test.py`.
- **It. 2b verdict: INCONCLUSIVE by the rule** (`results/ba_mechanism/floor_test.{png,json}`, 5 seeds).
  - Ratio r = o²(250, 1)/o²(50, 1) by degree bin: 0.98 (k ≈ 11), 0.77 (15), 0.64 (20), 0.55 (27),
    0.51 (36), 0.47 (48), 0.45 (64, 84), 0.41 (153). No bin reaches 0.35; low-degree bins are
    above 0.5. The structural part changes by < 0.1%.
  - **Shape change (post hoc):** the 50-walk rise-then-fall becomes a monotone fall at 250 walks
    (0.32 at k ≈ 11 → 0.095 at k ≈ 153).
  - **Reading, untested:** the part that shrinks with corpus size is concentrated at higher
    degree, where it made the rise; what stays at low degree behaves like a floor that does not
    shrink with more data. The comparison is not update-matched (5× the updates), so a floor
    that grows with updates and corpus noise that shrinks cannot be separated by this test.
    The jitter-free full-batch comparison at N = 10^4 is the direct test.

## Theory gate (2026-11-20): can any continuous-time theory produce the curve? (no new runs)

**Premise:** the full-batch toy (`toy_sgns.py`) is the exact deterministic gradient flow of the
same finite-corpus loss. A continuous-time theory built from items 2–4 (noise statistics,
preconditioned factorization, unseen-pair drift) can at best reproduce it. If the toy lacks a
feature that Gensim shows on the *same corpus*, no such theory can produce that feature.

**Same corpus** (n = 2,000, seed 0, W = 10, E = 5, sample = 0), median balanced norm per
degree bin (`results/ba_mechanism/toy/{toy,gensim}_n2000_*.npz`):

| bin (nodes) | toy α = .025 | Gensim α = .025 | toy α = .0125 | Gensim α = .0125 |
|---|---|---|---|---|
| k 5–7 (916) | 1.518 | 1.527 | 1.319 | 1.315 |
| 14–20 (131) | 1.731 | 1.703 | 1.332 | 1.337 |
| 20–28 (70) | 1.909 | 1.777 | 1.345 | 1.356 |
| 28–40 (39) | 2.136 | **1.805 (peak)** | 1.372 | 1.384 |
| 40–60 (22) | 2.381 | 1.776 | 1.437 | 1.432 |
| 60–100 (13) | 2.514 | 1.750 | 1.568 | 1.505 |

- **The fall exists only in Gensim.** The exact flow rises monotonically. Gensim departs from it
  above k ≈ 14–20 at α = .025, and only in the top bin at α = .0125.
- **Toy hub trajectories rise to the end** (k 40–100 peak at epoch 4.5, within 0.2%). One seed,
  13–39 nodes in the top bins.
- **Verdict:** at Gensim defaults, the fall (O1) is not a property of the loss under
  continuous-time dynamics. Steps 1 and 2 as planned (continuous time first) cannot pass O1, so
  they are not attempted.

**Remaining toy–Gensim differences, and which survive:**
- **±6 score cutoff (Gensim skips the update when |u·v| ≥ 6, `word2vec_inner.pyx` sg_neg):**
  irrelevant. The largest trained |x| is 2.56 (N = 10^4, α = .025, seed 0).
- **Single-step instability (edge of stability):** excluded. The per-update curvature times step
  is ≤ η(k+1)·¼·max‖v‖² = 0.25. A target row's ≤ 10 consecutive updates give ≈ 0.2. Both are far
  below the stability limit of 2.
- **Left:** finite-step drift and sampling noise of SGD (fresh negatives, window draws, walk order).

**Derived candidate: SGD implicit regularization** (Smith, Dherin, Barrett & De, ICLR 2021; mean
iterate, first order in η, random shuffling assumed).
- **Modified loss:** L + (η/4) Σ_e ‖∇ℓ_e‖². Per positive example the center gets
  (η/4)·β·‖u‖², with β = σ(−a)² + Σ_neg σ(a)² ≈ 0.83. Summed, this is an implicit weight decay
  on u_i of rate d_i = (η/2)β M_i ∝ η·degree.
- **Effect on growth:** a flat noise mode coupling a row (decay d_u) to contexts (decay d_v)
  grows at λ = −(d_u+d_v)/2 + √((d_u−d_v)²/4 + s²).
  - For a hub-localized mode, s ≈ 0.78√M_i, so the decay overtakes the coupling (d_u ≈ s) at
    M* = (1.56/(ηβ))². That is k* ≈ 12 (η = .025) or ≈ 48 (η = .0125), with M_i = 480·k at
    W = 10, L = 80, mean degree 10.
  - Above k*, the hub row is slaved to the context field with gain s/d_u ∝ 1/(η√k): o ∝ k^−1/2.
- **What it gets right (zero constants; post hoc, since derived after the table):**
  - where Gensim leaves the flow: k* ≈ 12–48 against the observed 14–20 at α = .025, and only the
    top bin at α = .0125 (k* ≈ 48–190);
  - a fall above k*;
  - lower hubs at larger α, in the direction of O4 and O6.
- **What it gets wrong:**
  - The hub *decline in time* (O5). The slaved gain ∝ 1/η *increases* as η decays and the context
    field is still growing, so hubs should rise late, the opposite of the decline observed at
    τ ≈ 0.055.
  - L1: hubs decline strongly at α = .0125, E = 20, where k* is ≈ 48–190.
  - Assumptions not met: walk order is not random shuffling, and the result is first order in η.
- **Status:** no theory passes O1–O8. No compute requested.

### SGD fluctuation term, derived (2026-11-20; no new runs)

**Derivation** (stochastic modified equation: Li, Tai & E 2017; drift and diffusion to the
leading order in η).
- Gensim's per-epoch randomness that is *not* repeated across epochs is:
  - fresh negatives;
  - fresh window draws b (lag r included with probability w_r = (6 − r)/5).
- Per positive example with center i, the flat-direction gradient on u_i has a fresh
  fluctuation with covariance
  - σ(a)² C_V per negative, with C_V = Σ_j q_j v⊥_j v⊥_jᵀ;
  - ω σ(−a)² C_V per positive, where ω = (Σw − Σw²)/Σw = 0.27 is the inclusion-indicator
    variance.
- Per unit τ the diffusion is 2D = η M_i [k σ(a)² + ω σ(−a)²] C_V. The curvature in the same
  directions is γ = M_i k σ(a) C_V.
- Each row is an OU process with per-direction equilibrium variance
  D/γ = η [kσ(a)² + ωσ(−a)²] / (2kσ(a)) = 0.196 η (with a = −1.63: σ(a) = 0.164).
  - The equilibrium does not depend on degree.
  - Rows relax at rate γ ∝ M_i ∝ degree, so hubs track the current η and rare rows freeze in
    what they accumulated.
- **Size:** at most 99 × 0.196 η = 0.48 (η = .025), 0.24 (η = .0125) and 0.10 (η = .005) in o²,
  as an upper bound in u-space. Only the part along V⊥ reaches the scores.

**What it predicts:**
- hubs' fluctuation part follows η(t), so it declines only as η anneals (freeze-out);
- it is larger at larger α.

**Against the data — excluded as the turnaround mechanism, on three counts:**
1. **Timing.** The top-bin turnaround is at a fixed τ* ≈ 0.055 in all 6 tracked runs, but at very
   different current step sizes: η/α = 0.39, 0.73, 0.88, 0.72, 0.48, 0.57 for (α, E) = (.025, 5),
   (.025, 10), (.025, 20), (.0125, 20), (.02, 7), (.035, 4). This takes τ* values in the order
   listed in "Step-size cap hypothesis". At E = 20, hubs turn around while η is still 88% of its
   initial value. A mechanism set by the current η cannot trigger there. The implicit-regularization
   drift has the same flaw.
2. **Magnitude.** At (.025, 20) the top-bin o² falls ≈ 1.0, from 1.79² − 1.72 to 1.47² − 1.72.
   The whole fluctuation part is ≤ 0.48.
3. **α direction.** It grows with α, but larger α lowers hub peaks (≈ α^−0.64).

(This is consistent with the earlier OU-class exclusion at the plateau.)

**Correction to the theory gate above.** "The fall is not in the loss under continuous time"
overclaims.
- What the same-corpus comparison shows is narrower: at τ = 0.0625 (n = 2,000), Gensim's hubs
  sit far *below* the exact flow. That is a step-size-dependent cap on *level*.
- It does not exclude a turnaround in the flow at a later τ. The n = 2,000 toy's predicted τ* is
  7.03/96 ≈ 0.073, beyond its τ_end of 0.0625.
- The timing argument (point 1) puts the trigger of the turnaround in the τ-clock, i.e. in
  continuous-time dynamics.

**Revised picture (derived constraints, not a theory):**
- **(i) the turnaround:** timed by accumulated learning τ, so continuous-time. The candidate is
  the two-ordering competition (growth order ∝ √k against endpoint order ∝ k^−0.7, sharing 99
  dimensions). It is not computed.
- **(ii) the hub level:** capped by the step size. The candidate is the implicit-regularization
  drift (damping ∝ η·degree; onset k* ≈ 12–48 at α = .025, against 14–20 observed). It is not
  computed. The fluctuation term is too small and has the wrong sign to be this cap.
- **Status:** no theory postdicts O1–O8.

### Competition model: turnaround time from the degree sequence alone (derivation and rules written before computing)

**Derivation (continuous time, quadratic expansion at the optimum).** In the free directions,
dU/dτ = (A − H∘UVᵀ)V and dV/dτ = (A − H∘UVᵀ)ᵀU.
- A is the corpus noise matrix. Its variance profile is
  v_ij = σ(−a_j)²·2Σ_r w_r²·tok'_i·π'_j, with w_r the shrink-window weights and tok', π' the
  retained counts.
- The curvature is separable: h_ij = r_i c_j, with r_i = M_i = 2Σw·tok'_i and
  c_j = k q_j σ(a_j).

1. **Growth order.** Early on, the modes of A grow as e^{s_k τ}, unweighted. The strongest are
   hub-localized (s ∝ √k). Mode k reaches half of its target t_k = P_kᵀ(D_r⁻¹ A D_c⁻¹)Q_k at
   τ_k = ½ ln(4 t_k / g_k) / s_k. Here g_k = ‖P_kᵀU0‖² = (d − 1)/(12 d²), Gensim's
   uniform(±0.5/d) initialization restricted to the d − 1 free directions.
2. **End order.** The fixed point is the curvature-weighted rank-(d−1) fit. Its rows are set by
   the whitened noise D_r^{-1/2} A D_c^{-1/2}, whose variance is row-independent. So it has no
   hub-localized modes.
3. **Competition.** The free part has d − 1 dimensions. Until mode d − 1 grows, each grown mode
   has its own dimension. After that, the subspace must rotate from the top-(d−1) of A
   (hub-localized) toward the top-(d−1) of the whitened matrix (delocalized). Hubs lose norm.
4. **Prediction.** A global turnaround at τ* = τ_{d−1} = ½ ln(4 t_{d−1}/g_{d−1}) / s_{d−1}.
   - It is the same for all hub degrees.
   - It is independent of α, because τ is the clock.
   - It moves with d, W, the window, the exponent and subsampling, through s, t and g.
5. **Not derived:** the rate of the rotation, so peak position, width and levels are not
   predicted.

**Computation.** No corpus and no training. Use a Gaussian surrogate A with the variance profile
above, built from the expected-BA degree sequence (Fig. 1(d), seed 0, N = 10^4, W = 10, L = 80).
s, P, Q come from its SVD. t_{d−1} and s_{d−1} are taken as medians over modes d−6 … d+4.

**Checks** (reported, not gates):
- the surrogate's s_99 against the corpus noise matrix's 143.7 (It. 4);
- at n = 2,000, the derived ½ ln(4t/g) against the toy's measured filter midpoint of 7.03.

**Pass rules:**
- **P1 (timing):** at defaults, d = 100, τ* is within ±20% of the observed 0.055 (6 runs,
  0.047–0.061).
- **P2 (turnaround or not; τ_end = E(α + 1e-4)/2):**
  - defaults, E = 5 (τ_end 0.063; observed fall): needs τ* < 0.063;
  - PNAS (d = 300, window 1, exponent 1, sample 0; τ_end 0.063; observed monotone rise): needs
    τ* > 0.063;
  - Schakel & Wilson (d = 100, window 10, sample 1e-4, E = 20; τ_end 0.251; observed fall): needs
    τ* < 0.251;
  - α/2, E = 5 (τ_end 0.031; observed monotone rise): needs τ* > 0.031.
- **Outside the model:** O6 (equal τ, different shapes) is impossible in continuous time; O8 is
  not addressed.
- **Then:** if P1 and P2 hold, the d = 50 and d = 200 values become the fresh prediction for a
  training test. If not, stop.

## Working plan for a theory of the shapes (2026-11-20; iterated before deriving)

**Why the earlier attempts failed** (a pattern, not one-off bugs):
1. **The wrong model class.** Independent modes or nodes, each rising to its own ceiling, cannot
   make a node's norm fall over time. Tuning the ceilings cannot fix that.
2. **Two clocks mixed.** The tests compared theory directly with Gensim, which mixes
   continuous-time effects (clock τ) with step-size effects (clock η). The data show both: the
   turnaround is timed by τ, and the hub height depends on α at equal τ.
3. **Linearizing where the problem is not linear.** Most of a low-degree node's context pairs
   are never seen (≈ 2,400 positive weight over 10^4 contexts at k = 5). Their optimum is −∞
   (Prop. 1). The quadratic expansion got the onset right and the saturation wrong, by up to 60×
   for hubs.
4. **Guessing at the hardest target first** (Gensim curves) instead of building up through
   models whose answers can be checked exactly.

**Plan v1:** compute τ* from competition, check it against the turnaround, then run the d test.
- **Critique:** it tests timing only. It assumes, without evidence, that the continuous-time flow
  turns hubs around at all: the toy has not been run past τ = 0.0625.
- It also cannot explain the decline of k ≈ 40 bins. Those nodes are not hub-localized outliers
  (only modes 1–20 are localized).

**Plan v2:** treat the exact flow (the toy) as level 1 and explain it before Gensim.
- **Critique:** the toy at n = 2,000 reaches k ≈ 47 only in bins of ≥ 15 nodes. In continuous
  time, though, only τ matters, so one long run gives the whole trajectory, and the mechanism can
  be seen at n = 2,000.
- **Risk:** drifting into open-ended simulation. That needs fixed rungs, each with a pass rule.

**Plan v3 (adopted): a ladder; no rung starts until the previous one passes.**
- **R0 (timing check, already written):** competition τ* from the degree sequence (P1, P2
  above). It is informative whatever the outcome.
- **R1 (does the model class turn hubs around at all?):** run the exact flow (toy, n = 2,000,
  α = .025) to τ ≈ 0.3, the E = 20 schedule.
  - **Pass:** the top bin (k ≥ 25) median o² peaks before the end and falls ≥ 20% from its peak,
    while the k 5–8 median never falls.
  - **If it fails:** the time decline is not continuous-time. Revisit the timing argument; the
    candidate becomes an SGD effect that accumulates with τ.
- **R2 (the minimal model):** find the simplest model reproducing R1. Candidates, in order:
  1. the quadratic expansion with the corpus's own A and h;
  2. the same with the Gaussian surrogate;
  3. the full logistic loss on the surrogate's Poisson counts.

  **Pass:** turnaround τ within ±20% of R1, the same sweep direction, top-bin peak height within
  ±20%. The first that passes tells which ingredient is essential, e.g. whether unseen pairs
  matter.
- **R3 (theory of the minimal model):** reduce to degree classes, as a cavity / mean-field
  self-consistency for each row against the shared context field. Predict the turnaround, the
  peak sweep and the late slope without simulating. **Pass:** within ±20% of R2.
- **R4 (Gensim):** add the derived step-size correction (implicit damping ∝ η·degree) to R3.
  Score O1–O8 under the pass rule written earlier.
- **R5 (fresh prediction):** d = 50 and d = 200, written to disk before any Gensim run.

### R0 result: competition turnaround time from the degree sequence (`results/ba_mechanism/competition_tau.json`)

- **Check, surrogate vs corpus:** s_99 = 146.4 against the corpus's 143.7 (+2%).
  - The top singular value is 281 against 562. The surrogate includes subsampling, which It. 4
    ignored, so the hub outliers differ.
- **Check, n = 2,000:** the derived midpoint ½ ln(4t/g) is 6.05 against the toy's measured 7.03
  (−14%). So τ* is biased early by about 14%.
- **P1 PASS (narrowly):** τ* = 0.0444 for defaults, d = 100, against the observed 0.055 (−19%;
  rule ±20%). The 14% early bias accounts for most of the gap.
- **P2 PASS (4/4):**

  | setting | predicted τ* | τ_end | call | observed |
  |---|---|---|---|---|
  | defaults, E = 5 | 0.044 | 0.063 | turnaround | turnaround |
  | PNAS (d = 300, window 1, exponent 1) | 0.1005 | 0.063 | none | monotone rise |
  | Schakel & Wilson (window 10, sample 1e-4, E = 20) | 0.041 | 0.251 | turnaround | fall |
  | α/2, E = 5 | 0.044 | 0.031 | none | monotone rise |

- **Fresh predictions** (not yet tested): τ* = 0.035 (d = 50) and 0.057 (d = 200). With the same
  −19% offset these become ≈ 0.043 and ≈ 0.070.
- **The toy (n = 2,000):** τ* = 0.061, just below its E = 5 end (0.0625). It matches the toy's
  hub bin peaking at epoch 4.5 (2.465 → 2.460). R1 tests this properly.

### R3a: per-row relaxation law (written before applying it to the R1/R2 runs)

**Derivation (quadratic model, after the free dimensions fill, τ > τ*).**
- With the context field V⊥ given, each row obeys du_i/dτ = V⊥ᵀ a_i − r_i K_V u_i, with
  K_V = Σ_j c_j v⊥_j v⊥_jᵀ.
- So row i relaxes toward its own fixed point at rate r_i·κ, where r_i = M_i ∝ degree.
- **The fixed point falls with degree.** Row noise ‖a_i‖² ∝ M_i, divided by the stiffness
  (r_i κ)² ∝ M_i², gives ∝ 1/M_i. This is the fully memorized level S_i (It. 7′, ∝ k^−0.7),
  computed from the corpus without training.
- **The law:** o_i²(τ) = S_i (1 − e^{−r_i Λ(τ)})², with Λ(τ) = ∫_{τ*}^{τ} κ a single field shared
  by all rows. It implies:
  - nodes with r_i Λ ≪ 1 are still rising, o² ∝ S_i r_i² Λ² ∝ k;
  - nodes with r_i Λ ≫ 1 sit at S_i, falling with k;
  - the peak sits at r_i Λ ≈ 1 and sweeps to lower degree as Λ grows;
  - hubs fall from any pre-fill excess (their own outlier modes) down to S_i.
- This is the global factor the per-node-time exploration found missing: per-node time is
  r_i Λ(τ), not α·E·k.

**Test (node-level form):**
- At each snapshot, one global Λ is chosen by least squares in log o² over all 2,000 nodes.
- **Pass for τ > 0.06:** every degree bin's median within [0.8, 1.25] of the run, and the peak
  bin within one bin.
- Script: `scripts/ba_mechanism/relax_law.py`.
- **If it passes,** R3b must derive Λ(τ) (the context stiffness growth), removing the one
  global number per snapshot.

### R1, R2, R3a results (2026-11-20; n = 2,000, seed 0, α = .025, E = 20, i.e. τ up to 0.251)

**R1 PASS: the exact continuous-time flow turns hubs around** (`toy_n2000_W10_E20_a0.025_d100_s0`,
`rung_eval_*.json`). Median o² per bin:

| bin (nodes) | peak at τ | peak | end | drop |
|---|---|---|---|---|
| k 5–8 (1,171) | 0.251 (still rising) | 3.73 | 3.73 | 0 |
| k 8–14 (547) | 0.226 | 2.47 | 2.46 | 0.3% |
| k 14–25 (178) | 0.090 | 2.10 | 1.57 | 25% |
| k ≥ 25 (104) | **0.069** | 3.04 | 0.94 | **69%** |

- The peak sweeps from high to low degree over τ.
- The top-bin turnaround (0.069) matches R0's τ* = 0.061 (−12%; the derived midpoint is 14%
  early).
- **This settles the timing argument:** the turnaround is a continuous-time property of the loss
  on the finite corpus. Step-size effects are not needed for it.

**R2 PASS: the minimal model is the quadratic expansion** (`..._quad`).
- Every bin's peak time is identical, and peak and end values are within 1–3% of the exact flow.
  For example, the top bin peaks at 3.01 against 3.04 and ends at 0.94 against 0.94.
- So the logistic nonlinearity (unseen pairs at −∞) is not needed for the shapes up to τ = 0.25.

**R3a, relaxation law with one global Λ(τ): FAIL for hubs, PASS for k < 14**
(`relax_law_toy_n2000_W10_E20_a0.025_d100_s0_quad.json`).
- For τ ≥ 0.11, bins with k < 14 are within 0–4% of the run at every snapshot.
- Hubs sit above the law: law/run = 0.27 (τ 0.11) → 0.59 (τ 0.25) for k ≥ 40.
  - The hub excess decays far more slowly than the row rate r_i Λ, which is largest for hubs.
  - So the excess is not held by the hub rows. It is held by the hubs' imprint on the shared
    context vectors, which relax on the slow column clock.
- **Λ(τ) is not the context stiffness.** ∫ Σc_j‖v⊥_j‖²/p dτ, from the saved ‖V⊥‖², overshoots
  the fitted Λ by a factor growing 0.92 → 3.6.
  - Low-degree rows approach S_i no faster than the context subspace aligns with the endpoint
    subspace, rather than at their own relaxation rate.
- **The law needs two derived pieces:**
  1. the subspace-alignment progress, which replaces Λ;
  2. the decay of the hub self-imprint in V⊥, on the column clock.

### R4: exact flow plus SGD's implicit drift vs Gensim on the same corpus (derivation and rule written before running)

**Derivation.**
- Two per-example steps in random order, θ₂ = θ₀ − η(g₁+g₂) + η² H₂ g₁, differ from gradient flow
  over time η by −(η²/4)∇(‖g₁‖² + ‖g₂‖²) on average. So Gensim's per-token SGD follows
  dθ/dτ = −∇[L + (η/4) Σ_e ‖∇ℓ_e‖²], with η the current per-update step (Smith et al. 2021,
  first order in η).
- Per example (input x; targets t = the positive plus k negatives):
  ‖∇ℓ_e‖² = ‖Σ_t g_t v_t‖² + Σ_t g_t² ‖u_x‖², with g_t = label − σ.
  Cross terms between different targets are dropped.
- Summing over the epoch gives decays with no free constants:
  - on u_x, rate (η/2)·β·M_x, with β = Σ_t π_t σ(−a_t)² + k Σ_n q_n σ(a_n)²;
  - on v_t, rate (η/2)·[M_t σ(−a_t)² + k q_t M_tot σ(a_t)²].
- **Assumptions:** random example order (Gensim's walk order is sequential); first order in η;
  fresh-sampling noise left out (derived above as ≤ 0.48 in o² and wrong in sign).

**Test.**
- `toy_sgns.py --implicit` (the exact flow plus these decays), n = 2,000, seed 0, E = 5,
  α = .025 and .0125.
- Compared with Gensim on the identical corpus (`gensim_n2000_W10_E5_a*_d100_s0.npz`).

**Pass:** in every bin with ≥ 10 nodes, the median balanced norm is within ±5% of Gensim at both
α, and the peak bin matches (Gensim: k 28–40 at α = .025; monotone at α = .0125).
- **Baseline without the term:** off by up to +44% (2.514 against 1.750, k 60–100, α = .025).

**R4 result: FAIL, by a large margin** (`toy_n2000_W10_E5_a*_d100_s0_impl.npz`). Median balanced
norm by bin, k 5–7 / 10–14 / 20–28 / 28–40 / 40–60 / 60–100, α = .025:

| run | values |
|---|---|
| exact flow | 1.518 / 1.644 / 1.909 / 2.136 / 2.381 / 2.514 |
| flow + implicit drift | 1.316 / 1.321 / 1.331 / 1.339 / 1.353 / 1.367 |
| Gensim | 1.527 / 1.649 / 1.777 / 1.805 / 1.776 / 1.750 |

- The derived drift suppresses memorization almost entirely, at every degree and at both α.
  Gensim instead matches the flow at low degree (within 1%) and is lower only for hubs.
- **Why the theory fails:**
  - Its expansion is in η times the curvature accumulated over the averaging window. For a row
    over one epoch that is ≈ 0.025 × 1.4 × M ≈ 84 at k = 5, not small.
  - Gensim does not shuffle: walk order is fixed, and a node's examples come in local bursts.
    So the order-dependent cross terms, which first-order theory averages to zero, do not cancel.
  - First-order backward-error analysis does not apply to Gensim's training.
- **Gensim's hub cap remains unexplained.** All three step-size routes have now failed with
  stated reasons: fluctuation (too small, wrong α sign); edge of stability (ηλ ≤ 0.25); first-order
  drift (invalid expansion; over-suppresses ~30× in o²).

**What sets the hub peak height** (check, no training; quadratic E = 20 run against corpus T = A/h):

| bin | median ‖T_i‖ | per-node peak o² | end o² |
|---|---|---|---|
| k 5–8 | 39.7 | 3.64 | 3.63 |
| 14–25 | 22.9 | 2.10 | 1.57 |
| 25–60 | 16.7 | 2.98 | 1.02 |
| 60–400 (20 nodes) | 10.7 | 5.08 | 0.56 |

- The peak is not "the hub memorizes its whole row in a private direction". ‖T_i‖ is 2–19× larger
  and falls with degree.
- The hub peak *rises* with degree while the endpoint falls. That is the growth ordering
  (s ∝ √k): hubs grow fastest until the free dimensions fill at τ*, then relax toward a
  degree-falling endpoint.
- The peak height should therefore follow from the onset solution evaluated up to τ*. That is not
  yet computed.

## STATUS 2026-11-20 (read this first): what the theory now explains

**Established, continuous-time part.** Each result carries its rule, written before computing.

1. **The hub turnaround is a property of the loss on a finite corpus under continuous-time
   gradient flow (R1).** It needs no step-size effects.
2. **The quadratic expansion around the optimum reproduces it within 1–3% (R2).** The
   unseen-pair nonlinearity is not needed.
3. **Mechanism: two orderings competing for d − 1 dimensions.**
   - *Growth* follows the unweighted corpus noise. Its strongest modes sit on hubs (s ∝ √k), so
     hubs rise first and highest.
   - The *endpoint* is the curvature-weighted fit, which falls with degree (S_i ∝ k^−0.7).
   - Once mode d − 1 has grown (τ*), hubs relax down toward S_i, low-degree nodes keep rising,
     and the peak sweeps to lower degree.
4. **τ* follows from the degree sequence and settings alone (R0).**
   - 0.044 against 0.055 observed in Gensim (−19%), and 0.061 against 0.069 in the flow (−12%).
   - It correctly calls turnaround or none for all four Fig. 1(d)-type cases: defaults; PNAS
     (none, since d = 300 and window 1 delay τ* to 0.10); Schakel & Wilson; α/2.
5. **Low- and mid-degree nodes (k < 14) follow** o² = S_i (1 − e^{−r_i Λ})² within 0–10%, given
   one global progress Λ(τ) (R3a).

**Not yet derived:**
- (a) Λ(τ) (it is not the context stiffness);
- (b) the slow decay of the hub excess, which is held in the context field;
- (c) the hub peak height (it should follow from the onset solution up to τ*).

**Unexplained:** Gensim's extra cap on hubs. Gensim sits up to 30% below the exact flow for
k ≳ 20 at α = .025, and only in the top bin at α/2. This is behind the step-size dependence at
equal τ (O6) and the α^−0.64 hub heights. Three derived routes fail, each with a stated reason:
- SGD fluctuations: too small, wrong α sign;
- edge of stability: ηλ ≤ 0.25;
- first-order implicit drift: the expansion parameter is ≈ 84, and the derived term
  over-suppresses ~30×.

A correct theory would need the discrete dynamics of Gensim's fixed (unshuffled) walk order.

**Fresh predictions on disk, untested:** τ* for d = 50 and d = 200 (0.035 and 0.057 raw;
≈ 0.043 and ≈ 0.070 after the −19% offset).

**Pending:** the other session's N = 10^4 exact-flow run (E = 10, 10 snapshots per epoch). It
will show how much of the Fig. 1(d) default curve (peak k ≈ 72, fall to 1.83) continuous time
explains at the real graph size.

## Minimal model, end to end: predicted norm–degree curves for all Fig. 1(d) settings (owner's redirection, 2026-11-20; written before running)

**Owner's requirements (relayed by the fork session):**
- every step outputs final o² and total balanced norm against degree, for defaults E = 5/10/20,
  α/2, PNAS and Schakel & Wilson, next to the matching Gensim curve;
- linear axes, fine bins (8 per decade) with n per bin;
- ≥ 3 seeds at N = 10^4, plus per-hub trajectories;
- shapes judged by eye (peak position, fall slope), with numbers on the plots; no PASS/FAIL
  titles.

**Model.** The quadratic flow of the free part (R2 showed it equals the exact flow within 1–3%),
with inputs from the degree sequence only.
- **Noise:** a Gaussian surrogate A with
  v_ij = σ(−a_j)²·2Σ_r w_r²·tok'_i·π'_j.
  - The per-setting window weights w_r are shrink-window weights; tok' and π' are retained counts.
  - Subsampling is treated as if the retained corpus repeats each epoch. That is an
    approximation: Gensim redraws it.
- **Curvature:** separable, h_ij = r_i c_j, with r_i = 2Σw·tok'_i and c_j = k q_j σ(a_j).
- **Init:** Gensim's, uniform ±0.5/d on the d − 1 free dimensions; V = 0.
- **Step-size cap:** the derived implicit-drift form, scaled by one constant c:
  - rows decay at c·(η(τ)/2)·β·M_i;
  - columns decay at c·(η/2)·[M_j σ(−a_j)² + k q_j M_tot σ(a_j)²].
  - c = 1 is the derived value, which over-suppresses (R4). **c is the model's only fitted
    constant.** It is fitted once, to the Gensim defaults E = 5 curve (seed 0, binned o²,
    least squares on the linear scale, scan c ∈ {0, .003, .01, .03, .1}), and then held fixed
    for every other setting.
- **Dynamics:** with separable H, R V = A V − D_r U (Vᵀ D_c V) exactly, so no N × N score
  matrix is formed. The linear stiff parts are integrated exactly per row, in the eigenbasis of
  the 99 × 99 Gram matrices, with Lie splitting. τ follows Gensim's linear decay for each (α, E).
- **Outputs:**
  - o² = squared row norms of the balanced flat factor;
  - total = √(n0² + o²), with n0 = 1.313 / 1.269 / 1.284 for defaults / PNAS / S&W
    (`theory_ba.json`).
- **Observed:** Gensim balanced norms. Observed o² is balanced norm² − n0², which assumes the
  structural part is at n0, as verified for defaults.

| setting | Gensim files | seeds |
|---|---|---|
| defaults E = 5 | `results/step0/runs/ba_A_s0–4` | 5 |
| E = 10, E = 20 | `results/ba_mechanism/runs/ba_W10_E{10,20}_s0–2` | 3, started 2026-11-20 |
| α/2 | `ba_W10_E5_s0–4_alpha0.0125` | 5 |
| PNAS | `ba_B_s0–4` | 5 |
| S&W | `ba_SW_s0–4` | 5 |

- **Seeds:** model seeds 0–2 use each Gensim seed's degree sequence
  (`data/derived/step0/ba_walks_s{s}.npz`), with surrogate and init seeded by s.
- **Script:** `scripts/ba_mechanism/minimal_model.py`.

### Minimal model at defaults E = 5: competition alone, and the pre-registered cap scan (N = 10^4, seed 0)

Median o² per bin (8 per decade, ≥ 10 nodes), model against Gensim seed 0:

| k | 5.8 | 7.7 | 10 | 14 | 18 | 24 | 32 | 43 | 58 | 77 | 103 | 137 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n (seed 0) | 1,839 | 2,027 | 1,423 | 820 | 500 | 223 | 151 | 84 | 45 | 38 | 18 | 10 |
| model, c = 0 | 0.86 | 0.95 | 1.09 | 1.27 | 1.45 | 1.69 | 1.95 | 2.54 | 3.84 | 5.69 | 9.55 | 10.54 |
| model, c = 0.1 | 0.76 | 0.87 | 1.02 | 1.23 | 1.44 | 1.73 | 2.06 | 2.61 | 3.88 | 5.14 | 7.55 | 8.34 |
| Gensim | 0.93 | 1.05 | 1.23 | 1.40 | 1.55 | 1.69 | 1.78 | 1.90 | 1.96 | 1.86 | 1.65 | 1.53 |

- **Competition alone (c = 0)** matches Gensim from k = 5 to 24, within −8% to −12%, rising to
  equality at k = 24.
- **Above that, the model's hubs keep rising, up to 7×.** At N = 10^4 the model's hubs have not
  turned around by τ_end = 0.0625. Gensim peaks at k ≈ 58 and falls.
- **The pre-registered cap form fails.** The decay rate c·η·β·M_i ∝ η·degree barely lowers hubs
  (SSE 162 → 96 over c = 0 → 0.1) while it already lowers low degree, which needs the opposite.
  c = 1 (derived) suppresses everything (R4).
- **What Gensim needs from the step-size ingredient:** a suppression factor ≈ 1.0–1.1 up to
  k ≈ 25, then ≈ k^−1.6 (0.75 at k = 43, 0.33 at 77, 0.15 at 137). That is a sharp, hub-only
  ceiling. No derived step-size term has this form. Stated gap.
- **Next, per the owner's rule:** the c = 0 curves for all six settings and 3 seeds, so it is
  visible which shapes competition alone produces and where the hub ceiling is needed.

**R0 plot** (`results/ba_mechanism/r0_turnaround.png`, `scripts/ba_mechanism/r0_plot.py`).
- Observed hub-bin turnarounds in the 6 Gensim tracking runs, with 95% bootstrap intervals over
  nodes (k 40–56: 49, k 56–80: 59, k ≥ 80: 77 nodes), span τ ≈ 0.047–0.070.
- The predicted τ* = 0.044 lies **below almost all of them**, and most intervals exclude it.
- The E = 5 bins peak at τ ≈ 0.063, the end of training, so their true turnaround is censored.
- The prediction is systematically early, by roughly 10–35% depending on the run and bin.
- **Restatement:** the earlier "P1 PASS (−19%)" compared against one summary number. By eye the
  prediction is early everywhere. The 14% early bias of the derived midpoint (6.05 against 7.03)
  is the likely cause, but that bias is not derived.

### Competition-only model, all six settings, seed 0 (`results/ba_mechanism/minimal/curves_c0.png`)

**No fitted constants (c = 0).**
- **Low and mid degree (k ≲ 25–30):** the model overlays Gensim in every setting, by eye
  (defaults E = 5/10/20, α/2, PNAS, S&W). That includes the pure-fall shapes (E = 10, E = 20,
  S&W: peak at the first bin, o² falling ≈ 2.7 → 1.3 for E = 10) and the pure-rise shapes (α/2,
  PNAS). PNAS sits slightly above Gensim.
- **Hubs:** the model's hubs overshoot everywhere.
  - Per-hub trajectories: model hubs rise to o² ≈ 20 by τ ≈ 0.035, then fall. Gensim's hubs rise
    slowly and never exceed o² ≈ 2.
  - At defaults E = 5, the Gensim interior peak (k ≈ 58) comes from that ceiling. The model has
    no interior peak and keeps rising to k = 137.
  - At E = 10, E = 20 and S&W, the model's hub bins sit above Gensim and turn up again at the top.
- **Reading:** competition gives the whole curve except the hub ceiling.

### Within-epoch forcing (fixed corpus order): derivation of the hub ceiling (written before running)

**Physics.**
- Gensim replays the corpus in the same order every epoch. The memorizable noise of pair (i, j) is
  defined only over a whole epoch: the epoch's count minus its expectation.
- Within an epoch, the running sum of a pair's count noise is a Brownian path B_ij(φ), φ ∈ [0, 1]
  the epoch fraction, with B(1) = A_ij. So the forcing at epoch fraction φ is dB/dφ, not the
  uniform A that the flow (and the toy, which feeds the epoch-summed counts uniformly) uses.
- **Slow modes** (growth per epoch s·Δτ_epoch ≪ 1, low degree) average over the epoch and see A.
  Memorization is unchanged, as observed: Gensim equals the flow at low degree.
- **Fast modes** (s·Δτ_epoch ≫ 1; hub outlier modes, s up to ≈ 560 at N = 10^4,
  Δτ_epoch ≈ 0.025 → s·Δτ ≈ 14) respond within a fraction of an epoch, to sub-epoch noise
  fragments that keep changing. They cannot build the epoch-coherent imprint.
- **Predictions:**
  - a hub-only ceiling;
  - the onset degree where s_k Δτ_epoch ≈ 1. With s ∝ √k this gives k* ∝ 1/α²;
  - smaller α at equal τ gives higher hubs (O4, O6);
  - E → ∞ at fixed τ recovers the flow.
- **No free constant:** the forcing statistics are those of the counts.

**Model change.** Each epoch is split into S equal chunks of epoch fraction.
- During chunk c the forcing is F_c = std ∘ Z_c / √(1/S), with Z_c i.i.d. standard Gaussian. So
  Σ_c F_c/S = A, the same epoch noise as before.
- **Z_c is identical in every epoch** (fixed corpus order): seeded by chunk index.
- S = 1 recovers the flow exactly. The SGD limit is S → ∞, so convergence in S is checked
  (S = 50, 200, 800 at defaults E = 5, seed 0).
- Left out: fresh per-epoch negative-sampling and window-draw noise.

**Then:** the six-setting curves with the converged S, against Gensim, on the same plot format.
No constant is fitted.

**Within-epoch Gaussian forcing (S = 50, defaults E = 5, seed 0): wrong in kind.**
- Median o² by bin: 1.51 1.57 1.64 1.63 1.63 1.57 1.52 1.54 1.82 3.07 5.70 4.42. Gensim:
  0.93 … 1.53. Flow: 0.86 … 10.54.
- Hubs do come down at the end (their o² peaks near 38 early, then falls to ≈ 2–5). But low degree
  is inflated by 60%.
- **Reason:** additive, state-independent forcing that varies in time pumps norm into a bilinear
  system. The second-order term Δτ_c F_c F_cᵀ does not vanish as S → ∞.
- In real SGD the gradient of each stretch of examples carries its own curvature (state-dependent
  restoring), so this model misrepresents it. Discarded.

### Minibatch flow with fixed corpus order (written before running)

- Each epoch's walks are split into S contiguous chunks, in Gensim's order.
- Chunk c's own exact loss (its window counts C_c, expected negatives k M_c q) is integrated by
  gradient flow over its share of the epoch's τ.
- S = 1 is the full-batch toy; S → number of examples approaches per-example flow. Nothing is
  fitted.
- **Hypothesis:** forcing and curvature that vary within the epoch (fixed order) cap the fast hub
  modes and leave slow low-degree modes as in the flow.
- **Test:** n = 2,000, seed 0, E = 5, α = .025 and .0125, S = 100 and 400 (convergence).
- **Comparison:** by eye, binned balanced norm and o² against Gensim on the identical corpus
  (`gensim_n2000_*`, 1 seed) and against the S = 1 toy. Numbers are printed.
- `toy_sgns.py --chunks S`.

**Fixed-order minibatch flow (S = 100): does not produce the cap.** n = 2,000, seed 0, E = 5. Median
balanced norm by bin, k 5–7 … 60–100:

| α | run | k 5–7 … 60–100 |
|---|---|---|
| .025 | flow | 1.518 1.568 1.644 1.731 1.909 2.136 2.381 2.514 |
| .025 | minibatch | 1.635 1.689 1.758 1.813 1.932 2.117 2.288 2.233 |
| .025 | Gensim | 1.527 1.578 1.649 1.703 1.777 1.805 1.776 1.750 |
| .0125 | flow | 1.319 … 1.437 1.568 |
| .0125 | minibatch | 1.323 … 1.467 1.651 |
| .0125 | Gensim | 1.315 … 1.432 1.505 |

- **At α = .025** the minibatch flow lowers the top bin by 11% and adds a slight interior peak
  (k 40–60). But it raises low degree by 8%, away from Gensim. Gensim sits 30% below the flow at
  the top.
- **At α/2** it raises hubs, while Gensim lowers them.
- **Within-epoch order is not the hub cap.** That is the fourth excluded route (after fluctuation,
  edge of stability and first-order drift).
- **Remaining candidates, untested:**
  - fresh per-epoch sampling (negatives drawn per example, window draws), which the toy replaces
    by expectations;
  - per-example discreteness beyond first order.

**Next single-ingredient check (justified by the failing curves): fresh sampling.**
- Same minibatch flow (S = 100, fixed order), but each epoch's chunk uses Gensim-like fresh draws:
  a random reduced window b ∈ 1…5 per position, and Poisson negatives with mean k M_c q.
- `toy_sgns.py --chunks 100 --sampled`, n = 2,000, seed 0, E = 5, α = .025 and .0125.
- **Question:** does it move hubs down toward Gensim (1.75 at k 60–100, α = .025) while keeping
  low degree near 1.53?

**Competition-only model, 3 seeds per setting** (`minimal/curves_c0.{png,json}`; Gensim: 5 seeds,
or 3 for E = 10/20).
- Seed bands are narrow (mostly within the markers). The seed-0 reading stands:
  - **Low and mid degree:** the model overlays Gensim in all six settings with no fitted constant.
  - **Hubs:** the model overshoots. Its per-hub trajectories peak at o² ≈ 20 (40 for PNAS)
    against ≲ 2 in Gensim.
- Printed shape numbers (total norm; peak bin, fall slope per decade from peak to last bin):

  | setting | model | Gensim | note |
  |---|---|---|---|
  | defaults E = 5 | rising to k = 137 | peak k ≈ 58, fall −0.12 | |
  | E = 10 | peak k ≈ 6, −0.15 | peak k ≈ 6, −0.47 | model turns up at the hub end |
  | E = 20 | peak k ≈ 6, −0.50 | peak k ≈ 6, −0.64 | |
  | S&W | peak k ≈ 6, −0.37 | peak k ≈ 6, −0.59 | |
  | α/2, PNAS | rising | rising | model hubs far higher |

**Fresh sampling: the first ingredient that brings the hub end into line.** Minibatch flow, S = 100,
fresh windows and Poisson negatives (`toy_n2000_W10_E5_a0.025_d100_s0_ch100_smp`), median balanced
norm by bin, k 5–7 … 60–100:

| run | k 5–7 … 60–100 |
|---|---|
| flow | 1.518 1.568 1.644 1.731 1.909 2.136 2.381 2.514 |
| minibatch | 1.635 1.689 1.758 1.813 1.932 2.117 2.288 2.233 |
| minibatch + fresh sampling | 1.858 1.895 1.895 1.895 1.881 1.915 1.919 1.797 |
| Gensim | 1.527 1.578 1.649 1.703 1.777 1.805 1.776 1.750 |

- **Hub end:** 1.80–1.92 against Gensim's 1.75–1.81, with an interior peak (k 28–60) and a fall at
  the top, as in Gensim.
- **Low degree:** inflated by 20% (1.86 against 1.53), flattening the rising branch.
- **Caveat:** each chunk's loss (1/100 of the epoch) is integrated by continuous flow over the
  epoch's τ share. That can over-fit each chunk's fresh noise far more than per-example SGD steps
  would. Whether the low-degree inflation is this artifact needs convergence in S (S = 400 or
  more; ≈ 4 h at n = 2,000 here) and the α/2 check. Neither has been run; the α/2 run was stopped
  to free the GPU.
- **Status:** fresh per-epoch sampling noise (not repeated across epochs) is the leading candidate
  for Gensim's hub ceiling. It is not established.

## Owner STOP (relayed 2026-11-20): theory on paper only, against the characteristic observations

**Instructions:**
- No runs. All of my model and training processes are stopped; the fork's PID 77252 is untouched.
- Derive on paper, write each prediction down, then check it against existing Gensim runs.
- Show predicted curves next to observed ones before asking for any run.

**Characteristic observations** (expected BA graph, W = 10, L = 80, defaults unless stated;
existing runs):
1. Defaults E = 5, N = 10^4: a modest interior hump (peak k ≈ 58, 1.895; 1.866 at k ≈ 103).
2. E = 7, 10, 20 turn it into a fall from low degree.
3. α = .018 and .0125 give a monotone rise, steepest at hubs.
4. N-dependence (seed-mean balanced norm, 8 bins per decade):
   - N = 10^4: 1.626 at k = 6 … 1.847 (k = 24) … 1.895 (k = 58) … 1.866 (k = 103);
   - 3·10^4: 1.663 … 1.846 … 1.867 … 1.869 (k = 103) … 1.857 (k = 137);
   - 10^5: 1.687 … 1.841 … dip 1.838 (k = 43–58) … 1.876 (183) … 1.939 (k = 325).

**Excluded from existing data:** subsampling. At N = 10^4, sample = 0 and sample = 1e-3 agree
(1.628 against 1.626 at k = 6; 1.882 against 1.895 at k = 58).

### Step 1 (paper): what can depend on N at fixed degree?

- Gensim's expected statistics per node are N-independent at fixed degree:
  - tokens per node: tok = W·L·k/⟨k⟩;
  - row noise variance Σ_j v_ij ∝ tok_i;
  - column noise variance Σ_i v_ij ∝ tok_j;
  - the optimum score a_i = log(π_i/(k q_i)) = ¼ log(k_i/⟨k⟩) + const.
- Collision skipping and self co-occurrence are ∝ π_i ≈ k/(10 N) ≤ 10^−3 here, so negligible.
- **So N enters only through counting:** how many nodes of each degree compete for the d − 1 = 99
  free dimensions, and how large the top degrees are.
- In the BA tail, the number of nodes with degree above k is ≈ N(5/k)², so a node's degree rank
  is r(k) ≈ N(5/k)². Any mechanism set by rank against d − 1 scales as k/√N, not k/N.

**Prediction P-N1, written before checking.** If the shape change comes from competition among
nodes for 99 dimensions:
- (a) the three N curves, plotted against rank r = N(5/k)², line up beyond the common rise
  better than they do against k/N;
- (b) the N = 10^4 hump (k ≈ 58) sits at r ≈ d − 1, i.e. r(58) = 74;
- (c) the N = 3·10^4 bend (above k ≈ 100) and the N = 10^5 dip (k 43–58) and rise (k ≥ 183)
  map to comparable ranks: r(100) at 3·10^4 = 75; r(50) at 10^5 = 1,000; r(183) at 10^5 = 75.

**Check method:** read the existing seed-mean curves at these points; no runs.

**P-N1 check: FAILS** (`results/ba_mechanism/n_collapse.png`; observed curves against k, against
rank N(5/k)² and against k/N; 5 seeds per N; no runs).
- **Matched rank does not give matched behaviour.**
  - At rank ≈ 75: N = 10^4 is at its peak (k = 58, 1.895); 3·10^4 is flat (k = 100, 1.869);
    10^5 is rising (k = 183, 1.876).
  - At rank ≈ 24: N = 10^4 is falling (k = 103, 1.866); 10^5 is at its top (k = 325, 1.939).
- **Against k/N:** the downturns fall in a similar range (≈ 0.004–0.006), but the curves do not
  collapse. 3·10^4 flattens and bends (≈ 0.0035–0.0046) before 10^4 peaks (0.0058). The levels
  differ by up to 0.07, beyond the seed bands at the hub end. 10^5 is still rising at the largest
  observable share (0.0032).
- **Common to all N:** the rise to ≈ 1.84 by k ≈ 24, in absolute degree. The low-degree level
  rises slightly with N (1.626 / 1.663 / 1.687 at k = 6).

**What this implies (derived, logical).**
- Step 1 showed every expected per-node statistic is N-independent at fixed degree. So any theory
  built from expected counts, including the continuous flow, the competition picture and its
  turnaround, can depend on N only through counting, i.e. rank. Rank alignment fails.
- **So continuous-time, expected-count mechanisms cannot produce the hub end's N-dependence.**
- A node's corpus share π_i = k/(N⟨k⟩) does appear in one place: SGD's update stream. π_i is the
  rate at which node i is updated per unit of the training stream, against which the learning
  rate is scheduled and other nodes' updates interleave.
- **Consistent with this:** the only ingredient that moved the hub end toward Gensim was fresh,
  per-stream sampling (n = 2,000, S = 100).
- **Next on paper:** a theory of a node's memorization in the update stream, depending on
  π_i, η and tok_i.
  - It must leave the common rise (k ≲ 25, set by absolute tokens) unchanged.
  - It must produce the N- and α-dependence of the hub end.
  - No candidate is derived yet.

### Step 2 (paper plus existing data): the hub fall is set by corpus share, and the threshold scales with α

**Correction to Step 1.** Per-node absolute statistics are N-independent at fixed degree. But a node's
*share* of the shared context field, π_i = k_i/(N⟨k⟩), is not. A context's updates come from row
i in proportion to π_i. So π enters through the shared V, beyond pure counting.

**Pooled hubs** (all seeds; existing runs). Median balanced norm by absolute degree band:

| N | k 100–150 | 150–220 | 220–330 | 330–500 | 500–800 | 800+ |
|---|---|---|---|---|---|---|
| 10^4 | 1.837 (98) | 1.782 (47) | 1.667 (25) | 1.516 (6) | | |
| 3·10^4 | 1.863 (265) | 1.841 (124) | 1.833 (59) | 1.789 (30) | 1.741 (11) | |
| 10^5 | 1.854 (807) | 1.876 (358) | 1.915 (180) | 1.941 (93) | 1.926 (41) | 1.824 (26) |

- Every N has a hub fall. Its onset is near k ≈ 60–100, 150–250 and 500–800, i.e. k/N ≈ 0.006–0.008,
  ≈ 0.006 and ≈ 0.005.
- **Corpus share fits; rank does not.** The 10^4 → 10^5 onset moves ≈ 6×, against 10× for k/N
  and 3.2× for rank.

**Link to the flow comparison (existing n = 2,000 runs, same corpus).**
- Gensim departs from the exact flow above k ≈ 14–20 at α = .025 (k/N ≈ 0.007–0.01): the same
  threshold.
- At α = .0125 it departs only above k ≈ 60 (−4% at k 60–100; equal at 40–60), so k/N ≳ 0.03: about
  4× higher.
- **Empirical constraint for any mechanism:** SGD departs from the flow (caps hubs) where
  π_i·α² ≳ const. The constant is ≈ 6–8·10^−4 × .025² in share units (k/N ≈ 0.007 at α = .025).
  - The flow has no α, so the effect is SGD-specific.
  - It is second order in α and proportional to a node's rate of updates per token of the
    stream (∝ π).

**Predictions P-S1 (written before looking at the hub ends of these runs).** Fall onset
k* ≈ 0.007·N·(.025/α)² at E = 5:
- α = .018, N = 10^4: k* ≈ 135. The curve rises up to k ≈ 90–200 and falls above.
- α = .0125, N = 10^4: k* ≈ 280. It rises through the observable hubs, with at most a fall in the
  top band.
- More epochs at α = .025 do not move k* (a stream property of α). The E-driven fall from low degree
  is the separate, continuous-time competition effect.

**Check:** pooled medians by absolute degree band in
`results/ba_mechanism/runs/ba_W10_E5_s*_alpha{0.018,0.0125}.npz` (5 seeds), and in E = 7/10/20.

**P-S1 check** (`results/ba_mechanism/kstar.png`, `scripts/ba_mechanism/kstar_plot.py`; pooled seeds,
95% bootstrap bands, n per bin).

| curve | predicted k* | observed (by eye) |
|---|---|---|
| α = .018, N = 10^4 | 135 | peak k ≈ 180 (2.41), falling to 2.31 and 2.06 |
| α = .0125, N = 10^4 | 280 | peak k ≈ 250 (2.65), falling to 2.53 in the top bin |
| N = 10^4 (calibration) | 70 | fall from ≈ 75–100 |
| 3·10^4 (calibration) | 210 | flat to ≈ 140, falling from ≈ 180 |
| 10^5 (calibration) | 700 | peak ≈ 320–560, fall from ≈ 560 |

- Both step-size predictions land within ≈ 1.3× of the observed peak. All five onsets lie within
  ≈ ±30% of k*.
- **Status of the law:** one constant (c = 0.007, read from the graph-size data) and one exponent
  (α², from a single n = 2,000 comparison). The two α curves are out of sample.
- **Not derived:** why the hub fall sits at corpus share × α² ≈ constant.
  - **Candidate, not derived:** π α² is a node's SGD diffusion per token of the stream. It takes
    ≈ 6π updates per token, each of size α·g·‖v‖, so D ∝ π α² g²‖v‖².
  - What π-independent per-token quantity it competes with is not identified. My attempts:
    - a relaxation-limited equilibrium gives a variance ∝ α, with no π;
    - imprint against noise in the contexts gives π/α.

**Combined picture (qualitative; each part checked separately):**
1. **Continuous-time competition, no fitted constant:** gives the common rise in absolute degree,
   the E-driven sweep into a fall from low degree, and pure rises at small τ. It matches Gensim
   for k ≲ 25–30 in all six settings (`minimal/curves_c0.png`).
2. **SGD-stream hub fall above k* = c·N·(.025/α)²:** gives the hump at defaults (k* = 70 at
   N = 10^4), its outward move with N (210, 700) and with smaller α (135, 280), and the uncapped
   hub rise at N = 10^5 below 700.

**Not yet:** a quantitative predicted curve that joins 1 and 2, and a derivation of 2.
- The N = 10^5 dip at k 40–60 (1.838 against 1.847, ≈ 0.01) is unexplained.
