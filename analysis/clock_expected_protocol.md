# Equal-clock test on the expected graph of BlogCatalog's degrees: protocol (frozen 2026-12-08, before any run)

Approved by the owner in chat, 2026-12-08. Question (paper Discussion, "why low-degree nodes approach their
optimum slowly"): is the low-degree shortfall a single function of a per-node training clock, however the clock
is advanced?

## Graph and optimum
- Expected graph of BlogCatalog's degree sequence: every token of every walk is an independent draw with
  probability proportional to degree (10,312 nodes; Sec. III B of the draft). All nodes have the same contexts.
- Optimum: the closed form of Sec. III B with Gensim's own tables (q, kappa, read-out 0.996x - 0.030), at the run's
  negative count k; every node has the same optimal balanced norm (||a||^2/n)^(1/4). No solver.
- Measure per node: shortfall s_i = 1 - (trained balanced norm) / (optimal norm). Per degree bin (4 log bins per
  decade, >= 30 nodes): median s.

## Runs (Gensim, corrected build, one worker, seed 0, fresh walks every epoch)
Defaults: d = 100, window 5 (shrinking), exponent 0.75, subsampling 1e-3, minimum count 5, k = 5, 5 epochs,
10 walks of 80 tokens per node, step 0.025 decaying linearly to 0.0001.

| Run | Change | clock tau1 = sum of step sizes over a node's centre-vector updates, relative to A |
|---|---|---|
| A | defaults | 1 |
| B | 10 epochs | 2 |
| C | 20 walks per node | 2 |
| D | step 0.05 -> 0.0002 (every step doubled) | 2 |
| E | k = 10 | 1 (more negative-sample updates of context vectors) |

B, C and D leave the optimum unchanged (walks and epochs only rescale the expected loss; the step size does not
enter it). E changes the optimum's level, which the ratio absorbs.

## Rules (written before any run)
- R0 (the graph shows the effect to explain): in run A, the lowest degree bin has median s >= 0.05.
  If R0 fails, the test cannot address the shortfall; report A's curve and stop.
- R1 (a clock of the form "sum of step sizes over updates" exists): for every degree bin, the medians s of B, C
  and D differ pairwise by at most 0.05 (the threshold of the earlier clock test, analysis/overnight_spec.md).
  Fail otherwise; report the largest difference and the run pair and bin that produce it.
- R2 (only if R1 passes; do negative-sample updates count?): tau1 predicts E = A, i.e. |s_E - s_A| <= 0.05 in every
  bin. If instead s_E < s_A - 0.05 in the lowest bin, the clock must count negative-sample updates (tau2).
  Anything else is reported as unresolved.
- Reported, not scored: overshoot (s < 0) in hub bins; run times.

## Outputs
`scripts/clock_expected/run.py` -> `results/clock_expected/{A..E}.npz` (degree, trained balanced norm, optimal norm,
settings); `scripts/clock_expected/score.py` -> `results/clock_expected/verdict.json`, `curves.png`.

## Addendum v2 (frozen 2026-12-08, after the runs finished and before any output was read; owner approved in chat)

v1's rules R0-R2 stand as written. v2 adds point predictions for the form of the clock, scored on the same runs.

Clocks per node, from Gensim's own tables for run A (kept-token probability p_i, proportional to degree x keep
probability; negative-sampling probability q_i), up to a factor common to all nodes:
- tau1_i = p_i (centre-vector updates).
- tau2_i = 2 p_i + k q_i (centre and context updates, including negative-sample hits; k = 5).
Runs B, C and D double every node's tau under both clocks (epochs, walks and step all multiply it by 2).
The clocks differ in how tau varies across nodes, so each predicts a different mapping from A to B, C, D.

- R0' (v2 is informative): in A and in B, the two lowest degree bins have median s >= 0.05. Otherwise v2 is void.
- For clock c in {tau1, tau2}: bin A's nodes by log tau_c (4 bins per decade, >= 30 nodes); s_A(tau) = median s per
  bin, interpolated linearly in log tau. For X in {B, C, D}: bin X's nodes by log(2 tau_c) the same way; in every bin
  whose tau lies inside A's range, |s_X - s_A(tau)| <= 0.05.
- R3: tau1 passes this for B, C and D. R4: tau2 passes it for B, C and D.
- Outcomes: one passes -> that clock; both pass -> the two clocks are not distinguishable at this tolerance (reported);
  neither -> no clock of either form, even with identical contexts. No other outcome.

## Addendum v3 (frozen 2026-12-08, before runs F-H; owner approved in chat)

Why: v1/v2 were void (R0: no shortfall on this graph; every node sits 2-13% above the optimum). Seen after the fact,
not scored: against tau2, runs A, B and C fall on one curve (largest gap 0.018; tau1 0.025), while D (step doubled)
sits far above. v3 tests that as a prediction on new runs, and tests whether the step size acts on its own.

New runs (same graph, fresh walks, seed 0): F = 20 epochs; G = 40 walks per node; H = step 0.0125 -> 0.00005 with
10 epochs (half the step, twice the epochs: the same tau as A for every node under both clocks).

Measure: ratio r = trained / optimal balanced norm per node. Curves as in v2: bins of log tau (4 per decade, >= 30
nodes), A's curve interpolated in log tau, compared only where A's range covers the bin.
- P1 (exposure collapse, out of sample): F and G at 4 tau2 lie within 0.05 of A's curve in every compared bin.
  Pass / fail. The same test with tau1 is reported and scored alongside (P1').
- P2 (does the step act only through tau?): H at its tau lies within 0.05 of A's curve in every compared bin (tau2).
  Pass: the clock is complete at these steps. Fail: the step size acts on its own; report the sign and size of
  H - A at A's peak bin.

## Addendum v4 (frozen 2026-12-08, before runs I-N and A1; owner approved in chat)

Goal: measure the law of the training part on this graph, not test a single mechanism. Seen after the fact, not
scored: along the trained leading direction every degree bin has the optimal norm (within 0.4%), and the whole excess
lies in the other 99 directions; that part's height and peak position move with the step size.

Measure, per node: o2 = |balanced vector minus its component along the trained score matrix's leading singular
direction|^2 / optimal norm^2. Exposure S1 = (update count factor) x p_i x mean step of the run's schedule
(p_i from run A's Gensim tables, scripts/clock_expected/score.tables). Bins: 8 per decade of S1, >= 30 nodes.

Runs (same graph, fresh walks, 5 epochs unless stated, linear decay to step/250 unless stated):
I step 0.00625; J step 0.0125; K step 0.1; A1 = A with seed 1; L constant step 0.025 (no decay);
M step 0.0125, 20 epochs; N step 0.05, 20 epochs. Existing: A (0.025), D (0.05), F (0.025, 20 epochs).

Form: o2(S1; a0, E) = a0^a * E^c * G(S1 * a0^b * E^e), one shared curve G.
- Fit: grid a, b in [-1, 2] and c, e in [-1, 1], steps 0.05; for each, rescale every linear-decay run's curve,
  interpolate in log rescaled-S1 onto a common grid inside the overlap, score = mean squared spread across runs.
  Fit set: J, A, D (5 epochs) and M, F, N (20 epochs). Report the best (a, b, c, e) and the score.
- Uncertainty: refit with A1 in place of A; report the change in each exponent.
- Seed spread: per bin, |o2_A - o2_A1|; tolerance T = 3 x its median.
- Held-out prediction: with the fitted form and G from the fit set, predict I and K (5 epochs). Report the largest
  per-bin |predicted - measured|, and whether it is within T. A miss bounds the law's step range; it is reported, not
  refitted.
- Annealing share: median o2 in the top decade of S1, run L divided by run A.
- Collapse quality: best-fit score divided by the seed-spread score (A vs A1 on the same grid).
Every quantity is reported with its value; none is reinterpreted afterwards.

## Addendum v5 (exploratory, 2026-12-08)

Refit of the v4 form with a, b, c, e in [-1, 3] (scripts/clock_expected/refit_v5.py): a = 1.45, b = 0.90, c = 0.25,
e = 1.15; score 0.0298 against v4's 0.0308. Widening the range does not remove the sideways offset, so no prediction
was made from it. Direct peak table (no fit): the peak's position in log10 S1 moves 0.3-0.6 decades per doubling of
the step, and 0.1-0.25 decades from 5 to 10 epochs, about nothing from 10 to 20; the two seeds of A differ by 0.13.

## Addendum v6 (frozen 2026-12-08, before runs R and S; owner approved in chat)

Runs: R = step 0.035, S = step 0.07 (5 epochs, linear decay to step/250, seed 0, fresh walks).
Predictions written to results/clock_expected/predictions_v6.json before training:
- Peak position: log10 S1 at the peak of o2 (8 bins per decade, >= 30 nodes, as in score_v4.py), linear interpolation
  of the 5-epoch peaks (J, mean of A and A1, D, K) in log10 step. Pass if within 0.2 decade.
- Peak height: 0.2555 x (step / 0.025)^1.4 (A and A1 mean; exponent from v4). Pass if within 15%.
Each of the four checks (two runs x position, height) is reported separately.
