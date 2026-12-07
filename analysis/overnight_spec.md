# Overnight runs: approved spec and frozen pass rules (2026-12-04, before any run)

Approved by the owner in chat on 2026-12-04, with changes from two side sessions folded in. Scripts:
`scripts/overnight/` (make_models.py, train_run.py, stage.py, gpu_lane.sh, launch.sh, status.py).

## What is tested
1. When (BlogCatalog): a node's fraction of its optimal length reached depends on its total nudging,
   c_i = Σ_e α_e m_{i,e} (mean step size × pairs updating node i in epoch e), counted from epoch 0.5.
2. Where (model graphs): optimal length follows specificity, not degree; on graphs with varying degree,
   training falls short at the low-degree end and closes with more epochs.

## Runs
- BlogCatalog: Gensim defaults except the window; windows 3, 5, 7, 10 (own exact optimum each, 3 solver
  starts); epochs 5, 10, 15, 20 (separate runs, starting step 0.025, Gensim's linear decay); fresh walks; 5 seeds.
  Window 3 fallback: if its optimum fails acceptance, window 4 replaces it; if window 4 also fails, the
  small-window test is dropped and only the epoch-20 prediction is kept.
- Model graphs (N = 5000, window 5, defaults): random regular (degree 20); regular block model (4 blocks of
  250, 2 of 2000, 16 edges inside, 4 outside, degree 20 everywhere); one Barabási–Albert degree sequence
  (m = 4, degrees 4 to 253) rewired neutral (r = −0.03), assortative (r = +0.21), disassortative (r = −0.17).
  Exact optimum (3 starts); Gensim at epochs 5, 10, 15, 20, fresh walks, 5 seeds. The expected BA graph is reused.
- Dropped: the small-step arm (it also changes the noise level).

## Recorded
Per run: per-node length / optimal length, part along the optimal vector, part pointing elsewhere at about 100
points; per-node pairs per epoch (simulated from that epoch's walks with Gensim's subsampling and shrinking-window
rules); full centre and context vectors at the start and every epoch end; status file with % done, elapsed and
time left from the run's own pace. Per graph × setting: specificity per node; D (share of negative weight on pairs
whose unconstrained optimal score is below −6; tracked, not a gate); solver-start agreement; per start the weight
on fitted scores beyond ±6 and score quantiles. Expected loss: computed afterwards from the saved vectors.

## Acceptance
An optimum is accepted if its 3 starts agree within 0.5% in every degree-bin median of balanced length.

## Pass rules (all on 5-seed medians, per degree bin with ≥ 10 nodes)
1. Clock law: at equal total nudging (from epoch 0.5), every degree bin of every BlogCatalog run is within 0.05
   of one curve in fraction reached. Agreement between two runs: largest |Δ fraction| over degree bins after
   interpolating each run against log nudging over the shared range.
   - Fallback (stated now): if one curve fails across windows but runs within each window agree within 0.05
     across epochs, report one curve per window (the window also changes each node's destination).
   - Failure: runs within one window that differ only in epochs disagree by more than 0.05.
   - Stated now: noise helps rare nodes and differs between windows and epoch counts, so it may blur the rare
     end. If the collapse fails only at the rarest degrees, that is reported as the clock law failing there;
     the smooth walk is shown as a diagnostic only.
2. Prediction: curve fitted on windows 5 and 7, epochs 5–15; predict windows 3 and 10 (all epochs) and epoch 20
   (all windows), every degree bin within 0.05 in fraction reached.
3. Random regular: optimal length spread (5th–95th percentile, max/min − 1) below 5% of the mean.
4. Block model: at equal degree, the block size predicted from specificity (`frozen.json`, written before solving)
   has the longer median optimal length.
5. Rewired trio: in at least 80% of shared degree bins, the order of the three graphs' median optimal lengths
   equals the order of their median specificity (`frozen.json`, before solving).
6. Departure: on the trio (varying degree), the 5-epoch shortfall (1 − fraction reached) is largest in the lowest
   degree bin and smaller there at 20 epochs.
Overshoot (fraction above 1) and non-monotone curves are reported in every case. Every plot shows each window's
own optimum.

## Additions made after launch, before any result was read (2026-12-04, 01:50)
- Clock with per-pair curvature (from a side-session derivation). Node i's relaxation rate near the optimum is
  M_i λ_i, with λ_i = u*_iᵀ H_i u*_i / (|u*_i|² M_i), H_i = Σ_j (J_ij + N_ij) σ(x*_ij) σ(−x*_ij) v*_j v*_jᵀ, computed
  from each exact optimum (no fitting, no training). Figure B is drawn against both c_i and λ_i c_i, with the same
  0.05 collapse rule for each; whichever collapses is reported as the answer. If only λ_i c_i collapses, the clock
  needs the per-pair curvature. Stated now: far from the optimum (small clocks, early epochs, rarest nodes) scores
  are near 0 and per-pair curvature is higher than at the optimum, so a failure confined to small clocks is reported
  as that, not as the clock failing.
- Robustness: failed training runs are retried once after the main queue (scripts/overnight/retry.sh); a final
  summary lists done, failed and skipped runs (results/overnight_logs/final_summary.txt).
- Optional, computation only: the block model's window-10 optimum (setting w10), for a later window comparison.
- Disk: about 16 GB of new output on /nobackup (147 of 191 GB quota used at launch).

## Results (scored 2026-12-04 morning; scripts/overnight/reduce.py on ash, analyze.py locally -> results/overnight/)
All 180 runs done, 0 failed; window 4 skipped (window 3 accepted). Numbers in results/overnight/rules.json.
1. Clock law — FAILS as frozen, on both axes (c and lam c).
   - Same degree bin, different epoch counts, at equal clock: w3 0.047, w5 0.045, w7 0.050 (pass, w7 at the
     line), w10 0.076 (fail). Every worst gap is in the top one or two degree bins (24-35 nodes, degree
     1300-2300) at the largest clocks: the hub end, not the rare end.
   - One curve across degree bins: worst 0.19-0.28 within a window (c), 0.15-0.27 (lam c). Fallback fails too.
   - Post hoc, not a rule: restricted to the rising part (pooled r < 0.95) the cross-bin gap is still
     0.19-0.22 (c) and 0.15-0.17 (lam c).
2. Prediction — FAILS. Worst errors (lam c): w3 0.22-0.28, w10 0.07-0.12, epoch 20 at w5 0.11, at w7 0.07.
3. Random regular — PASS. Spread p95/p5 - 1 = 0.020.
4. Block model — PASS. At degree 20: blocks of 250 have median optimal length 3.733, blocks of 2000 3.547.
5. Rewired trio — FAILS. The order matches in 3 of 6 bins (50%). The mismatches are at degree 12, 40 and 69,
   where neutral and disassort swap and the length gaps are under 2%.
6. Departure — FAILS on all three graphs. None has a low-degree shortfall: at 5 epochs every bin is already
   at or above its optimum (r = 1.00-1.05). These graphs' clocks at epoch 0.5 are already in BlogCatalog's
   saturated range (Fig. B).
Overshoot: during training, hub bins rise above the optimum (peak r 1.28 at w3, 1.15 at w5, 1.08 at w7, 1.06
at w10) and relax to about 1.0 by the end. On the model graphs, the final length is 1-2% above the optimum at
every epoch count. The part along the optimal vector ends at 0.94-0.97 (BlogCatalog, epoch 20).
D: largest on assort (0.18); every other graph is at most 0.009. Expected-loss gap to the optimum at the end:
0.16-0.84% (BlogCatalog), 0.5-1.6% (model graphs), shrinking with epochs in every case.

## Post hoc, after reading the results (owner's question, 2026-12-04): where the clock starts
Not part of the frozen test; the frozen verdict above stands. Same data, two other clock origins:
- Restart the clock at epoch 1 (results/overnight/t1/): worse. Across bins 0.31, prediction 0.32. Restarting
  drops the nudging a node already got but keeps the progress it bought, so the lines start further apart.
- Count from epoch 0, judge only from epoch 1 (results/overnight/c0/; epoch-0 nudging is exact from the
  saved chunk clocks): across bins 0.13-0.15 within a window, 0.15 overall; prediction 0.10-0.15. Within a
  window, every degree bin traces the same shape, and higher-degree bins sit to the right (more nudging for
  the same fraction). Same bin, different epoch counts: w3 0.035, w5 0.045, w7 0.050, w10 0.074.

## Post hoc: why degree bins don't share one curve (2026-12-04; diagnostics, not tests)
Clock from epoch 0, judged from epoch 1. "Gap" = worst gap among the degree ≤ 13 lines.
- Ruled out at equal degree and equal clock:
  - neighbours' degree: same-degree nodes with hub vs low-degree neighbours differ by ≤ 0.04;
  - specificity terciles: differ by ≤ 0.02;
  - a factor shared by all nodes (dividing by the hubs' fraction): no gain;
  - per-pair curvature at the optimum: runs the wrong way within degree.
- Context vectors start at zero. The visit-weighted context length is 0 at epoch 0.1, 0.6-0.8 at 0.25 and
  ~1 by epoch 1. Weighting the clock by it closes only 0.02-0.04 of the gap.
- Shift needed to land on the degree-1 curve: about +0.2 (degree 2.4) up to +0.7 (degree 13) in log nudging
  at window 5. It shrinks somewhat toward r = 0.9.
- Counting negative-sample hits as nudging closes most of the gap, with no fitted number. Each node's clock is
  multiplied by 1 + 5 q_i P / m_i, with q_i from Gensim's table and P the positive pairs.
  - Negative hits per positive pair: 9.3 (degree 1), 5.9 (4-6), 4.3 (13-20), 2.4 (100-300), 1.4 (1000+).
  - Gap: w5 0.152 -> 0.067, w7 0.168 -> 0.067, w10 0.176 -> 0.079, w3 0.131 -> 0.116.
  - One curve, all bins: w5 0.132 -> 0.078, w7 0.133 -> 0.047, w10 0.135 -> 0.051; w3 unchanged at 0.152.
  - What remains is the hub overshoot above 1, and window 3.
  - Figure: results/overnight/c0/fig_clock_negatives.png.
  - Assumption: a negative hit counts as one unit of nudging, the same as a positive pair (it moves only the
    context vector).
- Length vs vector (results/overnight/c0/fig_split_progress.png; window 5, seed 0 for the spectrum).
  - The part along the optimal vector rises on one curve against nudging that includes negative hits, then
    flattens near 0.85-0.95 for every degree.
  - The part pointing elsewhere is 0.3-0.7 of the optimal length after epoch 1 and still 0.24-0.37 at epoch 20.
    For hubs it shrinks on a track shared across degrees against epochs, not against nudging.
  - Optimum's 100 directions (singular values 28298 down to 261). Share of each band the trained left space
    captures, at bands 1-10 | 11-30 | 31-60 | 61-100:
    - E5 at epoch 5: 0.93 | 0.79 | 0.68 | 0.61.
    - E20 at epoch 20: 0.97 | 0.91 | 0.84 | 0.78.
  - Trained strength / optimal, same bands:
    - E5 at epoch 5: 0.87 | 0.69 | 0.59 | 0.55.
    - E20 at epoch 20: 0.98 | 0.91 | 0.83 | 0.80.
  - Strong directions are learned first and weak ones last, on a clock shared by the whole embedding.
  - The three solver starts agree on per-node direction to 0.995-0.998, so this shortfall is not an ill-posed optimum.
- Nudging budget (window 5, E20; nudging includes negative hits and step size).
  - Nudging needed to put 0.8 of the optimal length along the right direction: log 5.31 (degree 1), 5.26 (2),
    5.35 (4), 5.48 (7), 5.67 (13), 5.85 (23), 6.04 (42). That is about the same budget, rising 2x by degree 42.
  - Bins of degree 74 and up are past 0.8 by epoch 1, with log nudging 6.2-9.0 (degree 2292 has about 40x
    degree 1's budget). Yet all of them sit at 0.81-0.85 along: a shared cap, not their own budget.
  - Hubs' along part against three clocks (worst / median gap across bins and epoch counts): own nudging
    0.111/0.059, epochs 0.069/0.027, summed step size 0.082/0.043.
  - Hubs' sideways part differs between runs both at equal current step size and at equal epoch, so it looks
    like jitter set by the current step plus weak directions not yet learned (not separated).
- Window 10, same diagnostics (results/overnight/c0/*_w10.png).
  - Budget to 0.8 along: log 5.54 (degree 1) rising to 6.69 (degree 42), a 3x rise (2x at window 5).
  - Bins of degree 74-713 are past 0.8 by epoch 1. Degrees 1342 and 2292 start below it (0.78-0.79) and get
    there only at epochs 1.1 and 2.1.
  - Hubs' along part (worst/median gap): own nudging 0.176/0.087, epochs 0.082/0.040, summed step 0.100/0.060.
  - Hubs' sideways part falls steeply at the end of every run, as the step size goes to zero (to 0.33 / 0.26 /
    0.25 / 0.23 at E = 5 / 10 / 15 / 20). Degree-1 nodes' sideways part stays flat near 0.38-0.41.
- Coupling through partners (owner's direction; scripts/overnight/coupled.py on ash).
  - Nudging re-weighted per pair by the partner's current progress (J-weighted), negatives by the q-weighted
    global progress. Worst gap among degree <= 42 lines (length fraction): w5 0.067 -> 0.048, w7 0.067 -> 0.038,
    w10 0.077 -> 0.052, w3 0.116 -> 0.132. Little change for hubs.
  - Hubs' direction tracks their partners' direction over time: own vs partners' along part, worst gap across
    bins and epoch counts 0.052 (w5) / 0.060 (w10), median 0.019 / 0.023. On BlogCatalog, hubs' partners are
    close to the whole graph, so this is not separable from a global clock.
  - Within a degree bin: nodes whose partners point better point better themselves. Spearman +0.26 to +0.80 for
    degree <= 231 at epochs 1-10. Degree-1 nodes differ by 0.08-0.22 in along part between the best and worst
    thirds of partners.
  - Controlling for the share of a node's optimal vector in the 10 strongest directions (which also predicts
    progress, +0.1 to +0.7), the link drops but stays positive (e.g. degree 1: +0.74 -> +0.67 at epoch 1,
    +0.52 -> +0.31 at epoch 10). Correlational only: a node and its partners may share a region learned early.
  - Model trio can't separate it: hubs in neutral / disassort reach along ~1.0 by epoch 1. In assort they stay
    at 0.88-0.95, but assort's optimum has D = 0.18 (weight beyond Gensim's -6 cut-off), a confound.

## Specificity check on the model graphs (2026-12-04; exact optima, no training)

Rules written into `scripts/overnight/spec_models.py` before computing; thresholds copied from
`spec_check.py` (P1: within-degree Spearman(length, KL_q) >= 0.7 in every group of >= 30 nodes; P2:
|partial(length, log degree | KL_q)| <= 0.2). Two measures: balanced split, and the split-free centred score
norm. Results: `results/overnight/spec_models/spec_models.json`, figure `fig_spec_models.png`
(`scripts/overnight/figure_spec_models.py`).
- Random regular: KL spread 1.6%, length spread 2.0% (balanced) / 2.5% (centred). Flat, as expected.
- Block: P1 fails (0.54 / 0.62). The rule was ill-posed here: one degree, and KL is nearly constant within each
  block size (IQR 1.828-1.850), so within-size ranks are mostly noise. The between-size effect is rule 4 (passed).
- Neutral: P1 passes in both measures (every group 0.79-0.93). P2 fails: +0.37 (balanced), +0.39 (centred).
  The BlogCatalog leftover (+0.41) replicates on a controlled graph.
- Assort: P1 balanced fails narrowly (groups at degree 15 and 16: 0.67, 0.69; others 0.71-0.94); centred
  collapses at degrees 8-17 (about 0). Clipped optimum (D = 0.18) is a stated confound. P2 passes (+0.19 / -0.08).
- Disassort: P1 fails at degrees 8-17 (0.19-0.70), where KL varies little (IQR 0.13-0.16 nats). P2 passes
  (-0.08) in balanced, fails (-0.25) in centred. At degrees 4-8 its KL rises with degree and so does its length
  (3.92 to 4.21): length follows specificity against degree there.
- Trio pooled: balanced P1 fails at high degree (0.61-0.70), P2 passes (+0.11); centred P1 fails, turning
  negative above degree 10 (to -0.76), mainly because assort sits about 25% higher at every KL.
- At equal degree across wirings, the KL order matches the balanced-length order, but no single KL-to-length
  curve fits the three graphs: at equal KL lengths differ by up to about 0.4 (Fig. b).
Verdict: specificity sorts nodes within a graph (neutral cleanly; elsewhere where KL varies enough), but length
is not one function of KL: degree adds at equal KL (neutral, BlogCatalog), and the wiring shifts the curve.
