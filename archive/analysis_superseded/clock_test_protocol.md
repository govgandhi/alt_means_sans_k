# Clock-law test on BlogCatalog: protocol (written 2026-12-04, before any run)

Serves the training-part section of `analysis/paper_narrative.md` (hypothesis → test → "we understand the
training curve"). Folds in seven refinements agreed with the owner in a side session. Nothing in this file
has been run; it needs the owner's go-ahead.

## Hypothesis

A node's fraction of its optimal length reached, r_i = L_i / L*_i, depends on training only through its
clock c_i: r_i ≈ g(c_i). Basis (exact): node i's share of the expected loss is M_i f(u; p_i, V), so with the
context vectors fixed, frequency scales the speed of its centre vector and not its destination. Expected
limits, stated now: it applies only after the context vectors have formed (about epoch 0.5); a node's context
profile p_i (and so the window) can change the path, and therefore g.

## Quantities

- **L*_i**: balanced-split length at the exact optimum of Gensim's expected loss for that run's window (own
  optimum per window; 3 solver starts, accepted if degree-bin medians agree within 0.5%).
- **L_i**: balanced-split length of the trained vectors; per node, the median over 3 seeds.
- **r_i = L_i / L*_i**. Not assumed ≤ 1: overshoot (r > 1) is reported, and g is not assumed monotone.
- **m_{i,e}**: the number of training pairs that update node i's vector in epoch e, counted exactly from that
  epoch's realized walks (fresh walks change each epoch), with Gensim's shrinking window (about W + 1 pairs
  per occurrence, not 2W) and subsampling (1e-3, which cuts hubs) applied in expectation given the walks.
  No "degree × window" rule of thumb is used anywhere.
- **α_e**: the mean step size during epoch e under Gensim's linear decay from α0 to 0.0001 over that run's E
  epochs.
- **Clock c_i = Σ_e α_e m_{i,e}**, summed from epoch 0.5 (the first half epoch is excluded, when contexts are
  still forming; the half epoch is counted with half weight).

## Runs

- Graph: BlogCatalog; Gensim defaults except the window; fresh walks every epoch; 3 seeds.
- Main grid: windows 5, 10, 15 × epochs 5, 10, 20, 40; α0 = 0.025 and linear decay in every arm, so step
  size is not confounded across arms. Window 1 excluded (no unique optimum).
- **Small-step arm** (refinement 7; step size is not ruled out at window 5, PR #62 showed only that the
  falling branch survives small steps): window 5, α0 = 0.0025, E = 50, which matches the clock of the
  window-5, E = 5 run to within the decay schedule's shape; 3 seeds.
- Optima: windows 10 and 15 are new (window 5 exists).
- Per run: per-node summaries at 200 points, full vectors at the end; partial saves during the run.

## Figures

- **A (shape)**: one panel per window; length vs degree (median per degree bin, middle-half band) for E = 5,
  10, 20, 40, optimum dashed.
- **B (test)**: r against c for every degree bin of every run (3-seed medians), coloured by window, marker by
  E, small-step arm marked; inset: the same against degree.
- **C (prediction)**: trained length predicted as L*_i × g(c_i) for runs not used to estimate g, drawn
  against the actual curve.

## Pass rules (all on the 3-seed median, per degree bin with ≥ 10 nodes, from epoch 0.5)

Agreement measure: for two runs, interpolate each run's r against log c over the overlapping clock range;
the gap is the largest |Δr| over degree bins at equal clock.

1. **Strong clock law**: one g for all windows. Every pair of main-grid runs agrees within 0.05 in r at
   equal clock, and the small-step arm agrees with the window-5 runs within 0.05.
2. **Fallback, stated now (refinement 3)**: if (1) fails across windows but, within each window, all epoch
   counts and the small-step arm agree within 0.05, report a **window-specific g** (the window changes the
   path through the context profile) and say so.
3. **The clock law fails** if, within a single window, runs differing only in E (or in α0) disagree by more
   than 0.05 at equal clock: then schedule or step size matters beyond the clock.
4. **Prediction (refinement 5; extrapolation, not interpolation)**: estimate g on windows 5 and 10 only (all E);
   predict the window-15 runs. Pass if predicted r (equivalently predicted length / L*) is within 0.05 of the
   actual in every degree bin at every E. Second prediction: with g from BlogCatalog, predict the factorial
   graph F at window 5 (its optimum exists; its Gensim runs are Stage 2) under the same rule. If (2) applies,
   the window prediction is replaced by the F prediction at matching window and stated as such.
5. Overshoot (r > 1) and any non-monotone g are reported in every case.

## Cost

Optima for windows 10 and 15 (3 starts each): about an hour on ash GPUs 0–3. Gensim: 36 main runs plus 3
small-step runs (E = 50 at window 5) — about 1.5–2.5 hours on this Mac's 10 cores (wider windows and the
50-epoch arm dominate).
