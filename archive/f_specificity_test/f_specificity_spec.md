# F test: does specificity change the shortfall at fixed degree? Spec (frozen 2026-12-05, before any run)

Approved by the owner in chat, 2026-12-05 ("ok do it"). Serves the stated gap in the GG_draft Results (why
low-degree nodes approach the optimum slowly) and PLAN 4.1. Background: `within_degree_protocol.md`.

## Design
- Graph F (`results/sampled_target/factorial/F/`): community size (small / large) crossed with degree class.
  At equal degree, small- and large-community nodes differ in specificity, with the same neighbour-degree
  distribution by construction.
- Optimum: the existing F optimum at Gensim defaults (3 solver starts, degree-bin medians agree within 0.14%;
  accepted under the 0.5% rule).
- Training: Gensim defaults, fresh walks every epoch, `scripts/overnight/train_run.py` unchanged; epochs 5 and 20
  (separate runs, Gensim's linear step decay over each); seeds 0–4. 10 runs, CPU on ash.

## Measure and estimate
- Per node: absolute shortfall a_i = optimal − trained balanced norm at the end of the run, averaged over the
  5 seeds.
- Nodes: F's low-degree class, exact degrees d with ≥ 10 nodes in each community size (expected d = 1–9).
- Per degree: Δ_d = mean a (small communities) − mean a (large communities), with its standard error from
  the node-to-node spread.
- Pooled: inverse-variance weighted mean of Δ_d over degrees, with a 95% confidence interval.
- Primary: 5 epochs. Secondary: 20 epochs, same estimate.

## Prediction (from BlogCatalog, `within_degree_protocol.md`)
Δ < 0: at equal degree, more specific (small-community) nodes are less short.

## Reading the result (primary, 5 epochs)
- Interval entirely below 0: prediction confirmed; specificity reduces the shortfall at fixed degree, size Δ.
- Interval entirely above 0: opposite of the prediction; specificity increases the shortfall, size Δ.
- Interval inside (−0.02, 0.02): at fixed degree, specificity changes the shortfall by less than 0.02
  (about 1% of the optimal norm); training does not read specificity at this resolution.
- Power (from BlogCatalog's spread of a at degrees 1–11, node SD 0.07–0.20 at 5 epochs): expected half-width
  of the pooled interval about 0.01, so one of the three readings is the expected outcome.

## Outputs
`scripts/factorial/f_specificity.py` → `results/sampled_target/factorial/F/specificity_test.json`.

## Results (2026-12-06; specificity_test.json, specificity_test.png)

- **Prediction refuted.** 5 epochs: pooled Δ = +0.114, 95% interval [+0.110, +0.118]. At equal degree,
  small-community (more specific) nodes are *more* short, by 0.15–0.20 at degrees 2–4; no difference at
  degree 1 (both about 0.9 short) and at degree 9.
- 20 epochs: Δ = +0.009 [+0.007, +0.011]. Above 0, so the frozen reading is "specificity increases the
  shortfall"; the interval also lies inside ±0.02. The difference remains at degrees 1–3 (+0.12, +0.05, +0.02)
  and is gone from degree 4 up.
- Observed, not tested: from degree ~4 (5 epochs, large communities) and degree ~3 (20 epochs, both), trained
  norms sit 0.03–0.05 *above* the optimum (negative shortfall).
