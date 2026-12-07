# Evidence inventory (2026-12-03)

> **Master evidence ledger** (see `analysis/INDEX.md`). Fig. 1(d) optimum corrected 2026-12-05:
> 1.304 / 1.259 / 1.275 (`results/step0/optimum_ba.json`).

Every piece of evidence we have, grouped by what it is about, for framing the narrative. Each item: what it
shows, how strong it is, where it lives, and what would extend it.

**Strength.** *Exact*: from the loss or computed without training. *Solid*: measured, several seeds, no
competing reading. *Rule-first*: pass/fail rule written before running, but on data we had already looked at.
*Exploratory*: no rule. *Gap*: unexplained. *Failed*: a rule we wrote failed (kept, because a failed test is
evidence too).

Lengths are in the balanced split unless stated (E26 shows it ranks nodes like Gensim's raw norms).
Default setting: Gensim defaults (d = 100, window 5 shrinking, exponent 0.75, subsampling 1e-3, 5 negatives),
10 walks × 80 steps per node. Detailed numbers and file names: `findings_for_draft.md`,
`blogcatalog_split_findings.md`, `training_part_findings.md`, `evidence_design.md`.

---

## A. The curve exists and moves with training

| # | Evidence | Strength | Where | Extend |
|---|---|---|---|---|
| E1 | Norm rises then falls with frequency in organization vectors (published), hep-th words and BlogCatalog; on the same data, different settings move or remove the peak | Solid | Fig. 1a–c; `scripts/step0/` | Quotes for each prior reading (to do) |
| E2 | Prior work: Zhang, Lu & Shai 2018 (BlogCatalog: high-degree norms plateau, low-degree ones overtake after ~10 iterations); Oyama et al. App. G (rare words short at 10 epochs, not at 100); Murray et al. SI S16 (rising branch from update counts) | Literature | `norm_prior_work.md`; memory note | Cite and position |

## B. Training alone can draw the curve (expected BA graph)

| # | Evidence | Strength | Where | Extend |
|---|---|---|---|---|
| E3 | Expected BA (N = 10⁴, m = 5): every node has the same optimal vector under each setting: length 1.304 (defaults), 1.259 (Murray et al.), 1.275 (Schakel & Wilson) | Exact | Fig. 1d; `optimum_ba.json` (was 1.313 with an exact sigmoid, `theory_ba.json`) | — |
| E4 | Trained norms on the same graph vary with degree, differently per setting (defaults rise then fall, Schakel & Wilson's settings fall, Murray et al.'s rise) | Solid | Fig. 1d | — |
| E5 | The part of each trained vector along the optimal direction equals the optimum at every degree (1.306–1.311 vs 1.313, 5 seeds; corrected optimum 1.304, so re-check the rule against it); all degree dependence sits in the rest, above the optimum | Rule-first, pass | `flat_directions*.json` | — |
| E6 | Most of that rest needs a reused corpus: fresh walks cut it to 0.15–0.25× (degree ≥ 10); exact full-batch training on fresh corpora: 0.19–0.29× | Rule-first, pass | `flat_repeat_test.json`, `toy_faithfulness.json` | — |
| E7 | A low-degree part of the rest does not shrink with more data | Gap | `floor_test.json` | — |
| E8 | The optimal part is complete within 2–10% of training | Exploratory | `side_tracking/` | Rerun as a test |
| — | Open on expected BA: training converges to the computed optimum; a split that uses no theory; "the rest is noise, not signal" (fresh-corpus loss) | Need | PLAN 2.4 | Each a short run |

## C. Structure in the optimum (expected block models)

| # | Evidence | Strength | Where | Extend |
|---|---|---|---|---|
| E9 | Optimum puts community in direction; degree cancels at exponent 1, enters only context vectors otherwise, at the predicted rate | Exact | `structure_noise_split.md`; `paper/current/main.tex` | — |
| E10 | Training reproduces each community's length and angles in 17 of 20 communities across five graphs; three small sparse ones fail | Solid / gap | `dcsbm_eval.json` | — |

## D. The exact optimum on a real graph (BlogCatalog)

| # | Evidence | Strength | Where | Extend |
|---|---|---|---|---|
| E11 | Exact minimum of Gensim's expected loss at defaults and S&W settings: 5 starts agree (bin medians within 0.27% and 0.55%) | Exact | `blogcatalog_split_findings.md` | — |
| E12 | The loss formula reproduces Gensim's own loss counter to 1e-4 (residual traced to the shrinking window); no trained run reaches a lower loss | Exact | same | — |
| E13 | Gensim's average update vanishes at the optimum (measured; 0.7% of its size at a trained point) | Rule-first, pass | `t1.json` | — |
| E14 | At defaults the optimal length falls monotonically with degree (3.64 at degree 1 to 2.44 at the top); the fall holds for every split with exponent ≥ 0.25 | Exact | `fig_split.pdf`, `gauge_sweep.json` | — |
| E15 | Window 1 (Murray et al.'s setting) has no unique optimum: 99.25% of pairs never co-occur, scores run to −∞, starts disagree by up to 16% per node | Exact | `blogcatalog_split_findings.md` | Out of scope |

## E. How trained runs depart from the optimum (BlogCatalog)

| # | Evidence | Strength | Where | Extend |
|---|---|---|---|---|
| E16 | Defaults, 5 epochs: trained lengths match the optimum above degree ~15 and fall short below (0.66 at degree 1); fresh walks the same | Solid (5 seeds) | `fig_split.pdf` | — |
| E17 | S&W settings: reused corpus overshoots at low degree (+30%); fresh walks within 0.08 | Solid | same | — |
| E18 | S&W: hubs end 0.08 below the optimum, cause unknown | Gap | same | — |
| E19 | Reproduces published Fig. 1(c) within 0.01–0.02 per bin (except degree 1, explained by walk starts) | Solid | same | — |

## F. What the training part is (BlogCatalog, defaults)

| # | Evidence | Strength | Where | Extend |
|---|---|---|---|---|
| E20 | Noise-free training (exact average update, same start and schedule) ends *further* short at low degree (0.59 vs 0.66) and overshoots hubs (1.24 vs 1.03), at lower loss (0.18% vs 0.53% above optimum); converged in sub-steps (< 0.0002) | Rule-first (neither outcome passed) | `smooth/report.json`, smooth-walk page | Repeat on F (planned) |
| E21 | Caveat: the average-update formula matches Gensim's measured update only to cosine 0.97 at a trained point | Gap | `t1.json` | — |
| E22 | At equal update count, defaults and S&W runs agree within 0.056; at equal degree they differ by 0.32 (overlap only for counts ≥ 32) | Rule-first, fail (by 0.006) | `clock_check.json` | — |
| E23 | Within one run, nodes at equal update count differ by up to 0.34 (rare nodes late are further along than hubs early) | Rule-first, fail | `clock_within_run.json` | Explained by E28 |
| E24 | Hubs sit at their best response to the current context vectors (distance 0.01–0.04); rare nodes are far from theirs (0.73 at epoch 2.5) | Rule-first | `cond_opt.npz` | — |
| E25 | Freezing the context vectors from epoch 0.5 and moving only centre vectors reproduces epoch 2.5 within 0.02 for every degree below 32; freezing earlier fails | Rule-first, pass | `centre_relax_frozen_*.npz` | — |
| E26 | Each node's own problem has curvature roughly ∝ degree: smallest eigenvalue 0.24 at degree 1 to ~500 at the top (five orders of magnitude in total) | Exact computation | `row_linear_e0.5.npz` | Derivation |
| E27 | Failed descriptions: linear relaxation at the optimum (errors to 0.07 / 0.24); weak modes learned last (predicts flat 0.73); optimal contexts from the start (mid degrees too fast); per-node linear closed form (rare too slow) | Failed | `hypotheses.png`, `training_part_findings.md` §3 | — |
| E28 | Exact: node i's part of the loss is M_i × f(u; p_i, V) (pair count × a function of its context profile), so its target ignores its own frequency and frequency sets its speed, while the context vectors are fixed | Exact | `training_part_findings.md` §5 | Clock-collapse test after epoch 0.5 (data exist) |
| E29 | The part of each vector pointing away from the optimum forms in the first 0.1 epoch and decays very slowly (5 epochs: 0.36–0.46 Gensim, 0.32–0.66 noise-free) | Exploratory | `guts.png` | — |

## G. More training (BlogCatalog, defaults, fresh walks, 30 epochs, one seed)

| # | Evidence | Strength | Where | Extend |
|---|---|---|---|---|
| E30 | Degree 1 reaches 0.80, 0.91, 0.96, 0.97 of its optimal length at epochs 5, 10, 20, 30; every degree within ~0.03 at 30; degrees 2–10 overshoot 2–3% around epochs 10–15 | Exploratory | 30-epoch page; `long_E30_summary.json` | Standard grid 5/10/20/40 × 3 seeds (Stage 2) |
| E31 | Noise-free version: degree 1 at 0.91 at epoch 30 with loss only 0.013% above the optimum | Exploratory | `walk_E30_K4000.npz` | — |
| E32 | Vectors at epoch 30: part along the optimum 0.91–0.97, part elsewhere 0.24–0.34 (from 0.88 / 0.52 at epoch 5) | Exploratory | `trajectory_E30.npz` | Stage 2 on all graphs |
| E33 | Degree's extra effect on trained length at fixed specificity decays during training (+0.84 → +0.39) to the optimum's own value (+0.41) | Exploratory | computed from `trajectory_E30.npz` | Stage 2 (T3) |

## H. What the optimum reads (specificity) and where frequency enters

| # | Evidence | Strength | Where | Extend |
|---|---|---|---|---|
| E34 | BlogCatalog: optimal length vs specificity rank 0.89 (vs degree −0.68); at fixed exact degree 0.67–0.92 (73 of 74 groups ≥ 0.7) | Rule-first, fail by one group | `spec_check.json`, `spec_check.png` | — |
| E35 | BlogCatalog: at equal specificity, degree still adds +0.41 (hubs longer by up to ~0.18) | Rule-first, fail | same | — |
| E36 | Exponent 1: degree's extra effect −0.08 (balanced split); exponent-1 optimum not yet accepted (5 starts, 0.86% vs 0.5%) | Rule-first, pass (provisional) | `d_exp1/spec_check.json`, `exp_test.png` | Tighter solver stop |
| E37 | Gauge-free: specificity predicts length at fixed degree in every measure (0.61–0.83); degree's extra effect does not survive (centred scores: +0.20 → −0.41 with exponent) | Rule-first, fail for the exponent claim | `gauge_free_check.json` | Choose a principled gauge-free length |
| E38 | Leaves on the same hub have identical contexts and identical optimal length | Exact | `spec_check.png` (a) | — |
| E39 | Factorial graph F: at fixed degree, small-community nodes have longer optimal vectors (4.12 vs 3.81; 3.66 vs 3.48), cells in exactly the order frozen from specificity before solving; holds at both exponents | Rule-first on new data, pass (balanced split) | `factorial/objective_scores.json`, `objective.png` | — |
| E40 | Same in centred score norms: fails (large-community nodes marginally longer) | Failed | same | Gauge decision |
| E41 | O2 ("community size moves length more than degree"): fails; specificity already said degree moves it more | Failed (wording) | same | — |
| E42 | Control C (no communities): length falls with degree (−0.94); F and C: length vs specificity 0.96–0.97, degree's extra effect −0.15 to 0.00 at both exponents | Rule-first on new data, pass | same | — |

## I. Training reads frequency (shortfall vs frequency and specificity)

| # | Evidence | Strength | Where | Extend |
|---|---|---|---|---|
| E43 | BlogCatalog, 5 epochs: at fixed specificity the shortfall follows degree (partial −0.79) | Rule-first, pass | `freq_channel.json` | F, C (Stage 2, T1) |
| E44 | At fixed degree, more specific nodes are slightly less short (−0.27; noise-free −0.44); both effects fade with training | Rule-first, fail | same | — |

## J. Measurement and method checks

| # | Evidence | Strength | Where |
|---|---|---|---|
| E45 | Balanced-split lengths rank nodes like Gensim's raw centre-vector norms (rank correlation 0.98–0.99; raw about 8% smaller), although Gensim's factors are not balanced | Exact computation | computed from `fresh_s0`, `normal_s0` |
| E46 | Smooth walk converged in sub-steps; Krylov/linear predictions converged; per-row Newton solves exact to 1e-15 | Exact | respective scripts |
| E47 | PR #62 (window 1, small graphs): gradient flow plus Smith et al.'s step-size penalty reproduces SGD node by node; at window 5 a 20× smaller step at matched total leaves BlogCatalog's curve in place | Solid (window 1) / one seed (window 5) | `norm_theory_notes.md` |

---

## What is missing, and how hard each is

| Need | Why | Cost |
|---|---|---|
| Training runs on F and C (Stage 2: epochs 5/10/20/40, 3 seeds, fresh; reused at 40) | Moves sections F, G, I off a single graph | ~40 min on this Mac |
| BlogCatalog at the standard epoch grid, 3 seeds | Turns E30–E33 from exploratory into tested | inside Stage 2 |
| A principled gauge-free length | E37, E40 make every "length reads specificity" claim split-dependent | analysis only, existing optima |
| Clock-collapse test after epoch 0.5 | Direct test of E28 | analysis only, data exist |
| Accepted exponent-1 optimum | E36 is provisional | a few GPU-minutes with a tighter stop |
| Second real graph (PPI / Wikipedia) | Replication beyond BlogCatalog | download approval + ~1 GPU-hour + Stage-2-sized runs |
| Expected-BA open checks (convergence, theory-free split, rest-is-noise) | Section B completeness | short runs |
| A formula for the size of the training part | PLAN Sec. 4's goal | research (degree-class theory) |
| The direction leftover (E29, E32) and whether it matters downstream | Link prediction (PLAN 5.2) | link-prediction setup exists in another session |
