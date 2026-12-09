# Findings for GG_draft, as one question chain (compiled 2026-11-20)

> **Status 2026-12-05.** Kept because PLAN.md cites it; the newer master ledger is
> `analysis/evidence_inventory.md`. Correction: the Fig. 1(d) optimum is 1.304 (defaults),
> 1.259 (Murray et al.), 1.275 (Schakel & Wilson) with Gensim's tables and sigmoid read-out
> (`scripts/step0/optimum_ba.py`); the 1.31/1.27/1.28 and 1.313 below used an exact sigmoid.

Every item gives its statement type (EXACT = derived, no training; TESTED = rule written
before running, with the verdict; POST HOC / EXPLORATION = seen after the data, not a test;
GAP = stated, unexplained) and its source file.

The draft (`paper/current/main.tex`) currently reaches Q1. The questions follow
from it in order.

---

## Q1. Where the objective holds no degree, does a norm–degree curve still appear? (in the draft)

- EXACT. On the expected BA graph the optimum is rank one with identical rows. The
  balanced norm is 1.31 (Gensim defaults), 1.27 (PNAS) and 1.28 (Schakel & Wilson).
  Source: draft lines 77–79, Fig. 1(d); `results/step0/theory_ba.json`.
- TESTED (Fig. 1(d)). Every trained curve lies above its optimum at every degree.
- TESTED, extra detail. Halving α (0.025 → 0.0125, N = 10^4, 5 seeds):
  - The plateau over degrees 20–30 falls from 1.844 ± 0.004 to 1.378 ± 0.002, against an
    optimum of 1.313. The excess² ratio is 0.104; the prediction was 0.60–0.82, so the
    SGD-equilibrium model FAILED.
  - At α/2, degree-5 nodes sit at the optimum (1.32). At the default α they sit above it
    (1.60).
  - So the curve is an excess *above* the optimum, not rare nodes falling short of it.

  Source: `results/ba_mechanism/alpha_plateau.json`; `ba_turnover_theory.md` §Plateau.

→ This raises Q2: the trained vector is the optimum plus something. What is that
something?

## Q2. Is the trained vector the optimum plus a remainder, and what is the remainder? (BA)

**Gauge.** Norms are compared in the balanced gauge: QR of U and V, then the SVD of the
core. Raw norms can carry components that no score uses. Source: draft line 79;
`analysis/factor_balance.md`.

**2a. The part along the optimum is the optimum.**
- TESTED, PASS. Seed 0, α = 0.025 and 0.0125: bin medians are 1.307–1.311 and 1.304–1.308,
  against n0 = 1.313, flat in degree. Source: `flat_directions.json` (It. 1).
- TESTED, PASS. 5 seeds: 1.3056–1.3112. Source: `flat_directions_5seeds.json` (It. 8).
- TESTED, PASS. With the direction defined from theory rather than from the trained
  matrix (6 runs):
  - medians 1.2962–1.3109, all within 1.3% of 1.3131;
  - angle to the trained leading direction 1.6–1.9° (α = 0.025) and 6.4° (α = 0.0125).

  Source: `theory_direction_split.json`.
- Caveat (Step 0a). The theory-direction estimator reads low when the free directions are
  still small: 1.20 at n = 2,000, α = 0.0125. There, the leading singular direction is the
  right estimator.

**2b. The remainder needs the corpus to repeat.**
- TESTED, PASS. (W, E) = (50, 1) has the same tokens and the same α schedule as (10, 5),
  but no repetition.
  - Remainder o² falls to 0.15–0.25× in every bin with k ≥ 10.
  - The parallel part changes by < 0.5% (5 seeds).

  Source: `flat_repeat_test.json` (It. 2).
- POST HOC. The no-repetition residual is not zero and has a shape: o² ≈ 0.33 → 0.39
  (k = 27) → 0.23 (k = 150).
- TESTED, INCONCLUSIVE (It. 2b, 2026-11-20). Comparing (250, 1) with (50, 1), the ratio by
  bin is 0.98 at k ≈ 11, 0.64 at 20, 0.51 at 36 and 0.41 at 153.
  - The part that shrinks with more data sits at higher degree.
  - The low-degree part does not shrink.
  - The comparison is not update-matched.

  Source: `floor_test.json`.
- TESTED, PASS (toy faithfulness F4). In the exact finite-corpus loss under full-batch
  flow, which has no SGD sampling noise, a fresh corpus each epoch gives 0.19–0.29× the
  repeated-corpus o². So the repetition effect is a property of the loss on a finite
  corpus, not of Gensim's sampling. Source: `toy_faithfulness.json`.
- TESTED, INCONCLUSIVE (It. 3). The remainder scores' correlation with the corpus count
  residual is 0.127 for (10, 5) against 0.071 for (50, 1). That is 1.8×; the rule required
  2×.
- **Precise wording supported:** "most of the remainder at degree ≥ 10 exists only
  because the finite corpus is repeated". Not supported: "all of the remainder is
  memorized corpus noise" (It. 2b).

**2c. Timing.**
- EXPLORATION (side-session tracking, N = 10^4, 6 runs). The structural part reaches n0
  at all degrees within the first 2–10% of training. After that, only the remainder
  changes. Source: `results/ba_mechanism/side_tracking/`.

→ This raises Q3: BA is a null case, because its structure is a constant. Does the split
hold when the optimum has structure?

## Q3. Does the split hold when the optimum has structure? (expected DCSBM)

**3a. Exact theory** (`analysis/structure_noise_split.md`; `scripts/split/dcsbm.py`).
- Setup: N = 10^4, K = 3, μ = 0.2, Pareto θ (pdf ∝ θ⁻³), W = 10, L = 80, stationary starts,
  Gensim defaults with sample = 0.
- EXACT. The walk factorizes as (P^r)_ij = (T^r)_ab θ_j/κ_b. In x*, θ_i cancels exactly,
  so X* = Z·R has rank ≤ K, and each block has one center vector.
  - n_a = 1.670 / 1.692 / 1.680;
  - block cosines 0.531 / 0.527 / 0.535.
- Why sample = 0: subsampling deletes tokens before the window is applied, which mixes
  lags and breaks the closed form.
- TESTED, PASS. Corpus block-pair shares match the formula, largest difference 0.0003
  (`dcsbm_check.json`).
- EXACT check of the rank-d solver. Full-batch L-BFGS on the exact loss reproduces n_a
  within 0.02% (weighted RMS 4.8e-5). Source: `archive/s1_hyperbolic/results/validate_dcsbm_solve.json`.

**3b. Theory-defined split** (5 seeds; `dcsbm_eval.json`; theory saved 15:03:47, before
any corpus).
- P1 PASS: structural bin medians are 1.664–1.672 / 1.686–1.692 / 1.674–1.680.
- P2 PASS: trained cosines are 0.528 / 0.526 / 0.534.
- P3 PASS:
  - Spearman(structural, degree) = 0.021 / 0.014 / 0.009;
  - Spearman(remainder, degree) = 0.81 / 0.78 / 0.80.

**3c. Degree goes exactly where the theory puts it** (negative-sampling exponent test;
`analysis/dcsbm_exponent_protocol.md`, `results/split/exponent/eval.json`).
- TESTED, PASS, R1: centers at e = 0.75 and e = 1 each sit 0.2% under their own n_a, and
  ≈ 2% from the other exponent's value.
- TESTED, PASS, R2: the context-norm slope against log θ is
  - −0.1425 / −0.1457 / −0.1448 at e = 0.75, against theory −0.1425 / −0.1463 / −0.1443;
  - +0.0011 / +0.0017 / +0.0007 at e = 1, against theory ≈ 0.
- GAP: the remainder rises then falls with degree at e = 1 too, where the theory has no
  degree anywhere.
- This directly supports draft lines 139–141 ("degree reappears only on the context
  side").

**3d. Is the split an artifact of defining structure by the theory?** (Stage 1 Step 1;
`split_check*.json`)
- The test: structure defined without theory, as what independent runs reproduce
  (cross-run Gram), checked against a planted known answer.
- First estimator (square root of the cross-run Gram): FAILED its own planted
  calibration, reading 14.3% outside against a planted 8.3%. Its real-data results were
  not interpreted.
- Revised estimator (Gram domain; rules written after that failure, before computing):
  ALL PASS.
  - plant recovered at 1.001–1.002;
  - reproducible/theory = 0.986–0.989, flat in degree;
  - cosines within 0.0025;
  - Spearman(run-specific part, degree) = 0.68–0.71.
- POST HOC check at the remainder's own scale: the reproducible share of the off-theory
  Gram is 0.083%. A planted extra 5% is recovered at 1.005×.
- Supported wording: on this graph, "structure" defined by reproducibility across runs
  equals the theory's structure, and the remainder contains no reproducible signal down to
  ≈ 0.1% of its size.

**3e. Across five graphs whose optimum contains no degree** (Stage 1 figure;
`results/split/graphs/eval.json`, `stage1_figure.png`; 3 seeds).
- The graphs:
  - G1: expected BA;
  - G2: DCSBM, K = 3;
  - G3: K = 10, heterogeneous;
  - G4: disassortative;
  - G5: heavier θ tail.
- Gate PASS: the predicted structural norms span 72% (1.314–2.257) over 20 blocks.
- R1 (level within ±2%, flat): 17/20 blocks PASS (0.993–1.011).
  - **FAIL: G3 blocks 0–2**, the three smallest and sparsest communities (234–396 nodes).
    Block 0 sits at 0.69 of theory; blocks 1–2 rise with degree.
  - GAP, unexplained.
- R2 (|Spearman(structure, degree)| < 0.1):
  - FAIL in G1 (0.119, with medians 0.995–0.997 of theory);
  - FAIL in G3 blocks 1–2 (0.75, 0.72).
- R3 (Spearman(remainder, degree) > 0.5): FAIL in G5 (0.42, −0.08, 0.34). There the
  remainder rises then falls, so the monotone rule was mis-set.
- R4 (agreement between runs):
  - remainder ≤ 0.02: PASS except G3 at low degree (0.03–0.04), where the failing blocks
    are;
  - planted control detected everywhere (0.10–0.14);
  - structural ≥ 0.95: FAIL in G1 (0.93), G4 (0.91) and G3 at low degree. The rule
    measures how much the theory row varies, not whether the structure is shared; it was
    badly set.

→ This raises Q4. On a sampled graph the target itself contains degree (draft line 84).
Does the split survive there?

## Q4. Does the split survive where the objective contains degree? (NOT DONE)

- Candidates for an *expected* graph with degree in the optimum:
  - **Uniform walk starts:** gate FAILED (`dcsbm_uni_gate.json`). The predicted
    structural spread is 2.4% at L = 5 and 0.003% at L = 80, against the ≥ 10% required.
  - **Soft configuration model:** protocol written (`structure_noise_split.md`, Step 2
    gate). Script `scripts/split/soft_config_gate.py` exists, but no result is logged.
  - **S1 (hyperbolic):** exact X* computed, nothing trained (`archive/s1_hyperbolic/results/theory.json; archived 2026-12-05`).
    - X* is far from low rank: singular values 10,538 / 4,143 / 331 / 148 / 66 at
      ranks 1 / 5 / 50 / 100 / 200.
    - The rank-d L-BFGS solve did not converge: grad_inf 99 and 65 after 2,200 and 3,200
      iterations, weighted RMS 0.45 from X*, and the center norm differs by 2% between
      the two inits.
    - Not usable as a prediction yet.
- Real graph (BlogCatalog) and text (hep-th): not started. Draft TODO at line 86.

## Q5. Where does the remainder's degree dependence come from? (partly answered)

**Tested and passing** (toy n = 2,000 unless stated):
- Exact onset of the remainder, U⊥ = P cosh(Sτ)PᵀU0, V⊥ = Q sinh(Sτ)PᵀU0.
  - Node-by-node Spearman 0.98–0.99, amplitude 0.90–0.96, up to τ ≈ 0.022 (o² ≈ 0.003).
  - Formally FAILED its written rule (78.7% of snapshots against 80%), because the window
    included the onset of saturation.

  Source: `step1_linear_o2_sv.json`.
- The noise spectrum follows from the degree sequence alone (EXACT derivation, checked on
  the corpus): v_ij = σ(−a_j)²·4.4·tok_i·π_j.
  - s_100: 96.3 corpus vs 97.7 surrogate;
  - IPR of the top 10 modes: 0.099 vs 0.102;
  - loading slopes: 1.747 vs 1.755.

  Source: `noise_spectrum_surrogate.json`.
- Node ordering on fresh corpora and settings: Spearman 0.92–0.95. Sources:
  `noncircular_test.json`, `weighted_eval.json`, `combined_eval.json`.
- Plateau level set by αE: (0.0125, E = 10) restores the (0.025, E = 5) plateau, with
  excess² ratio 1.13. TESTED, PASS for the plateau only. Source: `lr_vs_epochs.json`
  (It. 5, N = 10^4).

**Exploration only (not tests):**
- The spectral filter collapses on s_k·τ (`spectral_filter.png`).
- Hub turnaround at τ* ≈ 0.055 ± 10% across 6 runs; hub peak height ≈ α^−0.64
  (`cap_limit_checks.json`).
- N-dependence: a hump above a common plateau, aligned on k/N only weakly, with one size
  disagreeing (`hump_ci.json`, `absolute_norms.json`).

**Failed** (each with a rule written first):
- an SGD-equilibrium / OU class;
- independent scores plus a rank cap (2/48 conditions);
- a separable form G(αE)·k^β (4/9 bands);
- a shared sigmoid in per-node time;
- the fully memorized S_i (wrong sign, Spearman −0.78);
- logistic filter saturation (rule A);
- a hard capacity cap;
- a curvature-weighted ceiling;
- a uniform ceiling;
- a pure step-size cap (L1, L2);
- the curve-level prediction at α = 0.025, E = 7.

The last one FAILED on peak (predicted k ≈ 23, observed k ≈ 8), slope (−0.84 vs −0.32)
and level (2–75× low). Source: `curve_prediction_test.json`.

**GAP (the closing assessment, `ba_turnover_theory.md`).** The curve is not predicted.
The observed shapes are:
- pure rise;
- rise then fall;
- pure fall;
- N-dependence;
- hubs non-monotone in time;
- at equal αE, step size lowering the hub peak.

The current theory cannot produce the last two. In the toy, the hub cap is absent (toy
2.14 vs Gensim 1.81 at k ≈ 33), so the cap needs something the full-batch flow lacks.
Discrete steps are a candidate, untested.

## Discussion items

**Prior art** (memory `prior-art-norm-frequency`; papers checked 2026-11-14):
- **Oyama et al. 2023:**
  - Sec. 5.2 tests norm² against KL on BERT, RoBERTa, GPT-2 and Llama 2. That is not a
    test of an inverted U.
  - Sec. 6 corrects KL for finite-corpus error with a shuffled baseline. That is the
    closest prior art to our remainder.
  - Appendix G was read only as a summary; verify it before citing.
- **Kim–Kojaku–Ahn (Sci. Adv.):** read partially. The appendix argues alignment
  monotonicity for cosine; no norm–degree derivation was found.
- **Karkada et al., arXiv:2502.09863:** closed-form learning dynamics of the structural
  part (quartic approximation, tied weights, population flow). It does not cover
  finite-corpus noise. The venue is unverified.
- **Residual2Vec (Kojaku et al. 2021):** "degree biases walk embeddings" is their premise,
  so our claim is the exact split, not that observation.

**Answers to draft hypotheses** (lines 97–101):
- **0, deviation without degree information:** yes (Q1, Q2).
- **0.5, transformers:** not tested by us. Oyama Sec. 5.2 is related but not the same
  question.
- **1, skip-gram or Gensim?** The finite-corpus remainder appears in the exact loss under
  full-batch flow (F4), so it is not specific to Gensim. The hub cap appears only in
  Gensim.
- **2, what training does on the way:** the structure forms first (2–10% of training),
  then the remainder grows (Q2c).
- **3, how X splits into W and C:** the balanced gauge; degree goes into the contexts at
  e ≠ 1 (Q3c).

---

## Draft text the evidence contradicts or sharpens

- **Lines 198 and 213 ("training stopped prematurely"; "B to C is training stopping
  early").** Contradicted. Trained norms lie *above* the optimum at every degree (Fig.
  1(d)), and the structural part is reached in the first 2–10% of training. The gap is
  excess, not shortfall.
- **Line 82 ("produced by training, not by the objective").** Sharpen to: produced in the
  directions the optimum leaves free. Most of it at k ≥ 10 exists only because the finite
  corpus repeats (Q2b).
- **Line 167 (isolating exposure and context).** This is the old thesis; nothing above
  tests it.
- **Lines 139–141 (degree only on the context side at e ≠ 1).** Now TESTED, PASS (Q3c).
- **Line 86 TODO (sampled graphs).** Still open (Q4).

---

## Everything done since the draft that is not in it (chronological)

- **2026-11-14:**
  - Sadamori's feedback evaluated, with a literature check (Oyama, Kim–Kojaku–Ahn).
  - Literature review `reports/Latent properties in embedding geometry.md`.
  - First BA theories: the fixed-V bowl (FAIL); the joint U and V noise fit (data scaling
    PASS ×1.15, dimension scaling FAIL ×1.52); mean-field independent scores (FAIL 2/48).
  - Peak-law toy (FAIL).
  - N = 10^5 pilot (FAIL; the hub peak sits at ≈ 350–400).
  - T1 (rise matches across N; no separate hub peak) and T2 (weak PASS).
  - Absolute norms: the divisor changes with N.
  - Plateau-plus-hump hypothesis (real; k/N alignment not fixed).
  - α-halving (the SGD-equilibrium model FAILED). The OU model was not computed, because
    the data already excluded its class.
- **2026-11-15 (overnight and day):**
  - Iterations 1–9 on N = 10^4 BA (verdicts in Q2 and Q5). It. 7 was superseded because
    its scalings were guesses.
  - Full-batch toy built (`toy_sgns.py`); faithfulness F1–F4 PASS.
  - Step 1 exact onset; spectral filter; capacity, weighted and uniform ceilings (all
    FAIL); noise spectrum from the degree sequence (match).
  - Side-session Gensim tracking; step-size cap limit checks; turnaround postdiction
    (d = 100). The d = 50 and d = 200 predictions are untested.
  - Curve-level prediction test FAILED; closing assessment written.
  - The owner redirected to the split figure. DCSBM exact theory, P1–P3 PASS; figure
    redrawn.
  - Negative-sampling exponent test, R1 and R2 PASS.
- **2026-11-16:** S1 (hyperbolic) exact theory; rank-d solver validated on the DCSBM;
  S1's rank-d solve not converged.
- **2026-11-20:**
  - Stage 1 Step 1 (data-driven split): the first estimator failed calibration; the Gram
    estimator passed.
  - Uniform-start gate FAILED. Soft-configuration gate written, no result logged.
  - Five-graph Stage 1 figure (Q3e).
  - It. 2b floor test, INCONCLUSIVE.
- **Process:**
  - ember (GPU server) access was denied by the session permission classifier, so all
    N = 10^4 work ran locally.
  - A stray `ln -sf` deleted the seed-0 vector file; it was regenerated identically.
  - Two rules were mis-set and recorded as such: Stage 1 R3 for G5, and R4 structural.
  - Several post hoc checks are labeled as such in the logs.
- Now committed (as of 2026-12-05): `analysis/{structure_noise_split,ba_turnover_theory,dcsbm_exponent_protocol}.md`,
  `scripts/{split,ba_mechanism}/`; the mechanism protocol is archived in `archive/analysis_superseded/`.
