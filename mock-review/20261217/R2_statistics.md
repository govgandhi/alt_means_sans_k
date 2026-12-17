# Referee report (Reviewer 2: statistics and empirical methods)

**Manuscript:** "Using networks to explain why embedding norms rise and fall with frequency" (PRE, Network Science for Understanding AI). Worktree sha `85cb58c`, `paper/current/main.tex` (main.pdf pp. 1–8) and `supp.tex` (supp.pdf pp. 1–3).
**Date:** 2026-12-17. Submission deadline 2026-12-31 (14 days).
**Scope of this report:** soundness of the numbers, uncertainty, rule-first status, identifiability, and generalization. Missing sections and polish are out of scope.
**Check scripts** (all read-only against the worktree; run with `uv run --no-project --with numpy,scipy python -I <script>`), in `<scratch>/round/r2/`:
`trace_numbers.py`, `repro_ba.py`, `ba_weighted_excess.py`, `linkpred_stats.py`, `lp_composition.py` (takes the BlogCatalog `.mat` path from the main checkout), `binning_robustness.py`, `token_predictor.py`, `gauge_demo.py`, `minc.py`.

---

## Summary

The paper computes the minimizer of the expected Gensim SGNS loss at finite walks, Gensim's sampling rules and rank *d*. It then defines the *remainder* as trained balanced norm minus optimal balanced norm. It makes four empirical claims:

1. On the expected BA graph the optimum is flat, yet trained norms vary with degree (Fig. 1(c)), mostly through corpus reuse (Fig. 2(a)).
2. On BlogCatalog the falling branch is the optimum and the rising branch is unfinished training, which closes with epochs (Fig. 2(b)).
3. Across six networks the remainder "ranges from the whole rising branch to nothing" (Fig. 2(c)).
4. Swapping trained vectors for the optimum "barely changes" link prediction (Fig. 3).

The exact computation and its loss-level check hold up. The numbers mostly trace: I reproduced 20 of the 24 numbers I checked from committed files (table below). Five problems remain:

- The decomposition is an accounting identity. Calling its residual "added by training" is not identified.
- One pre-written rule that failed is reported as passed (t1 R1). Several frozen rules that failed are omitted.
- The cross-network claims rest on single seeds, undefined thresholds and one unaccepted optimum.
- The link-prediction "null" is contradicted by the authors' own pre-written reading rule. As designed, the test also barely samples the nodes where norms differ.

---

## Strengths

1. **The expected loss is checked against Gensim with a rule fixed in advance.** Agreement is within 0.0035% and |z| ≤ 1.64 at two settings (`results/sampled_target/{stage0,defaults}/loss_check.json`; App. A3, l.448–451). The table-sigmoid read-out (App. A1) is a real, checkable contribution.
2. **The expected-BA null is exact and reproduces.** The optimal norms are 1.3041 / 1.2591 / 1.2751, with a seed range ≤ 0.00125 (`results/step0/optimum_ba.json`). Every trained bin lies above its optimum in every seed (minimum per-seed excess 22%, 4.0%, 3.2%; `r2/repro_ba.py`). As an existence result this is clean.
3. **Two interventions are controlled, with seed-level error bars.** Fresh vs reused corpus (Fig. 2(a)) and epoch count at a fixed optimum (Fig. 2(b); epochs only rescale the expected loss, l.177). Both use 5 seeds, and the code computes per-seed bin statistics before taking the s.e. (`scripts/paper_figs/fig1.py:seed_bins`, `fig2.py`). Node-pooled s.e. is not passed off as seed-level s.e. in Figs. 1–2.
4. **Traceability is mostly good.** Nearly every number has a source comment and a JSON file, which made this audit possible.

## Weaknesses, ranked

1. **The remainder is a residual, and the paper reads it as a mechanism** (abstract l.22–23, l.181, l.205–207, Fig. 2 caption l.272). It absorbs corpus estimation error, optimization shortfall, the mismatch between Gensim's update and the modeled loss (t1, below), solver error and gauge non-locality. "Added by training" is not identified.
2. **Failed rules are reported as passed or left out.**
   - t1 rule R1 is defined at the trained point, where it fails (mean z² = 1.39 > 1.2). The manuscript reports it as passed, using the value at the optimum (l.199–202).
   - The frozen overnight rules failed and are not mentioned: the clock law, the prediction, the model-graph departure rule and the rewired-trio order.
   - The model-graph null (no shortfall on five graphs) is omitted.
3. **The link-prediction "barely changes" (abstract l.24, l.326–328) is not an equivalence result.**
   - The optimum wins by more than 2 seed SDs in 20 of 24 graph × split × score comparisons.
   - Split-level 95% CIs exclude zero in 7 of 8 graph × score cells.
   - The authors' own ±0.005 margin fails for BlogCatalog (dot and cosine) and wiki-Vote (cosine).
   - The design barely samples low-degree nodes. The cosine score cannot see norms at all.
4. **The cross-network claims (Fig. 2(c), l.299–301) lack uncertainty and thresholds.**
   - Five of six networks have one seed.
   - "Match" and "within 4%" are undefined. Bitcoin OTC reaches 4.3%.
   - Counting Cora's unaccepted optimum turns 2 of 4 into "three of the five other networks", and the caption says something different.
   - An obvious predictor of the shortfall is never checked before the text says "we cannot yet predict".
5. **The balanced gauge is non-local.** A node's balanced norm moves when only *other* nodes' scores change (2–9% in a toy demo). So deviations at the 2–4% level, and the size of the low-degree shortfall, are gauge-contingent. No gauge-free per-node check is given.
6. **The causal wording outruns the designs:** the title, l.220, l.261, l.288, l.298 and l.328.
7. **The generalization is thin.**
   - The interventions use one real graph.
   - The Fig. 1 curves (the "puzzle") are never decomposed: BlogCatalog in Fig. 1 uses a different walk protocol, for which no optimum is computed.
   - There is no optimum for text, although the title and abstract are about word embeddings.
8. **Binning and the supplement.**
   - The curve shapes survive rebinning, but the peak locations shift by a factor of 1.6–2.1 depending on bin choices.
   - The top bins have 10–24 nodes.
   - Fig. S1 does not show the current Fig. 1: it uses raw norms, different bins and the published PNAS vectors.

---

## Detailed comments

### A. Identifiability of the optimum–remainder decomposition (focus 4)

**1. The decomposition holds by definition, and the abstract states it as a finding.**

- *Location:* abstract l.22 ("The norm–frequency curve is thus the sum of an optimum … and a remainder added by training"); l.181; l.205 ("We call the trained norm minus the optimal norm the remainder").
- *Problem:* For any trained vector, trained = optimal + (trained − optimal). "Thus" adds nothing, and nothing in the definition ties the residual to training.
- *What the remainder contains*, by the paper's own list (l.206) and its own checks:
  - (i) finite-corpus estimation error: the minimizer of the realized-corpus loss, Eq. (1), differs from that of Eq. (2);
  - (ii) optimization shortfall (epochs, step size);
  - (iii) the gap between Gensim's update rule and the gradient of the modeled loss (comment 3);
  - (iv) solver error in the "optimum" (2 starts, a bin-median criterion; comment 15);
  - (v) gauge non-locality (comment 6).
- *Evidence that (i) is large:* on the expected BA graph, fresh walks remove 73% (defaults), 96% (Murray) and 81% (S&W) of the node-mean excess (`r2/ba_weighted_excess.py`: 28.3% → 7.7%, 8.1% → 0.3%, 51.6% → 9.8%). Fresh walks leave the expected loss unchanged, so that part is estimation error, not training dynamics.
- *Fix:*
  - (PR) Call the decomposition an accounting identity. Reserve "training" for components identified by an intervention.
  - (ISSUE) Add the **realized-corpus optimum**: minimize Eq. (1) with the realized positive counts n⁺ and the conditional negatives k q_j(Σ_ℓ n⁺_iℓ − n⁺_ij). Gensim redraws negatives every epoch even when it reuses one corpus. The same Adam/L-BFGS solver applies.
  - This splits the remainder into estimation error (realized optimum − expected optimum) and optimization error (trained − realized optimum). It also turns "memorization" (l.261) into a measured quantity.

**2. "Memorization" is untested.**

- *Location:* l.261 ("mostly memorization of the reused corpus"), Fig. 2 caption l.272.
- *Problem:* The fresh/reused contrast shows that reuse matters, not that the vectors memorize the corpus. PLAN §3.1 lists the direct test ("the rest raises loss on a fresh corpus") as **[need]**.
- *Fix:* Compute the expected loss Eq. (2) and the training-corpus loss Eq. (1) for trained-reused, trained-fresh and optimum vectors. Otherwise say "corpus reuse".

**3. The t1 rest-point test: R1 fails at its designated point, and the manuscript reports it as passed.**

- *Location:* l.198–202 and the source comment l.202 ("R1 passed at the optimum, mean z² 1.13").
- *What the rule says:* `scripts/sampled_target/t1_gradient.py:12–20` defines R1 as "at Pg [the trained Gensim endpoint] … mean z² ≤ 1.2". The check at P* belongs to R2's measurement step.
- *Evidence:* `results/sampled_target/blog/defaults/t1.json`, `gensim`:
  - mean_z2 = 1.392 and R1_pass = false;
  - cosine between the measured and formula updates 0.967;
  - R2 fails both by the formula (max |Δ| = 0.062 > 0.05) and by measurement (0.348 at degree ≈1342; −0.139 at degree ≈713).
- *What the failure means:* The average update derived from the expected loss does not match Gensim's measured update at a trained point. The abstract and l.20 say the paper optimizes "the expected loss that Gensim … minimizes". The t1 script's own docstring (l.3–4) says Gensim's update "is not exactly the gradient of that loss". Above degree about 400, the computed optimum is not Gensim's rest point. That is exactly where l.298 says "the falling branch of the trained curve is the optimum".
- *Further problems:*
  - The omnibus mean z² pools about 2×10⁶ U and V coordinates (`t1_gradient.py:113–123`), most of them from low-degree nodes. A pooled 1.13 can hide large z on the hub coordinates.
  - The s.e. is estimated from 20 corpora, so under the null z ~ t₁₉ and E[z²] = 19/17 ≈ 1.12, not 1. The 1.13 at P* is therefore the null value, the 1.39 at Pg is a clear rejection, and the 1.2 threshold leaves a margin of only 0.08 above the null.
- *Fix (PR):*
  - Report R1 as failed at Pg and passed at P*.
  - Restrict "falling branch = optimum" to degrees below about 400.
  - Report z² per degree bin.
  - Change "the loss Gensim minimizes" to "the expected loss of Gensim's sampling, whose gradient Gensim's update approximates (cosine 0.97 at a trained point)".

### B. Rule-first status of each claim (focus 5)

**4. Several frozen tests failed and are not reported; the model graphs are omitted.**

- *Location:* Sec. III C (l.284–301); Discussion l.336–340.
- *The frozen rules* (`analysis/overnight_spec.md`, results in `results/overnight/rules.json`):
  - Rule 1, clock law: **FAIL** (`strong_pass` false, `fallback_pass` false).
  - Rule 2, prediction: **FAIL** (`prediction_pass` false; worst errors 0.07–0.28).
  - Rule 5, rewired-trio order: **FAIL** (3 of 6 bins).
  - Rule 6, "on graphs with varying degree, training falls short at the low-degree end and closes with more epochs": **FAIL on all three graphs**. There is no shortfall at all (r = 1.00–1.05 at 5 epochs).
- None of these appears in the manuscript. The model graphs (random regular, block, rewired BA trio; N = 5000, 5 seeds × 4 epoch counts) are absent.
- *Why this matters:* The repo's paper rules (CLAUDE.md, "Rules for the paper") admit only exact results, tested predictions and stated gaps. A failed test must be reported as failed. Rule 6 is the paper's central qualitative claim tested prospectively, and it failed. The abstract's "ranges … to nothing" is compatible with that, but the reader cannot see that the only prospective test came out "nothing".
- *Fix (PR):* Add a table of every tested prediction behind the results (rule, date, data, outcome), including the failures. Report the model-graph null in one sentence with its file.
- *Already raised:* the 12-07 pre-review (§3, `paper/reviews/2026-12-07_pre_review.md`) raised the clock law. The new evidence here is rules 5–6 and the omitted model graphs.

**5. Status of each result.** In the current text, only the loss check (App. A3), the t1 check (R1 fail and R2 fail at the hubs; see comment 3) and the exact computations are rule-first. All other results are observations:

| Result (location) | Status | Basis |
|---|---|---|
| Fig. 1(a), curve across data (l.217) | Observation | 5 seeds; 3 networks at 1 seed |
| Fig. 1(b), peak moves with settings (l.218) | Observation | bundles of settings (comment 12) |
| Fig. 1(c), flat optimum (l.249) | Exact | `optimum_ba.json` |
| Fig. 2(a), "mostly memorization" (l.261) | Observation + untested interpretation | PLAN §3.1 [need] |
| Fig. 2(b), closing with epochs (l.297) | Observation from pre-registered runs whose rules failed | `overnight_spec.md` |
| Fig. 2(c), six networks (l.299–301) | Exploratory pilot, 1 seed for 5 of 6 | `scripts/linkpred_pilot/` |
| Fig. 3, link prediction (l.326–328) | Exploratory; design draft with thresholds "to be confirmed" | `analysis/linkpred_design.md` |

*Fix (PR):* Label each result as exact, tested or observed in the text or a supplementary table.

### C. Uncertainty and unit of replication (focus 2)

**6. The balanced gauge is non-local. Ratio judgments at the 2–4% level, and the shortfall's size, are gauge-contingent.**

- *Location:* l.183–188, Fig. 2(c), l.299–300.
- *Problem:* A node's balanced norm, ‖u_i‖² = [(MMᵀ)^{1/2}]_ii, depends on the whole score matrix, not only on row i. Trained and optimal norms are on the same gauge *definition* (both go through `balanced_center`, `scripts/paper_figs/style.py`). But the trained/optimal ratio at node i also picks up errors elsewhere.
- *Evidence* (`r2/gauge_demo.py`; n = 2000, d = 32, heterogeneous rows):
  - Scaling only 5% of the score rows by 1.2 leaves every other row of M bit-identical, yet moves the untouched nodes' balanced norms by a median of 2.3% (max 3.2%).
  - Scaling 5% of the context vectors by 1.5 moves them by a median of 6.7% (max 8.8%).
- *How this bears on the claims:*
  - AS Internet and Bitcoin "within 4%" (l.300) are of this size.
  - So is BlogCatalog's "match" at 1.02–1.03 (l.272; `fig2_ratios.json`).
  - Trained context vectors are known to differ from optimal ones (E32: 24–34% of the optimal norm points elsewhere).
- The Spearman correlation of 0.975–0.998 between raw and balanced norms (l.188) is dominated by the between-degree trend. It does not test the trained/optimal ratio at low degree.
- *Fix (ISSUE):* Repeat Figs. 2(b) and 2(c) with two gauge-free per-node measures: the score-row norm ‖M_i·‖ (trained vs optimal) and the per-node expected-loss gap ℓ_i(trained) − ℓ_i(optimum). If the shortfall survives both, say so. If not, the low-degree claim is gauge-specific.

**7. Fig. 2(c): no uncertainty for 5 of 6 networks, and no thresholds for the categorical claims.**

- *Location:* Fig. 2 caption l.272 and l.277; text l.299–301.
- *Evidence:* `results/paper_figs/fig2_ratios.json`, `seeds` = 1 for wiki-Vote, ca-AstroPh, Cora, AS Internet and Bitcoin OTC. No error bars are drawn. The top bins have 12–40 nodes (AS: 12; ca-AstroPh and Bitcoin: 16).
- "Within 4% at every degree": Bitcoin OTC max ratio 1.0433, i.e. 4.3% (**mismatch**). AS Internet 0.9616–1.0390 (matches).
- "Match the optimum at high degree" (caption l.272) covers BlogCatalog at 1.009–1.030 and wiki-Vote at 1.005–1.044. "None" (l.300) covers AS at up to 3.9% above. No margin separates "match", "within" and "shortfall".
- *Fix:*
  - (ISSUE) Add ≥3 training seeds per network. Gensim at defaults on graphs of ≤23k nodes takes minutes, and the optima already exist.
  - (PR) Fix an equivalence band in advance, for example |r − 1| ≤ max(2 seed s.e., the solver start gap) + δ with δ stated, and apply it uniformly.

**8. Cora: the optimum is not accepted, the pattern differs, yet it is counted.**

- *Location:* l.299 ("The same shortfall appears on three of the five other networks … 0.65 on Cora, whose optimum is not yet accepted"). The Fig. 2 caption (l.272) instead says "On three of six networks … on Cora they fall short at every degree".
- *Problem:* The two counts disagree.
  - The text counts Cora among the shortfall networks.
  - The caption separates it.
  - Cora is different in kind: the ratio is 0.86–0.87 at every degree ≥ 7 (`fig2_ratios.json`), a global 13% deficit, not a low-degree shortfall.
  - With unaccepted optima excluded, the count is 2 of 4 other networks (wiki-Vote, ca-AstroPh; Bitcoin shows none).
- *Fix (PR):* Exclude unaccepted optima from every count. Use one count in the text and caption. Report D (weight beyond ±6) and the per-node start spread for Cora and AS. A uniform deficit points to the optimum, not to training.

**9. Fig. 3 uncertainty uses the wrong unit and has no CIs.**

- *Location:* Fig. 3 caption l.310–311 ("Seed-to-seed standard deviations are at most 0.0011").
- *Problem:* The comparison is paired within a split, so the replication unit for "optimum vs trained" is the split (n = 3), not the training seed. Split-to-split variation of the trained AUC on BlogCatalog is 0.0013 (0.7839 / 0.7865 / 0.7852), larger than the seed SD (≤ 0.0007).
- *Evidence:* `r2/linkpred_stats.py`, paired optimum − trained, 95% t-CI over splits:

| Graph | Dot score | Cosine score |
|---|---|---|
| BlogCatalog | +0.0040 [0.0028, 0.0052] | +0.0106 [0.0094, 0.0119] |
| wiki-Vote | +0.0037 [0.0029, 0.0045] | +0.0055 [0.0051, 0.0059] |
| ca-AstroPh | +0.0004 [0.0003, 0.0006] | +0.0034 [0.0033, 0.0035] |
| Cora | −0.0001 [−0.0007, +0.0006] | +0.0007 [0.0000, 0.0014] |

- *Fix (PR):* Report these paired differences with CIs, plus the relative reduction in AUC error, ΔAUC/(1 − AUC_trained): 1.6–2.9% for the dot score on BlogCatalog and wiki-Vote, 5–6% on ca-AstroPh; 2.7–3.7% for the cosine score on BlogCatalog and wiki-Vote, 17–18% on ca-AstroPh.

**10. Error-bar conventions.**

- *Location:* Fig. 1 caption l.79; Fig. 2 caption l.273, l.275.
- *Problem:* ±1 s.e. with 5 seeds (t₄) is about a 63% interval. Optimum uncertainty (solver starts) is not propagated into the ratios. Fig. S1 uses a node-level bootstrap on seed 0 only. This is labelled, but it measures heterogeneity within a bin, not replication.
- *Fix (PR):* Use t-based 95% intervals or say what ±1 s.e. means. Add the solver start gap to the ratio uncertainty.

### D. Binning and bin support (focus 3)

**11. The curve shapes are robust; the peak locations are not; Fig. S1 checks a different figure.**

- *Location:* Fig. 1 caption l.79; supp. Fig. S1 caption.
- *Evidence* (`r2/binning_robustness.py` on the committed `results/step0/runs`, balanced norms, 5 seeds):
  - Rise-then-fall survives without bins. Seed-0 Spearman below / above the peak:
    - organizations (A): +0.84 / −0.50 (n = 4025 / 2999);
    - BlogCatalog (A): +0.64 / −0.63 (5494 / 4818);
    - hep-th (A): +0.94 / **−0.21** (9949 / 957). The fall is weak and its last bins hold 10–13 words.
  - The peak location moves with bin width (3/4/6 per decade) and offset:
    - organizations 3828–6681;
    - hep-th 311–657;
    - BlogCatalog (A) 14–24, with the per-seed peak at 13 in one seed and 23.5 in four;
    - expected BA (A) 42–72, with a falling side of 68 nodes.
  - Bin support at the ends: BlogCatalog's lowest bin has 267–270 nodes (adequate). Top bins: BlogCatalog 24–35, expected BA 13 (min over seeds), hep-th 10–13.
  - Fig. 1(b)'s "peak moves with settings" (2 → 23 → 231) is a tenfold shift and survives rebinning. Any reading of peak *location* as a property (Schakel & Wilson's tf ≈ 30) does not.
- *Fig. S1 is stale* (`scripts/step0/bin_support.py`, docstring l.16–19). It plots raw norms; Fig. 1 plots balanced norms. Its bins split low-degree quarter-decades into integer bins; Fig. 1 uses `style.log_bins`. Its panel (a) uses the published PNAS vectors; Fig. 1(a) uses `results/step0/runs/real_A`. It also lacks wiki-Vote, ca-AstroPh and Cora. Its caption claims it shows "every node behind each bin of Fig. 1", which is not true for this version.
- *Fix:*
  - (PR, ≤1 day) Regenerate S1 from the Fig. 1 inputs and bins.
  - Report the peak with a binning range or a bin-free running-median peak.
  - Say in the text that the peak location is resolved only to a factor of about 2 (about 0.2–0.3 decades).
- *Related:* issue #55 (inverted-U thinly resolved); the new evidence is on the current figure.

### E. Does "depends on training settings" rest on a controlled comparison? (focus 6)

**12. No, and the paragraph's conclusion contradicts its own caveat.**

- *Location:* l.216–220; Fig. 1(b).
- *Problem:* The three "settings" are bundles that differ in d (100/300), window (5/1/10), exponent (0.75/1), subsampling (10⁻³/off/10⁻⁴), epochs (5/5/20) and minimum count (5/50/1). Murray et al.'s minimum count removes 11.5% of the nodes (`r2/minc.py`; the paper's "12%" matches). The update budget differs more than tenfold across the bundles.
- l.219 correctly says that the settings change both the objective and how far training gets. l.220 then concludes "A norm–frequency curve is therefore not set by the graph and the objective alone". A setting-dependent curve is exactly what one expects if the curve *were* set by graph and objective, because the objective changes with the settings. The "therefore" is a non sequitur.
- The controlled comparisons in the paper (same graph, same objective, one factor varied, 5 seeds) are Fig. 2(a) (reuse) and Fig. 2(b) (epochs). Only those support "training changes the curve".
- *Fix (PR):* Delete or move l.220 to after Sec. III B. State that Fig. 1(b) varies bundles.
- *Related:* issue #50 (curve shapes depend on training budget); the new point is the logic error in l.219–220.

### F. Link prediction (focus 7)

**13. The design hardly samples the nodes where norms differ, and two of its features make it insensitive to norms.**

- *Location:* l.316–328; Fig. 3.
- *Evidence 1: who is in the test set* (`r2/lp_composition.py`; simulating the BlogCatalog protocol on the original graph: spanning tree kept, 10% held out, degree-corrected negatives, 3 seeds):
  - 34% of nodes have training degree ≤ 10, the region where trained/optimal < 0.95 (`fig2_ratios.json`).
  - Only 5.9% of held-out edges and 7.6% of negatives have a lower-degree endpoint ≤ 10.
  - At degree ≤ 4 (15% of nodes): 1.3% and 1.7%.
  - Degree-1 nodes fill 0.07% of endpoint slots; their edges are never held out (spanning tree).
  - With 25% held out: 7.7% and 10.0%.
  - So about 93% of the AUC is decided among pairs where trained ≈ optimal norms.
- *Evidence 2: what the scores can see.*
  - AUC is rank-based, so a common rescaling of all norms leaves the dot-score AUC unchanged. Cora's near-uniform 13% deficit (comment 8) cannot show up in it.
  - The cosine score is norm-free by construction. Its differences (the largest in Fig. 3: +0.0106 on BlogCatalog) come from *directions*, not norms.
- *Consequence:* l.328 ("The shortfall of trained norms at low degree barely changes which held-out edges are ranked first") is not what was tested. The comparison swaps whole vectors.
- *Fix (ISSUE, ≤1 day; `scores.npz` exist per split on the cluster, per `scripts/linkpred_pilot/score.py`):
  - (a) Report AUC within bins of the lower-endpoint degree, with counts, as planned in `analysis/linkpred_design.md` "Output 3".
  - (b) To attribute any effect to norms, add one norm-only swap: optimal directions with trained norms, or the reverse. The owner excluded hybrids (design doc), so then (c) applies.
  - (c) Otherwise drop the norm attribution and say "replacing whole vectors".

**14. By the authors' own reading rule, the optimum is resolvably better. "Barely changes" needs a margin fixed in advance.**

- *Location:* abstract l.24; l.326–327.
- *The rule:* `analysis/linkpred_design.md` ("Pre-written reading") calls a difference resolved if it has the same sign in all 3 splits and exceeds 2 trained-seed SDs in each. A resolved difference below 0.005 AUC counts as negligible ("threshold to be confirmed").
- *Evidence* (`r2/linkpred_stats.py`):
  - The optimum exceeds the trained mean by more than 2 seed SDs in **20 of 24** graph × split × score comparisons: all 18 on BlogCatalog, wiki-Vote and ca-AstroPh (4–55 SDs), plus Cora cosine on 2 splits. The trained vectors win by more than 2 SD once (Cora dot, split 0, −3.0 SD; unaccepted optimum).
  - Under the ±0.005 margin, equivalence is *not* shown for BlogCatalog dot (CI upper 0.0052), BlogCatalog cosine (0.0094–0.0119) or wiki-Vote cosine (0.0051–0.0059).
- *Number check:* the paper's own figures pass: "at most 0.0045" and "at most 0.011" (start 0: 0.0045 and 0.0106; mean of starts: 0.0044 and 0.0112).
- *Fix (PR):* Replace "barely changes / almost equally well" with "the optimum is consistently better, by 0.0004–0.0044 AUC (dot) and 0.0034–0.0112 (cosine), i.e. a 2–18% relative reduction in AUC error". Fix the equivalence margin before any rerun.
- *Already raised:* the 12-07 pre-review (§4). This version still makes the claim. New here: the split-level CIs, the equivalence result, the composition numbers and the norm-free cosine point.

**15. The BlogCatalog bars come from runs the plan says must not be cited, and the protocols are mixed.**

- *Location:* Fig. 3 (BlogCatalog†); l.320–321; the source comment ("10% on blogcatalog because rerunning it took time").
- *Evidence:* `scripts/linkpred_pilot/blog_1202.py` rescored the 2026-12-02 runs (`ember:/nobackup/.../sampled_target/linkpred/`). PLAN.md §0 item 9 says these runs "must not be cited".
  - BlogCatalog holds out 10% with a spanning tree. The other graphs hold out 25% with the `dclp` splitter.
  - Cora's optimum is one unconverged start on split 2 (`scripts/paper_figs/fig3.py` docstring; start gaps 1.96% and 1.29%).
- *Fix (ISSUE):* Rerun BlogCatalog at 25% with `dclp` (3 splits × 5 seeds + 2 optimum starts), or drop it. Drop Cora from Fig. 3 until its optimum is accepted, or show it greyed and uncounted.

**16. Baselines.**

- *Location:* Fig. 3.
- *Problem:* PA and CN are fine anchors. The practically relevant comparator for "does reaching the optimum help" is *more training*, e.g. the 20-epoch fresh-walk runs of Fig. 2(b), which nearly reach the optimum.
- *Fix (ISSUE, optional):* Add Gensim at 20 epochs on one graph.

### G. Generalization and cross-network prediction (focus 9)

**17. "We cannot yet predict which a given network will show" (l.301), yet the obvious covariate was never checked.**

- *Location:* l.301; abstract l.23.
- *Evidence* (`r2/token_predictor.py`): Under the Fig. 2(c) protocol (10 walks × 80 tokens from every node), a degree-1 node gets about 10 + 790/⟨k⟩ tokens. Estimates and lowest-bin ratios:

| Network | Tokens per degree-1 node (approx.) | Lowest-bin ratio |
|---|---|---|
| BlogCatalog | 22 | 0.69 |
| wiki-Vote | 38 | 0.83 |
| ca-AstroPh | 46 | 0.73 |
| Cora | 115 | 0.65 (unaccepted) |
| Bitcoin OTC | 127 | 1.02 |
| AS Internet | 230 | 1.00 |

  - Spearman between tokens and ratio is 0.80 over accepted optima (n = 4) and over five networks excluding Cora; 0.54 with Cora.
  - The omitted model graphs (min degree 4, ⟨k⟩ ≈ 8, so about 400 tokens) show no shortfall (overnight rule 6).
  - PLAN §0 item 5 states this hypothesis already. With n = 4–6 this is a hypothesis, not a result, but it is the first thing a referee will try.
  - ⟨k⟩ for Cora, AS and Bitcoin is approximated from bin counts in `compare.json`.
- *Fix:*
  - (ISSUE, ≤1 day) Run a controlled test on one graph. Vary walks per node on BlogCatalog (the optimum is unchanged, l.177) and show that the lowest-bin ratio tracks tokens per node.
  - (>1 day) Then predict the shortfall on a held-out graph before running it. This would turn a stated gap into a tested prediction.

**18. The "puzzle" curves of Fig. 1 are never decomposed.**

- *Location:* Fig. 1 caption l.80 (BlogCatalog: "10n walks … started in proportion to degree"); Fig. 2 (BlogCatalog via `scripts/sampled_target/blog.py`: "10 per node, 80 tokens, uniform starts").
- *Problem:* Uniform starts give each degree-1 node 10 extra tokens, about half its total at ⟨k⟩ = 65. The low-degree shortfall therefore depends on the start protocol, and the optimum does too (through s₀). No optimum is computed for the protocol whose curves define the problem (Fig. 1(a),(b)). The same name, "Gensim defaults on BlogCatalog", refers to two different corpora in Figs. 1 and 2.
- *Fix (ISSUE, ≤1 day):* `target.py` accepts any `s0` (MEMORY 2026-12-05). Compute the optimum for the step-0 protocol at defaults and at S&W settings, and overlay it on Fig. 1(b).

**19. Scope of the abstract and title.**

- *Location:* title l.9; abstract l.18, l.23.
- *Problems:*
  - The title promises to "explain why" norms rise and fall; l.25 and l.337–338 say neither the lag nor the shape of the optimum is explained.
  - "On real networks the optimum falls with degree" has four accepted networks behind it. AS Internet's optimum is non-monotone: 3.79 at k ≈ 2, 3.93 at k ≈ 40, 4.26 at k = 1 (`results/linkpred_pilot/as-22july06/compare.json`). The bumps of 2–4% exceed its 0.64% start gap, though AS is itself unaccepted.
  - No optimum is computed for text or mobility data, although the opening sentence frames words, nodes and trajectories.
  - The interventions (fresh walks, epochs) are on BlogCatalog only.
- *Fix (PR):* Scope the claims to "four networks with accepted optima at Gensim defaults, interventions on one". Retitle away from "explain why".

**20. Fig. 2(c) mixes reused corpora into a figure captioned as two separated parts.**

- *Location:* Fig. 2 caption l.272 ("The two parts of the remainder: an excess from reusing one corpus, and a shortfall at low degree from unfinished training"); l.286–288 ("With fresh walks, the departures … therefore come from training itself").
- *Problem:* All six networks in panel (c) use one reused corpus (caption l.277), so the two parts are superposed and partly cancel.
  - BlogCatalog: reused 0.688 vs fresh 0.660 at the lowest bin (`fig2_ratios.json` vs `fig2_numbers.json` w5 E5).
  - BlogCatalog mid-degrees: reused runs sit 2–3% above the optimum, a reuse excess that the caption calls "match".
- *Fix:* Run fresh-walk versions for the six networks, or say that the parts are not separated in (c).

### H. Causal language (focus 8)

**21. Wording that outruns the design** (PR, ≤1 h). Each item below gives the location, the claim and what the design shows.

- **Title (l.9), "explain why".** No mechanism is shown (l.25, l.337–338).
- **Abstract l.22, "thus … a remainder added by training".** The remainder is a residual (comment 1).
- **Abstract l.23, "a rising branch appears where training has not yet brought low-degree nodes to it".** An intervention (epochs) exists only on BlogCatalog. The other networks have one seed, one epoch count and no intervention.
- **Abstract l.24 and l.328, "barely changes".** The design is insensitive, and the effect is resolved and favours the optimum (comments 13–14).
- **Abstract l.26, "Embedding norms can be read as properties of the graph only through their optimal part".** This is normative, and no reading was tested.
- **l.181, "frequency dependence beyond what the optimum contains is added by training".** True by definition. Say so.
- **l.220, "therefore not set by the graph and the objective alone".** A non sequitur (comment 12).
- **l.261, "mostly memorization".** Only reuse was manipulated (comment 2).
- **l.288, "therefore come from training itself".** Fresh walks remove reuse but not the update/loss mismatch or the gauge effects (comments 3 and 6).
- **l.298, "the rising branch is the part … training has not yet reached".** Supported on BlogCatalog, w5 fresh: 0.66 → 0.81 → 0.88 → 0.92 at 5/10/15/20 epochs, s.e. ≤ 0.009. Scope it to that graph.
- **Fig. 2 caption l.272, "a shortfall … from unfinished training".** The same applies, plus comment 20.

### I. Optimum acceptance and traceability

**22. The acceptance rule hides per-node non-uniqueness.**

- *Location:* l.195–196.
- *Evidence:* On the sampled BA graph the bin-median gap is 0.13%, but the per-node max is 1.29% (`results/sampled_target/step1/N10000/step1.json`, C2).
- *Problems:*
  - Fig. 3 and any per-node use (link prediction) need per-node agreement.
  - "2 random starts (maybe we need ot increase it to 5)" (l.195) is still in the text. The figures use 2, 3 or 5 starts.
- *Fix (PR):* Report the per-node spread and the number of starts per figure (the TODO Table S1, l.203).

**23. Traceability gaps** (related to #52).

- *Location:* l.188, l.292, l.451.
- *Problems:*
  - "79% at window 1" (l.292) exists only in `analysis/blogcatalog_split_findings.md:57`, with no JSON behind it.
  - "Without the read-out, they differ by 1.4%" (l.451) has no committed JSON; I could not trace it.
  - The inputs of Figs. 2(b) and 2(c), Fig. 3 and `raw_vs_balanced.py` are not committed, because `*.npz` is ignored. They are also absent from the main checkout: `results/overnight/blog/fig2_seeds.npz`, `results/sampled_target/blog/defaults/{setup,normal_s*,opt_s*}.npz`, `results/linkpred_pilot/*/normal_s0.npz`. So Figs. 2 and 3 cannot be regenerated from the repository.
  - The JSON label "BlogCatalog (Fig. 2b) A" in `raw_vs_balanced.json` refers to what is now Fig. 2(c).
- *Fix (PR, ≤1 day):* Commit per-node norm arrays (as for step 0) and small JSONs for 79% and 1.4%. Relabel the JSON keys.

**24. Caption details** (PR, ≤1 h).

- Fig. 2 caption l.279 says hollow markers apply in (a) and (b). `fig2.py` `series()` also hollows bins with < 30 nodes in (c).
- Fig. 1 caption l.79 says "tokens" where it means nodes or words per bin.
- Fig. 2(b) has an overshoot (w3, 5 epochs: r_max 1.067) that the text does not mention.

---

## Number-tracing table

These are the headline numbers I could trace to committed files. "✓" = matches to the stated precision.

| # | Claim | Location | Source (file → field) | Paper | Mine | Match |
|---|---|---|---|---|---|---|
| 1 | Expected-BA optimum norms | Fig. 1 caption l.76 (p.3) | `results/step0/optimum_ba.json` → `settings.*.level_mean.gensim` | 1.304 / 1.259 / 1.275 | 1.3041 / 1.2591 / 1.2751 | ✓ |
| 2 | Seed-to-seed range of the optimum | l.76 | same → `runs[*].level.gensim` | < 0.002 | 0.00065 / 0.00028 / 0.00125 | ✓ |
| 3 | Qiu level √log 5 | l.77 | → `qiu_level` | 1.269 | 1.2686 | ✓ |
| 4 | Every trained curve above its optimum at every degree | l.78 | `results/step0/runs/ba_*` (`r2/repro_ba.py`) | all bins | min per-seed excess 22.1% / 4.0% / 3.2% | ✓ |
| 5 | Optimal scores in [−2.3, −0.8] | l.250 (p.4) | `optimum_ba.json` → `score_range_gensim` | −2.3 to −0.8 | −2.285 to −0.817 | ✓ |
| 6 | Excess falls from up to 134% to at most 12% | l.260 (p.4) | `results/paper_figs/fig1c_fresh.json` → `excess`; recomputed from `runs`, `runs_fresh` | 134% → 12% | 133.7% (B, top bin, ≥13 nodes) → 11.6% (SW, lowest bin) | ✓ (max over thin bins; node-mean excess 28.3 → 7.7% at A) |
| 7 | Remaining excess 5–12% (defaults, S&W) | l.261 | same | 5–12% | A 6.0–10.9%; SW 4.6–11.6% | ✓ (4.6 rounds to 5) |
| 8 | Lowest-bin fraction of optimum | l.299 (p.5) | `fig2_ratios.json` → `ratio[0]` | 0.69 / 0.83 / 0.73 / 0.65 | 0.688 / 0.827 / 0.731 / 0.650 | ✓ |
| 9 | AS, Bitcoin "within 4% at every degree" | l.300; caption l.272 | → `ratio` min/max | ≤ 4% | AS 0.962–1.039; **Bitcoin 0.980–1.043** | ✗ Bitcoin 4.3% |
| 10 | "Three of the five other networks" show the shortfall | l.299 vs caption l.272 | → `ratio`, `start_gap` | 3 of 5 (text) / 3 of 6 incl. BlogCatalog (caption) | 2 of 4 others with accepted optima | ✗ (count rests on unaccepted Cora; text ≠ caption) |
| 11 | Cora, AS start gaps | caption l.278 | → `start_gap` | 0.56%, 0.64% | 0.559%, 0.638% | ✓ |
| 12 | Fig. 2(b) start agreement | caption l.276 | `results/overnight/fig2_numbers.json` → `5.start_spread` | 0.27% | 0.275% | ✓ |
| 13 | Supp. Fig. S2 start agreement | supp. caption | → max `start_spread` | 0.34% | 0.341% (w3) | ✓ |
| 14 | Weight below −6: w3 0.03%, w5+ ≈0 | l.292 | `results/overnight/rules.json` → `D` | 0.03%, ≈0 | 3.1e-4, 2.7e-8, 0, 0 | ✓ |
| 15 | Weight below −6 at window 1: 79% | l.292 | `analysis/blogcatalog_split_findings.md:57` (no data file) | 79% | — | not traceable to data |
| 16 | Sampled BA: starts agree within 0.13%; \|x\| ≥ 6 weight < 0.01% | l.196 (p.4) | `results/sampled_target/step1/N10000/step1.json` → C2, C3 | 0.13%; < 0.01% | 0.132% (per-node max 1.29%); pos 0.0037%, neg 0.0096% | ✓ |
| 17 | t1: change at optimum 0.7% of trained; "indistinguishable from noise" | l.200 | `results/sampled_target/blog/defaults/t1.json` | 0.7%; R1 passed | 0.73%; R1 at P* z² 1.13 pass, **R1 at Pg (as defined) z² 1.39 fail** | ✗ status |
| 18 | Hub drift up to 0.35 | l.201 | same → `delta_measured.max_abs` | 0.35 | 0.348 (formula: 0.062) | ✓ |
| 19 | Loss check within 0.004% and 1.64 s.e. | l.450 (p.7) | `results/sampled_target/{stage0,defaults}/loss_check.json` | 0.004%; 1.64 | max 0.0035%; max \|z\| 1.638 | ✓ |
| 20 | Without read-out, 1.4% | l.451 | none found | 1.4% | — | not traced |
| 21 | Raw vs balanced Spearman 0.975–0.998; raw up to 24% smaller | l.188 (p.3) | `results/paper_figs/raw_vs_balanced.json` | 0.975–0.998; 24% | 0.9750–0.9983; min ratio 0.757 | ✓ |
| 22 | Min count removes 12% of BlogCatalog (Murray) | caption l.84 | `results/step0/runs/blog_B_s*.npz` (node count) | 12% | 11.5–11.7% | ✓ |
| 23 | AUC differences: dot ≤ 0.0045 (wiki/Blog 0.003–0.0045; AstroPh 0.0005); cosine ≤ 0.011 | l.327 (p.6) | `results/linkpred_pilot/*/auc.json` | as stated | dot 0.0035–0.0045 (start 0) / 0.0044 (mean of starts); AstroPh 0.0004–0.0005; cosine ≤ 0.0106 (start 0) / 0.0112 (mean) | ✓ numerically; ✗ interpretation (resolved, comment 14) |
| 24 | Seed SD ≤ 0.0011; Cora PA 0.485; Cora start gaps up to 2.0% | Fig. 3 caption l.310–311 | same | as stated | 0.00107; 0.4852; 1.96%, 1.29% | ✓ |

Of 24 numbers, 20 match (✓), 2 do not match the data or misstate a rule's status (items 9 and 17), 1 is an internal inconsistency (item 10) and 2 cannot be traced to data (items 15 and 20). Item 23 matches numerically, but its interpretation fails.

---

## Questions for the authors

1. Was any pass/fail rule written before Fig. 2(c) or Fig. 3 were run? If so, where, and with what margin for "match", "within" and "barely"?
2. For each of the six networks, what are D (weight beyond ±6), the per-node start spread and the number of starts? Why does Cora fall 13% short at *every* degree ≥ 7 if hubs are well trained?
3. Why does the manuscript report t1 R1 as passed at P* when `t1_gradient.py` defines R1 at Pg, where it fails (z² = 1.39)? What source of mismatch do you attribute the cosine of 0.967 to?
4. Does the low-degree shortfall survive a gauge-free per-node measure (score-row norm, per-node loss gap)?
5. Under the Fig. 1 protocol (degree-proportional starts, about 12 tokens per degree-1 node instead of about 22), is the BlogCatalog shortfall larger? What is the optimum for that protocol?
6. What share of each graph's test pairs touches nodes with trained/optimal < 0.95, and what is the AUC within those pairs?
7. How much of the reused-corpus excess on the expected BA graph does the realized-corpus optimum reproduce?
8. Why are the five model graphs of the overnight runs, and their failed departure rule, left out?

---

## Recommendation and confidence

**Recommendation: major revision.**

- The exact expected-loss machinery is sound and well checked. The expected-BA existence result and the BlogCatalog epoch intervention are solid.
- The paper's interpretive layer is not supported as written: "remainder added by training", "unfinished training" across networks, and "barely changes link prediction".
- In two places it misstates or omits the outcome of its own pre-written tests (t1 R1; the overnight rules, including the model-graph departure rule).
- Several categorical claims lack seeds, margins or accepted optima.
- None of this requires new theory. Most fixes are rewording plus a few days of computation on existing pipelines.

**Confidence: 4/5.**

- I reproduced the numbers from committed files and checked the rule definitions in code.
- I could not rerun Figs. 2(b), 2(c) or Fig. 3 from factors, because their `.npz` inputs are neither in the worktree nor in the main checkout.
- The link-prediction composition estimate simulates the BlogCatalog protocol on the original graph rather than reading the actual test pairs.

---

## Action items

Severity: blocker / major / minor. Type: PR = concrete fix now; ISSUE = needs analysis or an owner decision. Effort: ≤1h / ≤1day / >1day.

**What fits before 2026-12-31:**

- All PR items, about 1.5 days in total.
- The ≤1day ISSUE items that run on existing pipelines: R2-04b, R2-06, R2-07b, R2-09a, R2-11, R2-12, R2-17b.
- R2-01b (realized-corpus optimum) is the most valuable >1day item. It is feasible only if started by about Dec 20.
- R2-09b (prospective prediction on a held-out graph) and a second real graph with the full epoch grid do not fit. State them as gaps.

| ID | Severity | Location | Problem | Proposed fix | Type | Effort |
|---|---|---|---|---|---|---|
| R2-01a | blocker | abstract l.22–23; l.181; l.205–207; Fig. 2 caption l.272 | Decomposition is an accounting identity; "remainder added by training" not identified (absorbs estimation, optimization, update/loss mismatch, solver, gauge) | Reword as an identity; say "training" only for intervention-identified parts; list the components | PR | ≤1h |
| R2-01b | major | Sec. II B; Fig. 2(a) | No separation of corpus-estimation error from optimization error | Solve Eq. (1) with realized n⁺ and conditional negatives for the same corpus (expected BA, BlogCatalog); report realized − expected and trained − realized | ISSUE | >1day |
| R2-02 | blocker | l.198–202 and source comment | t1 R1 defined at Pg fails (z² 1.39 > 1.2; cos 0.967) but reported passed; R2 fails also by formula (0.062); hub rest point off above degree ≈400 | Report R1 as failed at Pg; scope "falling branch = optimum" to degree < 400; per-bin z²; reword "the loss Gensim minimizes" | PR | ≤1h |
| R2-03 | major | Sec. III C; Discussion | Frozen overnight rules 1, 2, 5, 6 failed and are unreported; model graphs (no shortfall) omitted | Add a tested-predictions table incl. failures; one sentence plus file for the model-graph null | PR | ≤1day |
| R2-04a | major | abstract l.24; l.326–328 | "Barely changes" contradicts the pre-written reading: optimum better by > 2 SD in 20/24 comparisons; split-level CIs exclude 0 in 7/8; ±0.005 equivalence fails for BlogCatalog dot/cos and wiki-Vote cos | Report paired differences with split-level 95% CIs and relative error reduction (numbers in `r2/linkpred_stats.py`); reword; fix margin before reruns | PR | ≤1h |
| R2-04b | major | Sec. III D; Fig. 3 | Test barely samples low-degree nodes (5.9% / 7.6% of pairs vs 34% of nodes at degree ≤ 10); AUC invariant to global norm scale; cosine norm-free → norm attribution untested | AUC by lower-endpoint degree bin with counts (scores.npz exist); either a norm-only swap or drop the norm attribution (owner decision on hybrids) | ISSUE | ≤1day |
| R2-05 | major | Fig. 3; l.320–321 | BlogCatalog bars are the 12-02 runs that PLAN §0.9 says must not be cited; 10% vs 25% split; Cora optimum unconverged on split 2 | Rerun BlogCatalog at 25% with `dclp` or drop it; drop or grey Cora | ISSUE | ≤1day |
| R2-06 | major | Fig. 2(c); l.299–301 | 1 seed for 5/6 networks; no error bars; top bins 12–16 nodes | ≥3 seeds per network; seed s.e. on ratios | ISSUE | ≤1day |
| R2-07a | major | l.299 vs caption l.272; l.300 | Count inconsistent (3 of 5 incl. unaccepted Cora vs 3 of 6); Bitcoin 4.3% ≠ "within 4%"; no margin for "match", "within", "shortfall" | Exclude unaccepted optima from counts; one count; fix an equivalence band; correct to 4.3% | PR | ≤1h |
| R2-07b | major | Fig. 2(c), Cora | Global 13% deficit at all degrees ≥ 7 suggests an optimum problem, not training | Report D and per-node start spread for Cora, AS; diagnose before any claim | ISSUE | ≤1day |
| R2-08 | major | l.183–188; Figs. 2(b),(c) | Balanced norms are non-local (toy: 2–3% shift of untouched nodes from row changes, 7–9% from context changes); 2–4% judgments and shortfall size gauge-contingent | Repeat (b), (c) with score-row norm ‖M_i·‖ and per-node loss gap | ISSUE | ≤1day |
| R2-09a | major | l.301; abstract l.23 | "Cannot yet predict" without checking tokens per low-degree node (Spearman 0.80, n = 4–5; model graphs fit) | Controlled walks-per-node sweep on BlogCatalog (optimum fixed) | ISSUE | ≤1day |
| R2-09b | minor | Discussion | Turn the covariate into a tested prediction | Freeze a predicted shortfall for a new graph, then run | ISSUE | >1day |
| R2-10 | major | l.216–220; Fig. 1(b) | Bundled settings (6 parameters, >10× budget); l.220 "therefore not set by graph and objective" is a non sequitur (cf. #50) | Delete or move l.220; state that Fig. 1(b) varies bundles | PR | ≤1h |
| R2-11 | major | Fig. 1 caption l.80 vs Fig. 2; Fig. 1(b) | Fig. 1 BlogCatalog uses degree-proportional starts; optimum only for uniform starts; the puzzle curves are never decomposed | Compute optimum with `s0` ∝ degree (target.py supports it) at defaults and S&W; overlay on Fig. 1(b) | ISSUE | ≤1day |
| R2-12 | major | Fig. 2 caption l.272; l.286–288 | Fig. 2(c) uses reused corpora, so the "two parts" are superposed (BlogCatalog reused 0.688 vs fresh 0.660; mid-degree 1.02–1.03 called "match") | Fresh-walk runs for the six networks, or state that the parts are mixed in (c) | ISSUE | ≤1day |
| R2-13 | major | title l.9; abstract l.18–26; l.181, 220, 261, 288, 298, 328 | Causal wording beyond the designs | Apply the comment-21 rewording; retitle away from "explain why"; scope to accepted networks and one intervened graph | PR | ≤1h |
| R2-14 | major | abstract l.23 | "On real networks the optimum falls with degree": AS optimum non-monotone (3.79 → 3.93 over k = 2–40); AS and Cora unaccepted | Scope to four accepted networks; report Spearman(optimum, degree) per network | PR | ≤1h |
| R2-15 | minor | l.261 | "Memorization" untested (PLAN §3.1 [need]) | Loss on training vs fresh corpora for reused, fresh and optimum vectors; or say "corpus reuse" | PR | ≤1h |
| R2-16 | minor | supp. Fig. S1; `scripts/step0/bin_support.py` | S1 is stale: raw norms, integer-split bins, published PNAS vectors, missing 3 networks | Regenerate from Fig. 1 inputs and `style.log_bins` | PR | ≤1day |
| R2-17a | minor | Fig. 1 caption l.79; text l.218 | Peak location binning-sensitive (×1.6–2.1: organizations 3828–6681, hep-th 311–657, BlogCatalog 14–24); hep-th fall weak (ρ = −0.21) on 10–13-word bins (cf. #55) | State resolution (factor of about 2); never read peak location as a property | PR | ≤1h |
| R2-17b | minor | Fig. 1 | — | Add bin-free running-median peak with seed range to S1 | ISSUE | ≤1day |
| R2-18 | minor | Fig. 1–2 captions; Fig. 3 caption l.311 | ±1 s.e. with 5 seeds ≈ 63% CI; Fig. 3 uses seed SD, not split-level; optimum start gap not propagated; t1 z² pooled over all node coordinates | t-based 95% CIs; split-level unit for Fig. 3; add start gap to ratio uncertainty; per-bin z² | PR | ≤1day |
| R2-19 | minor | l.195–196, l.203 | Bin-median acceptance hides per-node spread (0.13% vs 1.29%); "2 starts (maybe … 5)" left in text; starts differ by figure | Table S1 with starts, bin and per-node spread, D per graph | PR | ≤1day |
| R2-20 | minor | l.292, l.451; Figs. 2–3 inputs | 79% and 1.4% have no data file; Fig. 2(b),(c), Fig. 3 inputs not committed anywhere (cf. #52); stale JSON label "Fig. 2b" | Commit per-node norm arrays and small JSONs; relabel keys | PR | ≤1day |
| R2-21 | minor | Fig. 2 caption l.279; Fig. 1 caption l.79; Fig. 2(b) | Hollow-marker rule applies in (c) too; "tokens" means nodes; w3 E5 overshoot 6.7% unmentioned | Caption fixes; mention overshoot | PR | ≤1h |
| R2-22 | minor | Fig. 3 | No "more training" comparator | Add Gensim at 20 epochs (fresh) on one graph | ISSUE | ≤1day |
