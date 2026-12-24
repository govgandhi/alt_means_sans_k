# R2 (statistics / numerical methods) — review of reframe_v1.md, 2026-12-18

Basis: reframe_v1.md; analysis/evidence_inventory.md (E9–E47 rows read); main.tex l.81–84, 178, 207, 264; prior R2 report (origin/review/mock-20261217). I ran no new numbers. Where I say "not checked", I mean it.

## Summary
The ladder O∞→O_d→O_C→T answers the 12-17 objection that the remainder is "true by definition". It does so only if O_C exists, is computed, and is resolved against corpus-seed spread. Today nothing in sections 4b and 4d has evidence: O_C is "not computed yet", and five of the six networks have one seed. The rank and optimization steps are sound in principle. The sample step as now evidenced (reused vs fresh corpus) confounds reuse with walk budget. Section 4a leans on rules that partly failed (E34, E35, E37, E40, E41).

## Weaknesses, ranked
1. **O_C is undefined in detail and uncomputed.** "Conditional on the realized walks" leaves open which quantities come from the corpus. That covers the positive counts and the unigram used for negatives and subsampling. It also covers the vocabulary itself, since min_count=5 is applied to corpus counts. Each choice gives a different object. If the unigram and vocabulary come from the corpus but the negatives' expectation does not, the step mixes two things.
2. **The fresh-vs-reused evidence (Fig. 2(a)) confounds reuse with budget.** A fresh corpus every epoch means 5× more distinct walks. "Sample step = reuse" is not separated from "sample step = walk count". By contrast, O_C under reuse does *not* depend on E: E epochs over one corpus scale its loss by E, and the minimizer stays the same (same argument as l.178). So the epoch confound the brief worries about is absent for O_C. It is present only in the fresh-walk comparison.
3. **Variance.** O_C is a random object. For the sample step to count as measured, |O_C − O_d| per bin must exceed the spread of O_C over corpus seeds, *and* |T − O_C| must exceed T's spread over SGD seeds at a fixed corpus. That needs a nested design (corpus seed × SGD seed). The existing 5-seed runs change both seeds together. Low-degree and top bins have few nodes (bin_support.json, not re-read); use per-seed bin means and drop bins with fewer than 20 nodes per seed.
4. **Section 4a's rules partly failed and are not stated as failed.** E34 fails by one group. E35: degree adds +0.41 at equal specificity (fail). E37: the gauge-free claim fails. E40: the centred-score norm fails. E41 fails. Read honestly, "the optimal norm reads specificity, not degree" holds in the balanced gauge on F and C (E39, E42). On BlogCatalog degree carries residual weight, and the claim is gauge-contingent.
5. **Section 4c: the optimization-step evidence is mostly exploratory.** E30–E33 are exploratory and E44 failed. Only E43 passed, on 5 epochs of one graph. The clock law (E22, E23) and the overnight rules failed. The proposal must not suggest the size of the optimization step is understood. Section 6 already lists that as a gap: keep it there.
6. **The gauge for O_C vs T.** The balanced gauge is non-local (prior R2, W5). Differences of 2–4% between rungs are inside gauge effects unless a gauge-free readout is reported alongside. Score-matrix (gauge-free) differences between rungs are available for every rung and should be the primary readout for the sample step.
7. **Section 4d (six networks × three steps)** needs O_C plus corpus × SGD seeds on six graphs. That is not feasible by 12-31 at a resolved level (see run set).

## Numbered comments
1. Write O_C as an equation. Recommended: J_C, N_C and the vocabulary all come from the realized corpus, with Gensim's per-pass randomness (window, subsampling, negatives) taken in expectation using the corpus unigram. Then solve with the same solver and acceptance rule as O_d (k starts, gap < 0.5%).
2. Sanity limit to report: O_C → O_d as the number of walks grows (with min_count effects matching). This is an exact consistency check. Run it before any claim.
3. The reused-corpus loss of T should be compared with O_C's loss, not O_d's. The loss gap T−O_C is the optimization step at the loss level, as in the prior loss check (stage0/defaults z-test).
4. Separate reuse from budget with one arm: a fresh corpus every epoch at **1/E of the walks per epoch** (same total tokens as reused). This is cheap and decisive.
5. On expected BA all O_d are equal, so the sample step there is the whole curve. Good as an existence case, but it is not a share estimate for real graphs.
6. Report shares as differences of bin means with seed-level CIs. Do not report "fractions of excess" when the excess is near zero (ratio blow-up: Bitcoin OTC 4.3% vs "within 4%").
7. Title candidate 1 ("Where…put degree and community") claims community too. The angle evidence is E9 (exact) and E10 (17 of 20, with 3 failures). State the failures.

## CLAIM–EVIDENCE table
| Proposal claim | Evidence | Status |
|---|---|---|
| Exact finite-walk counts, ~1e-13 | App. A; loss_check.json | exact |
| Community → direction, degree cancels at α=1 | E9 | exact (review) |
| Training reproduces community angle/length | E10 | 17/20 pass, 3 fail (gap) |
| O_d norm reads specificity, not degree | E34, E38, E39, E42 vs E35, E37, E40, E41 | mixed: exact (E38), pass in balanced gauge (E39, E42), fail on BlogCatalog residual degree / gauge-free / centred (E35, E37, E40) |
| Expected BA: all optimal vectors equal | optimum_ba.json | exact |
| Reused corpus gives the rising curve; fresh removes most | Fig. 2(a), 5 seeds | tested-pass as an intervention; confounded with budget |
| O_C reproduces the reused excess | none | no evidence |
| Low-degree shortfall shrinks with epochs | Fig. 2(b), E30–E33, E43 | 5 seeds on one graph; mechanism exploratory; E44 fail |
| Six-network three-step decomposition | fig2_ratios.json (1 seed ×5) | no evidence for 3 steps |
| Window 1: 79% of negative weight unfixed | not checked by me | exact (claimed) |
| Clock / prediction of the optimization step | E22, E23, overnight rules | tested-fail: must not be leaned on |
| Link prediction "optimum better" | prior R2 W3 | tested; ±0.005 margin fails on 3 cells |

## Proposed frozen rules (freeze before solving O_C)
- **R-OC0 (consistency).** On expected BA (and ER), O_C's balanced norms per degree bin move toward O_d monotonically as walks/node go 10→40→160. At 160 they lie within 1% of O_d in every bin with ≥ 20 nodes. Fail otherwise.
- **R-OC1 (main).** Expected BA, defaults, 10 walks × 80, reused. For each bin with ≥ 20 nodes, take the mean over 5 corpus seeds of (O_C − O_d) and compare it with the mean of (T − O_d). Pass if, for every such bin, (O_C − O_d) is ≥ 0.7 × (T − O_d) and T − O_C stays below 0.3 × (T − O_d). Both conditions use corpus-seed s.e. The sign of O_C − O_d must also match in every bin.
- **R-OC2 (budget vs reuse).** At matched total tokens, the fresh-per-epoch excess over O_d is ≥ 50% smaller than the reused excess in the lowest bin. If not, the paper says "walk budget", not "reuse".
- **R-OC3 (resolution).** A step is "reported" only if its bin-mean size exceeds 2 × the corpus-seed SD. Otherwise it is "unresolved", and that word is printed.
- **R-OC4 (BlogCatalog).** Same as R-OC1 with the thresholds unchanged, 3 corpus seeds. Outcome reported whatever it is.

## Minimal run set (by 12-31)
| Run | Graph | Seeds | Cost (estimate, not measured) |
|---|---|---|---|
| O_C solver (new code + test vs O_d at large walks) | — | — | 2–3 days of coding; the dominant risk |
| O_C + T, nested 5 corpus × 2 SGD | expected BA, defaults | 10 | small (CPU, hours) |
| Walks 10/40/160 for R-OC0 | expected BA | 3 | small |
| Matched-token fresh arm | expected BA | 5 | hours |
| O_C + T, 3 corpus × 2 SGD | BlogCatalog, defaults | 6 | O_d-scale solve ×3; ~1 day of GPU on ash (not measured) |
| 4d on six networks | — | — | **infeasible** at resolved level; report as single-seed exploratory or drop |

## Link prediction
Drop it from the main text. It tests none of the three steps, its pre-written margin failed on 3 cells, and the design barely samples the low-degree nodes where the steps differ. If kept, put it in the supplement with the rule and its outcome as written.

## Recommendation
**Adopt with changes.** Confidence: moderate. The ladder is the right fix for circularity, but sections 4b and 4d are currently promises. Shrink 4d to BlogCatalog plus expected BA. Restate 4a with its failed gauge checks. Freeze R-OC0 to R-OC4 before writing the O_C solver output to disk.

## ACTION ITEMS
| ID | Sev | Problem | Fix | Effort | Before 12-31? |
|---|---|---|---|---|---|
| R2-01 | critical | O_C undefined/uncomputed | equation + solver + R-OC0 | 3 d | yes, tight |
| R2-02 | critical | No frozen rule for 4b | freeze R-OC1–3 now | 1 h | yes |
| R2-03 | major | Reuse confounded with budget | matched-token fresh arm | hours | yes |
| R2-04 | major | Seed design not nested | corpus × SGD seeds | hours (BA) | yes |
| R2-05 | major | 4a hides E35/E37/E40/E41 fails | state as failed; gauge caveat | 2 h | yes |
| R2-06 | major | 4d unsupported | restrict to 2 graphs; rest exploratory | — | yes (by cutting) |
| R2-07 | major | Gauge non-locality at 2–4% | add score-matrix (gauge-free) step sizes | 1 d | yes |
| R2-08 | minor | 4c leans on exploratory E30–E33 | label exploratory; E44 fail stated | 1 h | yes |
| R2-09 | minor | Link prediction off-frame | move to supplement or drop | 1 h | yes |
| R2-10 | minor | Ratio shares near zero excess | report differences + CIs | 2 h | yes |
