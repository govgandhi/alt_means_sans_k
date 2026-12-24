# R3 (SGNS theory / Gensim) — review of reframe_v1.md (2026-12-18)

Basis: reframe_v1.md, scripts/sampled_target/target.py, cond_opt.py, and Gensim 4.4.0 `word2vec_inner.pyx` in `.venv` (read this session). Davison et al. 2024 Lemma S9 and Qin–Rohe 2013: **not checked** (not opened). Effort-limited review; no numerics run.

## Summary
The ladder O∞ → O_d → O_C → T turns "trained = optimum + remainder" (true by definition) into three differences of separately defined objects. That is the right repair. But as written O_C is not well defined: (i) it omits that the noise table, subsampling keep-probabilities and min-count are functions of the *realized* corpus, so the sample step changes more than pair counts; (ii) Gensim's ±6 rule makes the effective loss flat, so the minimizer can be a set; (iii) O∞ for a corpus has −∞ entries. The angle "review" claims are derivable in two lines for expected DCSBM counts but break under non-stationary walk starts, which the paper must state. Gauge: the ladder makes it worse unless readouts are score functions.

## Weaknesses (ranked)
1. O_C loss under-specified (corpus-level tables, ±6 dead zone, non-uniqueness).
2. Norm at O∞ undefined as stated; rank-step comparison needs a score-only readout.
3. "Degree cancels at α=1" true only for stationary starts and expected counts; finite L / uniform starts break centre-side cancellation.
4. Balanced norms are non-local and change basis across rungs; norm differences between rungs are not node-local quantities.
5. Epoch-independence of O_C holds only for the expected objective; with linear LR decay the optimization step also absorbs order effects.

## Comments

**C1. Explicit O_C loss.** Fix the walk corpus C (R walks of length L). Let c_i = realized token count, f_i = c_i/Σc, keep prob p_i = min(1, (√(f_i/t)+1) t/f_i) (Gensim formula, uses *realized* f), noise q_j ∝ c_j^α over the realized vocabulary {c_j ≥ min_count}. Per pass, Gensim removes tokens independently with prob 1−p_i, then for each kept centre draws b ~ U{1..W} (shrink) and pairs it with kept tokens within b positions *of the subsampled sequence*. Define
 J^C_ij = E_pass[# (centre i, context j) pairs] (sum over occurrences in C of keep/window probabilities; depends on the token sequence between them, because deletions shorten distances),
 N^C_ij = k · E_pass[# kept centre-context events with centre i] · q_j, minus the self-draw skip (Gensim `continue`s when target==word, so N^C_ii = 0 and the other entries are not renormalized).
Then O_C = argmin_{U,V ∈ R^{n×d}} Σ_ij J^C_ij ℓ₆(u_i·v_j) + N^C_ij ℓ₆(−u_i·v_j), where ℓ₆(x) = −log σ(x) for |x|<6 and has **zero gradient** for |x| ≥ 6 (lines 226–227: `if f_dot <= -MAX_EXP or f_dot >= MAX_EXP: continue`). ℓ₆ is not a loss with a minimizer in the usual sense; define O_C as the stationary set of this gradient field, or (cleaner) use the smooth loss and report the fraction of pairs with |score| ≥ 6 at the optimum as a check. If that fraction is non-negligible the claim "O_C is what training converges to" is not supported.
Computability: J^C is sparse (only pairs within W of each other in C), N^C is rank-1 (outer product), so the existing solver structure (sparse J + low-rank N) carries over. J^C_ij requires a pass over C with the exact per-occurrence keep/window probabilities — the same machinery as `check_subsampling_exact.py` but on realized sequences instead of the chain. Cost O(R·L·W·(path keep product)), feasible.

**C2. "Observed once ⇒ unbounded" is the wrong pitfall.** N^C_ij > 0 for every pair with c_i, c_j above min-count, so pointwise optimum log(J/N) is finite whenever J^C_ij > 0. The divergent entries are the *unobserved* pairs (J^C_ij = 0 → −∞), i.e. most of the matrix. Full-rank O_C does not exist; only rank d (plus the ±6 dead zone) makes it finite. So the corpus side of the ladder has no O∞^C rung, and "rank step" and "sample step" do not commute — say so. Rank d regularizes the −∞ entries only implicitly; uniqueness up to GL(d) is not guaranteed (non-convex). Use the existing k-start acceptance rule on scores.

**C3. Sample step is not just "pair counts".** O_d uses expected c, p, q; O_C uses realized ones. For rare nodes the realized c_i fluctuates by O(√c_i) and min-count can drop them entirely (default min_count=5). Report the step split into (a) table change and (b) pair-count change, or fix tables at expected values in a variant to see which carries the BA excess.

**C4. Epochs.** Each pass redraws subsampling/window/negatives with the same law, so E[gradient over E passes] = E × per-pass expected gradient of the C1 loss; positive scaling leaves the stationary set unchanged. Hence O_C is independent of E (and O_d is independent of R·E trade-off only through counts), and the "optimization step" absorbs epochs, LR schedule, init. Caveat: this is the expected objective; finite-pass SGD noise with decaying LR is part of the optimization step, not of O_C. That is consistent with the proposal; state it as a one-line exact result.

**C5. Norm at O∞.** O∞ is an n×n score matrix M (indefinite in general). Balanced factorization U = PΣ^{1/2} from the SVD M = PΣQ^⊤ gives ‖u_i‖² = ((MM^⊤)^{1/2})_ii — defined (score function, unique when M is), but not comparable to O_d norms because truncation changes P. Principled comparison: use readouts that are functions of the score matrix at every rung: (a) r_i = ‖M_i·‖ (row norm of scores, gauge-free, node-local); (b) ((M_d M_d^⊤)^{1/2})_ii, which equals the balanced norm² at rank d and the above at full rank, so it is one readout across all rungs. Balanced norm then appears only as (b).

**C6. Angle derivation.** For expected DCSBM counts with stationary starts: J_ij ∝ θ_iθ_j G_{g_i g_j} (holds for every window power, since P^r has product form in θ_j for r≥1), N_ij ∝ θ_i θ_j^α. So log(J/N) = log G + (1−α) log θ_j + const: θ_i cancels exactly; θ_j enters only as a context-side additive term (absorbable into a constant centre coordinate). Matches the proposal's claim. Subsampling preserves it in expectation (keep prob depends on node via θ, next-kept-node law stays ∝ θ_j p_j × block term; Gensim's noise uses raw counts, giving an extra log p_j context term). What breaks it: (i) non-stationary starts (uniform starts, per the 12-10 memory note on start conventions) add an i-dependent term in early positions for finite L; (ii) finite corpora (sample step). Whether Davison Lemma S9 states exactly this: **not checked**.

**C7. Gauge.** The ladder multiplies gauge comparisons (four rungs, each with its own balancing basis). Balanced norms are non-local (each depends on the whole M via the square root), so "node i lost norm in the sample step" mixes everyone's change. Carry the norm story on (a) row-norm of scores and (b) ((MM^⊤)^{1/2})_ii; keep raw/balanced vector norms for the supplement. `gauge_free_check.py` exists — use it.

**C8. Cheap exact additions.** (i) Epoch invariance of O_C (C4). (ii) For a node with c_i = 0 after min-count, it has no vector — trivial but the curve's left end. (iii) Rare-node bound: if J^C_i· has support S_i, the row's loss depends on V only through the |S_i| contexts plus the rank-1 noise term; with |S_i| ≤ d the centre problem is a logistic regression in d dims with all scores reachable, so its optimal scores hit log(J/N) exactly or the ±6 wall — a direct prediction of large rare-node norms at O_C (testable from C via cond_opt.py-style Newton with V fixed).

## Recommendation
Adopt with changes. Confidence: medium (Gensim code read; literature not opened; nothing computed).

## ACTION ITEMS
| ID | Sev | Problem | Fix | Effort | Before 12-31? |
|---|---|---|---|---|---|
| R3-01 | major | O_C loss omits realized tables, self-skip, ±6 dead zone | Write C1 loss in App. A; report % pairs at |score|≥6 | 1 day | yes |
| R3-02 | major | No full-rank corpus rung; steps don't commute | State in Sec. 2; define steps only at rank d | 1 h | yes |
| R3-03 | major | Norm at O∞ / across rungs gauge-dependent | Use ‖M_i·‖ and ((MM^⊤)^{1/2})_ii as cross-rung readouts | 1 day | yes |
| R3-04 | major | Degree cancellation needs stationary starts | State assumption; check against the walk-start convention used | 2 h | yes |
| R3-05 | minor | Sample step mixes table change and pair change | Variant O_C with expected tables (BA only) | 1–2 days | maybe |
| R3-06 | minor | Epoch invariance unstated | Add as exact remark (C4) | 1 h | yes |
| R3-07 | minor | Literature claims (Davison S9, Qin–Rohe) unverified | Open and quote, or drop attribution | 2 h | yes |
| R3-08 | minor | O_C non-uniqueness | k starts, score-level acceptance rule as for O_d | in solver run | yes |
