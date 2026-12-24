# Step-by-step audit of the rescope plan (2026-12-18)

Goal, fixed: norms and angles of random-walk SGNS embeddings and how network information gets into them.
Angles: review. Norms: a ladder full rank (idealized) → finite settings (full rank) → rank d → Gensim, reporting at each rung what changes in the norms and why.
Starting point: paper/current/main.tex. Fixes below must not change this goal.

For each step: what the plan says; does it hold (math, data, feasibility); faults; fix; status after fix.

---

## Step 0. What "norm" means at every rung

**Plan.** Compare norm–degree curves across four rungs.

**Checks.**
- The loss depends only on the scores M = UVᵀ, so norms need a convention (verified: same M, different norms; scratchpad/gauge_check.py).
- Balanced factors give ‖u_i‖² = [(MMᵀ)^{1/2}]_ii for any M (checked numerically to 2e-7, theory_check 8). This is defined for an n×n full-rank M and for a rank-d M, so one formula serves all rungs.
- At full rank the vectors live in Rⁿ, at rank d in R^d. The balanced norm is still the same function of M; comparing it across rungs compares one functional of the score matrix.
- Balanced norms are not node-local: they depend on all of M.

**Faults.**
- F0.1: Trained Gensim vectors are not balanced. The current draft balances them before comparing (draft Sec. II.B); raw norms are up to 24% smaller.
- F0.2: Norms are invariant to an orthogonal rotation of balanced factors, so they are comparable; vector differences are not.

**Fix.** One readout at every rung: balanced norm of the rung's score matrix (trained: of UVᵀ from Gensim). Raw norms in the supplement, as now. No vector differences anywhere. Angles: cosines of balanced center vectors.

**Status.** Holds.

---

## Step 1. Full rank, idealized (Levy–Goldberg / Qiu)

**Plan.** Closed-form optimal scores x∞ = log(J/N) with infinite walks, stationary starts, fixed window, α = 1, no subsampling, exact sigmoid; factorize (balanced); norm–degree curve.

**Checks.**
- The closed form is Qiu et al. Thm 2.3 and Levy–Goldberg Eq. 6 (both opened, theory_check 1–2).
- Center frequency cancels from x∞ (exact).
- Expected BA: all rows equal → flat norm, √(log k) = 1.269 at k = 5 (draft Fig. 1(c) dashed line).
- Real graphs: J_ij > 0 only for pairs within W hops. Measured on BlogCatalog (this session): pairs that never co-occur are 38.3% at W = 2, 0.52% at W = 3, 0 at W ≥ 4.

**Faults.**
- F1.1 (major): where J_ij = 0, x∞_ij = −∞, so full-rank norms are undefined. This happens whenever the window is shorter than the distance between some pair: BlogCatalog at W ≤ 3; very likely on sparse graphs with large diameter at W = 5 (wiki-Vote, ca-AstroPh, Cora, AS, Bitcoin OTC: diameters not yet checked).
- F1.2: Qiu's NetMF replaces log by log max(·,1) to avoid this; that is a different object and cannot be called the optimum.
- F1.3: the full-rank matrix is n×n dense: 0.85 GB at n = 10,312, 4.3 GB at n = 23,166 (float64). Balanced norms need an eigendecomposition of MMᵀ at that size. Feasible on one GPU or a large-memory CPU, not on a laptop for the large graphs.

**Measured (this session, LCC, 200 sampled sources; eccentricity is a lower bound on the diameter):**

| graph | n (LCC) | max eccentricity | pairs beyond 5 hops (J = 0 at W = 5) |
|---|---|---|---|
| BlogCatalog | 10,312 | ≤ 4 (all pairs within 4 hops) | 0 |
| wiki-Vote | 7,066 | ≥ 7 | 0.06% |
| Bitcoin OTC | 5,875 | ≥ 8 | 0.83% |
| AS (as-22july06) | 22,963 | ≥ 9 | 4.4% |
| ca-AstroPh | 17,903 | ≥ 13 | 10.3% |
| Cora | 23,166 | ≥ 17 | 58.2% |

So at the default window the full-rank optimum is finite only on BlogCatalog among the real graphs (and on the expected graphs).
Possibly related (not verified): Cora and AS are the two networks whose rank-d optima failed acceptance; scores on never-co-occurring pairs may drift without bound at rank d too.

**Fix.**
- Rungs 1–2 (full rank) are shown exactly where they are finite: expected BA, expected block models, BlogCatalog at W ≥ 4. Sec. II states the boundary condition: the full-rank optimum is finite only when every pair co-occurs within the window.
- For the other five networks the paper does not show a full-rank norm. Option (to decide with the owner): report them at the full-rank level under Gensim's own ±6 limit (scores on never-co-occurring pairs held at −6, the value at which Gensim stops updating, as blog.py already does for window 1). This is a defined object of the implementation, but its norms depend on the constant 6 and must be labelled as such.
- For rung 3 on these networks, check whether scores on J = 0 pairs keep drifting (existence); report the share of negative weight beyond −6 per network; this may be the reason Cora and AS fail acceptance.
- Never substitute NetMF's truncated matrix for the optimum.

**Status.** Holds after the fix, with reduced scope at full rank on real graphs (BlogCatalog only, unless the ±6 convention is adopted).

---

## Step 2. Full rank, finite settings

**Plan.** Same full-rank optimum, but with Gensim's exact finite counts: finite L, uniform starts, shrinking window, subsampling, α = 0.75, min count, context exclusion, sigmoid table.

**Checks.**
- Counts exact and brute-force verified (draft Eqs. 3–4, App. A–B; 2e-13).
- On an expected block model each setting enters x∞ in one place (theory_check 5): α adds (1−α) log θ_j (context side only, rows in a block stay equal); context exclusion adds −log(1 − J_ij/Σ_ℓJ_iℓ) (the only term that separates rows in a block; 0.25 at n = 120, size at n = 10⁴ unknown); uniform starts O(1/L); subsampling keeps the form with + log κ_j.
- Center frequency still cancels (each row of J and N is S_i times a function of the context distribution; exact).

**Faults.**
- F2.1: "what information each setting brings in" is not defined. Without a measure this is hand-waving.
- F2.2: the sigmoid table is a finite setting too: Gensim optimizes σ(0.996x − 0.030) (draft App. A; solver uses it). Mixing exact sigmoid at rung 1 and read-out at rung 3 without a step in between hides a 1.4–3.1% loss gap.
- F2.3: Gensim's tables q and κ come from the realized corpus of each seed (blog.py header), so "expected counts" use corpus-dependent tables.
- F2.4: block-model statements are exact; their size on real graphs is not.

**Fix.**
- Operational measure: the change in the balanced norm–degree curve. Turn the settings on one at a time, in a fixed order written in advance (idealized → finite L with uniform starts → shrinking window → subsampling + min count → α = 0.75 → context exclusion → sigmoid read-out), each an exact full-rank computation, no training. Report the curve after each toggle and the per-bin change. This is an ablation of a deterministic function: no noise, no fitting, no circularity.
- Interpretation in words is allowed only where an exact formula supports it (the block-model terms); elsewhere the paper reports the change, not a mechanism.
- Use the same q and κ tables in rungs 2 and 3, and state that they come from one corpus per seed; report the seed spread.

**Status.** Holds after the fix; requires the full-rank toggles (cheap per graph, subject to F1.1).

---

## Step 3. Rank d

**Plan.** The rank-100 minimizer of the rung-2 loss (read-out sigmoid). Existing: expected BA (flat), BlogCatalog (falls with degree, windows 3–10), six networks.

**Checks.**
- Solver: Adam then L-BFGS, float64 stop rule (blog.py). Draft accepts with 2 starts when degree-bin medians agree within 0.5%.
- Cora and AS starts differ by 0.56% and 0.64% (draft Fig. 2 caption): not accepted.
- Exact: frequency does not enter center vectors at any rank (round4_theory R1; checked: factor-20 frequency difference, norms 2.5242 vs 2.5245).
- Rank does not spread blocks of an expected block model (exact, by the above; toy confirms < 1%).
- ±6: share of optimal negative weight beyond −6 is 3.1e-4 at W = 3, ~0 at W ≥ 5 on BlogCatalog (draft line 296; source results/overnight/rules.json is deleted in the working tree).
- T1 check ("training from the optimum stays put"): rule R1 failed at the trained point (mean z² 1.392 > 1.2) and R2 failed; the draft reports it as passing (mock review).

**Faults.**
- F3.1: acceptance on bin medians with 2 starts is weak; rank-d loss is non-convex.
- F3.2: T1 misreported.
- F3.3: rules.json deleted locally.
- F3.4: comparing rung 2 (n-dim) with rung 3 (d-dim) is a comparison of two functionals of two different score matrices; fine, but "what rank removes" must be stated as the change in the curve, not as removed "information" without a measure.

**Fix.**
- ≥ 3 starts (5 where affordable), acceptance on every node's balanced norm within 0.5%; graphs that fail are listed and shown hollow.
- Report T1 as failed, with numbers.
- Restore rules.json from git before citing it.
- Rung-2→3 statement: the curve change, plus the exact fact that the change cannot come from a node's own frequency.

**Status.** Holds after the fix.

---

## Step 4. Gensim

**Plan.** Trained vectors at the same settings; deviations from rung 3 explained by what Gensim does: reuse of one corpus (noise), unfinished optimization, ±6.

**Checks.**
- Fresh walks remove 73–84% (defaults), 97–98% (Murray), 83% → −25% (Schakel–Wilson, low → high degree) of the expected-BA excess (fig1c_fresh.json, recomputed this session).
- BlogCatalog: low-degree shortfall shrinks with epochs 5–20 (draft Fig. 2(b), fresh walks, 5 seeds).
- Six networks: shortfall on three of five, one reused corpus, one seed for five of six (draft Fig. 2(c)); Bitcoin OTC reaches 1.043, so "within 4%" is wrong.

**Faults.**
- F4.1: "Gensim deviation = noise + unfinished optimization" is circular unless each piece is shown by an intervention.
- F4.2: the fresh arm changes the walk budget as well as reuse (5× more distinct walks).
- F4.3: one seed for five networks; no seed spread.
- F4.4: Schakel–Wilson high-degree excess grows with fresh walks: reuse does not explain it.

**Fix.**
- Attribution only by intervention, each against the fixed rung-3 optimum: (a) reuse → fresh walks at equal total walks; (b) unfinished optimization → more epochs with fresh walks. What neither removes is reported as unexplained (Schakel–Wilson high degree is already one).
- ≥ 3 seeds per network for the trained rung.
- Correct the Bitcoin OTC statement.

**Status.** Holds after the fix; requires the budget-matched arm and seeds.

---

## Step 5. Angles (review)

**Plan.** Community sets direction; restate in our formulation; show it holds at every rung.

**Checks.**
- Prior results opened: Qin–Rohe Lemma 3.3, Jin SCORE, Davison Lemma S9 (α = 1, asymptotic), Zhang–Tang.
- At rungs 1–3 on expected block models with stationary starts, rows within a block are identical up to the context-exclusion term (exact), so directions are block-constant.
- Rung 4: E10, 17 of 20 communities reproduced (results/split/graphs/eval.json), stationary starts.
- Real graphs: no community labels except BlogCatalog's 39 overlapping groups.

**Faults.**
- F5.1: "holds at every rung" can be shown only on block models.
- F5.2: block-model runs use stationary starts, the norm ladder uses uniform starts.

**Fix.**
- Angle section on expected block models only, as review plus our exact rung statements; BlogCatalog not used for angles.
- State the start law where it differs; the O(1/L) bound covers the difference.

**Status.** Holds after the fix.

---

## Cross-cutting

- Graph set: expected BA, BlogCatalog, wiki-Vote, ca-AstroPh, Cora, AS, Bitcoin OTC (the current paper's set). No new graphs needed for the goal.
- Settings: Gensim defaults as the main line; Murray (window 1) is outside every rung's validity (J = 0 on 99.25% of pairs) and appears only as a boundary condition.
- Every failed rule reported as failed: T1, Appendix A read-out, BlogCatalog loss checks, overnight rules.
- Provenance before writing: restore rules.json and blog stats.json; inputs of Figs. 2, 3, S2, S3 off /nobackup.
