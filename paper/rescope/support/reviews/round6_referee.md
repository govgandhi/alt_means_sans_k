# Round 6 referee report on paper/rescope/PLAN_final.md (v2), 2026-12-18

Basis: PLAN_final.md; round5_referee.md and round5_theory.md; main.tex lines 187–213; AUDIT.md (grep). No computations run. Math checks below are derivations only.

## The existence statement (main.tex l.187–189)
- **Full rank, iff: correct.** At full rank each x_ij is free. A J=0 pair contributes N_ij·softplus(x_ij), which has infimum 0 and never reaches it, so no minimizer. If J>0 everywhere, x = log(J/N) is the unique minimizer. Two hidden conditions must be stated: N_ij > 0 for all pairs (every node kept by min count, q_j > 0, M_i − J_i· > 0 under exclusion), and walk length L > W with nonzero probability on every offset ≤ W. "J_ij > 0 iff dist(i,j) ≤ W" holds because the shortest path is itself a walk.
- **Wording error.** "decreases without bound as x → −∞" is false. softplus(x) → 0, so it is bounded below. The point is that the infimum is not attained. Fix the sentence.
- **Scope overclaim.** l.188 says the optimum "exists only when" the graph is complete, with no "at full rank". At rank d the "only if" is not proved (the comment on l.190 admits this; round5 item 3 shows it only for a never-co-occurring block with spare rank). The main text must say "at full rank". The plan header gets this right; the draft does not.
- **Rank d, if: correct.** When co-occurrence is complete, every term is coercive in its score. The set of rank-≤d matrices is closed, so a minimizer exists in score space. Factors exist, but they are not unique (gauge). R-acc then certifies only agreement between starts, not a global minimum. Call it "accepted numerical minimizer".

## Objections
| # | Item | Verdict |
|---|---|---|
| 1 | Shift/tail domination; spectral split | **Partly.** Using an SVD for non-symmetric x is right and well defined: the top-d part Σ_{r≤d} s_r u_ir² is exactly the balanced norm² of the rank-d truncation (unique unless s_d = s_{d+1}). Rank-d UVᵀ can be any rank-d matrix, so my old "negative-eigenvalue share" is moot. But the split does **not** remove the −log k shift: its rank-1 term has the largest singular value and sits *inside* the top-d part. "Report shift and remainder separately" is undefined, because x = PMI − log k·11ᵀ is not orthogonal and norms do not add. Name the operation (double-centred readout in the main text next to the raw one, or the projection onto 1 reported per rung). |
| 2 | Rung 3 "exact" | **Resolved** (subject to the wording fixes above). |
| 3 | E10 rules and failures | **Resolved at plan level.** The text is not yet written. |
| 4 | Toggle order | **Partly.** 64 subsets is feasible: full SVD of a ~10⁴ dense matrix is minutes to tens of minutes, so 128 runs take ≤ about 2 days on CPU. Shapley per bin is linear and well defined because every subset is a deterministic matrix and the toggles keep the J>0 pattern. Not specified: (a) whether Shapley is computed on the full-rank readout or on the top-d part (by #1 only the top-d part is comparable, so say which); (b) the six toggles (AUDIT lists seven steps, including finite L, so the count must be reconciled); (c) level vs shape. round5_theory §2 found the effects mostly uniform level shifts, so report per-bin change minus its mean separately, or the table mostly re-measures the shift. |
| 5 | "Information" | **Resolved, with one gap.** Give the form of the degree regression (binned/nonparametric in log degree, not linear), or "residual variance" depends on the fit. |
| 6 | Only BlogCatalog | **Partly.** The expected block model is a complete weighted graph, so it lies in the class trivially. It is "sparse in expectation" but not sparse in co-occurrence. It adds degree heterogeneity, not the sparse regime. Say so. |
| 7 | Cross-network | **Resolved by withdrawal.** This is honest. |
| 8 | Budget-matched arm | **Plan sound. Result pending.** Until the run exists, reuse is "not attributed". |
| 9 | Novelty | **Resolved.** Item (ii) is elementary. Present it as a boundary condition, not a headline. |
| 10–12, 14, 15 | App. A loss, link prediction, provenance, own-frequency wording, ±6 | **Resolved.** One caveat on the rung-4 boundary sentence: "trained vectors set partly by Gensim's ±6 limit" is untested. Write it as a stated gap or support it with the |x|≥6 weight share per network. |
| 13 | Feasibility | **Resolved.** |
| Th.1 | Readout level dependence | Partly (same as #1). |
| Th.2 | Non-commutation | Partly (same as #4). |
| Th.3 | Rank-d non-existence with J=0 | Resolved by scope. |
| Th.4, Th.5 | Own frequency; ±6 | Resolved. |

## Scope honesty
The class is narrow: small-diameter graphs at the stated W. Among real graphs it so far contains only BlogCatalog, and BlogCatalog's membership rests on 200 sampled sources (AUDIT: eccentricity is a lower bound on the diameter). That does not prove completeness. An all-sources BFS diameter is cheap and must be computed. The plan says rungs 1–3 apply "only" in the class, which is honest. But Discussion item "what it means for sparse networks at practical windows" must not extrapolate optimum-based claims to them. Report the measured J=0 shares (l.191) in the main text, so readers see that 5 of 6 benchmarks are outside the class.

## Recommendation
**Minor revision of the plan.** The structure is sound and both round-5 blockers are addressed in design. What "results will support it" requires (Shapley table, rung 2′→3 gap, budget-matched arm) is not judged here.

To reach "accept as is":
1. Fix l.188: "decreases toward zero without attaining it"; "at full rank" on the "only if"; state the N_ij>0 and L>W conditions.
2. Define the shift-separation operation (double-centred readout or the projection onto 1) and put it in the main readout, not only the supplement.
3. Specify the Shapley target (top-d vs full), list the toggles (six vs seven), and report level and shape separately.
4. State the functional form of the degree regression.
5. Compute BlogCatalog's exact diameter (all sources). The W range follows from it.
6. Describe the expected block model as complete in co-occurrence, not as a sparse case.
7. Write the rung-4 ±6 sentence as a stated gap unless it is measured.
