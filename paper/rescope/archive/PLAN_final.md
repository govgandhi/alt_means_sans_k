# Rescope plan, v2 (2026-12-18): every round-5 objection answered at plan level

Goal (unchanged): how network information gets into the angles and norms of random-walk SGNS embeddings. Angles reviewed; norms followed up a ladder from the idealized optimum to Gensim.
Inputs: paper/current/main.tex; AUDIT.md; support/reviews/round5_referee.md, round5_theory.md.
New since v1: the existence condition is in the draft (main.tex, Sec. II.B: the optimum exists at full rank iff the co-occurrence graph within W steps is complete, i.e. W ≥ diameter; at any rank when it is complete).

## Scope rule (from the existence condition)
Rungs 1–3 are reported only for (graph, window) pairs whose co-occurrence graph is complete. Every claim about optima is stated for that class. Networks outside it appear only at rung 4, with the boundary stated: their trained vectors are set partly by Gensim's ±6 limit, not by the objective.
Graphs: expected BA; an expected degree-corrected block model with heterogeneous degrees (sparse in expectation, complete co-occurrence); BlogCatalog (W ≥ 4). Other benchmark networks enter rungs 1–3 only if they satisfy the condition at the stated window (to be counted later; not needed for the structure).

## Objection → fix

| # | Round-5 objection | Fix in the plan | Status |
|---|---|---|---|
| 1 | Full-rank balanced norm is dominated by the −log k shift and the n−d small directions; rung 1–2 not comparable with rank d | Readout at every rung = balanced norm plus its spectral split: top-d singular directions vs the rest (M is not symmetric, so singular values, not eigenvalues). Only the top-d part is compared across rungs. Add rung 2′ = top-d truncation of the rung-2 matrix (exact, no solver). Rung 2→2′ = truncation; 2′→3 = SGNS weighting at fixed rank. Report shift and remainder separately on BlogCatalog (singular-value ladder) | fixed in plan; theory check showed the split is needed (31% top direction, 41% beyond 10 on BA toy) |
| 2 | Rung 3 called exact; existence at rank d unproved | Existence now proved where co-occurrence is complete (draft Sec. II.B), and rungs 1–3 are restricted to that class. Rung 3 called "numerical rank-d minimizer, accepted under rule R-acc"; failures listed by name | fixed |
| 3 | E10 needs seeds, a rule written before, the three failures named | State E10 as run, with its frozen rules R1–R4 and the three small sparse communities that fail | fixed in text plan |
| 4 | Rung-2 toggles do not commute | All 2⁶ = 64 subsets on BlogCatalog and on the expected block model (deterministic; 64 dense decompositions at n ≈ 10⁴); per-toggle Shapley change per degree bin, largest pairwise interaction reported; fixed order only as figure strip. Fallback: forward and reverse orders with their difference as the interaction bound | fixed in plan |
| 5 | "What information enters" undefined | Defined once: the part of the norm readout explained by a named graph statistic (degree; context specificity, the KL of a node's window-W context distribution from the marginal; community). Per rung: binned curve plus variance of norm left after regressing on degree. Descriptive, not causal; specificity is a function of J and is stated as such | fixed |
| 6 | BlogCatalog alone is the densest, least typical case | Add the expected heterogeneous block model at all rungs; BlogCatalog stated as one exact case study; no generalization beyond the class | fixed |
| 7 | Cross-network claim (T-024): seeds, budget match, Bitcoin OTC 4.3%, failed model-graph rule | The six-network rank-d comparison is withdrawn: five of six fail the existence condition at W = 5. Those networks appear at rung 4 only. Bitcoin OTC sentence removed with it; failed overnight rules reported as failed | fixed (by scope) |
| 8 | Fresh-walk arm not budget-matched | Budget-matched rerun with its rule written first; until then reuse is "not attributed". Report the two interventions' sum against the gap; residual = stated gap | fixed in plan; needs one run |
| 9 | Novelty narrow | Contribution paragraph lists exactly: (i) exact finite-L Gensim counts; (ii) existence condition (co-occurrence graph, diameter); (iii) same context profile → same optimal center vector at any rank; (iv) per-setting Shapley attribution; (v) intervention split at rung 4. Cite Fan 2026 and Hashimoto 2016 for the decomposition concept; no claim to it | fixed |
| 10 | App. A validates the counter loss, solver minimizes the update read-out | App. A states which loss each check validates; all rungs from 2 on use the read-out | fixed |
| 11 | Link prediction: exclude 12-02 runs, report "optimum better" where the rule says so | Supplement only, current-commit runs only, rule outcome as written | fixed |
| 12 | Provenance silent | Every figure input regenerated into a tracked results/ path before submission; restore rules.json and blog stats.json | fixed in plan |
| 13 | Feasibility (seeds × six graphs, starts) | Removed by #7: rung 3–4 comparisons only on three graphs; rung 4 seeds on six for Fig. 1 only | fixed |
| 14 | "Own frequency never enters" too strong (theory) | Worded as: nodes with the same context profile have the same optimal center vector at any rank | fixed |
| 15 | ±6 convention | Rejected | fixed |

## Round-6 items (referee: minor revision of the plan)

| # | Item | Resolution |
|---|---|---|
| 6.1 | Existence wording in main.tex | Fixed: "falls towards zero without reaching it" (I had written "decreases without bound", which was wrong); "only if" restricted to full rank; conditions L > W and N_ij > 0 stated; rank-d non-existence not claimed |
| 6.2 | Top-d split does not remove the −log k shift | Main readout gets a second component: the projection of the score matrix onto the constant direction (the shift) is reported separately from the double-centred remainder; both at every rung |
| 6.3 | Shapley spec | Computed on the top-d (rung 2′) readout, on six toggles: finite L with uniform starts; shrinking window; subsampling with min count; α = 0.75; context exclusion; sigmoid read-out. Level (mean over nodes) and shape (curve minus its mean) reported separately |
| 6.4 | Form of the degree regression | Norm on log degree, natural cubic spline with knots at the degree-bin edges; report R² and residual variance per rung; specificity entered after degree, same form |
| 6.5 | BlogCatalog diameter | Already exact, not sampled: the BlogCatalog check used full boolean powers of the adjacency matrix over all pairs (all pairs within 4 hops). The 200-source sampling applied only to the five benchmark networks |
| 6.6 | Expected block model adds heterogeneity, not sparsity | Described that way; the sparse case is outside the class by the existence condition, and said so |
| 6.7 | "Rung 4 set partly by ±6" untested | Written as a stated gap; measurable later by the share of trained scores at the ±6 limit |

## Paper structure
- I. Introduction: current paras 1–2; lengths need a convention; the ladder; scope = graphs whose co-occurrence graph is complete; contribution list (#9). Fig. 1 kept.
- II. Formulation: loss and optimal scores; rung 1 as the Levy–Goldberg/Qiu limit; rung 2 exact counts; existence condition; rung 2′ truncation; rung 3 minimizer and R-acc; balanced readout and spectral split; boundary conditions (±6, window 1).
- III. Angles (review): expected block model; community sets direction at rungs 1–3 (exact, context-exclusion caveat) and rung 4 (E10 with rules and failures).
- IV. Norms up the ladder: expected BA, expected block model, BlogCatalog; per rung the curve, the degree-residual variance, and for rung 2 the Shapley table. Figs. 2–3.
- V. What Gensim changes: two interventions against the rung-3 optimum; unexplained part stated. Fig. 4.
- VI. Discussion: results by status; relation to Arora, Oyama, Murray, Zhang–Lu–Shai, Hashimoto, Fan; the existence boundary and what it means for sparse networks at practical windows.
- Supplement: link prediction, raw norms, windows 3, 7, 10, double-centred readout.

## Remaining runs (not planned in detail here)
Full-rank rungs and 64 subsets on BlogCatalog and the expected block model; rung 2′; rung 3 for the block model; budget-matched fresh arm; E10 restatement.
