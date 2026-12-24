# Round 5 referee report on paper/rescope/PLAN_smooth.md (2026-12-18)

Basis: PLAN_smooth.md, AUDIT.md, support/theory_check.md, support/prior_art.md (grep-level for the last three), mock meta-review 2026-12-17. main.tex not re-read in full. No computations run; statements about spectra below are derivations, not checked numerically.

## Ground rules — holds with fix
Fault: "balanced norm of the rung's score matrix" is one readout only formally. For a symmetric full-rank M, [(MMᵀ)^{1/2}]_ii = [|M|]_ii sums |λ| over all n eigendirections, including the n−d small ones and the negative ones that no rank-d SGNS can represent (theory_check §8: not node-local).
Fix: define the readout for every rung as balanced norm *and* its spectral split: top-d part (|λ| ranked) vs remainder, plus negative-eigenvalue share. State in Sec. II.E that only the top-d part is comparable to rungs 3–4.

## I. Introduction — holds
Replacing "optimum + remainder" by a ladder removes the circular-remainder objection (T-025) as framing. Keep one sentence saying the rung-4 gap is still defined by subtraction and is attributed only by intervention.

## II. Formulation — holds with fix (probe 1)
Fault 1 (main). At rung 1 the expected-BA norm is √(log k) = 1.269 at k = 5 (AUDIT step 1). That number is the shift: x = PMI − log k·11ᵀ, and the rank-1 shift term has eigenvalue ≈ −n log k, which contributes ≈ log k to every diagonal entry of |M|. So the rung-1/rung-2 full-rank norm is dominated by a constant plus the n−d tail; a rung-1 vs rung-3 comparison would mostly measure truncation and the shift, not "network information". A referee will say the flat BA rung 1 is trivially flat for this reason.
Fix: (a) report full-rank norms with the shift and the PMI part separated (eigenvalue ladder plot, BlogCatalog, rungs 1–2); (b) insert the truncated rung "2→3": top-d |λ| truncation of the rung-2 matrix (exact, no solver), so the rung-3 change splits into *truncation* (exact) and *SGNS weighting at fixed rank* (solver vs truncation). Without (b) the full-rank rungs are not linked to rank d.
Fault 2. "Exact" at rung 3 is a numerical minimizer; existence at rank d is unproved (theory_check §7a). Fix: call it "numerical rank-d minimizer, accepted under rule X", and list graphs that fail (Cora, AS) as failed, not hollow-and-silent.

## III. Angles — holds
Review is fine and correctly credited (Qin–Rohe, Davison S9, Kojaku 2024). Fix: E10 "17 of 20 communities" needs seeds and the rule written before; state the 3 failures.

## IV. Norms up the ladder — holds with fix (probes 2, 3, 5)
Fault 1 (toggle order). The six toggles do not commute (α and context exclusion both act on the negative term; subsampling changes counts that α re-weights; sigmoid read-out rescales everything after). A single fixed order assigns interaction terms to whichever toggle comes later.
Fix: compute all 2⁶ = 64 subsets on BlogCatalog (deterministic; cost = 64 dense eigendecompositions at n≈10k, feasible) and report per-toggle Shapley change per degree bin plus the largest pairwise interaction; show the fixed order only as the figure strip. If 64 is unaffordable, report forward and reverse orders and state the difference as the interaction bound.
Fault 2 ("what information enters"). Undefined. "Change in the norm–degree curve" measures degree-conditioned mean norm only; it cannot say *which* graph property entered.
Fix: define operationally, once: information = the part of the readout explained by a named graph statistic (degree; specificity/KL row of the window-W transition, already exact in the project; community). Report, per rung, the binned curve and the residual variance of norm after regressing on degree, so "new information" means variance not carried by degree. Keep it descriptive, not causal.
Fault 3 (scope). Full rank on BlogCatalog alone among real graphs is acceptable *as an exact case study* only if the text says so and does not generalize; BlogCatalog is the densest graph (0% never-co-occurring pairs), the least typical. Fix: owner decision 1 → omit full rank on sparse graphs (do not adopt ±6: it is Gensim's clipping, not the objective, and breaks rung purity); add one sparse expected graph (DCSBM with heterogeneous θ) at full rank so the exact case is not only dense.
Fault 4 (cross-network, T-024). Rung 3 vs 4 on six graphs with ≥3 seeds and a budget-matched fresh arm answers the objection, provided Bitcoin OTC is reported as 4.3% and the failed model-graph rule appears.

## V. What Gensim changes — holds with fix
Reuse and unfinished-optimization interventions are the right answer to the circular remainder. Fault: "fresh walks at equal total walks (exists without budget match)" — the existing run is not budget-matched, so it cannot be cited for attribution. Fix: one budget-matched rerun, rule written first; otherwise state reuse as "not attributed". Report the two interventions' sum vs the gap; the unexplained residual is the stated gap.

## VI. Discussion — holds with fix (probe 4)
Novelty a referee would credit is narrow. Not new: shifted PMI (Levy–Goldberg), NetMF (Qiu), block-constant rows (Davison), norm ≈ KL (Oyama, who already blames training for rare words), finite-corpus vs SGD split in concept (Fan 2026; Hashimoto 2016). Creditable: (i) exact finite-L Gensim pair counts (Eqs. 3–4, verified to 1e-13); (ii) exact statement that a node's own frequency never enters its optimal center vector at any rank; (iii) the per-setting attribution of the norm–degree curve (Shapley table) — no prior work has it; (iv) the intervention split of the rung-4 gap into corpus reuse and unfinished optimization. Fix: write the contribution paragraph as these four, cite Fan and Hashimoto explicitly, drop any claim to the decomposition concept.

## Earlier objections
Circular remainder: answered if V uses interventions only. Failed checks (T1, App. A read-out, loss checks, overnight rules): plan lists them as corrections — holds; App. A must also say the solver minimizes the update read-out, not the counter loss, or re-solve with one. Cross-network: answered by seeds + budget match. Link prediction: plan moves it to supplement "with its pre-written rule outcome"; must exclude the 12-02 runs and report "optimum better" where the rule says so. Provenance (T-007): plan is silent. Fix: add a line — every figure input regenerated into a tracked results/ path before submission.

## Feasibility by 2026-12-31
Doable: rungs 1–2 on BlogCatalog with 64 subsets, truncated rung, expected DCSBM, corrections, provenance. At risk: ≥3 seeds × six graphs at rung 4 plus budget-matched arm plus ≥3 solver starts per graph in 13 days on ash GPUs 0–3. Fix: fix the run list now; if late, cut to the four graphs that pass acceptance and say so.

## Overall
Major revision of the plan, not rejection. Goal intact. Two blockers: (1) full-rank balanced norms are dominated by the −log k shift and the n−d tail, so the rung 2→3 step needs an exact truncation rung and a spectral split; (2) toggle effects must be reported order-free (Shapley over 64 subsets or bounded by forward/reverse). Define "information" operationally before any run.
