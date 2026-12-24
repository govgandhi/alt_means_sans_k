# Rescoping plan (combined 2026-12-23, for the owner's review)

This is the plan for a proposed **rescoping** of the paper, not the project's plan. There is no
project plan file (owner, 2026-12-23). Nothing here is approved.

Combined from `archive/PLAN_smooth.md` (v1, 2026-12-18) and `archive/PLAN_final.md` (v2, the
same day, after review rounds 5–6). Where they differed, v2 wins. The step-by-step checks behind
each choice are in `AUDIT.md`. The reviews are in `support/reviews/`. `LEDGER.md` is an earlier
claim ledger and disagrees on scope (see "Open decisions").

## Goal
How network information gets into the angles and norms of random-walk SGNS embeddings.
- **Angles:** a short review in one formulation.
- **Norms (new):** follow the norm–degree curve up a ladder from the idealized optimum to Gensim's
  trained vectors. At each rung, report what changes and what an exact formula says about why.

## The ladder
| Rung | Object | Exact statements available |
|---|---|---|
| 1. Full rank, idealized | x = log(J/N): infinite walks, stationary starts, fixed window, α = 1, no subsampling, exact sigmoid (Levy–Goldberg; Qiu et al.) | the center node's frequency cancels; block model: identical rows within a block; expected BA: flat |
| 2. Full rank, Gensim's counts | rung 1 with Gensim's exact finite counts; six settings toggled | block model: α adds a term that depends only on the context; uniform starts give an O(1/L) spread; subsampling keeps the form |
| 2′. Top-d truncation of rung 2 | exact, no solver | separates truncation (2→2′) from the SGNS weighting at fixed rank (2′→3) |
| 3. Rank d | numerical rank-d minimizer of the rung-2 loss, accepted under R-acc | nodes with the same context profile have the same optimal center vector, at any rank |
| 4. Gensim | trained vectors, same settings, ≥ 3 seeds | none; attribution only by intervention |

## Scope
- **Where rungs 1–3 apply:** only (graph, window) pairs whose co-occurrence graph is complete,
  i.e. the window is at least the diameter. This is the existence condition in the draft's Sec. II.B.
  Claims about optima are stated for that class only.
- **Graphs:** expected BA; an expected degree-corrected block model with heterogeneous degrees;
  BlogCatalog (W ≥ 4).
  - Other networks appear only at rung 4, with the boundary stated: Gensim's ±6 limit sets part of
    their trained vectors. That limit's effect is a stated gap, which could be measured by the share
    of scores at ±6.
- **Window 1 is outside the ladder:** 99.25% of BlogCatalog pairs never co-occur.
- **Six-network rank-d comparison:** withdrawn, because five of the six networks fail the existence
  condition at W = 5.

## Readout (the same at every rung)
- **Balanced norm** of the rung's score matrix, ‖u_i‖² = [(MMᵀ)^{1/2}]_ii. Angles: cosines of
  balanced center vectors. Never vector differences. Raw norms go in the supplement.
- **Split into three parts, reported separately:**
  - the projection on the constant direction (the −log k shift);
  - the top-d singular directions;
  - the rest.
  Only the top-d part is compared across rungs.
- **"Information" in a norm:** the part of the readout explained by a named graph statistic
  (degree, then specificity, community).
  - Fit: a natural cubic spline in log degree, with knots at the degree-bin edges. Report R² and the
    residual variance per rung.
  - This is descriptive, not causal. Specificity is a function of J.

## Rung-2 attribution
- **Method:** all 2⁶ = 64 subsets of the six toggles, on BlogCatalog and on the expected block model.
- **Toggles:**
  1. finite L with uniform starts;
  2. shrinking window;
  3. subsampling with minimum count;
  4. α = 0.75;
  5. context exclusion;
  6. sigmoid read-out.
- **Output:** a Shapley change per toggle and degree bin on the top-d readout, with level and shape
  reported separately, plus the largest pairwise interaction.
- **Fallback:** forward and reverse orders, with their difference as the interaction bound.

## Rung 4: what Gensim changes
- **Corpus reuse:** fresh walks against a reused corpus, at equal total walks (the budget-matched
  arm, with its rule written first). Until that run exists, the reuse effect is "not attributed".
- **Unfinished optimization:** BlogCatalog, epochs 5–20, fresh walks.
- **Accounting:** the sum of the two effects is compared against the gap; what remains is a stated
  gap (e.g. the Schakel–Wilson high-degree excess, slow low-degree nodes).

## Paper structure
- **I. Introduction.** Current paragraphs 1–2. Then:
  - lengths need a convention;
  - the ladder;
  - the scope;
  - the contributions: (i) exact finite-L Gensim counts; (ii) the existence condition;
    (iii) same context profile → same optimal center vector at any rank; (iv) per-setting Shapley
    attribution; (v) the intervention split at rung 4.
  - Cite Fan 2026 and Hashimoto 2016 for the decomposition idea; claim no priority for it.
- **II. Formulation:**
  - the loss and optimal scores;
  - rung 1 as the Levy–Goldberg/Qiu limit;
  - rung 2, exact counts;
  - the existence condition;
  - rung 2′;
  - rung 3 with R-acc;
  - the balanced readout and spectral split;
  - boundaries (±6, window 1).
- **III. Angles (review):**
  - expected block model: community sets direction at rungs 1–3;
  - rung 4: E10, stated with its frozen rules R1–R4 and the three small, sparse communities that fail.
- **IV. Norms up the ladder.** Expected BA, expected block model, BlogCatalog. Per rung: the curve
  and the residual variance after degree; for rung 2, the Shapley table. Figs. 2–3.
- **V. What Gensim changes.** The two interventions and the unexplained part. Fig. 4.
- **VI. Discussion.**
  - Results grouped by status.
  - Relation to Arora, Oyama, Murray, Zhang–Lu–Shai, Hashimoto, Fan.
  - The existence boundary for sparse networks at practical windows.
- **Supplement:**
  - link prediction (current-commit runs only; rule outcome as written; the 12-02 runs excluded);
  - raw norms;
  - windows 3, 7, 10;
  - the double-centred readout.
- **Fig. 1:** v2 kept the current Fig. 1. That is now open: see issue #80.

## Carries over
Eqs. 1–4; App. A–B (App. A must say which loss each check validates); the BlogCatalog rank-d
optimum and epoch runs; the fresh-walk expected-BA runs.

## To compute
- full-rank rungs and the 64 subsets on BlogCatalog and the expected block model;
- rung 2′;
- rung 3 for the block model;
- the budget-matched fresh arm;
- the E10 restatement.

## Provenance before writing
Regenerate every figure input into a tracked `results/` path. Restore `results/overnight/rules.json`
and BlogCatalog's `stats.json`. Commit `paper/rescope/` if it is kept.

## Open decisions (owner)
1. **Whether to rescope at all.** The draft `main.tex` still has the old structure.
2. **Graph set.** This plan uses three graphs; `LEDGER.md` proposed all 90 benchmark graphs plus
   BlogCatalog, grouped by family. These conflict.
3. **Murray et al.'s window-1 setting.** Keep it only as a boundary condition?
4. **Fig. 1.** Current data figure, YY's conceptual figure (issue #80), or both.
