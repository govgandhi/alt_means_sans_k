# Claim–evidence ledger for the rescoped paper (v2, 2026-12-18, not approved)

Scope (PR #74): how random-walk SGNS embeddings encode graph properties in angle and norm; one formulation; angle mostly review, norm new.
Writing: newman-pre-writing (wins on conflict), then pre-writer.
Revised after three reviews (support/reviews/round3_*.md). Supporting checks: support/theory_check.md, support/prior_art.md, support/repo_facts.md.

## Rules every piece of evidence must meet

1. One claim per panel; no exploratory panels in the main text.
2. Graph set fixed before results: every graph in `data/external/dclp_benchmark/raw` (90) plus BlogCatalog, largest connected component, undirected, unweighted. No graph dropped after looking. Graphs whose optimum fails acceptance or whose target does not fit in GPU memory are listed with the reason, and their degree distributions are compared to the accepted set (to expose selection).
3. Families reported separately: Facebook100 (41 graphs), Gnutella (7), all others. A cross-graph claim passes only on a sign test across families and no family failing in majority.
4. Rule before run, approved by the owner; a failed rule is reported as failed with counts.
5. One protocol at every level: Gensim defaults, uniform starts (10 walks × 80 steps per node), d = 100, read-out loss of App. A. The block-model results use stationary starts because the exact result needs them; the text says so and carries the O(1/L) difference.
6. Only norms and cosines are compared across levels. Balanced factors leave an orthogonal rotation free, so vector differences are never used.
7. Trained vs optimum compared only where the optimum's scores lie inside Gensim's ±6.

Levels: O∞ (full-rank pointwise optimum, closed form), O_d (rank-d optimum of the expected read-out loss, numerical), T (Gensim).

## Claims

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| C1 | Gensim's loss on walks has an exact expectation with closed-form counts J, N at finite L, shrinking window, subsampling, min count, any α, context exclusion. | exact | Eqs. J, N; App. A; brute force 2e-13 | exists |
| C2 | Levy–Goldberg Eq. 6, NetMF Thm 2.3, Davison Lemma S9 are limits of this loss. | exact + cite | support/theory_check.md 1–3 | exists |
| C3 | Expected DCSBM, stationary starts: full-rank optimal score = block term + (1−α) log θ_j + Gensim's context-exclusion term; centre directions depend on block only, up to that term. | exact | theory_check 5; size of the correction at n = 10^4 | correction size [TODO compute] |
| C4 | Community direction survives the rank limit and training on expected DCSBMs. | tested | Fig. 2(a): pre-fixed DCSBM grid; existing E10 (17 of 20 communities); BlogCatalog shown as one illustration only after a multi-label rule is fixed | [TODO grid run] |
| C5 | At any rank and under all of Gensim's sampling rules, the optimal center vector depends on a node only through its context distribution p(·|i); frequency S_i cancels (each row of J and N is S_i times a function of p). Replaces the earlier, wrong claim that frequency returns through the rank limit's weights. | exact | main.tex Eq. row-loss; support/reviews/round4_theory.md R1; scratchpad/freq_invariance.py | exists |
| C6 | Expected BA: with degree-proportional starts every optimal vector is identical; with uniform starts the spread is O(1/L) (5e-4 at L = 40); trained norms vary with degree. | exact + run | theory_check 6; results/paper_figs/fig1c_fresh.json, optimum_ba_uniform.json (tracked, 5e178b8) | exists |
| C7 | Description: shape of the optimal norm–degree curve on every accepted graph. | descriptive | Fig. 3(a) | [TODO run] |
| C8 | On planted factorial graphs the order of optimal norms across cells matches the order predicted from community size, frozen before solving. On real graphs, Spearman(norm, specificity at fixed degree) is reported as description only, because both are functions of J. | tested (planted) + descriptive | E39 (passed, balanced); E40 (failed in centred scores); BlogCatalog E34 P1/P2 failed | report failures |
| C9 | Trained norms approach the optimal norms as training proceeds (fresh walks). | tested | Fig. 4(a), per graph | [TODO run] |
| C10 | Trained norms of low-degree nodes fall short of optimal ones; reported for reused and fresh corpora, per family. | tested (count) | Fig. 4(b); 6 graphs exist (fig2_ratios.json, reused only) | [TODO run] |
| C11 | Reusing one corpus adds an excess on the expected BA graph, removed by fresh walks; per setting. | tested | fig1c_fresh.json; SW top bins already fail (−25%) | budget-matched arm [TODO run] |

Cut: window-1 claim (no result file; owner said ignore window 1; one boundary sentence remains without a number). Link prediction (underpowered, pilot rule failed) moves to the supplement with its rule outcome, or is dropped.

## Rules (drafts; owner sets final values)

- **R-acc:** 5 starts; every node's balanced norm agrees across starts within 0.5%; else "not accepted". If over budget: 3 starts on graphs above 10^4 nodes, stated.
- **R-C4:** on the pre-fixed grid, pass if AMI(T) ≥ AMI(O_d) − 0.05 in ≥ 90% of grid points and AMI(O_d) > AMI(degree-only k-means) + 0.1 there.
- **R-C8:** planted factorial graphs; any inversion of the frozen cell order = fail.
- **R-C9 (convergence):** fresh walks, fixed learning-rate schedule family (same initial and final rate, epochs 5, 10, 20, 40), 3 seeds; bins merged to ≥ 20 nodes; σ = seed SD of bin median. Pass for a graph if |gap| decreases monotonically over the four budgets in every bin where |gap(5)| > 2σ, and a fit gap(E) = a + b E^{-c} gives |a| < 2σ. Claim passes on the family sign test (p < 0.01). Fallback written now: if R-C9 fails, u* remains the exact optimum but not the limit of training, and the paper states the decomposition as a comparison, not a limit.
- **R-C10:** shortfall if the upper 95% seed interval of T/O_d < 1 in the lowest resolved bin; counts per family, for reused and fresh arms. No pass threshold: a count.
- **R-C11:** per setting, pass if removal > 50% in every bin; outcomes reported per setting.

## Runs (coordinate with "Graph embedding evaluation framework")

Compute estimates (support/reviews/round3_feasibility.md, extrapolated): O_d ≈ 34 GPU-h per start over 91 graphs (≈ 170 GPU-h for 5); Gensim ≈ 215 core-h for 3 seeds × {reused, fresh} × epochs. Risks: target.py needs ≈ 60 GB at n ≈ 26k, W = 10 (check before the largest graphs); /nobackup quota; torch builds differ between ash and ember.
Schedule: spec approval and provenance 12-18/19; one O_d sweep + Gensim 12-19 to 12-21; decision 12-22; remaining runs 12-23 to 12-26; writing 12-27 to 12-30. Cut order: extra starts on large graphs, epoch 40, C3 correction (stated gap), C4 real-graph illustration.

## Provenance to fix before writing

Restore results/overnight/rules.json and blog stats.json (deleted in working tree); commit paper/rescope/ and its support files; data/external and result arrays are gitignored, so archive inputs (PROVENANCE) somewhere durable.
