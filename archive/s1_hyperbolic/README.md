# S1 (hyperbolic) exact-theory panel — archived 2026-12-05

`s1_theory.py` computed expected pair counts with walks started from the stationary distribution and
without subsampling. The training corpora start 10 walks at every node and subsample, so these counts are
not the reference target; use `scripts/sampled_target/target.py` (`expected_counts`) instead. PLAN.md
leaves the hyperbolic graph out of the paper. Archived, not deleted.

`results/validate_dcsbm_solve*.json` record the rank-d solver's validation on the expected DCSBM (exact
answer known); `analysis/findings_for_draft.md` cites them at this path.
