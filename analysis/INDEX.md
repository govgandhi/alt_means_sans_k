# analysis/ index (2026-12-05; updated 2026-12-06)

Start from `paper/current/PLAN.md`; every live file below serves one of its points.
Read only the **Live** files unless a task names another. Where a file disagrees with PLAN.md,
PLAN.md wins.

## Live: the current paper (GG_draft)

| File | PLAN point | What it is |
|---|---|---|
| `evidence_inventory.md` | all | **Master evidence ledger**: every result, its strength and file. Read first. |
| `findings_for_draft.md` | 2–3 | Older ledger (2026-11-20) that PLAN.md cites; superseded by the inventory. |
| `training_part_findings.md` | 3–4 | BlogCatalog training part: smooth walk, lag, two channels. Primary write-up. |
| `blogcatalog_split_findings.md` | 3.2–3.3 | Optimum vs remainder split on BlogCatalog. Primary write-up. |
| `structure_noise_split.md` | 3.1 | DCSBM split (structure vs noise). |
| `dcsbm_exponent_protocol.md` | 3.1–3.2 | Degree only in context vectors, at the predicted rate. |
| `sampled_target_stage0_protocol.md` | 2.4, 3.2 | Expected loss on a sampled graph: Gensim loss check, rank-d optimum checks. |
| `ba_turnover_theory.md` | 2, 4 | BA training theory log (2461 lines). Read its status block at line ~2054 ("STATUS 2026-11-20") first; do not load it whole. |
| `norm_theory_notes.md` | 4.3 | Step-size hub cap (PR #62). |
| `mode_interaction_protocol.md` | 2.3, 4.1 | BA noise modes. |
| `overnight_spec.md` | 4 | Frozen rules of the 2026-12-04 overnight runs (clock test: failed across degree bins). |
| `linkpred_protocol.md` | — | 2026-12-02 link-prediction test. **Set aside 2026-12-06** (owner): no check that trained and optimal curves differ at the settings tested; results in `results/sampled_target/linkpred/` must not be cited. Replaced by PLAN 5.3. |
| `downstream_tasks_survey.md` | 5.3 | Literature survey of norm-sensitive downstream tasks (T1–T7), with verification level per source. |
| `paper_narrative.md` | — | Working narrative; subordinate to PLAN.md. Its §5 clock framing failed on 2026-12-04. |
| `evidence_design.md` | — | Figure and gate run plan; subordinate to PLAN.md; used by `scripts/factorial/`. |

## Reference: YY's embedding-geometry branch (PR #69); open item in PLAN (draft 2026-12-09), exploratory

`community_radius_*.md`, `embedding_geometry_review_brief.md`, `embedding_geometry_synthesis.md`,
`sgns_saturation_{protocol,findings}.md`, `hub_geometry_animation.html`, `why_embedding_norms_peak.html`.
Community recovery and peaks at the exact optimum. `sgns_saturation` may bear on PLAN 2.4.

## Old manuscript (`paper/archive/20261207_norm-turnover/main.tex`, norm turnover / prospective validation)

PLAN.md leaves this direction out. The manuscript moved to `paper/archive/20261207_norm-turnover/` on 2026-12-07 (before then it was
`paper/current/`, and older notes, reports and mock reviews still use that path). The notes stay in place because results READMEs,
scripts and a hash manifest (`prospective_validation_protocol.md`) point at them by path. Do not use
their numbers in GG_draft without re-verification.

- Prospective validation: `prospective_validation_protocol.md`, `prospective_validation_protocol_addendum.md`, `prospective_baselines.md`
- Negative sampling: `negative_sampling_control_protocol.md`, `negative_sampling_revalidation_protocol.md`
- Audits: `issue20_realized_graph_audit.md`, `realized_graph_audit_protocol.md`, `issue31_prior_theory_audit.md` (still useful for PLAN 5.1 attribution)
- Subsampling and trajectories: `subsampling_origin_{protocol,findings}.md`, `training_trajectory_{protocol,findings}.md`
- Windows: `window_comparison_{findings,reproduction}.md`, `window_optimization_amendment.md`, `window_training_exploration_{protocol,findings}.md`
- Identifiability: `norm_identifiability_{protocol,findings}.md` (four-node counterexample)
- Gauge: `factor_balance.md` (PLAN needs only the two-line balanced split)
- Prior work: `norm_prior_work.md` (2026-11-23). Contains citation errors recorded in the repo
  `MEMORY.md`; use the ledger under PLAN 1.2 in `GG_draft/main.tex` instead.

## Archived (`archive/analysis_superseded/`)

- `ba_turnover_mechanism_protocol.md`: never frozen; replaced by the iterations in `ba_turnover_theory.md`.
- `norm_front_findings.md`: single-seed exploration; replaced by `ba_turnover_theory.md` and `training_part_findings.md`.
- `clock_test_protocol.md`: never run; the clock test ran under `overnight_spec.md`.

## Archived code (`archive/s1_hyperbolic/`, 2026-12-05)

- `s1_theory.py` and its `results/split/s1/` outputs: the hyperbolic S1 panel (PLAN leaves it out). It built
  pair counts from stationary walk starts without subsampling; the reference target is
  `scripts/sampled_target/target.py`. Its DCSBM solver-validation files stay citable there.

## Archived (`archive/f_specificity_test/`, 2026-12-06)

- `within_degree_protocol.md`, `f_specificity_spec.md`, their scripts and results: specificity vs shortfall at
  fixed degree (BlogCatalog; F training). Off the paper's current question; results kept in the protocol files.

## Archived plan (`archive/plan/`, 2026-12-06)

- `PLAN_2026-11-29.md`: the plan of 2026-11-29 (revised 11-30), replaced by the 2026-12-06 rewrite of
  `paper/current/PLAN.md`; its Section 0 lists what changed.

## Archived manuscript (`paper/archive/20261207_norm-turnover/`, 2026-12-07)

- The old manuscript and its supplements (`main.tex`, `supp.tex`, `factor_balance.tex`, `norm_geometry_supplement.tex`,
  `note.tex`, `norms_community_discussion.tex`), formerly `paper/current/`. The GG draft took its place as
  `paper/current/`. Notes, reports and mock reviews dated before 2026-12-07 that cite `paper/current/` mean this folder.
- Superseded draft figures `fig1_problem.pdf` and `fig_linkpred.pdf` (replaced by `fig1_problem_v2.pdf` and
  `fig3_linkpred.pdf`) are in `paper/archive/20261207_superseded_figures/`.
