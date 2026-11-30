# alt_means_sans_k — project grounding

Research repo (Gov Gandhi; collaborators Sadamori Kojaku, Yong-Yeol Ahn) being finished as a paper
for the PRE special collection "Network Science for Understanding AI" (editors Jankowski, Radicchi,
Loureiro). **Confirm interest by 2026-09-01; submit by 2026-12-31 (internal target: Oct–Nov).**

## The paper (current thesis)

*"Degree Information and Norm Turnover in Random-Walk Network Embeddings"* — norm turnover
(inverted-U of embedding norm vs degree/frequency) as a competition of two forces:
- **Exposure** (number of positive SGD updates; rising branch — an *optimization* effect)
- **Context specificity** (KL of a node's context distribution from the marginal; falling branch —
  the *objective's* structural signal)

Population theory: exact radial–angular factorizations under the DCSBM; at unigram negative
sampling the SGNS optimum is degree-free (θ cancels); α≠1 adds a context-side log-degree term.
Norms are only defined given a gauge (tied or balanced factors) — every norm claim names its gauge.
Preregistered validation passed: frozen predictions on unseen graph families + NetScience; median
peak error 0 bins, 8/9 within one bin, pooled Spearman 0.881.

## Where things live (branch map)

- **`main` is the working branch** (as of merge commit 325ab07, 2026-08-18): it now contains the
  real paper — `paper/current/main.tex` is the REVTeX norm-turnover draft — plus the 5 simulation
  scripts (`scripts/simulate_*.py`, `prospective_norm_turnover.py`), all results
  (`results/{turnover_surface,prospective_validation,gensim_threshold_sweep,exact_center_exposure,
  norm_frequency_simulation}/`), `analysis/prospective_validation_protocol.md`, and
  `paper/current/note.tex` (the D1–D7 derivation program + E1–E3 experiment strategy).
  `references.bib` carries both papers' citation-key sets (merged by key; snapshot won collisions).
- `paper/archive/20260813_pre-pivot-main.tex` — the January 2026 draft ("Why Node2Vec Resists
  Theoretical Analysis"), **refuted by audit** (double-subtraction error: it subtracts marginals
  already divided out of C; the true PMI = log C + const; its "PMI makes degree additive" claim
  predicts the wrong sign). Archived; never build on it.
- `origin/norm-turnover-paper-snapshot-2026-08-14` — frozen record of the Aug 14 draft; do not
  develop on it. `origin/backup/2026-08-13` — old notebook checkpoints only; no experiment data.
- Day-to-day: work on `main`; use short-lived feature branches + PRs for risky changes.
- 2023–2025 notebooks on main: treat all headline numbers as **untrusted** unless re-verified —
  a 2026-08 audit found unseeded single runs, tautological ablations, stale checkpoints, and
  selective reporting throughout. Details in the collaborator brief (below).

## Key references

- **Paper plan (read first when deciding what to work on):** `paper/drafts/GG_draft/PLAN.md`
  (agreed 2026-11-29). It supersedes the thesis summary above. Every experiment, derivation and
  draft edit must serve one of its numbered points; change the plan file before changing course.

- Collaborator brief (project state, audit findings, literature landscape):
  https://claude.ai/code/artifact/ebca05bd-d7e8-4f43-aaad-bbe62da00c7e
- First-principles derivation with assumption ledger: `~/norm_degree_derivation.md`
  (Routes A/B, closed form KL_i = log 2m − log d_i − ⟨log d_j⟩_{j∼i})
- Prior art boundary: "degree biases walk embeddings" is Residual2Vec's premise (Kojaku et al.,
  NeurIPS 2021) — the contribution is the quantitative law + mechanism + preregistered validation,
  never the qualitative observation. Angle=community is known (Qin–Rohe 2013; GRDPG 2022;
  Kojaku et al. Nat. Comms 2024).

## Environment

- `uv` project (Python ≥3.13) with pytest scaffold (`make test`); `dependencies = []` is still
  mostly empty — the snapshot's scripts need numpy/scipy/networkx/gensim (check per script).
- Legacy conda envs (`environment.yml` py3.9 CUDA, `environment_gensim.yml`) are for the old
  notebooks only; will not solve on Apple Silicon.
- `libs/` submodule dirs are empty gitlinks (no .gitmodules); upstreams live under
  github.com/skojaku (node2vec, LFR-benchmark, BeliefPropagation, embcom, …); SHAs via
  `git ls-tree -r HEAD | grep 160000`.
- Old cluster data paths (/nobackup/gogandhi/…, /l/research/gogandhi.NOBACKUP/…) are unreachable;
  policy: regenerate, don't recover.

## Open work (as of 2026-08-18)

1. Merge the snapshot branch into main (paper + scripts + results).
2. Adversarial referee pass on the *new* draft (the January draft also looked fine until audited).
3. Angle-purity test — does degree leak into embedding *directions* (anisotropy)? Missing from the
   draft; cheapest remaining high-value experiment.
4. Free predictions to consider adding: node2vec p (return parameter) should dial norms; p/q ≠ 1
   norms should track the biased stationary measure.
5. Rewrite collaborator brief around the discovered draft; Sept 1 confirmation to editors.

## Conventions

- Workflow: branch off main (`exp/…`, `paper/…`, `fix/…`), commit on the branch, PR into main.
  **Do not request reviewers on PRs**; the owner adds `skojaku` (Sadamori) or `yy`
  (YY Ahn) when a review is needed (owner's instruction, 2026-11-11).
- Commit only when asked (owner's preference: ~daily, not per-change).
- Reproducibility: seeded, config-driven, `make all`-style regeneration; every figure traces to a
  script; every number traces to a source (see ~/.claude/CLAUDE.md standards).
- Never present notebook numbers from 2023–2025 without re-verification against the audit notes.
- **Paper statement types (owner's rule, 2026-11-12).** Only three kinds of statement go in the paper:
  1. *Exact results*: derived or computed without training (e.g., the optimum is flat on the
     expected graph).
  2. *Tested predictions*: a curve derived from theory and compared with training, with the
     pass/fail rule written down before running (as in `analysis/prospective_validation_protocol.md`).
  3. *Stated gaps*: "theory gives X, training gives Y, and we can't explain the difference",
     reported as a finding, not chased.
  No experiment without a theory prediction attached; this stops the goalposts moving.
