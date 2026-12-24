# Project memory

Dated log of decisions, PRs and runs, oldest first (newest at the bottom).
Entries before 2026-11-12: `archive/memory_2026-11-02_to_11-11.md`.

## Step 0 figure PR #49; #46-#48 merged — user request, 2026-11-12

- Merged on GitHub with merge commits: #48 (YY: `.review.toml` enabled + `mock_review = true`)
  `4fa9ed7`, #46 `8c84320`, #47 `41c35b0` (its reviewer requests were still pending). Local
  `main` fast-forwarded to `41c35b0` without checkout. Mock review now targets the manuscript
  on main (`paper/current/main.tex`, the two-force draft), not GG_draft.
- Opened #49 `paper/step0-problem-figure` -> main (commits `6ba2a67`, `294783f`), no reviewers:
  Fig. 1 (a PNAS published, b hep-th text, c BlogCatalog, d expected BA graph with exact flat
  optimum under Gensim defaults / PNAS / Schakel & Wilson settings), `scripts/step0/`,
  85 committed runs in `results/step0/runs/`, `paper/drafts/GG_draft`. Branch is based on
  `ecf5013`; merges cleanly with current main. No CI on the repo.
- Draft claim is scoped to the expected graph; sampled graphs need their own rank-d optimum
  (TODO in GG_draft main.tex). Derivation write-up also TODO.

## 2026-11-12 — Step 0 (problem figure) and GG_draft, from the fork session

Fork session "work-orientation-fork" (local_cd488058…) built Step 0 and edited the
author's draft. (Untracked then; committed since.) `scripts/step0/` (run_all.sh,
train.py, theory.py, figure_paper.py, fetch_data.py with SHA-256 checks),
`results/step0/` (runs/, fig1_problem.{pdf,png}, theory_ba.json, checks.json),
`paper/drafts/GG_draft/` (main.tex intro + Fig. 1). Rebuild from downloads was
byte-identical; figure redraw pixel-identical (per that session).
Fig. 1 panels: (a) Murray et al. published org vectors (PNAS settings only; career
paths not public); (b) hep-th abstracts (Schakel & Wilson corpus); (c) BlogCatalog
(DeepWalk repo commit abe220b6; 10,312 nodes); (d) expected BA graph (N=1e4, m=5),
where Qiu's M = -log b for any T, optimum rank one, flat at 1 under all settings.
Settings: Gensim defaults; PNAS (d=300, window 1, exponent 1, 5 epochs, min_count 50);
Schakel & Wilson (d=100, window 10, sample 1e-4, 20 epochs, min_count 1); walks 10 x 80.
In (d): PNAS rises (no fall; only ~1.5 decades of degree), defaults rise-then-fall,
S&W falls. Reframed problem: "what sets the norm-frequency relation", not "explain
the U". Parked for the next figure: on the structureless control, 50 epochs flips the
curve as never-observed pairs are pushed below -6 (Gensim MAX_EXP); Gensim vs plain
SGNS check. Draft TODO: write up the Qiu/expected-graph derivation (theory.py).

## Literature review: where latent properties live in embeddings — user request, 2026-11-14

- Prompted by the user's worry that the Step 0 curve-tracking path adds complexity, not theory.
  Report: `reports/Latent properties in embedding geometry.{md,pdf}`; notes, verification and
  scripts: `research_notes/Latent properties in embedding geometry/` (see its README). Not committed.
- Scope (user's choice): network latent geometry (spectral/latent-space + hyperbolic) and SGNS /
  word-vector geometry. Optimization-dynamics theory and LLM geometry were excluded.
- Verified findings that bear on the paper:
  - The α=1 degree-free SGNS optimum on the DCSBM is prior art (Zhang & Tang TPAMI 2024;
    Davison–Morgan–Ward NeurIPS 2024).
  - Two-force account is qualitatively prior art: Murray et al. 2023 SI (Kojaku/Ahn co-authors),
    Oyama et al. 2023 App. G (inverted-U at 10 epochs, monotone falling at 100), and
    Zhang–Lu–Shai 2018 (norm–degree order reverses with epochs).
  - Davison–Morgan–Ward App. F / Thm S3 use a tied-model symmetric negative kernel in an untied
    ordered loss at α≠1 (simulation confirms); the ordered answer is context-only (1−α)log θ_j,
    matching the draft's corollary.
  - Kojaku et al. 2024 Eq. 9 has D^{+1/2} where Eq. 7 implies D^{-1/2}; ask Sadamori.
  - node2vec p alone leaves the stationary measure ∝ degree (Avena et al. 2026), so open item 4
    ("p dials norms") can't act through the marginal.
- Verdict offered: drop curve-shape cataloguing; options A (test Oyama's 2·KL law with exact graph
  KL), B (centre/context placement as exact result), C (angle purity), D (dynamics of peak). Recommended
  A+B+C. User has not yet chosen.

## PR #63 merged (paper Makefile) — user request, 2026-11-25

- YY's automated-review PR #63 (`review/paper-build-dependencies`): marks main/supp/note PDFs
  phony so latexmk checks figure changes; adds `-pdf` to the note target (no .latexmkrc, so it
  defaulted to DVI). Verified in a scratch worktree before merging: clean `make all` builds all
  three PDFs; unchanged rebuild runs 0 pdflatex; touching a referenced figure reruns main
  (main's old Makefile said "up to date"). Merged with merge commit `3f115d6`; branch kept.
- Local `main` fast-forwarded 41c35b0 → `3f115d6` without checkout.
- #61 (README: install PyMuPDF/sympy/mpmath audit pins) verified — pins match
  `analysis/realized_graph_audit_requirements.txt`; suite 144 passed + 1 skipped without them,
  152 passed with them — merged as `e405b18`; local main fast-forwarded.
- #62 (step-size norm note, 43 files) NOT merged: review incomplete. Done: ruff clean, pytest
  144+1 skip; torch/numba scripts run unpinned (`uv run --with torch`). Citation audit of
  `analysis/norm_prior_work.md`: 27 works exist; WRONG — Khodak 2018 "inverted U" (their Fig. 1
  is ‖Av‖/‖v‖ after a learned transform), Sulc 2026 "Spearman −0.80" (it is Pearson r = −0.801);
  imprecise — Murray SI S16 pages (60–64), Kunin 2021 scope, Zhang–Lu–Shai LINE crossing ~20 it,
  Wilson & Schakel is CBOW, Karkada "no frequency dependence" too strong; novelty line should
  cite Su, Ren & Veitch 2026 (minibatch-noise norm law ∝ η, opposite sign, flat in frequency).
  Script reruns and the code/claims audit were stopped by the user mid-run (no results).
  Scratch worktree of #62 left at the session scratchpad `pr62/` with partial .npz outputs.

## 2026-12-02/03 — The training part on BlogCatalog defaults (smooth walk, two channels)

Write-up: `analysis/training_part_findings.md` (status of every claim, rules, files, rebuild order).
- Smooth walk (Gensim's average update, no noise; ash A100) leaves rare nodes *shorter* than Gensim
  (0.59 vs 0.66 at degree 1): the defaults shortfall is too little optimization, not noise.
- Lag sits in rare nodes' own centre vectors (contexts frozen from epoch 0.5 predict epoch 2.5 within 0.02
  below degree 32); row curvature ∝ degree. H1 (linear at optimum), H2 (best response), H4, H5 failed.
- 30 epochs, fresh walks: norms within ~0.03 of the optimum; vectors still ~30% off-optimum.
- Objective reads specificity (KL of context profile vs q); extra degree effect (+0.41) drops to −0.08 at
  negative exponent 1 (provisional: starts differ 0.75%). Training reads frequency as a clock
  (exact: L_i = M_i f(u; p_i, V)).
- ash: work dir `/nobackup/gogandhi/alt_smooth` (uv venv, torch 2.15 cu132); use GPUs 0–3 only (owner);
  home quota is tight — keep caches on /nobackup (UV_CACHE_DIR).
- Local branch also merges YY's `claude/norm-degree-curve-hypothesis` and `research/embedding-geometry`
  (PR #69).

## 2026-12-05 — Methods section, corrected Fig. 1(d) optimum, guidance consolidation

- GG_draft Methods (Sec. II): expected loss, exact pair counts, rank-d optimum, remainder; the
  token-deletion recursion is in `supp.tex` Sec. S1. Prose rules: `.claude/skills/paper-prose/`.
- Fig. 1(d) optimum lines now come from `scripts/step0/optimum_ba.py` (Gensim tables + sigmoid
  read-out x̃ = 0.996x − 0.030): 1.304 / 1.259 / 1.275, replacing 1.31 / 1.27 / 1.28 (exact sigmoid,
  `theory.py`). `run_all.sh` runs it and passes `--optimum` to `figure_paper.py`; legend says
  "Murray et al. settings". Ledgers and PLAN 2.2 note the change; the 2.2 pass rule needs a re-check.
- `scripts/sampled_target/target.py` takes any walk-start distribution `s0` (default uniform,
  unchanged); checked against the stationary closed form.
- Consolidation: CLAUDE.md rewritten around PLAN.md; AGENTS.md points to it; `analysis/INDEX.md`
  added; superseded notes moved to `archive/analysis_superseded/`; `notebooks/laplacian_n2v_theory`
  and the unused `workflow/` template moved under `archive/`; this log trimmed (older entries in
  `archive/memory_2026-11-02_to_11-11.md`); five clean worktrees of merged branches removed
  (branches kept). Old-manuscript analysis notes stay in place (paths referenced by paper/current,
  results READMEs and a hash manifest); INDEX.md labels them.

## 2026-12-07 — Draft promoted to paper/current; PR #68 merged

- PR #68 merged into main (figures remade by `scripts/paper_figs/`, referee points addressed, `pre-review` skill,
  first review in `paper/reviews/2026-12-07_pre_review.md`).
- `paper/drafts/GG_draft/` is now `paper/current/`; the old manuscript moved to `paper/archive/20261207_norm-turnover/`. Path references in
  CLAUDE.md, READMEs, skills, analysis/INDEX.md and figure scripts updated; older notes still say `paper/current/`
  for the old manuscript (INDEX.md says so).
- Fig. 2(b): low-degree shortfall on four of six networks (BlogCatalog, wiki-Vote, ca-AstroPh, Cora); none on
  AS Internet and Bitcoin OTC; Cora and AS Internet optima fail the 0.5% start rule (`results/paper_figs/fig2_ratios.json`).

## 2026-12-18 — Fig. 1 and expected BA under uniform walk starts (cluster runs)
- All Fig. 1 Gensim runs rerun on cinder (`scripts/step0/run_fig1_cluster.sh`, 70/70); expected-BA optima solved
  numerically for uniform starts, 15/15 accepted (`scripts/sampled_target/optimum_ba_uniform.py` ->
  `results/step0/optimum_ba_uniform.json`): mean balanced norm 1.305 / 1.261 / 1.276, degree-bin medians within 0.6%.
- Old vs new per bin: `results/step0/compare_walk_starts.json` (BlogCatalog defaults lowest bin 2.264 -> 2.533; BA
  reused and fresh runs and hep-th unchanged to 3 decimals; organizations' low-strength bins now populated).
- Fig. 1 and S3 regenerated; main.tex Fig. 1 caption, Sec. III B and Fig. 2(a) numbers (133%, 11%, 4–11%) updated;
  Murray min count now removes 9% of BlogCatalog nodes (was 12%). Old fig1c_fresh.json in
  `archive/walk_starts_degree_2026-12-10/results/paper_figs/`. Addresses mock-review T-010 (#54) item 9.
- Part 3 lanes switched to `run_part3_claim.sh` (shared pool, cinder takes ember's queued optima when free).

## 2026-12-22 — Part 3 optima finished; 47 of 100 rejected and kept as rejected (owner)
- All 100 Part 3 optima decided on ember (cinder's hand-off lanes exited at once: relative script path run from the
  wrong directory, so ember ran the whole pool). 53 accepted, 47 rejected under the 0.5% start rule. All BlogCatalog
  Fig. 2(b)/S2 (20) and sampled-BA stage0 (5) accepted. Rejected: every Cora unit (18; 25 of 54 starts hit the
  300-round float64 cap with medians still moving 2.5e-4), AS 3/3, ca-AstroPh 12/18, BlogCatalog splits 9/15,
  Bitcoin OTC 2/3, wiki-Vote 3/18. Worst bins are mostly high-degree bins of 12-67 nodes (BlogCatalog split0 also
  degree 1, 413 nodes); final losses of the starts agree to about 6 digits.
- Owner, 2026-12-22: report them as rejected (no threshold change, no fallback); draw them dashed in Fig. 2(c), Fig. 3.
- train_run.py skips seeds with a rejected optimum, so 11 of 15 Fig. 2(c) runs never trained. Owner: train them;
  new flag `--train-rejected`, launcher `scripts/sampled_target/run_fig2c_rejected.sh`.
- Fig. 2(b)-(c) inputs extracted on the cluster by `scripts/paper_figs/fig2_inputs.py` ->
  `results/paper_figs/fig2_inputs.npz`; optimum = start with the lowest final loss (as optimum_ba_uniform.py).
  Note: train_run.py's own summary.npz compares against start 0, not the lowest-loss start; Fig. 2 uses vec files.
- Fig. 3 scoring not started: the 5% gate and 0.005 AUC thresholds are "to be confirmed" in
  `archive/analysis_stale_20261211/linkpred_design.md` (spec Part 4 still cites it at analysis/).

## 2026-12-23 — PLAN.md archived, no replacement plan file (owner)
- `paper/current/PLAN.md` (12-06 rewrite, never marked approved) moved to `archive/plan/PLAN_2026-12-06.md`.
  Owner: too detailed and too old; detailed plans constrain more than they guide. It had gone stale (uniform
  walk starts listed as left out; optima 1.304/1.259/1.275; Fig. 1 panel letters; replication still "need").
- `paper/rescope/PLAN_final.md` is a set of checks, not a plan (owner). Combined with PLAN_smooth.md into
  `paper/rescope/RESCOPE_PLAN.md` (a plan for the proposed rescoping only, for owner review); originals in
  `paper/rescope/archive/`.
- CLAUDE.md, analysis/INDEX.md and the pre-review skill now point to the draft instead.

## 2026-12-23 — Stale context removed from orientation (owner)
- CLAUDE.md no longer paraphrases the working question (the draft states it), no longer sends readers to
  analysis/INDEX.md or the evidence ledger first, and drops "prediction of the remainder" from the contribution line.
- Auto-memory: research-state notes (norm curve 11-24, training part 12-03/04, specificity, LFR screen) moved to an
  unindexed archive; stale GG_draft/PLAN pointers fixed. distill-evidence skill rewritten short and generic.

## 2026-12-23 — Figs. 1(a) and 2(a) now use an expected block model (owner)
- Expected DCSBM (n = 3000; communities 1500/900/600; B 1 in, 0.05 out; theta Pareto, exponent 2.5), Gensim defaults,
  5 seeds: `scripts/paper_figs/fig1c_sbm.py`, launchers `run_sbm_{cluster,epochs,dims,d3_reused}.sh` (ash), results
  `results/illustration/sbm/` (summaries tracked; vectors stay on ash, /nobackup/gogandhi/alt_smooth_sbm). All optima accepted.
- Fig. 1 reordered: (a) block model (reused corpus, optimum flat in degree per community), (b) BlogCatalog settings,
  (c) data from earlier studies. Fig. 2(a): trained/optimal pooled over communities, reused d = 100 -> fresh d = 100
  -> fresh d = 3. Paper files `fig1_problem_sbm`, `fig2_sbm`; the expected-BA versions are in archive/figures_superseded/,
  the old Sec. III.A-B text in archive/paper_snippets/.
- Epoch rule (written before running): reused part passed, fresh part failed (largest pooled bin ratio 1.064-1.069 at
  10-20 epochs). d = 3 runs (fresh: side session; reused: approved spec) put reused and fresh on the optimum; no rule
  was written for them, so the paper states them as measurements.
- Exploratory, not in the paper (seed 0, scratch scripts): the d = 100 excess lies outside the optimum's rank-3 subspace;
  real-network optima spread over most of the 100 dimensions. Open: block-model derivation in Sec. III.A needs the
  owner's check; TODO on Gensim's +-6 skip for the block-model optimum.
