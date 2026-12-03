# Project memory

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

## Research-plan critique: verified checks — user request, 2026-11-11

The user asked for a thorough, legitimate critique of the claude.ai PRE plan ("Where
Degree Lives…" doc). Checks run on main `ecf5013` with the pinned patched env. Scripts
and outputs are in the session scratchpad only (NOT in the repo yet); rerun before citing.
- Step 1 run as the plan prescribes (141 runs, 563 checkpoints): corrected Gensim (win 1/5/10,
  sample 0/1e-3, E=1/5/20/100) + the custom exact-count trainer (4 exposure conditions).
  Gate (imbalance<0.05 & Spearman>0.95) passes 88/563, almost all custom-trainer or 1-epoch.
  Gensim imbalance 0.47–0.55 at win1 E=100, 0.8–1.9 at win5, 3.3–3.8 at win10; Spearman
  ≥0.965 everywhere; mean |Δcos| ~0.1 at win5/10; turnover gap raw−balanced up to −0.13.
  Custom trainer stays balanced (0.02–0.10), readouts agree (gap diffs ≤0.03).
  #42 had covered only 20 five-epoch endpoints; the earlier "Step 1 already fails" was overstated
  at the time, though the full test now confirms the gate fails for Gensim.
- τ-only Step 3 hypothesis fails on PR36 data (win1, t=0): at matched τ, the constant-rate
  curve has no peak (gap +0.54) where τ-only predicts one (−0.15); misfit correlates with
  degree (r=0.83–0.90). Shared endpoint, so no G(τ, node features) can fix it.
- Gensim 4.4.0 skips any pair with |score|≥6 (verified in word2vec_inner.pyx). At win1, 96% of
  exact negative mass has x*=−∞; 73–89% of negative weight is frozen during training. At win
  5/10 exact targets lie inside (−6,6) (≤0.1% outside).
- U-shape appears only at win1 (E=1 rising → E=5/20 peaked → E=100 falling, as the plan
  predicts); win5/10 curves fall from epoch 1 to 100 in these 600-node graphs.
- Plan code bug: tau_input divides by number of walks, not tokens. Qiu weights need (L−r).
- Oyama et al. (read via agent): raw ||u||² empirically, ns exponent 3/4, text8, 100 epochs;
  keyword extraction does not use norms.

## Whole PR stack merged into main — user request, 2026-11-11

The user merged #35 → #36 → #37 via GitHub, then asked us to finish the stack.
#38 conflicted after the upstack rewrite; main's tree equalled #38's old base
(d2739b9), so merge commit `71dbeef` kept #38's side and its tree equals `48fe3f3`.
Then merged in order with merge commits: #38 `c167582`, #41 `29577c3`, #42
`ecf5013`. Main's tree now equals old #42 head `ebe1993`. Issues #29 and #40
auto-closed. **No open PRs remain.** This supersedes every earlier note saying
#35–#42 await YY's review or must not be merged by us.

- GitHub treats these as stacked PRs: `gh pr merge` fails; use
  `PUT /repos/{owner}/{repo}/pulls/{n}/merge-async` (API version 2026-03-10),
  which also merges all open downstack PRs. After a downstack merge GitHub may
  rebase the upstack branch (#42 became single commit `475f3e5`, same tree).
- Remote branches were kept. Root checkout (`exp/angle-purity`) and local `main`
  fast-forwarded to `ecf5013`. Its 28 stale untracked #35 copies were removed after
  review: 27 byte-identical to tracked files on main (the old
  `scripts/negative_sampling_control.py` is main's
  `archive/negative_sampling_control/calibration_source/` copy); the 28th, an
  uncommitted Nov 2 draft of `tests/test_negative_sampling_control.py`, was
  deleted at the user's choice. Main's versions are the single source.
  Stale local copy: `tmp/issue29-balance` has `codex/factor-balance` at
  `ebe1993` (remote `475f3e5`, identical tree). `tmp/issue20-realized` was
  synced to `71dbeef`; its uncommitted Discussion rewrite and stash are intact.
- PR #46 (`fix/test-import-guards`, worktree `tmp/fix-test-guards`, commit
  `47e1bc6`) adds importorskip guards to 10 tests from #38/#41/#42 that broke
  `make test` on a clean clone. Verified: default env 1 passed/17 skipped/0 errors;
  pinned env (README build + sympy/PyMuPDF) 136 passed/0 skipped. Open, reviewers
  skojaku + yy. Unmerged local work remaining: the Discussion rewrite in
  `tmp/issue20-realized` (conflicts with #41's Discussion additions; user decision).
- Still open: #44 (sample_walks undercount). Code fixed by #35; the Gensim
  threshold sweep and norm-frequency figures have not been regenerated.

## PRs stacked in dependency order — user request, 2026-11-04

User explicitly asked to stack PRs where there is an order. Completed order:
`main → #35 → #36 → #37 → #38 → #41 → #42`.
#37 now bases on `codex/subsampling-origin`; #38 bases on
`codex/prior-theory-attribution`; the other bases were already correct.
All six PR descriptions document the merge order. Existing commits/review
history were preserved using merge commits, with no force-push and no PR merge.
GitHub exposed a pre-existing #35/main conflict in README.md. Resolved it by
retaining corrected-experiment setup plus main's repaired manuscript link and
submodule instructions, then propagated current main through all six branches.
No scientific code or results changed. PR35's existing untracked interrupted
setup archive was preserved.

Final heads: #35 `f528af2`, #36 `61024ce`, #37 `d2739b9`, #38 `48fe3f3`,
#41 `cc67145`, #42 `ebe1993`. Pushed all six final updates atomically.
The top manuscript in
`tmp/issue29-balance/paper/current` now includes all six open PRs, including
#37's attribution (supersedes the earlier note that it was missing).
Main builds to 15 pages, supplement three, note four; no undefined references
or overfull boxes. Attribution table visually checked. No experimental code,
results or tests changed during restacking. Conflicting manuscript wording
retains newer #38 scope/limitations and explicit learning-rate history, plus
#40's prespecified baseline requirements.

The pre-existing local Discussion rewrite in `tmp/issue20-realized` remains
uncommitted and unpublished, with its entire Discussion section verified
identical to the pre-stacking copy. Backup files:
`/private/tmp/pr38-discussion-before-stack.tex`,
`/private/tmp/pr38-before-stack.patch`; a named preservation stash also remains.
Other worktrees are clean. Personal writing draft was not modified.

## Remote sync — user request, 2026-11-04

Fetched origin with prune. No new commits on PR branches #35–#38, #41 or #42;
all six local branches already match their remote tips. Fast-forwarded the
root checkout (`exp/angle-purity`) and local `main` from `37d90a9` to `0251ce9`,
matching `origin/main`. Incoming changes were PR32's `.gitmodules` and root
README updates. Existing `paper/README.md` edits, personal draft and all other
untracked work were preserved. No PR was merged; #37 remains separate from
the #42 manuscript, and the PR38 local Discussion rewrite remains separate.

## Issues 40 and 29 packaged for review — user request, 2026-11-04

User asked to package #40 in a linked PR, then read and finish #29. Both bounded
responses are complete and published, with issue comments cross-linking them.
Issues remain open pending review/integration; no PR was merged and YY's
existing #35–#38 branches were not changed.

- PR #41, `codex/prospective-baselines`, commit `e97b7ed`, base
  `codex/realized-graph-scope` (#38): completed #40 baselines, concise main-text
  qualifications and full supplementary comparisons. Worktree
  `tmp/issue40-baselines` is clean. Eight tests pass; previous clean-export
  reproduction/build checks confirmed. Issue comment:
  https://github.com/govgandhi/alt_means_sans_k/issues/40#issuecomment-6637668776
- PR #42, `codex/factor-balance`, commit `41b388e`, base
  `codex/prospective-baselines` (#41): short main-text clarification, supplement
  `paper/current/factor_balance.tex`, Du/Hu/Lee 2018 attribution, native-factor
  diagnostic and reproducible scripts/tests. Worktree `tmp/issue29-balance`.
  Flow conservation is conditional, not attraction to exact balance; zero
  context initialization has relative imbalance one. All 20 original five-epoch
  corrected Gensim endpoints replay with exact factor hashes. Gram imbalance
  0.0786–0.163; norm-vector error 0.55–1.15%; max node error 12.45%; absolute
  imbalance grows from ~0.41 to 225–910. Scope excludes historical uncorrected
  runs, custom mini-batch pipeline and later schedules. Do not claim their
  native balance was measured, or conserved initialization explains the norm
  agreement. Seven tests, Ruff, symbolic identities, and clean-export byte
  reproduction of both artifacts pass. Clean export:
  `/private/tmp/issue29-clean-yvmrpo32`. Main is 14 pages, supplement three;
  references resolve, no overfull boxes, changed pages visually checked.

Integration order is #38 → #41 → #42 (with #38's earlier dependencies intact).
Each PR body includes `Closes` for its issue; because their bases are not main,
GitHub's automatic closing link is not active yet, so explicit issue comments
provide cross-links. Do not treat publication as merge/issue closure.
The user's personal `paper/drafts/GG_draft/main.tex` and the pre-existing local
PR38 Discussion rewrite were preserved. No wholesale manuscript reorganization
was made. User's priority is finishing bounded corrections and returning to
their own writing, not expanding the research agenda.

## Issue 40 detail moved to supplement — user direction, 2026-11-04

The user asked to move the detail out of the main manuscript while retaining
appropriate answers to all three #40 questions. In `tmp/issue40-baselines`,
`paper/current/supp.tex` now contains a two-page PRE-style supplement: all 15
primary comparisons, all 15 balanced-norm comparisons, methods, criterion-four
interpretation, future-test requirements and reproduction details. The former
empty supplement template is preserved at `paper/archive/20261104_supp-placeholder.tex`.
Main text keeps the .842/.293 comparison, separates observed peak ordering from
the three predictive tests, limits causal interpretation and prespecifies future
comparators. It references supplementary Sec. S1 and Tables S1–S2 via xr-hyper.
`make main.pdf` builds supp first; main is 14 pages, supp 2, all refs resolved,
no overfull boxes, changed pages visually inspected. Eight tests and Ruff pass;
all numerical results exactly match the original audit. Table generator now emits
`balanced_table.tex` as a fourth artifact. No publication or commit has occurred;
branch remains `codex/prospective-baselines`, #40 open, YY's PRs untouched.

## Issue 40 implemented locally — user approval, 2026-11-04

User approved the focused #40 fix and asked to retry after an approval-service
usage-limit failure. Retry succeeded. Implementation is in isolated worktree
`tmp/issue40-baselines`, branch `codex/prospective-baselines`, based on PR38 head
`31108fae024b3231af802b84f7a4ec4b02f218a9`. Changes are uncommitted/unpushed;
no PR was opened or changed and #40 remains open. Do not start #29 yet.

The original PR38 worktree has pre-existing uncommitted Discussion rewrites
in `paper/current/main.tex`; these were inspected and preserved, not included.
The #40 change adds a generated six-row post hoc baseline table and brief edits
to Abstract/Results/Discussion: separate criterion four's observed response
property, limit claims to improved predictive ranking, and prespecify comparators
and within-curve criteria in the next test. All three issue questions are answered
in `analysis/prospective_baselines.md`. Frozen protocol/results are unchanged.

`scripts/prospective_baselines.py` reuses only existing data, fits baselines on
calibration data, checks original/corrected manifests and metadata, and produces
`results/prospective_baselines/{summary.json,README.md,table.tex}`. Full original
and both corrected arms, all ablations and both responses retained. Eight tests
and Ruff pass; all data reproduce earlier audit exactly; all three outputs are
byte-identical in clean export `/private/tmp/issue40-clean-tv3urt5v`.
`make main.pdf` now explicitly uses PDF mode and tracks the generated table.
The 15-page PDF builds with resolved references/no overfull boxes; table and
changed Results pages visually inspected. Ready for review/integration; publication
destination has not been selected. Main workspace and YY review branches untouched.

## Issues 29 and 40 audited — user priority, 2026-11-04

The user named #29 and #40 as the two next issues. Local reproducible audit:
`reports/issue29_40_audit/README.md`; no PR, manuscript or frozen record changed.
#40 reproduced exactly and holds in both corrected PR35 noise arms. Degree plus
threshold passes all four criteria (degree alone does not). Corrected retained
noise baseline gets 9/9 peaks vs full predictor 8/9. Full predictor's median
within-curve Spearman remains much higher: .835/.285 retained, .817/.284 raw.
Criterion four tests observed responses only. Proposed fix is explicitly post hoc
comparators, separate three predictive criteria from the response property, and
narrow claims to predictive information rather than causal mechanism.
#29 flow identity is correct and known; all 20 PR36 native Gensim controls were
replayed with exact final factor hash matches. Relative Gram imbalance .079–.163;
aggregate raw/balanced norm discrepancy .55–1.15%, individual errors up to 12.45%.
Finite-step imbalance is measurable; small initialization is not exact balance.
Custom mini-batch pipeline and later schedules were not replayed in this audit.
Both issues remain open; #35–#38 remain with YY. See audit for scope and commands.

## PR32 completed and merged — user approval, 2026-11-02

The user approved adding the recovered mapping, updating PR32 and merging it.
Fix commit `41d2e428bb1314ef3897e47fce84fe667a03a86b` adds the eighth URL mapping
on the existing `review/libs-submodules` branch. All eight paths are mapped and
checkout at exactly their original pinned revisions; no gitlink changed.
The library-only fetch and full recursive submodule update both pass in the
isolated checkout. The README PDF link also resolves. This validates retrieval,
not installation or execution of all legacy notebooks.
PR32 is **MERGED**, merge commit `0251ce94e8b4f08c0fc997f5b7935376c940bb2c`.
The main workspace/personal draft was not checked out, merged or modified.
This supersedes the unmerged review status below.

## PR32 review — missing revision recovered, 2026-11-02

PR32 (`review/libs-submodules`, head `4a59048599a70e6e6a347bc998127b2f80a405cd`)
is open/ready, mergeable against unchanged main, with no reviews or CI checks.
Its seven mappings work; the documented `git submodule update --init libs`
fetched all four library pointers at their pinned revisions in an isolated clone.
The unrestricted update fails on the eighth unmapped archived pointer as reported.
However, its exact commit `098836c2c97292a3d77f071a99a46dc2675234a1` **is public**
in `skojaku/community-detection-via-neural-embedding`, not in the similarly named
`skojaku/research_graph_emb_detec_limit` repository. GitHub commit search found it,
the commit API verified it, and a real checkout fetched that exact revision.
Adding a three-line mapping for `archive/kmeans/research_graph_emb_detec_limit`
to `https://github.com/skojaku/community-detection-via-neural-embedding.git`
makes `git submodule update --init --recursive` pass for all eight pointers,
without changing any pinned commit. Local tested patch is in
`/private/tmp/pr32-review-Z6A9ql/.gitmodules`; PR32 itself has NOT been changed or
merged. Recommendation: add this mapping to the same PR and update its description,
then integrate. No historical-fork question or scientific decision is needed.
This supersedes older notes below treating the revision as unavailable.

## Exact shapes and normalized fits added to PR38 — user decision, 2026-11-02

The user subsequently authorized the useful, bounded follow-up and explicitly
asked to add it to PR #38. This supersedes the deferred status immediately below.
Commit `31108fae024b3231af802b84f7a4ec4b02f218a9` is pushed on
`codex/realized-graph-scope` in `tmp/issue20-realized`; PR38 remains ready for
review, #20 closed, #39 consolidated/closed, and #35/#36 untouched for YY.

- New Proposition 12 proves that a fixed triangle-plus-pendant SGNS objective
  permits rising/falling/peaked balanced profiles at any positive loss tolerance,
  with equal RMS across profiles at each tolerance. RMS may grow as tolerance
  shrinks; losses need not be equal. This is not training selection, a claim about
  large-graph rank-24 optima, or a literature-novelty claim.
- All 40 saved final fits / 24,000 nodes are reanalysed from factors. Per-fit RMS
  normalization precedes averaging starts within graph. Window5→10 normalized
  upper gaps weaken from −0.112947±0.005360 to −0.093384±0.005299 in every pair.
  Every window contrast exceeds both observed within-window start discrepancies;
  this is descriptive robustness, not a global optimality/uniqueness certificate.
- Short-window normalized start disagreement persists, with large low-degree
  outliers. Both objective gaps are retained; do not describe these as two
  certified tiny-gap shapes. Normalization reverses the L2/L5 upper-gap ordering;
  retain the rejection of a monotone all-window law.
- Supplementary full-support radius bounds are uninformative for all ten L10
  fits (127.5–226.4 vs target RMS 2.83–2.84; normalized cap sqrt(2)). This means
  accuracy not certified, not instability. Actual normalized target errors are
  0.0505–0.0537. Complete PNAS mechanism and smoothing/training sweeps remain deferred.

Read `analysis/norm_identifiability_findings.md` in the active worktree.
New evidence is isolated under `results/norm_identifiability/`; original frozen
sources and outputs are unchanged. Main manuscript is 14 pages, supporting
calculations two pages; personal draft untouched. Independent math/code review,
15 new tests, Ruff, PDF builds/visual checks and clean-export byte reproduction
of all 12 new artifacts pass. No new training and no new PR were performed.

## Expanded identifiability study deferred — latest user decision, 2026-11-02

After proposing a broader study of whether near-optimal SGNS loss identifies
balanced norm--degree shape, the user asked to finish the existing work as PR #38
and consider a separate PR only if needed after review. Stop the expansion.
PR #38 is ready for review at `6319f701e33394d047da3430b8e1d244060d7674`;
#20 and #39 remain closed. No expanded-study edits or experiments were made.

The deferred request is preserved in
`/Users/fjb5wj/.codex/attachments/cdb96704-7b3c-468b-a7b4-78e1045ddfd0/pasted-text.txt`.
It proposes a quantitative full-support loss-to-radius bound, a triangle-plus-pendant
counterexample with distinct normalized profiles, and certificates from existing
saved factors. Preliminary mathematical reasoning exists but is not a published
result or part of PR #38. Re-derive and validate it if the user resumes this work;
in particular, a loose certificate means “not certified,” not “unstable,” and a
zero target RMS makes normalized shape undefined. Do not start another PR or
training sweep by default. The completed bounded analysis below remains current.

## Issue 20 investigation closed — user decision, 2026-11-02

The user narrowed the aim to: **When does an embedding norm represent network
structure rather than the particular training procedure?** They requested three
bounded additions without another experiment, then closure of this investigation.
All three are implemented in `paper/current/main.tex` in the issue20 worktree:

1. Proposition 11 and proof: fixed positive weights everywhere give a unique
   finite unrestricted score optimum and converging balanced norms along minimizing
   sequences. Zero-positive pairs force negative score tails and divergence of
   total squared balanced norm along unrestricted minimizing sequences. This is
   a direct consequence of the loss, not a new-theorem claim or rank-24 optimizer
   guarantee. Full support guarantees existence for rank at most r, not uniqueness.
2. Window five versus ten is the empirical result, with stability counts 7/10
   and 10/10. The monotone all-window claim is retired; short-window results remain
   optimization diagnostics. Existing data and figures were reused.
3. One paragraph connects idealized population scores, realized context targets,
   factorization and optimization. The full PNAS inverted-U remains future work.

Current commit: `6319f701e33394d047da3430b8e1d244060d7674` (pushed).
PR #38 is **open and ready for review**, title “Clarify when SGNS norms admit
structural interpretation”; it is no longer draft and has not been merged.
Issue #20 is **closed as completed**. PR #39 stays closed and consolidated.
PRs #35/#36 remain untouched for YY; #21/#22 retain their own scope.
This supersedes older instructions below to keep #20 open or #38 draft.

Symbolic checks and independent mathematical review pass. Read-only validation
of all 50 existing conditions and report aggregates passes. The 13-page manuscript
builds with resolved references and no overfull boxes; changed pages were visually
checked. No new fitting or empirical experiment ran in this finalization.
Do not reopen or expand this investigation by default; move to the next repository
issue. The user's personal draft was not edited.

## Latest correction — keep this investigation together, 2026-11-02

The user objected to unnecessary PRs #38/#39 and to treating the window study
as finished. **Do not create another PR for a step of this same investigation.**
PR #39 is now closed; its work is consolidated into **draft PR #38**, branch
`codex/realized-graph-scope`, based on `codex/subsampling-origin` (PR #36).
Active worktree: `/Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue20-realized`.
PRs #35/#36 remain untouched for YY. This supersedes the older PR39 status and
the instruction below saying the bounded study was complete and not to extend it.
Consolidation commit: `977ae14`; current continuation commit:
`baf7de55ce6d6e3adf42ab79ad08057ee369827a` (pushed to the same PR #38).

The requested fixed-graph/exposure/noise window comparison has now been continued
with score-preserving factor balancing: all 40 endpoints, up to 12×250 additional
iterations, plus 10 matched raw-coordinate controls. All graph/start outcomes
are retained. Results and full reproducibility live in the same draft PR.

Current findings (older 500-iteration window trend is superseded):

- Upper-bin norm gaps for windows 1/2/5/10 are +.09150, −.94921, −.32580, −.21735;
  stable-start counts are 0/10, 0/10, 7/10, 10/10. The original monotone all-window result
  does not survive improved optimization.
- Window 5→10 absolute KL and norm declines attenuate in every paired graph/start;
  normalized norm declines also weaken. KL's relative decline instead grows:
  no common scale-free KL/norm law follows. Window 10 has full positive support
  but still declining norms, so exact missing pairs are not necessary.
- Window 1 uppermost-bin rebounds occur in 6/10, but lowest-to-highest declines remain
  in 8/10. Low-degree outliers and starting-point disagreement remain substantial.
- Two window 1 fits are within 1.303e−6 and 7.327e−7 of the unrestricted loss infimum
  while highest-bin norms change 5.01% and 1.13% in the final block. The free-loss
  lower bound also bounds rank-24 objective suboptimality above: nearly optimal
  loss need not identify stable radial geometry. No proof of divergence or
  rank-24 non-attainment is claimed.
- Conditioning controls improve actual loss/gradient in 10/10 matched cases.
  Independent full-SVD checks and fresh seed-zero repeats support the saved evidence.
  Broader issue/U-shape questions remain open; keep PR #38 draft.

Validation: 98 numerical/pipeline tests plus eight symbolic/PDF tests pass;
50 conditions, 464 block records and all report aggregates independently checked;
30 fresh-repeat scientific files identical; 13 resume/report files identical;
clean tracked-file export passes the continuation audit. Manuscript builds.

Read `analysis/window_comparison_findings.md`, its reproduction note and frozen
`window_optimization_amendment.md` in the active worktree. All raw/checkpoint
readouts, final factors, four plot sets and generated tables are under
`results/window_training_continuation/`. Do not replace this evidence with the
old first-pass curves or claim the empirical PNAS U-shape is explained.

## Working priority — user decision, 2026-11-02

Finish the existing GitHub issue and PR work before starting the new research
direction below. Then return to learning-rate history as a possible explanation
of the inverted-U norm curve in Murray et al.'s PNAS paper. The user considers
this an important scientific lead and wants it preserved, not lost among fixes.

**Review ownership clarified by the user:** PRs #35 and #36 were created by us,
and the user has requested YY's review. Both currently list `yy` as the requested
reviewer. Leave review/resolution of these PRs with YY; do not put them back at
the head of our work queue or merge them ourselves unless the user changes this
instruction. Address reviewer feedback when it arrives. PR #32 is separate and
currently requests review from `govgandhi`.

Keep unresolved scientific questions open or explicitly deferred; finishing the
queue does not mean claiming an untested mechanism is established. In particular,
some remaining questions in #21 and #22 overlap with the deferred research.

## Research direction to resume: training dynamics and the inverted-U

**Demonstrated result.** In five paired synthetic configuration graphs, changing
only learning-rate history changes the presence of an interior binned norm peak
at twenty epochs with subsampling disabled. The original schedule decreases from
0.025 to 0.0001 over five epochs and stays at 0.0001 through twenty; the alternative
stays at 0.0025 throughout. Graphs, walk corpora, initialization, 64 dimensions,
negative distributions and training duration are paired. Raw/effective token
counts match at every epoch.

- Original schedule: interior raw and balanced maxima on 5/5 graphs by epoch two,
  persisting through epoch twenty.
- Constant rate: no interior maximum at any recorded checkpoint; all five curves
  increase across all six occupied degree bins at epoch twenty.
- Equal-graph mean raw norms near degree 7.73 and in the highest bin, centred at
  16.04: original 5.572 -> 5.343; constant 5.613 -> 6.135. These are bin centres,
  not the maximum observed node degree.
- The full experiment has forty trajectories across four filtering settings.
  Intermediate filtering can retain peaks under constant-rate training; do not
  generalize the unfiltered result to all conditions.

**Scientific significance.** The peak is sensitive to training even with the
underlying graph and corpus fixed. Graph structure and subsampling alone do not
determine this finite-training curve. The result motivates checking training
dependence before interpreting a norm peak as contextual specificity or another
structural property.

**Candidate mechanism, not yet demonstrated.** Different-degree nodes may develop
their norms at different speeds, and learning-rate decay may preserve an
intermediate inverted-U profile. Different schedules might instead lead to
different long-term representations. We have not isolated initial rate versus
decay versus later rate, established convergence, or shown that high-degree
nodes have reached their optima.

**PNAS connection.** Murray, Yoon, Kojaku, Costas, Jung, Milojević and Ahn (2023),
*Unsupervised embedding of trajectories captures the latent structure of
scientific migration*, DOI: [10.1073/pnas.2305414120](https://doi.org/10.1073/pnas.2305414120).
Its Methods report Gensim, initial learning rate 0.025, five passes, window one,
five negatives and negative-sampling exponent one. Supplementary texts S15–S16
discuss exposure and contextual diversity and leave the complete mechanism open.
[Source checked in this task](https://arxiv.org/html/2012.02785v3).
The published main analysis used empirical trajectories and 300 dimensions;
our clearest comparison uses 600-node synthetic graphs, 64 dimensions and no
filtering. The exact original implementation and decay still need verification.
Do not describe our result as a reproduction, proof of the published mechanism,
or evidence that the published curve is an artifact.

**Resume with these tests, after the existing queue:**

1. Reproduce the PNAS synthetic inverted-U experiment using its original settings;
   then intervene only on learning-rate history.
2. Separate initial learning rate, decay duration and training duration in a fixed
   design; distinguish graph effects from optimization effects.
3. Continue a model that already has a peak under alternative schedules. Track
   per-degree raw/balanced norms, score changes and objective diagnostics to see
   whether the peak moves, persists or disappears. Curve or loss stability alone
   is not proof of convergence.

## Evidence and working locations

- [PR #36](https://github.com/govgandhi/alt_means_sans_k/pull/36) contains the graph,
  numerical comparison, scientific significance, PNAS connection and limitations
  directly in its description. This update is already published.
- Evidence commit: `029e6ba4c02e55ab265418e6fbed36e08126d065` on
  `codex/subsampling-origin`.
- Within that checkout: `analysis/training_trajectory_findings.md`,
  `analysis/training_trajectory_protocol.md`,
  `results/training_trajectory/unfiltered_schedule_comparison.png`,
  `results/training_trajectory/summary.json`, and complete `runs/` records.
- Local worktree: `/Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue21-control`.
- PR #36 depends on PR #35 (`codex/negative-sampling-control`) and currently uses
  that branch as its base. Preserve that dependency when integrating work.
- The main workspace is on `exp/angle-purity` and contains personal drafts and
  other uncommitted work. Preserve it; use isolated worktrees for fixes.

## Queue snapshot — checked 2026-11-02; refresh before acting

- Open PRs: #32 (submodule mappings), #35 (sampling/runtime fixes and corrected
  revalidation), #36 (subsampling and learning-rate trajectories).
- Open issues: #17 (prospective negative distribution), #20 (population versus
  realized graph), #21 (turnover without subsampling), #22 (exposure–context
  interaction), #29 (factor balance), #31 (prior-work attribution).
- #35 and #36 are awaiting YY's requested review, rather than being our next
  implementation tasks. #17 is covered by #35's pending work; #21 is substantially
  addressed by #36, with remaining scientific questions explicitly open.
- #32 maps seven submodules but leaves one archived gitlink unmapped because
  its pinned commit is unavailable at the proposed upstream. Do not claim all
  recursive-clone paths work until that limitation is resolved or scoped clearly.
- No merge or issue closure was performed when recording this memory.

## Issue 31 — attribution revision published as PR 37, 2026-11-02

The user asked us to read the issue, verify its points and fix the document.
Both concerns are supported by the primary papers: Davison–Morgan–Ward's
Lemma S9 already states block constancy at alpha=1; Jin's SCORE Lemma 2.1
already gives raw-adjacency population rays. Davison–Austern is also relevant,
but its original nonedge-only negative sampler adds a finite-density correction.

Prepared a separate local revision in
`/Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue31-attribution`, branch
`codex/prior-theory-attribution`, based on current main `37d90a9`.
Changed `paper/current/main.tex` and `references.bib`: explicit credit beside
Corollary 8, split/cited raw-adjacency and stationary-pair table rows, clarified
ordered versus symmetric sampling, added the two missing references and a
balanced-factor citation, and framed established theory as foundations.
All displayed equations and theorem/corollary/lemma statements remain unchanged.
Source pages, assumptions, PDF hashes and decisions are in
`analysis/issue31_prior_theory_audit.md` in that worktree.
The manuscript compiles; relevant source and rendered pages were checked.
The user authorized repository updates to reflect the research implications.
The README now records the priority: established population results are the
foundation, while explaining and predicting finite-training turnover remains
the research opportunity. The manuscript outlook prioritizes separating
realized-graph sparsity from training dynamics before transfer to natural
sequences, retaining prediction freezes before new target training. The older
`paper/current/note.tex` is visibly marked as historical.

Published commit `ac1c7d31543e0d26cdfecca569b5fed04074a32a` as
[PR #37](https://github.com/govgandhi/alt_means_sans_k/pull/37), targeting main.
It is open and mergeable, with `Closes #31` verified by GitHub. Issue #31 remains
open until merge; no merge or manual closure was performed. The worktree is clean.
The main manuscript adds approximately 75 prose words, excluding bibliography,
and remains 11 pages. Main and historical note both build without unresolved
references or overfull boxes; minor underfull warnings remain. A three-way file
merge against the pending #35/#36 changes was clean. No new experiments ran.
PRs #35/#36 and the user's personal draft are untouched. Do not repeat the source
audit or create another attribution PR. For the next scientific issue, #20 is
the natural priority because it separates population, realized-graph, and
optimization effects; that recommendation is not a completed resolution.

## Issue 20 — thorough audit published as PR 38, 2026-11-02

The user explicitly requested a thorough point-by-point audit of this issue.
Published [PR #38](https://github.com/govgandhi/alt_means_sans_k/pull/38), branch
codex/realized-graph-scope, commit 6e2b79f5ceda2307282db86ece91dc0ea03e04c0.
Worktree: /Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue20-realized.
It is open and mergeable against main, has no requested reviewers and no closing
issue reference. Issue #20 remains open for the norm-mechanism question and review.
PRs #35/#36 were not modified or merged; YY still owns their requested review.

Core findings:
- The diagonal-inclusive DCSBM proxy has block-constant context KL; K=1 gives
  KL=0 and ordinary unigram-noise scores -log k. Exact K=1/K=3 checks across
  alpha=.75/1/1.25 and windows 1/2/5/10 pass within 5.69e-14.
- Realized one-step simple graphs have edge scores log(vol/(k d_i d_j))
  under stationary, collision-allowing noise; nonedges have -infinite scores.
  This does not prove a decreasing trained norm. An exact reversible two-state
  counterexample reverses KL and balanced-norm ordering.
- Exposure weights the rank-constrained objective even when it cancels from
  free pair scores. Recomputing noise from positive contexts changes the target.
  Literal Gensim's skipped positive collisions give another expected objective.
- The original controlled grid uses intended KL, not its saved empirical KL.
  Largest-remainder allocation can change noise/support: full mixing with equal
  exposure leaves 387–390 of 600 contexts at zero noise mass across the five graphs.
  This is an intervention confound, not a demonstrated allocator coding bug.
- A new no-training window diagnostic holds uniform center share and stationary
  noise fixed. Across all five original graphs, the KL/log-degree slope weakens
  from about -1 at window 1 to [-.248835,-.223626] at window 10. All context rows
  have full support by window 10, but their KL remains nonzero.
- The historical pooled slope -0.9941285280913252 is reproduced; the old
  "population" JSON field actually means realized-graph KL.
- Neither increasing window averages nor adding edges guarantees monotonically
  decreasing KL in general; explicit counterexamples are in the audit.

Changes: concise main.tex qualifications (about 110 net prose words; still
11 pages), explanatory source docstrings, and three corrected figure labels.
Historical numeric results and original figure are retained. The new PDF export
verifies 1,353 vector paths outside the title regions and all other text unchanged.
Detailed derivations and all three issue answers are in
analysis/issue20_realized_graph_audit.md; reproduction protocol, fully pinned
requirements, scripts/audit_realized_graph.py, eight tests, compressed node-level
results, provenance, and the window figure accompany it.

Validation: 8 tests pass; Ruff/diff checks pass; final PDF builds without
unresolved references or overfull boxes and changed pages were visually checked.
A clean archived checkout reproduces every generated artifact AND provenance
manifest byte for byte. No embeddings or density sweep were run.

Integration note: main.tex overlaps #36 (two text regions) and #37 (abstract).
Preserve #36's corrected training evidence, #37's attribution, and #38's
qualifications when reconciling after review. Do not overwrite pending work.

Remaining scientific task: test balanced trained norms with graph, uniform c,
fixed q=pi, rank and negative convention held fixed across windows, preferably
using the expected weighted objective to avoid integer allocation. Compare
objective/gradient diagnostics and budgets/initializations before claiming
convergence. This relates to #22's interaction question. Do not call #20's
falling-branch explanation, or the connection to the PNAS inverted-U, proved.
Keep the broader PNAS/learning-rate research direction queued until the review
issues are handled, per the user's standing priority.

## Window/history exploration completed as PR 39 — 2026-11-02

The user explicitly authorized exploration after the #20 audit and selected
**both context windows and training history**. This supersedes the earlier
instruction to defer this particular exploration until every review issue is
finished. The bounded study is now complete; do not rerun or expand it implicitly.

Published PR #39: https://github.com/govgandhi/alt_means_sans_k/pull/39
Branch codex/window-training-exploration, commit
709d4ac3ced6adc9f8aa05e8715a938d6ff05109, based on PR #36's
codex/subsampling-origin (029e6ba). Worktree:
/Users/fjb5wj/Documents/alt_means_sans_k/tmp/window-training-exploration.
Open/mergeable, no requested reviewers or closing issue references. PRs #35/#36
remain untouched for YY's review. The manuscript and personal root draft are
unchanged; only this memory entry was added to the root checkout.

Completed evidence:
- Five exact epoch-five Gensim forks, each continued fifteen epochs at either
  .0001 or .0025. Complete state/RNG pairing and token counts verified; floor
  checkpoints match uninterrupted PR36 factors exactly. Reheating preserves the
  inherited interior peak on all five graphs at every saved checkpoint, in raw
  AND balanced norms. PR36's constant-.0025-from-start reference has no peak.
  Balanced high-minus-penultimate gap: shared5 -.17602; floor20 -.15834;
  reheat20 -.16810; constant-from-start20 +.53922. Thus finite-training history
  matters even at the same final rate; late reheating alone does not erase the
  peak within this budget. Do not call this permanent trapping/hysteresis.
- Reheat smooth expected loss is WORSE than the fork on every graph: means
  .386216 at5, .384713 floor20, .386902 reheat20. Negative weighted mass outside
  Gensim's update range at20 is87.55% floor/90.70% reheat; no positive mass lies
  outside. These masses are not loss contributions or proof of a clipping cause.
- Forty exact expected-objective rank24 fits: five graphs, two starts, windows
  1/2/5/10, uniform exposure, fixed stationary noise, collision-allowing negatives,
  no integer allocation. Every fit hits maxiter500 without success. Grad-max
  range 5.37e-5–.0861; starts have substantial loss/node-norm disagreement and
  short-window low-degree outliers. Balanced upper gap weakens in every one of
  ten matched graph/start sequences; graph means -1.2563,
  -.5964, -.3760, -.2166. These are UNCONVERGED endpoints, not identified optima.
- Exact finite full-rank window10 free-score benchmark has negative upper gap
  on all five graphs (mean-.14602); residual finite-graph degree dependence
  survives. It is distinct from rank24. Window1 nonedges have -infinite free
  scores, so no finite whole-matrix target norm exists.

Saved findings: analysis/window_training_exploration_findings.md; all raw node
outcomes/factors/stop records, four figure sets and generated tables under
results/window_training_exploration/. Frozen protocol and fully pinned runtime
included. Main scripts: scripts/window_training/{schedule_fork,expected_window,
report,verify,reproduce}.py. The full wrapper rebuilds prior local references on
a fresh platform before new forks; it was not rerun in full here.
Validation: 78 tests pass; independent reconstruction of 60 schedule checkpoints,
40 window endpoints, 241 reported curves and 40 initialization comparisons; full
score-SVD norm checks; fresh seed0 repeats match 42 scientific artifacts byte for
byte; figures/report manifest reproduce byte for byte; all artifact/source audits
pass from a clean export of tracked files. Worktree clean after commit/push.

Next recommended research step (PROPOSED, not run): bounded optimizer-conditioning
and budget validation, starting with full-support window10; compare score-
preserving balanced restarts with original parameterization, inspect stable
scores/norms and independent starts. Do not claim global convergence from a
single small factor-gradient residual (gauge dependent). The exact beta1/lambda0
controlled-SGD trajectory in #22 remains unrun. Issues #20/#21/#22 remain open.
The PNAS link is a training-history hypothesis, not an empirical reproduction or
an established explanation of its inverted-U.

## 2026-11-12 — Step 0 (problem figure) and GG_draft, from the fork session

Fork session "work-orientation-fork" (local_cd488058…) built Step 0 and edited the
author's draft. All of it is UNTRACKED and uncommitted: `scripts/step0/` (run_all.sh,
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
