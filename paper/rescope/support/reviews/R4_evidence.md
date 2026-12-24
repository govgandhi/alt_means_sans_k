# R4 — Evidence provenance review of reframe_v1 (2026-12-18)

## Summary
The ladder rests on evidence of three very different grades. The exact pieces (counts formula, window-1 79%, factorial F/C) are tracked and trace to scripts. But (i) the uniform-walk-start rerun that now feeds Fig. 1(c)/2(a) exists only as **untracked** files written today; (ii) E34, the headline "norm reads specificity" on BlogCatalog, lives only in `archive/vocab_separate_corpus_2026-12-10/`, untracked, under a superseded corpus convention, and its ledger entry omits that its second rule (P2) also failed; (iii) the angle "review" (E9/E10) and the factorial/control graphs (E39/E42) were built under **degree-proportional walk starts**, not the uniform convention the draft adopted on 12-18 — a silent convention split across Sections 3–4. The new rung O_C has no code, no file, no rule. Section 4d (six-network three-step decomposition) has no evidence at all.

## Evidence table
| Item | Used for | File | Script | Tracked? | Seeds | Conventions | Reuse as is? |
|---|---|---|---|---|---|---|---|
| E9 | angle review (exact) | `results/split/dcsbm_theory.json`, `analysis/structure_noise_split.md` | `scripts/split/dcsbm.py` | yes | n/a (exact) | expected DCSBM, K=3; corpus check uses start block ∝ κ·d (degree-weighted), not uniform | exact part yes; corpus check needs rerun or disclosure |
| E10 | training reproduces angle, 17/20 | `results/split/graphs/eval.json` (ledger wrongly says `dcsbm_eval.json`, which is one K=3 graph, seed 0 cosines) | `scripts/split/*` | eval.json tracked? not checked; `dcsbm_eval.json` yes | 5 seeds | `split/` explicitly listed as "left as is" (non-uniform) in walk_starts_uniform_spec.md | no — convention differs, rerun or flag |
| E34 | 4a: BlogCatalog length vs specificity | `archive/vocab_separate_corpus_2026-12-10/results/sampled_target/blog/defaults/spec_check.json` | `scripts/sampled_target/spec_check.py` | **no** (archive, untracked); canonical path `results/sampled_target/blog/defaults/spec_check.json` missing although `exp_figure.py` reads it | single optimum opt_s0 | superseded separate-vocab corpus; uniform starts | **no** — regenerate on current corpus |
| E38 | 4a exact: leaves on same hub | `spec_check.png` (a) | `spec_figure.py` | same problem as E34 | — | — | exact claim yes; figure no |
| E39 | 4a rule-first factorial | `results/sampled_target/factorial/objective_scores.json` | `scripts/factorial/score_objective.py`, `make_graphs.py` | yes (12-05) | 3 solver starts, one graph | starts as of 12-05 `blog.py` pipeline (uniform per spec table) — not verified for F/C; gauge balanced | yes, after confirming start law |
| E42 | 4a control C | same | same | yes | same | same | yes |
| Fig. 1(c) | 4b reused corpus | `results/step0/runs/*.npz`, `optimum_ba_uniform.json` | `ba_corpus.py`, `train.py`, `sampled_target/optimum_ba_uniform.py` | runs: 20 tracked (old law?); `optimum_ba_uniform.json` **untracked**, written 12-18 12:53 | 5 seeds | uniform since 12-18 | yes once committed |
| Fig. 2(a) | 4b fresh walks | `results/paper_figs/fig1c_fresh.json`, `results/step0/runs_fresh/` | `train_fresh.py`, `paper_figs/fig1c_fresh.py` | **untracked** (json and all runs_fresh, though .gitignore whitelists them) | 5 seeds | uniform | yes once committed |
| Fig. 2(b)/4c | low-degree shortfall | `results/paper_figs/fig2_ratios.json`, `results/overnight/fig2_numbers.json` | `paper_figs/fig2.py` | yes | — not checked | BlogCatalog uniform | yes |
| Window-1 79% | 5 | `analysis/blogcatalog_split_findings.md` l.57 (a note, not a result file); windows 3–10 `results/overnight/rules.json` | not named | note tracked; **rules.json deleted in working tree** (`git status: D`), as are `overnight/blog/*/stats.json` | — | PNAS settings | number traces to prose only → regenerate into a JSON |
| Link prediction | 5 | `results/linkpred_pilot/*/auc.json` | `gensim_pilot.py`, `figure_linkpred.py` | mostly yes | 3 splits | uniform | yes, if reported by pre-written rule (prior R3 #5) |
| Brute-force count check | 2 | main.tex l.442 says 2e-13 | `check_subsampling_exact.py` → `subsampling_exact.json` | yes | — | — | yes; proposal says "~1e-13", draft says 2e-13 |
| O_C | 4b, 4d | none | none | — | — | — | must be built |

## Spot checks
| Claim | Proposal/draft | File | Match |
|---|---|---|---|
| E39 cell medians | 4.12 vs 3.81; 3.66 vs 3.48 | objective_scores.json F_defaults: 4.118, 3.810, 3.658, 3.483 | yes |
| E42 C length–degree | −0.94 | C_defaults −0.936; C_d_exp1 −0.936 | yes |
| E42 degree partial | −0.15 to 0.00 | −0.099, −0.132, +0.002, −0.149 | yes (+0.002 rounds to 0.00) |
| E34 | 0.89 / −0.68; 73/74 ≥0.7; min 0.67 | 0.891 / −0.679; 73/74; 0.670 | yes — but P2 (degree partial 0.41, rule fail) unreported in ledger |
| Fresh-walk excess | 133% → ≤11% | max excess 1.328 → 0.115 | yes |
| "fresh walks remove 73–96%" | proposal brief | 1 − fresh/reused max excess = 76%, 98%, 83% | **not reproduced**; definition unknown, source not found |
| Fig. 2 BlogCatalog lowest bin | 0.69 | fig2_ratios 0.688 | yes |
| Window 1 | 79% | prose note only | unverifiable from a result file |
| Brute force | ~1e-13 | draft 2e-13 | wording mismatch |

## Weaknesses, ranked
1. **Fig. 1(c)/2(a) evidence untracked.** The whole sample-step argument (4b) rests on files written today and not in git (`optimum_ba_uniform.json`, `fig1c_fresh.json`, `runs_fresh/`, `compare_walk_starts.json`).
2. **E34 is orphaned and partly misreported.** Only copy is an untracked archive under a superseded corpus convention; P2 failed as well as P1 — the ledger says "fail by one group" only.
3. **Silent convention split.** DCSBM (`split/dcsbm.py`: start block ∝ κ·d) feeds the angle review under the old start law; spec file explicitly leaves `split/` unrerun. Mixing it with uniform-start Sections 4 violates the 12-10 "no silent convention changes" rule.
4. **O_C does not exist** (no code, rule, or file). 4b's "tested prediction" and all of 4d depend on it; per project rules no run before the draft states the question and the owner approves the spec.
5. **Section 4d has zero evidence**: needs O_C + fresh-walk + multi-seed runs on six networks.
6. **Deleted tracked results** in working tree (`results/overnight/rules.json`, `overnight/blog/*/stats.json`) cited by draft line 300.
7. **E10 ledger points at the wrong file**; 17/20 is in `results/split/graphs/eval.json` (structure_noise_split.md l.326).
8. **Single-graph/single-optimum items**: E34/E38 opt_s0 only; E39/E42 one graph each, 3 solver starts (not seeds). Exploratory: 73–96% figure, window-1 number (prose).

Rule-first: E34 (failed), E39, E42, link prediction. Exact: E9, E38, 79%, count check. Exploratory/descriptive: E10 (R1 was a rule, 17/20 pass = rule failed overall?), Fig. 1(c)/2(a) (descriptive, 5 seeds).

## Data availability under the new structure
Achievable only if: all uniform-start outputs are committed or deposited (Zenodo) with the pinned `.venv`/Gensim patch; DCSBM/split outputs regenerated under uniform starts; E34 regenerated into `results/`; O_C solver and outputs archived; six-network fresh-walk runs (large npz) deposited externally, since `*.npz` are gitignored except whitelisted paths.

## Recommendation
Do not adopt 4d; adopt 3, 4a–4c, 5 only after the items below. Confidence: high on provenance facts (checked in files), medium on E10/E39 start law (not traced line by line for `make_graphs.py`/`graphs/`).

## Action items
| ID | Sev | Problem | Fix | Effort | Before 12-31? |
|---|---|---|---|---|---|
| R4-01 | blocker | Uniform BA results untracked | commit json + runs_fresh (whitelisted) on a branch | 0.5 h | yes |
| R4-02 | blocker | E34 orphaned, superseded corpus, P2 omitted | rerun spec_check.py on current BlogCatalog optimum; report P1 and P2 as failed if they fail | 0.5 day | yes |
| R4-03 | major | DCSBM/E9–E10 under ∝-degree starts | rerun split/ under uniform starts or state the law in text | 1 day | yes |
| R4-04 | major | O_C absent | write question + pass/fail rule in draft, owner approves, then build solver | 3–5 days | tight |
| R4-05 | major | 4d unsupported | drop 4d or restrict to BA + BlogCatalog | — | yes (by dropping) |
| R4-06 | major | rules.json / stats.json deleted locally | restore from git or regenerate; check why deleted | 0.5 h | yes |
| R4-07 | minor | 79% only in prose | write a script emitting JSON | 2 h | yes |
| R4-08 | minor | "73–96%" not reproducible | define and compute in fig1c_fresh.py, or drop | 1 h | yes |
| R4-09 | minor | ledger E10 file wrong; count check 1e-13 vs 2e-13 | fix ledger and proposal | 15 min | yes |
| R4-10 | minor | E39/E42 start law unverified | confirm in make_graphs/blog.py, log in MEMORY | 1 h | yes |
