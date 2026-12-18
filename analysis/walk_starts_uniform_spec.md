# Walk starts: one convention (uniform) everywhere — rerun spec (DRAFT, awaiting owner approval)

Owner decisions, 2026-12-10: one walk law for every corpus, expected graphs included:
- start: 10 walks of 80 steps at every node (uniform starts, as in DeepWalk/node2vec);
- step: to a neighbour in proportion to edge weight (uniform neighbour on unweighted graphs).
On an expected graph the edge weight between i and j is k_i k_j / 2E, so the same step rule lands on j in
proportion to k_j from any node; that is the graph's step, not a separate rule. The only thing that changes
anywhere is the start. Nothing below runs until the owner approves this file.

## What differs today (found 2026-12-10, never logged)
| Corpus | Script | Starts | Feeds |
|---|---|---|---|
| BlogCatalog, Fig. 1 | `scripts/step0/blogcatalog_corpus.py` → `corpora.walks` | ∝ degree | Fig. 1(a)–(b), Fig. S1, Fig. S3, `raw_vs_balanced.json` |
| Organizations (Murray et al. network), Fig. 1 | `scripts/step0/corpora.py:57` | ∝ strength | Fig. 1(a), Fig. S3, `raw_vs_balanced.json` |
| Expected BA graph | `scripts/step0/ba_corpus.py`, `train_fresh.py` | every token ∝ degree | Fig. 1(c), Fig. 2(a), E3, E4, E5–E7 |
| Expected BlogCatalog-degree graph | `scripts/clock_expected/run.py:47` | every token ∝ degree | equal-clock test (12-08) |
| BlogCatalog, Fig. 2 / overnight clock | `scripts/sampled_target/blog.py:90` | uniform | unchanged |
| Link prediction | `scripts/linkpred_pilot/gensim_pilot.py` | uniform | unchanged |

Not in the paper, left as they are (exploratory or superseded): `norm_front/sgns.py`, `norm_tests/window_match.py`,
`simulate_norm_frequency.py`, `split/`, `sgns_saturation.py`, `ba_mechanism/` (incl. `paper_figs/fig1c_knobs.py`).
`sampled_target/check_subsampling_counts.py` tests both start laws on purpose and stays.

## Part 1: real networks (Fig. 1(a)–(b))
Code: `corpora.walks()` first column `np.repeat(np.arange(n), WALKS_PER_NODE)`; docstrings of `corpora.py`,
`blogcatalog_corpus.py`, `figure.py:211`, `checks.py` check 1 (token counts vs strength) updated.
Runs (`train.py`, pinned `.venv`, one worker, seeds 0–4, settings unchanged): blog A, B, SW (15); real A, B (10).
null and pop corpora share `corpora.walks` but are not in the paper: not rerun now.

## Part 2: expected graphs
On an expected graph the neighbour step does not depend on the current node (P = 1πᵀ, π = degree share). Today
the start is drawn from π too, so every token is a draw from π and the optimum has the rank-one closed form of
`optimum_ba.py` (Sec. III B). With uniform starts the first token of each walk is uniform, the closed form no
longer holds, and the optimum must be solved.

Code:
1. `ba_corpus.py`, `train_fresh.py` (fresh epochs), `clock_expected/run.py`: first token of each walk = its start
   node (10 walks per node); later tokens by the graph's step, unchanged.
2. Expected counts J, N: `target.py`'s recursion with s0 uniform and P = 1πᵀ applied as a rank-one operator (no
   dense 10⁴ × 10⁴ adjacency), Gensim's own q, κ tables per seed and setting, as in `blog.py`.
   Check before use: J against Monte Carlo pair counts of the new corpus law (as `optimum_ba.py`'s check), and
   the loss formula against Gensim's loss counter (as `check_loss_formula.py`), both at the existing tolerances.
3. Rank-d optimum: `blog.py`'s solver (Adam then L-BFGS), 3 starts (owner, 2026-12-10: as the overnight optima and
   `stage.py accept`), accepted when degree-bin medians agree within
   0.5% (PLAN §2). Report the share of weight beyond ±6 per setting (as `stage.py`).
   `optimum_ba.py` closed form kept and reported alongside as the ∝-degree reference, not as the optimum.

Solves: expected BA, 3 settings × 5 seeds (each seed is its own graph) × 3 starts = 45; clock graph: see Part 3.
GPUs (owner, 2026-12-10): ash 0–3, ember 0–1, cinder 0–3; each solve waits until its GPU holds no process of any
user. Solver env for every new optimum: `/nobackup/gogandhi/alt_means_sans_k/.venv-toy` (torch 2.14.1+cu126, the
env blog.py names for the optimum stage). Reason: torch 2.15.0 (`alt_smooth/.venv`, used for the earlier optima)
exists only as CUDA 13 builds, which have no kernels for ember's V100s; 2.14.1+cu126 runs on all three servers.
Every earlier optimum is re-solved under Part 3, so all optima in the paper come from one env. Run time not estimated.

Runs:
- Fig. 1(c): `train.py` ba A, B, SW × 5 seeds, one reused corpus (15).
- Fig. 2(a): `train_fresh.py` ba A, B, SW × 5 seeds, fresh corpus every epoch (15).
- Equal-clock test: every run in `clock_expected/run.py` RUNS (A–N, R, S, A1), rescored with
  `clock_expected_protocol.md`'s frozen rules (R0–R4 and later addenda) unchanged. The 12-08 verdicts stay in the
  record as results under ∝-degree draws; the new verdicts are reported next to them, not in their place.

What changes in the paper's claims, stated before running:
- E3 (every node has the same optimal vector) holds under ∝-degree draws only. Under uniform starts the optimum
  is reported as computed, per degree bin with node counts and the max/min ratio of bin medians. Whether Fig. 1(c)
  still serves PLAN 1.4 ("training alone can draw the curve") is the owner's call after seeing it.
- The draft's closed form (Sec. III B) stays as an exact result for ∝-degree draws; the text must say the
  figures no longer use that law.

## Part 3: Gensim's tables from each run's own training corpus (owner, 2026-12-10) — DRAFT, awaiting approval
Found 2026-12-10: Fig. 1 and the expected-BA runs build Gensim's vocabulary (negative-sampling table q, keep
probabilities κ) on the corpus they train on; `blog.py`, link prediction (`gensim_pilot.py`), `step1.py`,
`t1_gradient.py` and the clock test build it on a separate corpus (rng [12345]). Measured on BlogCatalog
(defaults): q differs between the two by 4% (median node), 10% (median node of degree ≤ 3), up to 76%; κ by ≤ 1.5%.
Convention from now on, as DeepWalk/node2vec use Gensim (from memory, not checked against their code): `build_vocab` on the corpus the run trains on; with fresh
walks, on the epoch-0 corpus. On one graph each training seed then has its own q, κ, hence its own optimum.
Also unified: 3 solver starts for every optimum (was 5 for BlogCatalog defaults, 3 overnight, 2 link prediction).

Code:
1. `blog.gensim_model(setting, seed, A)`: vocab on `walks(A, rng([seed, 0]))`, which is the reused corpus of
   `train normal`, epoch 0 of `train fresh` and epoch 0 of `overnight/train_run.py` for that seed. Setup, target and
   optimum stages take the seed; outputs under `SETTING/seedS/`.
   Checked 2026-12-10: `stage_train` uses rng [seed, 0] for the reused corpus and rng [seed, e] for fresh epoch e
   (e from 0); `train_run.py` uses rng [seed, e]; Fig. 3's split runs go through `blog.py` (`run_linkpred.sh`).
2. `linkpred_pilot/gensim_pilot.py`, `step1.py`, `t1_gradient.py`: the same rule. `clock_expected/run.py`: vocab on
   its epoch-0 corpus (rng [seed, 1000]).
3. `expected_graph.py` clock setup: one optimum per distinct vocabulary (seed, walks per node).

Reruns, paper only (old results to the archive first):
| Item | Optima (× 3 starts) | Gensim runs |
|---|---|---|
| Fig. 2(b)–(c) BlogCatalog defaults, window 5 | 5 seeds → 15 solves | reused 5; fresh E 5/10/15/20 × 5 = 20 |
| Supp. Fig. S2, windows 3, 7, 10 | 15 → 45 solves | 3 × 20 = 60 |
| Fig. 2(c) wiki-Vote, ca-AstroPh, Cora, AS, Bitcoin OTC | 5 → 15 solves | 5 |
| Fig. 3 link prediction: 4 networks × 3 splits × 5 seeds | 60 → 180 solves | 60 |
| main.tex window-1 weight (79%): murray targets, BlogCatalog | 5 targets, no solve | — |
| main.tex l. 196 sampled BA, stage0 setting (`step1.py`; seeds 0–4 trained) | 5 → 15 solves | 10 (ordinary, fresh) |
| main.tex l. 199–202 (`t1_gradient.py`, seed-0 optimum, frozen rules R1, R2 re-scored unchanged) | from row 1 | 20 corpora |
| main.tex l. 292 (weight beyond −6 at windows 3, 5, 7, 10) | from rows 1–2 | — |
| Equal-clock test (Part 2): distinct vocabularies, seed 0 at 10, 20, 40 walks, seed 1, k = 10 | 5 → 15 solves | 19 |
| Expected BA (Part 2): already from the training corpus | 45 (running) | 30 |
About 330 solves. Measured A100 times: 5–35 min at n ≈ 10⁴, 150 min for Cora and AS. Fig. 3 is 180 of them.

Implementation notes (2026-12-10, after approval):
- The sampled BA of main.tex l. 196 now runs through blog.py (setting `stage0`, graph from `step1.py graph`) instead
  of step1.py's own float32 solver, so every optimum comes from one solver. Fig. 2(c)'s five networks are trained by
  blog.py `train normal` instead of gensim_pilot.py (same recipe; one trainer for every run).
- Owner, 2026-12-10: Fig. 3's BlogCatalog uses new splits made like the other graphs (split.py, 25% held out,
  seeds 0–2; graph from blogcatalog_graph.py). The 12-02 10% splits and blog_1202.py are archived.
- Old results moved to `archive/vocab_separate_corpus_2026-12-10/` (locally) and the same path under the cluster work
  dir; this includes the BlogCatalog murray, sw and d_exp1 optima, which are not rerun.
- Lanes: `scripts/sampled_target/run_part3.sh` (units ROOT:GRAPH:SETTING:SEED). Targets on the CPU (float64, as on the
  GPU); Cora, AS and ca-AstroPh on ember's V100s, the rest on cinder, solver blocks of 2,000 rows everywhere.

Pairing and plotting (new: there is now one optimum per training seed):
- Every trained run is compared with the optimum of its own seed (same vocabulary). Ratios (Fig. 2(c), Fig. 3) are
  per seed, then averaged over seeds; s.e. over seeds as now.
- Where a figure draws "the optimum" (Fig. 2(b), S2), it draws the mean over seeds of the per-seed degree-bin
  medians, with the seed-to-seed range stated in the caption.
- An optimum whose 3 starts disagree by more than 0.5% in some degree-bin median is rejected: reported, drawn dashed
  and hollow (as `fig2.py` does now), never replaced by a fallback.
- Draft text: "2 random starts (maybe ... 5)" (main.tex l. 195) → 3 starts.

Not rerun now (PLAN evidence outside the draft); each marked in `evidence_inventory.md` as "separate-corpus vocab;
rerun before use": BlogCatalog murray/sw optima (E17, E18), exponent-1 optimum (E35, E36), model graphs (§0.5),
factorial and control graphs (E39, E42), trajectory and smooth-walk runs (E20, E25, E32), the 12-04 clock verdict,
`core_periphery/` (exploratory). The loss-formula checks (E12, C4) do not depend on the convention.

## Part 4: revisions from the 12-17 mock review (#76, #77, #78) — owner decisions 2026-12-17, DRAFT for approval
1. Target (#76): the optimum is the rest point of Gensim's expected update, the function the solver already
   minimizes (smooth read-out σ(0.996x − 0.030) in both terms). No re-solve. Appendix A's loss-counter check validates
   the counts J, N, not this function; a gradient-level check of the update read-out is added (spec before running),
   and T1's failed rules R1, R2 are reported as failed.
2. Fig. 2(c) (#78): all six networks with fresh walks, 3 seeds (BlogCatalog 5), each seed with its own optimum, and
   the optimum against degree drawn for every network. One trainer for Fig. 2(b) and 2(c): overnight/train_run.py at
   E = 5 (BlogCatalog's E = 5 runs serve both panels). Adds optima for seeds 1, 2 of the five networks (10 units, 30
   solves); replaces the five reused-corpus runs. BlogCatalog `train defaults normal` stays for seed 0 only (t1's
   trained point).
3. No corpus optimum now (#78): the fresh-walk runs remove corpus fitting; the text calls the decomposition a
   definition and drops "training alone".
4. Fig. 3 (#77): runs as planned (BlogCatalog now at 25% with committed code). Scoring follows
   `analysis/linkpred_design.md` in full: gate plot, the pre-written reading per graph and score reported as it comes
   out, and the by-degree plot (AUC within bins of the lower endpoint's degree). The 0.005 "negligible" threshold is
   marked "to be confirmed" there: confirmed or changed by the owner before scoring.
5. Missed in Part 2 and added now: the 30 expected-BA Gensim runs (Fig. 1(c) reused, Fig. 2(a) fresh).
6. Disk (owner, 2026-12-11): each unit's target.npy is removed once its acceptance is decided. Targets live on each
   host's local /tmp (owner, 2026-12-17: use scratch; /scratch and /data need an admin-made folder).
7. One machine for every Gensim run (owner, 2026-12-17): all Fig. 1 runs (BlogCatalog, organizations, hep-th, expected
   BA reused and fresh) rerun on the cluster with `scripts/step0/run_fig1_cluster.sh`; step0/train.py and
   train_fresh.py use blog.py's BLAS rule (`gensim_training.require_blas_within`, relative error < 1e-6; ember's
   OpenBLAS is off by 7e-7). Cluster corpora are byte-identical to the laptop's (checked). The laptop runs are in
   `archive/fig1_laptop_runs_2026-12-17/`.

## Reporting (before replacing anything in the draft)
- Every rerun series: old vs new bin medians side by side, with node counts per bin; optima likewise.
- Old runs, optima and figures moved to `archive/walk_starts_degree_2026-12-10/`, with a line in `analysis/INDEX.md`.
- Figures regenerated: `paper_figs/fig1.py` (+ `--raw`, Fig. S3), `fig2.py`, `fig1c_fresh.py`,
  `raw_vs_balanced.py`, `step0/bin_support.py` (Fig. S1), `clock_expected/figure.py`.

## Draft and ledger edits after the reruns
- `main.tex` Fig. 1 caption (l. 75, 80), Sec. III B text and Fig. 2(a) caption: start law and any changed numbers.
- `evidence_inventory.md`: E1, E3, E4, E5–E7, E19 re-checked; `PLAN.md` 1.4 and 3.1 statuses.
- Repo `MEMORY.md`: dated entry recording the switch and why.
