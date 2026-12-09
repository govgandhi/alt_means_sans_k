# alt_means_sans_k

Govind Gandhi's paper (with Sadamori Kojaku and Yong-Yeol Ahn) for the PRE special collection "Network Science for Understanding AI". **Submit by 2026-12-31.** Draft: `paper/current/main.tex`.

## Read first

- `paper/current/PLAN.md`: scope and open decisions. Where another file disagrees, PLAN.md wins; change it before changing course.
- `analysis/evidence_inventory.md`: every result and its strength. `analysis/INDEX.md`: which notes are live.
- `MEMORY.md`: dated log of decisions and runs, newest at the bottom.

## Rules for the paper (owner)

- Only three kinds of statement go in the paper: *exact results* (derived or computed without training), *tested predictions* (pass/fail rule written before running), and *stated gaps* ("theory gives X, training gives Y, unexplained"), reported, not chased.
- No run starts until the draft states the question and the owner has approved the exact spec.
- Never use 2023–2025 notebook numbers without re-verification (a 2026-08 audit found unseeded single runs, tautological ablations and selective reporting).
- `paper/archive/20260813_pre-pivot-main.tex` is **refuted** (double subtraction of marginals). Never build on it. `paper/archive/20261207_norm-turnover/` is the older manuscript: reuse its derivations, not its framing or numbers.
- Known results get credit: degree biases walk embeddings (Residual2Vec, Kojaku et al. 2021); angle = community (Qin–Rohe 2013; GRDPG 2022; Kojaku et al. 2024).
- Every norm claim names its gauge (balanced or raw).

## Environment

- The patched, pinned Gensim 4.4.0 environment is `.venv` (`scripts/step0/run_all.sh` uses it).
- GPU runs: `ash`, `/nobackup/gogandhi/alt_smooth`, GPUs 0–3 only, caches on /nobackup (home quota is tight). Cluster paths from 2023–2025 are gone: regenerate, don't recover.
- `environment*.yml` (conda) are for old notebooks only and don't solve on Apple Silicon. `libs/` holds empty gitlinks.

## Conventions

- PR into main. **Do not request reviewers**; the owner adds them.
- Seeded and script-driven: every figure traces to a script, every number to a file.
- Archive, don't delete: superseded material goes under `archive/`, with a line in `analysis/INDEX.md` or `MEMORY.md` saying why.

## How to respond (owner, 2026-12-06)

- Answer the question asked, first and briefly. If you think it's the wrong question, say so in one line, then answer it.
- Say "I don't know" rather than guess. Mark the basis of any claim not verified this session ("from memory", "not checked"); never cite a paper, number or result you have not seen.
- A failed test is reported as failed: no changed thresholds or reframing afterwards. When wrong, say "I was wrong about X".
- No unrequested alternatives or next steps.
