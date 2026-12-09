# alt_means_sans_k

Govind Gandhi's paper (with Sadamori Kojaku and Yong-Yeol Ahn) for the PRE special collection "Network Science for Understanding AI". **Submit by 2026-12-31.** Draft: `paper/current/main.tex`; scope: `paper/current/PLAN.md`; evidence: `analysis/evidence_inventory.md`; log: `MEMORY.md`.

## Rules for the paper (owner)

- Only *exact results*, *tested predictions* (pass/fail rule written before running) and *stated gaps* go in the paper.
- No run starts until the owner has approved the exact spec.
- Re-verify any 2023–2025 notebook number before using it (a 2026-08 audit found unseeded runs and selective reporting). `paper/archive/20260813_pre-pivot-main.tex` is **refuted**; never build on it.
- Every norm claim names its gauge (balanced or raw).
- A failed test is reported as failed: no changed thresholds or reframing afterwards.
- Never cite a paper, number or result you have not seen; mark claims not verified this session.

## Environment and conventions

- Patched, pinned Gensim 4.4.0 lives in `.venv`. GPU runs: `ash`, `/nobackup/gogandhi/alt_smooth`, GPUs 0–3 only, caches on /nobackup.
- PR into main; **do not request reviewers**.
- Every figure traces to a seeded script, every number to a file. Archive superseded material under `archive/`; don't delete.
