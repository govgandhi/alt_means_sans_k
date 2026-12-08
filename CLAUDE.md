# alt_means_sans_k — project grounding

Research repo (Gov Gandhi; collaborators Sadamori Kojaku, Yong-Yeol Ahn) for a paper in the PRE
special collection "Network Science for Understanding AI" (editors Jankowski, Radicchi, Loureiro).
**Submit by 2026-12-31.**

## Read first

1. `paper/current/PLAN.md` — the agreed plan (2026-11-29, revised 11-30). Every experiment,
   derivation and draft edit serves one of its numbered points; change the plan file before
   changing course. Where any other file disagrees with it, PLAN.md wins.
2. `analysis/INDEX.md` — which analysis notes are live, which belong to the old manuscript, which
   are archived. `analysis/evidence_inventory.md` is the master evidence ledger.
3. `MEMORY.md` (repo root) — dated log of decisions, PRs and runs, newest at the bottom.
   Entries before 2026-11-12 are in `archive/memory_2026-11-02_to_11-11.md`.

## The paper

Working question (PLAN 1.5): which part of an embedding's norm–frequency curve comes from the data
and which from training, and can we predict the training part? Method: the trained vector is the
exact optimum of the expected loss Gensim minimizes (computed from the graph and the settings) plus
a remainder added by training. The draft is `paper/current/main.tex` (REVTeX, PRE).

- `paper/archive/20261207_norm-turnover/main.tex` is the older manuscript ("Degree Information and Norm Turnover…":
  exposure vs specificity, prospective validation). PLAN.md leaves that direction out; reuse its
  exact derivations, not its framing or numbers.
- `paper/archive/20260813_pre-pivot-main.tex` (January 2026) is **refuted** (double subtraction of
  marginals). Never build on it.
- Prior-art boundary: "degree biases walk embeddings" is Residual2Vec's premise (Kojaku et al.,
  NeurIPS 2021); angle = community is known (Qin–Rohe 2013; GRDPG 2022; Kojaku et al. 2024). The
  contribution is the separation into optimum and remainder and the prediction of the remainder,
  never the qualitative observation.
- Norms are defined only in a gauge; every norm claim names it (balanced or raw).

## Rules for the paper (owner, 2026-11-12 and 11-20)

- Only three kinds of statement go in the paper: *exact results* (derived or computed without
  training), *tested predictions* (pass/fail rule written before running), and *stated gaps*
  ("theory gives X, training gives Y, unexplained"), reported, not chased.
- No run starts until the draft states the question and the owner has approved the exact spec.
- **Paper prose** follows the `paper-prose` skill (`.claude/skills/paper-prose/SKILL.md`).
- Never present 2023–2025 notebook numbers without re-verification (a 2026-08 audit found unseeded
  single runs, tautological ablations and selective reporting).

## Environment

- `uv` project (Python ≥ 3.13), `make test`. Scripts state their own dependencies; the pinned,
  patched Gensim 4.4.0 environment is `.venv` (`scripts/step0/run_all.sh` uses it).
- GPU runs: `ash`, work dir `/nobackup/gogandhi/alt_smooth`, GPUs 0–3 only, caches on /nobackup
  (home quota is tight). Older cluster paths from 2023–2025 are gone: regenerate, don't recover.
- Legacy conda envs (`environment*.yml`) are for old notebooks only and do not solve on Apple Silicon.
- `libs/` holds empty gitlinks (upstreams under github.com/skojaku).

## Conventions

- Branch off main (`exp/…`, `paper/…`, `fix/…`), commit on the branch, PR into main.
  **Do not request reviewers**; the owner adds `skojaku` or `yy` when needed.
- Commit only when asked (about daily).
- Reproducible: seeded, script-driven; every figure traces to a script and every number to a file.
- Archive, don't delete: superseded notes and code go under `archive/`, with a line in
  `analysis/INDEX.md` or the repo `MEMORY.md` saying why.
- `AGENTS.md` only points here; keep this file the single source.

## How to respond (owner, 2026-12-06)

- Answer the question asked, first. No preamble, no recap of the question, no closing summary.
- Shortest answer that is complete. No filler hedges or restatements.
- If you don't know, say "I don't know", or say what you would check to find out. Never present a guess as fact.
- Mark the basis of every factual claim not verified in this session: "from memory", "from the abstract", "not checked". Never cite a paper, number, section or result you have not seen.
- Do not substitute a different question, task or goal. If you think the question is wrong, say so in one line, then answer the question asked.
- Do not move goalposts: a failed test or rule is reported as failed. Do not reinterpret the rule, change the threshold or reframe the result afterwards.
- No unrequested alternatives, extensions or next steps, unless the requested approach cannot work; then say why in one line.
- When wrong, say "I was wrong about X" plainly.
- Prefer "this failed / this is unknown" over a plausible-sounding explanation.
