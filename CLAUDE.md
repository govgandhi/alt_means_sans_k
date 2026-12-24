# alt_means_sans_k — project grounding

Research repo (Gov Gandhi; collaborators Sadamori Kojaku, Yong-Yeol Ahn) for a paper in the PRE
special collection "Network Science for Understanding AI" (editors Jankowski, Radicchi, Loureiro).
**Submit by 2026-12-31.**

## Read first

1. `paper/current/main.tex` — the draft; its introduction states the current question. There is no
   detailed plan file (owner, 2026-12-23: detailed plans constrain more than they guide). The last
   one is archived at `archive/plan/PLAN_2026-12-06.md`; read it for history only.
2. `MEMORY.md` (repo root) — dated log of decisions, PRs and runs, newest at the bottom.
   Entries before 2026-11-12 are in `archive/memory_2026-11-02_to_11-11.md`.

## The paper

The question is the one the draft (`paper/current/main.tex`, REVTeX, PRE) states; don't restate it
from older notes. Older manuscripts under `paper/archive/` are history: don't reuse their framing or
numbers, and never build on `20260813_pre-pivot-main.tex` (refuted).
Analysis notes, the evidence ledger and `analysis/INDEX.md` date from earlier framings; read one only
when a task names it.
- Prior-art boundary: "degree biases walk embeddings" is Residual2Vec's premise (Kojaku et al.,
  NeurIPS 2021); angle = community is known (Qin–Rohe 2013; GRDPG 2022; Kojaku et al. 2024). The
  contribution is never the qualitative observation.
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
