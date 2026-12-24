# Round 4 — inviting editor's read on ambition (2026-12-18)

Basis: paper/rescope/main.tex (skeleton, all four figures placeholders), LEDGER.md v2, first ~5 kB of analysis/evidence_inventory.md, PR #74 description. main.pdf, prior_art.md in full and the newman-pre-writing skill were not read in this pass; claims about prior art below are "from memory" unless the ledger says otherwise.

## 1. What the paper claims now

One sentence: *for SGNS random-walk embeddings, the exact optimum of Gensim's expected loss puts community in the direction and no degree in the length, finite sampling moves degree only into context vectors, and the rank limit brings the centre's frequency back through row weights, so degree in trained norms comes from the rank limit and from training (corpus reuse, unfinished optimization).*

Interesting beyond embedding specialists? As written, barely. It reads as an audit of Gensim. The collection wants "how AI systems learn and organize"; the paper contains exactly that question (where does structural information go when a learner is capacity- and time-limited?) but never states it. The current title ("what the exact optimum predicts") advertises a method, not a finding.

## 2. The most ambitious defensible version

**Principle: in a factorized learner, the data's structure is stored in angles; frequency enters lengths only through two non-equilibrium or capacity channels — the rank constraint's weighting and finite training — and the exact optimum lets you separate them on any trained embedding.**

That is a statement about learned representations, not about node2vec. It is defensible because each half is either exact (C1–C3, C5 first part, C6) or a tested prediction (C9–C11). It generalizes naturally: SGNS on words is the same loss (Levy–Goldberg), and the norm–frequency curve in transformer token embeddings is a known phenomenon (from memory; no transformer evidence in this repo). The paper can *frame* the transformer link in the discussion as a hypothesis with the reason it would or would not transfer (no closed-form optimum, tied embeddings, Adam), but must not claim it.

Three concrete upgrades, in order of value:

A. **Phase diagram for "degree in the optimal norm"** at rank d: on DCSBMs, the within-block norm spread of O_d as a function of (d / number of distinct rows, degree heterogeneity, W). The exact baseline is known at both ends: zero when rows are identical (BA, any d) and zero at full rank. So the order parameter is pinned at two boundaries — a physicist's figure.

B. **A diagnostic for any trained embedding**: decompose ‖u_i‖ into the optimum's norm (computed, no training) plus a remainder, and project the trained vector on the optimal direction (E5 already does this on BA). Report, per graph, the fraction of norm variance that is optimum vs remainder. This is the "where does graph information go" number, and it is usable by others.

C. **Statistical-physics reading**: the expected loss is a weighted low-rank energy; corpus reuse is quenched disorder (one fixed sample) versus fresh walks as annealed. E6 (fresh walks cut the excess to 0.15–0.25×) is then a quenched–annealed difference, and the walk-count scaling of the remainder is finite-size scaling. This is reframing of existing results, not new claims.

## 3. Requirements, reachability, risk

| Extension | Needs | Reachable? | Overclaim risk |
|---|---|---|---|
| A. Phase diagram | rank-d solver on a pre-fixed DCSBM grid (C4 grid already planned); optional perturbative derivation of spread near full rank (weighted PCA, small 1 − d/r) | Runs: yes (solver exists, small graphs). Derivation: uncertain; a leading-order expansion near the identical-rows boundary looks plausible but is not done | Medium: must not call it a "phase transition" unless a sharp change is seen; call it a diagram of an order parameter |
| B. Diagnostic | O_d on all 91 graphs (C7), trained runs, rule for "fraction explained" fixed before running | Yes, but GPU-memory limits on large graphs; listing failures (ledger rule 2) handles selection | Low if reported per family with counts; high if summarised as one average |
| C. Quenched/annealed + scaling | remainder vs number of walks n_w and epochs at fixed optimum; check exponent, e.g. 1/sqrt(n_w) for sampling noise | Runs on expected BA are cheap; E7 (low-degree part does not shrink) is a gap that must be shown, not hidden | Medium: the floor in E7 already breaks simple scaling; report it as the stated gap |
| Word/LLM implication | none new; one paragraph plus words panel from Fig. 1(a) | Yes (words already exist) | High if it goes beyond SGNS words. Keep transformers to discussion, labelled hypothesis |
| "General principle" | wording only, backed by A+B | Yes | Medium: say "factorized SGNS learners", not "learned representations" generally |

Main risk to all of it: C5's consequence for norms has no derivation ("derivation needed" in the ledger). If A shows the rank limit adds little degree dependence on real graphs, the principle reduces to "training does it", which is close to Oyama/Murray (from the ledger's prior-art note). The paper's novelty then rests on B (the separation, done exactly). Write the story so it survives either outcome.

## 4. Revised story figures

1. **"The same graph gives different norm curves; the objective predicts none."** Words, networks, expected BA flat optimum vs three trained curves. [exists: E1, E3, E4]
2. **"Structure is stored in angles at every level; degree reaches length only through capacity."** DCSBM, columns O∞ / finite sampling / O_d; centre vectors and within-block norm vs degree. [cols 1–2 exact; col 3 needs solver runs; context-exclusion size at n=10^4 TODO]
3. **"When does capacity put degree into length: an order-parameter diagram."** Within-block norm spread of O_d over (d/r, heterogeneity), boundaries pinned exactly at 0. [new runs; derivation of boundary behaviour optional/new]
4. **"Optimum plus remainder on 91 graphs: how much of each curve is data, how much is training."** Per-family small multiples plus the variance fraction; cosine trained vs optimal. [new runs; 6 graphs exist]
5. **"The remainder is a quenched-sample effect that fresh walks remove, except a low-degree floor."** Reused vs fresh (budget-matched) on BA, remainder vs n_w and epochs, floor shown as stated gap. [partly exists E6, E7; budget-matched arm new]

## 5. Cut or demote

- Old Fig. 4(c) (cosines) folds into Fig. 4 as an inset; angle–community is review, not result.
- Fig. 3 "how much the optimum predicts" is replaced by the decomposition Fig. 4.
- Subsampling, min count, sigmoid table, uniform-start O(1/L) bullets: appendix, one sentence each in text.
- C8 specificity/planted factorial: supplement, with E40 and BlogCatalog failures reported there.
- Link prediction: drop (already underpowered, rule failed).
- Gensim-specific narration in Sec. IV ("Gensim does not minimize..."): shorten; describe as stochastic optimization on one fixed sample.
- Title: change to the finding, e.g. "Where graph structure goes in a learned embedding: angles from the data, lengths from capacity and training" — only after Figs. 3–4 support it.
