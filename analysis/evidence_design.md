# Evidence plan for the paper (revised 2026-12-03)

> **Status 2026-12-05.** Run plan for figures and gates, subordinate to
> `paper/current/PLAN.md`; where they differ, PLAN.md wins.

One plan from the first figure to the last. Every branch that has been settled is closed at a named gate, so
later experiments run only on what survives. Standards (graphs, settings, epochs, seeds, measures) are fixed
once, with reasons, and apply to every run. Narrative: `archive/analysis_stale_20261211/paper_narrative.md`.

---

## 1. Standards

**Graphs.**
| Role | Graph | Why |
|---|---|---|
| Null case | expected Barabási–Albert (N = 10⁴, m = 5) | every node has the same contexts, so the optimum is flat (exact); isolates training |
| Centrepiece | factorial block model **F** (N = 7,921 after taking the largest component) | crosses community size (moves specificity) with degree class (moves frequency) by construction |
| Control | Chung–Lu graph **C** on F's degrees (N = 7,699) | no communities: specificity tied to degree, the "standard" case |
| Real anchor | BlogCatalog (N = 10,312) | the graph used by prior work on norms vs degree (Zhang, Lu & Shai 2018) and in Fig. 1 |
| Replication (needs approval to download) | PPI (3,890), Wikipedia (4,777) | the other node2vec benchmark graphs; small enough for the exact optimum |

**Training setting.** Gensim defaults throughout (d = 100, window 5 shrinking, negative exponent 0.75,
subsampling 1e-3, 5 negatives), 10 walks of 80 steps from every node. Other settings appear only where a gate
needs them (exponent 1 for the objective; window 1 to show it has no unique optimum).

**Corpus.** Fresh walks each epoch, after Gate C. Reason: a reused corpus adds memorized noise that has
nothing to do with the data (Gate C shows it), so it would contaminate every other comparison.

**Epochs.** E ∈ {5, 10, 20, 40}: Gensim's default and three doublings, each a separate run with Gensim's
linear step-size decay over its own E epochs (so "trained for E epochs" means what a user would get).
- Doubling, because the clock argument makes progress depend on summed step size, which is proportional to
  E; equal spacing in log E gives equal resolution of that clock.
- 40 is the top because BlogCatalog's rarest nodes reach 0.97 of their optimal length by 30; 40 leaves a
  margin and still costs little.
- A run with more epochs is not "the shorter run, continued", so each E is its own run; within each run,
  per-node summaries are also saved along the way (below) for time courses.

**Seeds.** 3 per arm for every Gensim run. Reason: on BlogCatalog, seeds agree within 0.01–0.03 per degree
bin, so 3 give a usable spread; per-node results are averaged over seeds. The smooth walk is deterministic
(one run). Exact optima: 3 solver starts, accepted if degree-bin medians agree within 0.5%.

**What each run saves.** Per-node summaries (length, part along the optimal vector, part pointing
elsewhere) at 200 points evenly spaced through training; full centre and context vectors at the end and at
10 evenly spaced points. Partial results written as the run goes, so a run can be watched and stopped.

**Measures.**
- *Length*: row norm in the balanced split of each score between centre and context vectors. Reason: it is
  defined for the optimum and for trained vectors alike; on BlogCatalog it ranks nodes almost exactly as
  Gensim's own raw centre-vector norms do (rank correlation 0.98–0.99; raw norms about 8% smaller), so it
  stands in for the quantity readers actually plot.
- *Gauge robustness*: every main claim is also checked on gauge-free score statistics. Which gauge-free
  statistic is the principled one is an open decision (Section 5); until settled, claims that hold only in
  the balanced split are labelled as such.
- *Specificity*: KL of a node's context distribution (its row of expected positive pairs) from Gensim's
  negative distribution. *Frequency*: degree; the node's total expected pair count gives the same results.
- *Shortfall*: 1 − trained length ÷ optimal length. *Clock*: pair count × summed step size.

**Rules.** Every test has its pass/fail rule written in the script before it runs. Predictions are scored
first on F and C, which played no part in forming the ideas, then replicated on BlogCatalog (and PPI,
Wikipedia if approved). A failed rule is reported, not re-worded.

---

## 2. Gates: branches closed once, early

| Gate | Question | Answer (evidence) | Consequence |
|---|---|---|---|
| A | Does the objective have a unique minimum at each setting? | Yes at window 5 (defaults, S&W): solver starts agree within 0.3%. No at window 1 (Murray et al.): 99% of pairs never co-occur, scores run off to −∞, starts disagree by 16% per node | Window 1 out of scope (one SI paragraph) |
| B | Is the computed optimum really Gensim's objective? | Formula reproduces Gensim's own loss counter to 1e-4; no trained run gets lower; Gensim's average update vanishes at the optimum (T1 check) | The optimum is the reference everywhere |
| C | Does reusing one corpus change the training part? | Yes: on expected BA and at S&W settings it adds memorized noise above the optimum, removed by fresh walks; at defaults on BlogCatalog it changes little at 5 epochs | Main runs use fresh walks; Fig. 6 shows reuse once, on F, C and BlogCatalog at E = 40 |
| D | Is the shortfall sampling noise? | No: the noise-free smooth walk is *more* short at low degree (BlogCatalog) | Gensim runs only from here; smooth walk repeated once on F as a check |
| E | Does frequency enter the objective? | On BlogCatalog at exponent 0.75, slightly (balanced split); on F and C, not measurably at either exponent | Exponent 1 used only for the objective (Fig. 3 SI), never for training |

---

## 3. Figures, each with its claim, evidence and the objection it answers

**Fig. 1. The puzzle** (exists). (a–c) Norm vs frequency in organization vectors, hep-th words and
BlogCatalog nodes under three settings; (d) expected BA, where the optimum is flat yet trained curves vary.
*Answers*: "the curve is a data property" (it moves with settings; it appears with no data signal).

**Fig. 2. The optimum can be computed, and it has a shape of its own.** Optimal length vs degree for expected
BA (flat), C (falls), F (falls, with community layers) and BlogCatalog (falls); inset: solver starts and
loss check (Gates A–B). *Answers*: "the optimum is unknowable / a solver artefact".

**Fig. 3. Where lengths go: the objective reads specificity.** Optimal length vs specificity, every node of F,
C and BlogCatalog on one axis; F's four cells at fixed degree, in the order frozen from specificity before
solving. SI: exponent 1, gauge robustness. *Answers*: "it's degree in disguise" and "specificity is circular"
(F varies specificity at fixed degree by construction; the ordering was predicted before solving).

**Fig. 4. The training part at the default 5 epochs, and why.** Shortfall per node vs degree, coloured by
specificity, for F, C and BlogCatalog; the same against each node's clock; inset: smooth walk vs Gensim
(Gate D). *Answers*: "the shortfall is noise" and "rare nodes are just noisier".

**Fig. 5. When lengths get there.** Fraction of optimal length reached vs E ∈ {5, 10, 20, 40}, per F cell and
per degree class of C and BlogCatalog; the number of epochs each class needs (E*); degree's extra effect at
fixed specificity vs E, approaching the optimum's own value. *Answers*: "how many epochs does it take" and
"is frequency part of what is encoded, or only of when".

**Fig. 6. Two signs of the training part.** Fresh vs reused corpus at E = 40, per class: shortfall vs
overshoot (Gate C). *Answers*: "train longer always helps" (only with fresh walks).

**Fig. 7. Lengths match before vectors do.** Part along the optimal vector and part pointing elsewhere vs E.
*Answers*: "a matching norm curve means training reached the optimum".

---

## 4. Predictions (written before the runs they concern)

Objective (exact optima; done, Section 6):
- O1: on F, within each degree class small-community nodes are longer, and the four cell medians follow the
  frozen specificity order. O2 (as worded): community size moves length more than degree does. O3: on C,
  length falls with degree (rank correlation ≤ −0.5).

Training (Gensim, fresh walks unless stated; to be frozen in a file before any run):
- T1 (clock): at E = 5, within each community size of F, shortfall is larger for low degree; and at fixed
  specificity, shortfall vs log degree has partial rank correlation ≤ −0.5 on F, C and BlogCatalog.
- T2 (when): every F cell and every degree class of C reaches a shortfall below 0.05 by E = 40; E* differs
  between degree classes and not between community sizes at the same degree class (by more than one doubling).
- T3 (where): degree's extra effect at fixed specificity on trained lengths is within 0.1 of the optimum's
  value at E = 40, on F, C and BlogCatalog.
- T4 (two signs): at E = 40 the reused corpus leaves low-degree classes above their optimal length by more
  than the fresh-walk runs do.
- T5 (directions): reported, not predicted.

---

## 5. Open decision: a gauge-free length

The balanced split ranks nodes like Gensim's raw norms, but a referee will ask for a measure that does not
depend on any split. Two candidates disagree: the centred score norm |X_i − mean| reproduces "length follows
specificity" across nodes but not the community-size effect on F. A principled candidate is the objective's
own readout, the average score a node gives its true contexts minus the average it gives negatives
(Σ_j (p_ij − q_j) x_ij), which is what Oyama et al.'s information-gain argument concerns. Decide before Stage 2
which measure is reported next to the balanced split.

---

## 6. Status and runs

**Done (no training on new graphs):**
- Gates A–D (BlogCatalog, expected BA); Gate E on all graphs.
- F and C built; specificity order frozen; exact optima at both exponents, 3 starts each (spread 0.05–0.15%).
  O1 passes in the balanced split at both exponents (low degree 4.12 vs 3.81, high degree 3.66 vs 3.48; cell
  order = frozen order); O2 fails (degree moves specificity, and so length, more than community size does —
  the frozen specificity values already said so); O3 passes (−0.94). In centred score norms O1 fails.
  Figure `results/sampled_target/factorial/objective.png`.
- BlogCatalog exponent-1 optimum: 5 starts, spread 0.86% (not accepted; rule 0.5%).
- BlogCatalog gauge-free repeat: specificity effect robust; degree's leftover effect measure-dependent.

**Stage 2 runs (needs approval):**
| Graph | Fresh walks | Reused corpus | Runs | Epochs |
|---|---|---|---|---|
| F | E = 5, 10, 20, 40 × 3 seeds | E = 40 × 3 seeds | 15 | 345 |
| C | same | same | 15 | 345 |
| BlogCatalog | E = 10, 20, 40 × 3 seeds (E = 5 exists, 5 seeds) | E = 40 × 3 seeds | 12 | 330 |
| Smooth walk (ash GPU) | F at E = 5 | — | 1 | — |

About 1,020 Gensim epochs at roughly 19 s each, about 5.5 CPU-hours: 35–45 minutes on this Mac's 10 cores.
