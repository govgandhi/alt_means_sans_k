# Norm turnover on the expected BA graph: mechanism test protocol

Drafted 2026-11-14. **Not frozen yet.** It is frozen by committing this file before any
run in the grid below; after that the rules here do not change.

## Hypothesis

On the expected Barabási–Albert graph of Fig. 1(d) the exact optimum of the expected
loss gives every node the same center vector (`scripts/step0/theory.py`). Any
norm–degree curve there therefore comes from outside that optimum. We hypothesize it
comes from two training effects with opposite signs:

- **H-rise (convergence speed).** A node's gradient scales with its frequency, so
  frequent nodes approach the common optimum first. At any finite stopping point rare
  nodes are shorter. This needs no finite-data effect.
- **H-fall (fitting the finite sample).** The corpus is a finite sample. Rare nodes have
  never been seen with most other nodes; the finite-corpus loss pushes those scores down
  without limit, so rare vectors grow once training has run long enough to fit their
  sample. Hubs have seen most of their pairs and stay near the common optimum.
- **The peak** sits at the degree where a node has had enough updates to begin fitting
  its own sample.

The hub-averaging account (hubs pulled toward the mean and shortened) is the rival.
In a toy with plain gradient descent, hubs stayed near the optimum and rare nodes grew
(scratchpad `toy_theory_check.py`, 3 seeds). That toy did not use Gensim.

## Fixed design

- **Graph and walks.** Exactly as Fig. 1(d) (`scripts/step0/ba_corpus.py`): BA degrees
  with N = 10,000 and m = 5, graph seeds 0–4, walks of length 80 on the expected graph
  (every token an independent draw in proportion to degree).
- **Training.** Gensim defaults, setting A in `scripts/step0/train.py`: 100 dimensions,
  window 5, five negatives, exponent 0.75, subsampling 1e-3, min count 5, alpha 0.025
  to 1e-4, one worker. Only walks per node (W) and epochs (E) change.
- **Nested corpora.** For each seed, generate one corpus of 800 walks per node. The
  W-walk corpus is its first W·N rows, so a smaller corpus is a subset of a larger one.
  Token seed: 5000 + graph seed, which reproduces the existing W = 10 corpus.
- **Grid (W, E).**

  | Axis | Cells |
  |---|---|
  | Training length at fixed data, W = 10 | (10, 5), (10, 20), (10, 80) |
  | Data at a fixed update budget W·E = 200 | (10, 20), (40, 5) |
  | Data at a fixed update budget W·E = 800 | (10, 80), (40, 20), (160, 5), (800, 1) |

  At fixed W·E, Gensim processes the same number of tokens with the same linear
  learning-rate decay. Only how often each sampled pair repeats changes. (800, 1) is
  the near-infinite-data limit: every pair is seen once.
- **Outcomes.** Primary: balanced center norm (`balanced_left_norm`). Secondary: raw
  center norm. Both are divided by their mean over nodes, as in Fig. 1.
- **Binning.** As in Fig. 1: log-spaced degree bins, four per decade, keeping bins with
  at least 10 nodes in every seed. Curve = seed mean per bin; s.e. over 5 seeds.
- **Theory line.** `theory.py` level for every cell. The optimum is flat in all cells.

## Quantities (computed per cell, exactly as defined here)

- **Peak bin p:** argmax of the seed-mean binned curve.
- **Fall F:** (curve[p] − curve[last]) / curve[p]. F = 0 when p is the last bin.
- **"Has a fall":** curve[p] − curve[last] > 2·SE, where SE is the s.e. over seeds of
  the per-seed difference (curve[p] − curve[last]).
- **Unseen-pair count U_i:** the number of nodes j never within 5 positions of i in the
  cell's corpus, counted before subsampling. Gensim subsamples and shrinks windows
  stochastically, so U_i is an approximation, stated in advance.
- **Within-bin association R:** in each bin at or above p, Spearman correlation between
  balanced norm and U_i across nodes, averaged over those bins. Computed per seed. This
  holds degree roughly fixed, because U_i and degree are almost collinear across bins.
- **Diagnostic (not a criterion):** for each node, the share of its scores u_i·v_j below
  −6, where Gensim's MAX_EXP stops updates.

## Predictions and pass/fail rules

- **P1, training length moves the peak** (W = 10, E = 5 → 20 → 80):
  - p is non-increasing across the three cells and strictly lower at E = 80 than at E = 5.
  - F is strictly increasing.
- **P2, data removes the fall at fixed updates:**
  - Budget 800: F strictly decreases along (10, 80) → (40, 20) → (160, 5) → (800, 1),
    and (800, 1) does not "have a fall".
  - Budget 200: F(40, 5) < F(10, 20).
- **P3, the fall follows unseen pairs:** R > 0 in all 5 seeds in cell (10, 80).

All criteria are evaluated on the balanced norm. Raw-norm results are reported beside
them and do not change the verdict.

## Interpretation (fixed now)

- **All pass.** The curve on this graph is explained by convergence speed plus fitting
  of the finite sample. The peak is a training-length and corpus-size quantity, not a
  property of the nodes.
- **P1 fails.** The peak is not set by training length. The hypothesis is rejected as
  stated.
- **P2 fails.** The fall survives when there is enough data to see every pair, so it is
  not finite-sample fitting. Next, test Gensim mechanics one at a time (the MAX_EXP
  cutoff, linear learning-rate decay, subsampling) in the plain-GD toy.
- **P3 fails while P1 and P2 pass.** Corpus size and training length matter, but not
  through unseen pairs specifically. Report this as a stated gap.
- **The (10, 5) cell has no interior peak in the rerun.** Report that the Fig. 1(d)
  default curve did not reproduce, and stop before interpreting the rest.

Every cell is reported, including failures. No rule is changed after the first run.

## Cost

Token passes in units of N·80·W·E summed over the 7 distinct cells: 50 + 200 + 800 +
200 + 800 + 800 + 800 = 3650. That is 2.9e9 tokens per seed and 1.5e10 for 5 seeds,
one Gensim worker per run. Before freezing, time one existing cell, (10, 5), to fix the
wall-clock estimate. That cell is already in `results/step0/runs`.
