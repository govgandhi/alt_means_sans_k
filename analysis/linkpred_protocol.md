# Link prediction: optimum of the expected loss vs trained Gensim vectors (PLAN.md 5.2)

Written 2026-12-02, before any BlogCatalog run. Code: `scripts/sampled_target/linkpred.py`,
`scripts/sampled_target/run_linkpred.sh`; training-graph stages are `blog.py`'s.

## Question and prediction
PLAN 5.2: the part of a trained vector beyond the optimum fits training noise, so scores from the
optimum should predict held-out edges better than Gensim's trained vectors. Stated risk (PLAN 5.2):
stopping short of the optimum can regularize, and on a sampled graph the optimum also fits the
absence of held-out edges; a failure is reported as a result.

## Data and split
- BlogCatalog as in `blog.py` (10,312 nodes, symmetrized, no self-loops).
- Splits k = 0, 1, 2 (seed [2026, 12, k]): a random spanning tree is kept; 10% of all edges are
  held out uniformly from the rest. Every node keeps an edge and the training graph is connected.
  Consequence (judgment call, flagged): edges of degree-1 nodes are never held out.
- Non-edges (true non-edges of the full graph), one per held-out edge:
  - uniform: random node pairs;
  - degree-matched: one endpoint kept (random side), the other replaced by one of the 20 nodes
    nearest in training degree (window doubled for hubs until a non-neighbour of the kept node exists).

## Runs per split and setting (Gensim defaults, PNAS/Murray et al., Schakel & Wilson)
- Optimum of the expected loss on the training graph, `blog.py optimum`, 3 starts.
- Gensim `normal` runs, seeds 0-4.
- Pairs touching a node dropped by min_count are excluded for that setting, for every method alike.

## Scores and metrics
- Primary: the model's score, (u_i·v_j + u_j·v_i)/2 (gauge-free). Metric: ROC AUC.
- Secondary: average precision; cosine of center vectors (Gensim raw U, the optimum's balanced U);
  cosine of balanced center vectors for both.
- Baselines on the training graph: common neighbours, preferential attachment.

## Pass/fail (primary score, per setting and non-edge type)
- PASS: optimum AUC (mean over starts) exceeds the Gensim mean AUC in all 3 splits, by more than
  twice the s.d. of Gensim's 5 seeds in that split.
- FAIL: Gensim exceeds the optimum by the same margin in all 3 splits.
- Otherwise: no difference resolved.
- PNAS (window 1) is predicted uninterpretable before running: a held-out edge is a non-edge of
  the training graph, so J = 0 for every held-out pair, and the clamped objective has zero gradient
  below score -6; the optimum's ranking of these pairs is set by the solver path, not the loss.
  Verified on a toy split (800 nodes): 100% of held-out and non-edge optimum scores <= -6. PNAS is
  reported, not scored.

## Checks before scoring (`linkpred.py check`)
No held-out edge in the training graph; training graph connected, minimum degree >= 1; J = 0 for
all held-out pairs at window 1 and J > 0 for > 99% at windows 5 and 10.
