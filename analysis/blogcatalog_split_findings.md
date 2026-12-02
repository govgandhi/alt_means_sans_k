# BlogCatalog: objective part vs training part (findings as of 2026-12-02)

Serves PLAN.md step 2 (split the Fig. 1 curves into what the objective rewards and what training adds).
Figure: `results/sampled_target/blog/fig_split.pdf`, from `scripts/sampled_target/figure_blog.py`.
Method, formula and checks: `scripts/sampled_target/{target,blog}.py`; walkthrough in the artifact
https://claude.ai/artifact/1ZEb5tP2SSwRfkoXWnzzDa.

## Definitions

- **Objective part**: the exact minimum of Gensim's expected loss E[L] for this graph and setting.
  E[L] = sum_ij J_ij (-log s(x~)) + N_ij (-log s(-x~)), x~ = 0.996 x - 0.030 (Gensim's sigmoid table),
  with J, N the expected positive and negative pair counts under the setting's window, shrinking
  window, subsampling, negative exponent and min_count. No walks are sampled and no step is taken
  in it. It is found numerically (Adam then L-BFGS, rank d, balanced gauge) from several random starts;
  agreement between starts is the evidence that it is the minimum.
- **Training part**: a Gensim run's balanced norm minus the objective part's, node by node.
  It contains everything E[L] does not model: step size and its decay, the number of epochs,
  reuse of one corpus across epochs (normal runs) vs a new corpus each epoch (fresh runs),
  sampling noise, Gensim's +-6 update skip (except at window 1, where it is in the objective),
  gauge drift between the two factors, and float32 arithmetic.

## Checks

| | defaults | PNAS (Murray) | Schakel & Wilson |
|---|---|---|---|
| nodes kept (min_count) | 10,312 | 9,398 (914 dropped) | 10,312 |
| formula vs Gensim's own loss, random vectors | +9.2e-5 | -1.2e-5 (pass) | +1.6e-4 |
| solver starts | 5 | 5 | 5 |
| largest spread of bin medians over starts (pass <= 0.5%) | 0.27% | 3.1% (fail) | 0.55% (marginal fail) |
| largest per-node spread over starts | 2.9% | 16% | 2.2% |
| E[L] above optimum, normal runs | +0.85% | +5.2% | +0.68% |
| E[L] above optimum, fresh runs | +0.53% | +4.7% | +0.18% |

The 1e-4 gaps at defaults and S&W come from the shrinking window: a brute-force count with an ideal
random generator agrees with the formula (-1.7 s.e.), so the formula follows Gensim's stated rule and
Gensim's actual behaviour gives ~1e-4 less loss. Cause not found (stated gap). Every trained run has a
higher E[L] than every solver start, as it must if the starts found the minimum.

## Findings

1. **Our Gensim runs reproduce Fig. 1(c)** (panels a-c): bin means agree within 0.01-0.02 except the
   degree-1 bin under defaults (0.745 vs 0.665). Difference in method: Fig. 1(c) starts walks in
   proportion to degree; these runs start 10 walks at every node (what the target formula assumes).
   That adds ~10 tokens to a degree-1 node's ~12, and under PNAS settings it keeps 117 nodes of degree
   2-3 that Fig. 1(c) drops (14). To make the comparison exact, rerun with degree-proportional starts
   (the formula only needs s_0 changed).
2. **Gensim defaults** (d, g): the objective part falls monotonically with degree (balanced norm 3.64 at
   degree 1 to 2.44 at the top bin). Trained runs fall the same way above degree ~15 (within ~0.1) but
   sit up to 1.15 below it at degree 1. So the rising side of the trained curve is training part; the
   falling side is objective part. Fresh runs show the same deficit, so it is not reuse of one corpus.
3. **Schakel & Wilson** (f, i; the 5 starts differ by up to 0.55% in a bin median, just over the
   0.5% rule, far below the effects read here): the objective part falls with degree. Normal runs sit up to 0.9 above it
   at low degree; fresh runs remove this (within 0.08 everywhere). So the low-degree excess, and the
   small peak at degree ~2-3, come from reusing one corpus for 20 epochs. Both fall ~0.08 below the
   objective at the hubs; source unknown.
4. **PNAS settings** (e, h): provisional. At window 1, 99.25% of node pairs never co-occur and carry
   79% of the negative weight, so the unclamped loss has no minimum. With scores clamped to +-6 (Gensim
   never moves a score past 6), any score already below -6 can grow further without changing E[L], so
   the norm level of the minimum is not fixed by the objective; five starts disagree up to 16% per node
   and 3.1% per bin.
   The black curve (peak ~12 near degree 150, trained ~8) is one of many equal minima. Panel (h)'s
   -4 difference is therefore not yet a measurement of the training part.

## Open (not started)

- Selection rule for the window-1 minima (e.g. minimum norm among minima), or report as a stated gap.
- Degree-proportional walk starts, to match Fig. 1(c) exactly.
- A theory prediction for the training part at low degree (step-size penalty over Gensim's decaying
  schedule), to be preregistered before any run.
- Cause of Gensim's 1e-4 shrinking-window residual.
