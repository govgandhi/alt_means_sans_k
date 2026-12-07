# Link prediction: trained vs optimal vectors — design (DRAFT, 2026-12-06)

Serves PLAN.md 5.3 (task 1). Draft for the owner's approval; nothing has been run. Replaces
`linkpred_protocol.md` (set aside 2026-12-06).

## Question
On held-out edges, do the optimal vectors (exact minimizer of Gensim's expected loss on the training
graph) rank true edges above non-edges better or worse than Gensim's trained vectors? If they
differ, is the difference carried by the norms?

No direction is predicted: the remainder may fit training noise (optimum better), or stopping short
may regularize (trained better; Gao et al., arXiv 1802.03560). Both outcomes are reported.

## Reference protocol
Aiyappa et al., ICML 2025 (arXiv 2405.14985; code github.com/skojaku/degree-corrected-link-prediction-benchmark):
- 25% of edges held out; one negative per positive; AUC-ROC; 5 repeats (Sec. 2).
- Degree-corrected negatives (Sec. 3, Alg. 1): draw both endpoints from a list where node i appears
  k_i times; reject edges, duplicates, self-pairs. Under uniform negatives a degree-only score
  (preferential attachment) reaches AUC 0.83 on average; under degree-corrected negatives 0.54.
- Their embedding score is the dot product of one embedding matrix (`calc_prob_i_j`).

## Design
| Item | Choice | Why |
|---|---|---|
| Split and negatives | Aiyappa et al.'s package (`dclinkpred`), β = 0.25, degree-corrected negatives, 1:1 | Reference protocol; not our own code |
| Repeats | 3 splits (seeded); per split 5 Gensim seeds and the optimum (2 solver starts, accepted under the 0.5% rule) | Separates split variance from training variance |
| Setting | Gensim defaults only (d 100, window 5, exponent 0.75, sample 1e-3, 5 epochs, 10 walks × 80, uniform starts) | One setting; window 1 has no unique optimum |
| Graph | BlogCatalog only (ASSUMPTION, owner to confirm) | Optimum machinery exists; at defaults it shows a low-degree shortfall (E16), so there is a norm difference to test |
| Score | The model's own score s_ij = (u_i·v_j + u_j·v_i)/2 | What the loss trains; gauge-free |
| Metric | AUC-ROC | Reference metric; one number = P(edge outscores non-edge) |
| Baseline lines | Preferential attachment, common neighbours | Anchor: what degree alone and a simple heuristic get |

**Gate (before any scoring).** On each training graph, plot balanced norm vs degree for trained
(5 seeds) and optimal vectors, with node counts per bin. Proceed only if at least one degree bin
with ≥ 30 nodes differs by more than 5% in bin median (threshold to be confirmed). Otherwise stop:
there is no norm difference for the task to detect.

**Two vector sets only** (owner, 2026-12-06): Gensim defaults and the optimum, both in the balanced
gauge so their norms are comparable. No hybrid or rescaled vectors.

**Pre-written reading (per split, then across splits).** Difference = optimum AUC − mean trained AUC.
Resolved if it has the same sign in all 3 splits and exceeds twice the trained seed s.d. in each.
A resolved difference below 0.005 AUC is reported as negligible in practice (threshold to be
confirmed).

## Output (three plots, nothing else)
1. **Gate plot:** norm vs degree, trained vs optimal, node counts per bin.
2. **Main plot:** AUC for optimal and trained (5 seed dots); one column per split; PA and CN as
   horizontal lines.
3. **By degree:** AUC within bins of the test pair's lower endpoint degree (both positives and
   negatives binned the same way), optimal vs trained. Shows where any difference sits.

## Checks before running
- No test edge in the training graph; negatives are non-edges of the full graph.
- Nodes isolated or dropped (min_count) in the training graph: pairs touching them are excluded
  for every method alike; report how many.
- Share of test pairs with zero expected positive count J at window 5 (pairs the optimum pushes to
  very low scores); report it.
- Read `dclinkpred`'s splitter (does it keep the training graph connected?) and Alg. 1's
  test-edge exclusion (the paper's text and algorithm differ) before using them.

## Not in this design
Uniform negatives, cosine scores, other settings, edge-feature classifiers, ranking metrics.
Each can be added later as one change against this baseline.
