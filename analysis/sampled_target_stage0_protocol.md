# Sampled-graph target, Stage 0: protocol

**Status: revised 2026-12-01; scope updated 2026-12-05 (see Not covered)** after the loss check and the N = 1,000 trial. Serves PLAN 3.2
(bridge: the optimum on a sampled graph) and, through C4, PLAN 2.4 ("training converges to a
different optimum"). Code: `scripts/sampled_target/` (`check_loss_formula.py`, `step1.py`,
`run_step1.sh`). Results: `results/sampled_target/`.

Revisions, with reasons:
- q is read from Gensim's own table, so the target carries no stated approximation.
- Gensim's sigmoid is read at an effective score x̃ = 0.996·x − 0.030 (its compiled table
  index is int((x + 6)·83), integer division). Found by the loss check, which was 1.4% off
  without it.
- C1 is replaced by the frozen-vector loss check (done, passed).
- C2 is restated at bin level. Reason: on the trial graph the target's singular values have no
  gap at rank d, so per-node optimal norms are only weakly determined; this is a property of
  the target. Owner asked for the fix 2026-12-01.
- Every vector set is scored on the loss the solver minimizes, not Gensim's reported-loss
  convention (which reads negative pairs at −x).
- Raw Gensim norms are reported next to balanced ones (published curves use raw norms).

## Question

For one sampled graph, what is the rank-d optimum of the loss Gensim minimizes on average,
and does Gensim trained without a repeated corpus land on it? If yes, that optimum is the
graph-and-settings part of the curve on that graph, and trained minus optimum is training.

## Stage 0 switches

| Piece | Stage 0 | In the target |
|---|---|---|
| Walk starts | 10 walks per node, L = 80 | exact: s_t = (1/N) 1ᵀPᵗ |
| Window | fixed, W = 5 (`shrink_windows=False`) | ρ_r = 1 |
| Negative exponent | 1 (`ns_exponent=1`) | q from Gensim's table |
| Subsampling | off (`sample=0`) | none (not derived) |
| Negatives | k = 5; a negative equal to the true context is skipped | exact (collision term) |
| Sigmoid | Gensim's table | effective score x̃ = 0.996·x − 0.030 |
| ±6 skip | always on in Gensim | not in the target; checked by C3 |
| Vocabulary | `min_count=1`, every node kept | — |

## Target (exact, no training)

- P = D⁻¹A, R = 10, L = 80, s_t = (1/N) 1ᵀPᵗ.
- J_ij = R N Σ_{r=1..W} ρ_r Σ_{t=0..L−1−r} [ (s_t)_i (Pʳ)_ij + (s_t)_j (Pʳ)_ji ].
- M_i = Σ_j J_ij, q = Gensim's negative table from one vocabulary corpus (seed 12345),
  shared by every run.
- N_ij = k q_j (M_i − J_ij).
- E[L](U, V) = Σ_ij J_ij (−log σ(x̃_ij)) + N_ij (−log σ(−x̃_ij)), x̃ = 0.996·UVᵀ − 0.030,
  U, V ∈ ℝ^(N×d).
- Read-out: balanced gauge (QR of U and V, SVD of the core), row norms of the input factor.

## Graph and runs

- Graph: networkx BA, N = 10⁴, m = 5, seed 0 (Fig. 1(d)'s model and size, sampled). d = 100.
- Optimum: two random starts (seeds 0, 1).
- Gensim: 5 seeds each of (a) one corpus reused for 5 epochs, (b) fresh walks every epoch, 5
  epochs; step size 0.025 → 0.0001; one worker.

## Checks and pass rules

- **C1 Formula = Gensim's loss (done, PASS).** Frozen vectors, Gensim's own C code at step
  size 0 on 200 fresh corpora, N = 500: formula within 0.002% and 1.6 s.e. (random vectors),
  0.001% and 0.6 s.e. (structured). |x| < 6 only.
- **C2 Determined at the level the figure uses.** Two starts: medians of balanced norms in
  every degree bin with ≥ 20 nodes agree within 0.5%. The per-node disagreement (max and
  median relative difference) is reported and drawn as the band; it is not a pass criterion.
- **C3 ±6.** Share of positive weight on pairs with x ≤ −6 and of negative weight on pairs
  with x ≥ 6, on the optimum. Pass: both ≤ 1%.
- **C4 Nothing scores lower.** Every Gensim run's E[L] exceeds both starts' E[L].
- **C5 Gensim on fresh walks reaches it.** In every degree bin with ≥ 50 nodes, the median
  ratio of fresh-walk to optimal balanced norm is within 1 ± 0.03, for every seed. Reported
  alongside, not tested: the reused-corpus runs and raw norms.
- **H1 (secondary).** Per-node Spearman between optimal norm and context KL_i ≥ 0.85.

Degree bins (fixed): [m, m+1), [m+1, 2m), [2m, 4m), [4m, 8m), [8m, 16m), [16m, ∞).

## Not covered

Window 1 (no finite optimum may exist) and other graph families.

**Update 2026-12-05.** Subsampling, `min_count` > 1 and shrinking windows are now in the formula
and checked against Gensim: C1 at Gensim defaults (shrinking window 5, ns_exponent 0.75,
sample 1e-3, min_count 5; 300 corpora) passes within 0.004% and 0.52 s.e. for both vector sets
(`results/sampled_target/defaults/loss_check.json`). The optimum checks C2–C4 and H1 also pass at
defaults (`results/sampled_target/step1/defaults/N10000/step1.json`). `target.py` now accepts any
walk-start distribution `s0` (default uniform).
