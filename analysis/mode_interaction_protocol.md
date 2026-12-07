# How corpus-noise modes interact during training (protocol)

Written 2026-11-20 18:20, after launching the N = 10^4 toy run and before looking at any of
its output. The rules below do not change after the data are seen. The owner asked for this
run directly and allowed no inconclusive verdicts, so every rule below is a binary split of
an exhaustive quantity.

## Question

Once training reaches the exact optimum (rank one, every node at n0), the rest of training
fits the finite corpus's noise into the free dimensions. Three questions:

1. Do hub norms rise and then fall over training under the *exact* continuous-time
   gradient (the full-batch toy, no sampling, no discrete-step error)?
2. If so, is the fall carried by the hub-localized noise modes?
3. Is it caused by each mode's own reaction (it overshoots or saturates against its own
   target), or by coupling to other modes, i.e. modes sharing the finite set of vector
   directions?

## Setting

**Toy** (`scripts/ba_mechanism/toy_sgns.py`): full-batch gradient flow of the exact
epoch-summed SGNS loss of a fixed corpus.
- Graph and corpus: N = 10^4 BA degrees (m = 5, seed 0); W = 10 walks of length 80; tokens
  iid ∝ degree (the expected graph); corpus rng 9000.
- Training: d = 100, k = 5, q ∝ count^0.75, sample = 0, α = 0.025 → 1e-4, E = 10.
- Snapshots: 10 per epoch, with U and V saved.
- At E = 10 the final accumulated learning is τ ≈ 0.125, past the Gensim hub turnaround
  τ* ≈ 0.055. Gensim's top bin fell to D = 0.33 at (α = 0.025, E = 10).

**Matched Gensim reference:** the same corpus and settings (sample = 0, one worker), trained
in 10 chunks per epoch with explicit learning rates, tracking balanced flat norms.

## Definitions

- **Accumulated learning:** τ(f) = E[α f − (α − 1e-4) f²/2], with f = epoch / E.
- **Optimum:** a_j = log(π_j / (k q_j)), the toy optimum without collision skipping.
- **Flat scores:** Y = U Vᵀ − 1 aᵀ.
- **Noise matrix:** A = C ∘ σ(−a) − Neg ∘ σ(a), the epoch-summed force at the optimum. Its
  full SVD is A = P S Qᵀ (float64).
- **Force at time t:** G = C ∘ σ(−X) − Neg ∘ σ(X). The toy's updates are dU/dτ = G V and
  dV/dτ = Gᵀ U, so exactly
  - dX/dτ = G V Vᵀ + U Uᵀ G.
- **Mode coordinates:**
  - Ũ = Pᵀ U, Ṽ = Qᵀ V, G̃ = Pᵀ G Q;
  - mode amplitude c_k = P_kᵀ Y Q_k.
- **Exact budget for each mode:**

      dc_k/dτ = Σ_j T_kj,   T_kj = G̃_kj (Ṽ Ṽᵀ)_jk + (Ũ Ũᵀ)_kj G̃_jk.

  Split exhaustively into three terms:
  - **drive** = s_k (‖Ũ_k‖² + ‖Ṽ_k‖²). This is the fixed corpus noise; since
    Pᵀ A Q = diag(S), it is never negative.
  - **self-reaction** = (G̃_kk − s_k)(‖Ũ_k‖² + ‖Ṽ_k‖²). This is mode k's own fit pulling
    back on itself.
  - **cross** = Σ_{j≠k} T_kj. These are other modes acting on mode k through shared
    directions.

  drive + self + cross = dc_k/dτ, an identity.
- **Mode groups:**
  - **H (hub-localized):** modes among the top 100 whose largest P_ik² is ≥ 0.1;
  - **B1:** the other modes of rank ≤ 400;
  - **B2:** the rest.
- **Node groups:** hubs are degree ≥ 81 (the earlier top bin); flat norm o_i² = ‖U_bal[i, 1:]‖².

## Gate (accuracy of the bookkeeping, not a hypothesis)

- **Rule:** for the top 400 modes, sum over all snapshot intervals of
  |Δc_k − trapezoid ∫(drive + self + cross)|, divided by Σ|Δc_k|. It must be ≤ 0.10.
- **If it fails:** the snapshots are too coarse, not the physics. Restart from the saved
  snapshot vectors with finer snapshots over the failing intervals and re-check. Verdicts
  are given only once closure passes.

## Hypotheses and decision rules (each binary)

**H1, does the exact flow produce the hub decline?** Take the median hub o² over time and
let D = final / maximum.
- D < 0.9 → YES.
- Otherwise NO: the exact continuous flow does not produce Gensim's hub decline. If the
  matched Gensim run has D < 0.9, the decline needs discrete or stochastic steps, which
  supports candidate B (step size) over a purely continuous mechanism.

**H2, do the hub modes fall?** For each mode in H, compute c_final / c_max.
- At least half of H have a ratio < 0.9 → YES.
- Otherwise NO.

**H3, mechanism of the fall** (applied to whatever falls: the H modes if H2 is YES,
otherwise the top 20 modes by drop c_max − c_final). For each falling mode, integrate the
three budget terms from its peak to the end; the sum is the drop. Pool over the falling
modes.
- I_cross < I_self (cross is more negative) → **COMPETITION.** Other modes take from it.
- Otherwise → **SELF-SATURATION.** The mode overshoots its own target and its own reaction
  pulls it back.

## Reported alongside (descriptive, not tested)

- The interaction map: the integrated T summed by group (H, B1, B2 → H, B1, B2) over the
  rise and fall phases. It shows who feeds whom.
- The diagonal share Σ_k c_k² / ‖Y‖_F² over τ, and the share of ‖Y‖² outside the top 400
  modes ("leakage").
- For each hub node, the peak time of its o² against the peak time of its own localized
  mode.

## Figures

1. **Gate and H1:** hub-node o² against τ, for the toy and the matched Gensim run (same
   axes), with D printed, τ* = 0.055 marked, and the verdict.
2. **H2:** c_k(τ) for every H mode, with B1 and B2 medians, and the verdict.
3. **H3:** stacked drive, self and cross against τ for the pooled falling modes, with the
   closure line, the integrated bars over the fall window, and the verdict.
4. **Interaction:** the group-flow matrices, rise phase against fall phase; the diagonal
   share and leakage over τ.

Script: `scripts/ba_mechanism/mode_budget.py`. Outputs: `results/ba_mechanism/modes/`.
