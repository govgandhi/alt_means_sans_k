# Negative-sampling exponent test on the expected DCSBM

Written 2026-11-15 16:33:05, after computing the theory (results/split/exponent/theory.json)
and before any exponent-1 training. Rules below do not change after training.

## Question
Where does the exact theory put degree, and does training put it there and nowhere else?
At exponent e, the optimum's context side carries (1 − e)·log θ_j; the centres are degree-free at
every e (θ_i cancels). Exponent 1 is the clean baseline (theory: no degree anywhere, apart from the
collision term, max 0.053); exponent 0.75 (the default) has a predicted context-side degree term.

## Design
- Same graph, walks (corpus seeds 0–4) and Gensim settings as scripts/split/dcsbm.py (sample = 0);
  only ns_exponent changes. The e = 0.75 vectors are the existing results/split/dcsbm_vec_s*.npz.
- Theory factors: balanced factorization of X* (rank 3): centre U*, context V*.
- Trained factors: balanced gauge of Gensim (U, V).
- **Cross-fitted alignment** (no quantity is tested on the data its rotation was fit to):
  - centres are tested after a rotation fit on contexts (trained V → V*);
  - contexts are tested after a rotation fit on centres (trained U → U*).
- Structural part = the 3 aligned coordinates; residual = the other 97.

## Theory values (from theory.json)
| | centre norm n_a (blocks 0,1,2) | context-norm slope vs log θ (per block) |
|---|---|---|
| e = 0.75 | 1.670, 1.692, 1.680 | −0.143, −0.146, −0.144 |
| e = 1.0  | 1.634, 1.654, 1.643 | ≈ 0 (< 3e-5) |

## Rules (per exponent, each block, pooled over 5 seeds)
- **R1, centre level:** median aligned-centre norm within 1% of its own exponent's n_a, and closer
  to it than to the other exponent's n_a (the two differ by ≈ 2.2%).
- **R2, context degree term:** within-block OLS slope of the aligned-context norm on log θ:
  - e = 0.75: within ±25% of the theory slope;
  - e = 1.0: |slope| ≤ 0.036 (a quarter of the e = 0.75 theory slope).
- Both exponents must pass for the claim "degree enters exactly where the theory puts it".
- **Not predicted (stated gap):** residual size vs degree. Shown, not tested.
- Figures: node-level density plots of trained vs theory for centres and contexts, both exponents.

## Results (results/split/exponent/eval.{json,png}; 5 seeds pooled)
- **R1 PASS, both exponents, all blocks.**
  - Centre medians: e = 0.75 gives 1.667/1.689/1.677 (theory 1.670/1.692/1.680); e = 1 gives
    1.631/1.650/1.639 (theory 1.634/1.654/1.643).
  - Every block is 0.2% under its own theory, and about 2% from the other exponent's value.
  - The uniform 0.2% shortfall is consistent with residual leaking into the 3 aligned dimensions;
    not investigated.
- **R2 PASS, both exponents.**
  - e = 0.75: trained slopes −0.1425/−0.1457/−0.1448 against theory −0.1425/−0.1463/−0.1443
    (seed s.d. ≈ 0.002).
  - e = 1: trained slopes +0.0011/+0.0017/+0.0007, i.e. zero within about one seed s.d.
- **Residual (not predicted; stated gap):**
  - The residual² rises and then falls with degree at both exponents, including e = 1, where the
    theory has no degree anywhere.
  - At e = 1 the centre and context residuals coincide up to log θ ≈ 2.4.
  - At e = 0.75 the context residual peaks lower and earlier than the centre residual.
  - The rise-then-fall shape is therefore produced by training alone, not by the objective.
- **Display change made after the results:** the residual panel's equal-count bins hid the hub
  end (one bin spanned log θ 1.1–6). It now uses fixed bins of 0.25, with the last bin pooling
  log θ > 3 (28 nodes per seed). This does not affect R1 or R2.
