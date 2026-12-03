# The training part on BlogCatalog at Gensim defaults (findings, 2026-12-02 to 12-03)

Serves PLAN.md Sections 3–4: what training adds to the exact optimum on a real graph, and where frequency
and specificity enter. Builds on `analysis/blogcatalog_split_findings.md` (the exact optimum and the
5-epoch Gensim runs). All runs: BlogCatalog, Gensim defaults (d = 100, window 5 shrinking, exponent 0.75,
sample 1e-3, 5 negatives, 10 walks × 80 per node, uniform starts) unless stated.

**Status words.** *Exact*: follows from the loss, no training. *Tested*: pass/fail rule written in the
script's docstring before running. *Exploratory*: looked at without a rule; not a paper statement.
Every number below comes from a file listed in the last section.

**Norms** are row norms in the balanced split of each score between centre and context vectors. Trained
vectors are rotated onto the optimum (one orthogonal matrix, scores unchanged) before being split into the
*part along* each node's optimal vector and the *part pointing elsewhere*, both divided by the optimal norm.

---

## 1. Summary in plain words

1. At defaults, rare nodes end far short of their optimal norm (0.66 at degree 1). This is too little
   optimization, not sampling noise: removing the noise makes it slightly worse.
2. The lag sits in rare nodes' own centre vectors. Their part of the loss is nearly flat (curvature ∝
   degree), and after the first half epoch they approach their target on their own.
3. Training longer with fresh walks closes the norm gap (30 epochs: within 0.03 at every degree), but the
   vectors keep about 30% of their optimal norm pointing elsewhere. A matching norm curve does not mean the
   embedding reached the optimum.
4. Two channels: the **objective reads specificity** (how unusual a node's contexts are), plus a frequency
   term that is mostly Gensim's negative exponent 0.75; **training reads frequency** as each node's clock,
   with specificity shaping the path.
5. A rising branch has more than one cause: under-training here, memorized walk noise on expected BA and
   with a reused corpus. Which one dominates depends on graph and settings.

## 2. Is the shortfall noise? The smooth walk

**Smooth walk** = Gensim's training with every update replaced by its exact average over corpora (its
sigmoid table and ±6 skip included), from Gensim's seed-0 start, Gensim's step schedule. No sampling noise.
Script `smooth_walk.py`; run on ash (A100).

- Converged in sub-steps: doubling from 4,000 to 8,000 to 16,000 per epoch changes bin medians by
  < 0.0002 (`report.json`). **Tested, pass.**
- Final norm ÷ optimal norm, by degree bin (1, 2.4, 4.5, 7.4, 13, 23, 42 … 2292):
  Gensim fresh (5 seeds) 0.66, 0.78, 0.85, 0.91, 0.96, 0.99, 1.00 … 1.03;
  smooth walk 0.59, 0.70, 0.76, 0.83, 0.89, 0.96, 1.00 … 1.24.
- Pre-written outcomes: "too little optimization" (within 0.05 of Gensim everywhere) and "noise" (within
  0.05 of the optimum everywhere). **Neither passed.** The smooth walk is *further* from the optimum at low
  degree (and overshoots at hubs), so noise does not cause the shortfall; noise helps rare nodes a little
  and damps hubs. Loss: smooth walk 0.18% above the optimum, Gensim 0.53%.
- The off-optimum part is not noise either: the smooth walk keeps 32–66% of the optimal norm pointing
  elsewhere.
- Caveat: the average-update formula matches Gensim's measured update exactly at the optimum but only to
  cosine 0.97 at a trained point (`t1_gradient.py`, other session). Part of the smooth-walk–Gensim
  difference could be that mismatch.

## 3. Why are rare nodes slow? Hypotheses (train window = epochs 0–2.5 of the 5-epoch smooth walk)

| | Hypothesis | Result | Status |
|---|---|---|---|
| — | Each node's own update count (t_i = updates × step) sets its progress | Across settings (defaults vs S&W fresh) the curves agree within 0.056 at equal t_i but only for t_i ≥ 32 (S&W has no rarer clock); within one run, nodes at equal t_i differ by up to 0.34 (rare nodes late are further along than hubs early) | Tested, both fail (`clock_check.py`, `clock_within_run.py`) |
| H1 | Linear relaxation in the loss's curvature at the optimum, from epoch 1 | Misses epoch 2.5 by up to 0.07 (mid degree) and 0.24 (hubs); too slow at degree 1, too fast at 10–40 | Tested, fail (`linear_predict.py`; Krylov converged) |
| — | Weak modes of the optimum are learned last | Mode 1 is 96% learned, mode 50 about 50%, but rare nodes do not sit in weak modes: predicts a flat 0.73 | Exploratory, fail (`mode_check.py`) |
| H2 | Centre vectors sit at their best response to the current contexts | Hubs do (distance 0.01–0.04 at epoch 2.5); rare nodes do not (0.73) — their best response is already 2–5× longer | Tested, fail for rare nodes (`cond_opt.py`) |
| H3 | Rare nodes' progress comes from their own centre vectors, contexts given | Contexts frozen at epoch 1: degree < 32 within 0.008 at epoch 2.5. Frozen at 0.5: within 0.02. Frozen at 0.1–0.3: fails | Tested, pass below degree 32 from epoch 0.5 (`centre_relax.py`) |
| H4 | Training-free: contexts = the optimum's from the start | Rare nodes roughly right (0.61 vs 0.55), mid degrees far too fast (error up to 0.33); infinite-time limit lands on the optimum (max |1 − ratio| 0.004) | Tested, fail (`centre_relax.py optimal`) |
| H5 | Closed-form linear relaxation of each node's own problem | Rare nodes too slow (0.46 vs 0.55): far from the target the row is steeper than at it | Tested, fail (`row_linear.py`) |

What survives: **two phases.** Epochs 0–0.5: context vectors form and every node is held back. After
0.5: low/mid-degree nodes approach their targets on their own, slowly when rare. Each node's own problem
has curvature roughly ∝ degree: smallest eigenvalue 0.24 at degree 1 to 500 at the top (`row_linear.py`,
figure `hypotheses.png` panel d). The part pointing elsewhere forms in the first 0.1 epoch and then decays
very slowly (`guts.png` panel b).

## 4. Longer training (exploratory; one seed, fresh walks, no prediction attached)

30 epochs, Gensim's decay stretched over all 30 (so epoch 5 here is not the end of a 5-epoch run).
Per-node records every 0.05 epoch; full vectors every epoch.

| Epoch | deg 1 | 2.4 | 4.5 | 7.4 | 13 | 42 | 129 | 402 | 1342 | 2292 |
|---|---|---|---|---|---|---|---|---|---|---|
| Gensim 5 | 0.80 | 0.92 | 0.97 | 1.01 | 1.02 | 1.02 | 1.03 | 1.03 | 1.02 | 1.03 |
| Gensim 10 | 0.91 | 0.99 | 1.02 | 1.03 | 1.02 | 1.01 | 1.02 | 1.02 | 1.03 | 1.04 |
| Gensim 30 | 0.97 | 1.01 | 1.02 | 1.01 | 1.01 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 |
| Smooth 30 | 0.91 | 0.97 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 1.03 | 1.03 |

- Norms reach the optimum; vectors do not. Gensim at epoch 30, along / elsewhere: degree 1 0.91 / 0.34,
  degree 8–31 0.96 / 0.29, degree ≥ 128 0.97 / 0.24 (from 0.88 / 0.52 at epoch 5).
- Smooth walk at epoch 30: loss 0.013% above the optimum while degree 1 is at 0.91 — the loss is very flat
  in rare nodes' directions.
- Only with fresh walks: with one reused corpus, more epochs trade under-training for memorized noise
  (S&W normal runs: +30% at low degree, `blogcatalog_split_findings.md`).

## 5. Two channels: specificity and frequency

**Specificity** KL_q(i) = KL of node i's context distribution (its row of expected positive pairs,
normalized) from Gensim's negative distribution q. From the expected counts alone. `spec_check.py`.

**Objective (at the exact optimum).**
- Optimal norm vs specificity, all nodes: rank correlation 0.89; vs degree: −0.68.
- P1, at fixed degree (exact degree groups, no binning below degree ~70): rank corr. ≥ 0.7 in every group.
  73 of 74 pass (0.67–0.92; degree 58, 37 nodes, at 0.67). **Tested, fail (narrowly).**
- P2, degree adds nothing once specificity is known: partial rank corr. 0.41 (rule ≤ 0.2).
  **Tested, fail**: at equal specificity, hubs have larger optimal norms (by up to about 0.18).
- **Exponent test** (rule written before computing the optimum): with negatives ∝ frequency (exponent 1,
  setting `d_exp1`), degree's extra effect is −0.08 (both solver starts: −0.081, −0.077). E1 (|.| ≤ 0.2)
  **pass**, E2 (smaller than at 0.75) **pass**. Caveats: the two exponent-1 starts differ by 0.75% in a bin
  median (acceptance rule 0.5%), so the result is provisional; P1 at exponent 1 fails more widely (21 of 74
  groups below 0.7, 0.60–0.9); a ±0.05–0.1 residual wave in degree remains.
- Side observation: degree-1 nodes attached to the same hub have identical contexts and therefore an
  identical optimal norm (horizontal stripes in `spec_check.png` panel a).

**Training (shortfall s = 1 − trained ÷ optimal norm).** `freq_channel.py`, saved runs only.
- F1, at fixed specificity frequency sets the shortfall: partial −0.79 (rule ≤ −0.5). **Tested, pass.**
- F2, at fixed frequency specificity does not: partial −0.27 (rule |.| ≤ 0.2). **Tested, fail**: at equal
  degree, more specific nodes are slightly less short. Smooth walk: −0.93 and −0.44. Both fade with more
  training (epoch 10 of 30: −0.11 and −0.08).

**Exact result (from the form of the loss).** Node i's positive and negative expected counts are
J_ij = M_i p_ij and N_ij = M_i k q_j (1 − p_ij), with M_i its total pair count (frequency) and p_i its
context profile (specificity). So its part of the loss is L_i(u) = M_i f(u; p_i, V). With the context
vectors V fixed, its centre vector follows the same path as any node with the same profile, at speed ∝ M_i:
frequency sets the clock, the profile sets the path and the target, and the target (the minimizer of f)
does not depend on M_i. This derives the per-node clock (YY's t_i) and says when it holds (contexts
settled, after about epoch 0.5) and when it cannot (the first half epoch). It also says the objective's
extra frequency effect must enter through the node's role as a context, where q carries the exponent —
which the exponent test supports.

## 6. Reconciliation with earlier results

| Earlier result | Fits? |
|---|---|
| Fresh = normal runs at defaults (shortfall not reuse) | Yes |
| PR #62: 20× smaller step at matched total leaves the window-5 curve | Yes (step size is not the cause at window 5); the smooth walk is the zero-step limit and its hubs overshoot more, the same direction as PR #62's top bin rising as the step shrinks |
| Oyama et al. App. G (rare words short from too few epochs) | Yes |
| YY synthesis: wider windows, rise = rare-node lag, fall = objective | Yes |
| **Expected BA (Fig. 1d): rise is memorized noise above the optimum, removed by fresh corpora** | **No — a different cause of a rising branch**; that optimum is one shared direction, learned in 2–10% of training |
| **S&W normal runs overshoot at low degree** | **"Train longer" holds only with fresh walks** |
| **YY: lag governed by t_i** | **Only after contexts settle** (exact result above); fails from the start of a run |
| S&W hubs 0.08 below the optimum | Unexplained (stated gap) |
| Window 1 (Murray settings) | Out of scope: no unique optimum |

## 7. Open

- Settle the exponent-1 optimum (more starts, 0.5% rule).
- Test the clock law on the dense 30-epoch smooth walk after epoch 0.5: nodes of similar specificity,
  plotted against M_i × (summed step since 0.5), should fall on one curve. Rule to be written first.
- Hold-out repeat of "15 epochs with fresh walks remove the rising branch" on a graph not yet seen.
- Per-node step sizes ∝ 1/degree should equalize convergence (curvature ∝ degree): a prediction, not run.

## 8. Files and how to rebuild

Data too large for git (`*.npz`, about 2 GB) lives in `results/sampled_target/blog/` locally and in
`/nobackup/gogandhi/alt_smooth/` on ash; every file is regenerated by the script named.

GPU stages (ash, `CUDA_VISIBLE_DEVICES` ∈ 0–3; the expected counts come from `blog.py target SETTING`):

| Script | Makes | Figure / page |
|---|---|---|
| `blog.py setup/target/optimum d_exp1 S` | exponent-1 optimum (2 starts) | — |
| `smooth_walk.py init` (local), `run K [E]`, `report` | smooth walk at K sub-steps, 5 or E epochs | `smooth_page.py` → `defaults/smooth/smooth.html` |
| `linear_predict.py E0 M CHUNK` | H1 | `guts_figure.py` → `defaults/smooth/guts.png` |
| `cond_opt.py` | H2 | `hypotheses_figure.py` → `defaults/smooth/hypotheses.png` |
| `centre_relax.py frozen|tracked E0 E1`, `optimal 0 5 5 4000` | H3, H4 | same |
| `row_linear.py opt|e0.5` | H5 | same |
| `spec_check.py compute SETTING` | specificity per node | `spec_check.py analyze SETTING`, `spec_figure.py`, `exp_figure.py` |

Local (Gensim, this Mac): `clock_check.py`, `trajectory.py [E]` (Gensim replay; 30 epochs with dense
records), `clock_within_run.py`, `mode_check.py`, `freq_channel.py`, pages `trajectory_page.py`,
`curve_page.py`, `long_page.py 30`.

Published pages (private; share from each page's menu):
- Training replay: https://claude.ai/artifact/KUDz3DVV5zMti7Ur4bMGgz
- Smooth walk vs Gensim: https://claude.ai/artifact/79AbCKqNVHHeW8BHcJwRZh
- Norm–degree curve over training (5 epochs): https://claude.ai/artifact/6JVmkqnu3CEPE5XfeJhMiZ
- Norm–degree curve over 30 epochs: https://claude.ai/artifact/FePWcAEpUKt1RZu87PJAJL
