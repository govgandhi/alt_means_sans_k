# Round-2 theory audit of rewrite_plan_v3.md (2026-12-18)

Basis: plan, main.tex (Eq. expected-loss, App. sigmoid l.392), target.py, word2vec_inner.pyx (l.112-128, 225-236), fig1c_fresh.json + scripts/paper_figs/fig1c_fresh.py. E2 numbers and E3 correction size not recomputed (not checked).

## 1. [exact] items

**Loss definition (Sec. 1): wrong as stated.** The plan writes L with s(x) and says the sigmoid table and the +-6 skip "do not change the loss or its minimizer". Gensim's expected update is -grad of L~, where each term uses s(x~), x~ = 0.996x - 0.030 (table index int((x+6)*83), 83 = 1000/6/2 integer), and is *flat* for |x| >= 6. The draft's solver minimizes the read-out loss (App. A); the draft says the two differ by 1.4%. So O_d/O_C are, and must be stated as, minimizers of L with x~ (affine read-out does not change rank or E1). The skip: L~ = L only on |x|<6; its stationary set contains every point whose remaining entries sit beyond +-6, and minimizers of L with entries beyond +-6 are not reachable by Gensim. Fix: "O is the minimizer of L(x~). If every entry of O satisfies |x|<6, O is a stationary point of Gensim's expected update; we report the share of entries (weighted by J+N) beyond +-6." E5 (window 1, weight below -6) already violates this condition, and O_C will violate it heavily (sec. 2). Call the skip an optimization-step obstruction, not "loss-neutral".

**N_ij = k q_j (sum_l J_il - J_ij): correct.** Gensim skips (does not redraw) a negative equal to the predicted word, so the expected count is as written. State the orientation: row = syn0 (window member), column = syn1neg (centre word); window width is drawn per centre.

**Epoch scaling: correct with conditions.** Holds for the conditional average because per-pass draws (reduced window, subsampling, negatives) are i.i.d. across epochs and independent of the corpus, so E epochs give E*(J^C,N^C) with the same argmin. Conditions to state: vocabulary/q/kappa frozen after build_vocab; linear alpha decay is optimization-step. For the fresh arm the target is the E-corpus sum, not O_d (sec. 3).

**E1: correct with conditions.** With degree-proportional starts on the rank-one expected graph *with self-loops*, tokens are i.i.d. ~pi, so J_ij = c pi_i pi_j kappa_i kappa_j g (g independent of identities, including subsampled distances), and log J/N depends on j only, with exclusion too. Breaks if self-loops are removed or min_count drops nodes unevenly (only q,kappa = 0 columns; harmless). State both.

**Balanced norm: correct.** U = P S^{1/2} gives ||u_i||^2 = [(MM^T)^{1/2}]_ii, rotation-invariant; T must be rebalanced from M_T = syn0 syn1neg^T (plan does).

**E3: derivation correct** (N + kqJ = k q_j M_i, so exclusion adds -log(1 - J_ij/M_i)); size at large n not checked. **E4: correct**, and incomplete at rank d (sec. 2).

## 2. O_C spec

Per walk w = (t_1..t_L) of the realized corpus C:
1. Drop tokens with corpus count < min_count *before* anything else (gaps close).
2. kappa_i = (sample_int_i+1)/2^32 and q from C's own counts (gensim_tables).
3. For positions p (centre, node j) and p' (node i) in the pruned walk: m = 1 + #kept among the tokens strictly between, Poisson-binomial over the kappa's of those tokens.
 J^C_ij += kappa_i kappa_j * sum_m P(m) * (W - m + 1)/W * 1[m <= W] (shrink_windows; use 1[m<=W] if off). Truncate the span when P(m <= W) < 1e-12.
4. N^C_ij = k q_j (sum_l J^C_il - J^C_ij).
Cost O(tokens x span x W): 8.2e6 tokens for BlogCatalog, minutes in numba. Validate against Monte Carlo of Gensim's own loop on one corpus (mc_pairs.py pattern) to 3 SE before use. Solver: target.py/step1.py already take (J,N) arrays, so swapping inputs is the main change; <= 3 days is plausible if it accepts dense N^C at n ~ 1e4 (not checked).

**Rank-d existence: not guaranteed.** Most pairs have J^C = 0, N^C > 0. If a zero block S x T exists, X_{d-1} + t(-1_S 1_T^T) has rank <= d and its loss falls monotonically in t; the infimum is at infinity whenever spending one dimension on the block beats using it on the data. Nothing rules this out at d = 128 with W = 10 and 10 walks/node. Also the unbounded entries are exactly those Gensim freezes at -6.
**Acceptance rule (frozen):** (a) gradient norm < 1e-6 x initial; (b) max |x| over J^C=0 entries changes < 1e-3 (relative) between iteration t and 2t; (c) 5 random starts agree in loss to 1e-7 relative and in each bin's readout to < 0.1 corpus-seed SD. Failing (b): declare "no rank-d minimizer" and either fall back (plan's 12-24 fallback) or report O_C restricted to readouts that converge, labelled.

## 3. Design

Nested seeds can separate corpus and SGD variance, but **the fresh arm alone cannot attribute the excess to sampling**: it changes the target (sum of E corpora) and the trajectory together (SW top bins show the fresh excess larger). Attribution needs O_C. SD from 3 corpora (df = 2) is too noisy for a ">2x SD" gate: use >= 5 corpora x 2 SGD seeds.

**R-OC1 (headline, freeze before running):** settings A, B, SW; uniform starts; >= 5 corpora x 2 SGD seeds; bins with >= 20 nodes. Per bin, e_T = mean_{c,s} T/O_d - 1, e_C = mean_c O_C/O_d - 1 (same readout). Bin is *resolved* if e_T > 2 SD_c(e_T). Pass if, in every resolved bin, e_C lies within [0.75, 1.25] x e_T *and* |e_T - e_C| < 2 SD_c of the difference. Report fraction of resolved bins passing; no post-hoc threshold change.
**R-OC2 (fresh arm):** O_C computed on the union of the E epoch corpora predicts the fresh-arm T by the same rule. This turns the fresh arm into a test instead of an ablation.

## 4. Numbers

Recomputed from fig1c_fresh.json: excess = T_norm/O_d_norm - 1 (balanced norm, per bin; O_d norm = 1.3055 for A, 1.261 for B; checked a/b share the baseline). 1 - excess_fresh/excess_reused: A 73.5, 73.0, 72.7, 73.8, 77.0, 80.9, 83.9%; B 97.3-98.3%; SW 82.7, 81.5, 78.4, 73.0, 53.0, 14.4, -25.1%. Plan's 73-84%, 97-98%, 83%/14%/-25% are **correct**. Fix the wording: "excess" is the *relative* excess of T over O_d (sample + optimization), single SGD seed per arm (to check), and the SW drop is gradual (53% in bin 5), not only top two bins.

## 5. Readout

||M_i.|| is gauge-free and comparable across rungs in principle, but **unsound for O_C**: rows are dominated by unobserved entries that O_C drives far negative and Gensim never trains past -6, plus a common column term (log k, (1 - alpha) log theta_j) that inflates every row. Use a loss-weighted centred norm: r_i^2 = sum_j w_ij (M_ij - mbar_j)^2 with w_ij = (J_ij + N_ij)/sum_l(J_il + N_il) from the expected counts (the same w for every rung), mbar_j = column mean. Keep ||M_i.|| only as a secondary readout. The balanced norm shares the same sensitivity; report the share of weight beyond +-6 next to it.

## Verdict: ready with changes
Required: restate the loss as L(x~), drop "skip does not change the minimizer" and add the |x|<6 condition; E1 self-loop condition; O_C spec + existence acceptance rule; R-OC1/R-OC2 frozen with >= 5 corpora; weighted centred readout; fix the "excess" definition.
