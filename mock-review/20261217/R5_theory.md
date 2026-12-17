# Referee report (Reviewer 5): theory of SGNS / random-walk embeddings

**Manuscript:** "Using networks to explain why embedding norms rise and fall with frequency" (PRE, Network Science for Understanding AI)
**Version reviewed:** worktree at `85cb58c`, `paper/current/main.tex` (PDF pp. 1–7), `supp.tex`, with notes, code and results in the repository.
**Scope of this report:** the derivations in Sec. II and Appendices A–B and the supplement's Sec. S1, how they connect to the experiments of Sec. III, and the theory around the "remainder". Unwritten sections and polish are not judged.
**Checks:** scripts and outputs in `<scratch>/round/r5/` (`outputs.txt` holds every number quoted below). None of them reads or writes the worktree.

---

## Summary

The paper computes the expected Gensim SGNS loss for DeepWalk corpora in closed form: finite walks, shrinking windows, subsampling and `min_count` deletion, the negative-collision skip, and the sigmoid table. It minimizes that loss at rank d and calls the trained balanced norm minus the optimal balanced norm the "remainder". On the expected Barabási–Albert graph the optimum has identical centre vectors, so any degree dependence in trained norms is not part of the optimum. On BlogCatalog the optimum falls with degree, and trained norms fall short of it at low degree. Across six networks this shortfall "ranges from the whole rising branch to nothing".

The pair-count algebra is correct, and I could verify it exactly. The weak points lie between that algebra and the claims:

1. The objective the "optimum" minimizes is not the one the loss check validates.
2. The only gradient-level check failed its own pre-registered rule, and the paper does not report the failure.
3. The window-1 argument gives the wrong reason.
4. "Exact optimum" on sampled graphs is a heuristically accepted numerical stationary point.
5. The six-network comparison uses reused corpora, so the two parts of the remainder the paper names can cancel.
6. Balanced norms are not a property of a node's own scores, and the paper never checks its conclusions in a node-local gauge-free measure.

## Strengths

1. Eqs. (3), (4), and (A2)–(A4) are exactly right for Gensim 4.4.0's pair generation: reduced windows drawn per kept position, deletion before windowing, `min_count` drops, a skipped (not redrawn) negative equal to the positive target, and non-stationary starts. I verified this by brute-force enumeration to a relative error of at most 7.6e-13 (`check_pair_counts.py`).
2. The expected-BA construction (Sec. III B) is a clean null model. Its rank-one optimum and its norms 1.304, 1.259 and 1.275 reproduce independently: 1.3045, 1.2592 and 1.2746 from `networkx` BA(10⁴, 5) with continuous tables.
3. The sigmoid-table index constant is right. The compiled C uses `((0x3E8 / 6) / 2)`, which is 83, not 83.33, and the half-bin mean read-out of 0.996x − 0.030 follows from it.
4. The authors freeze acceptance rules and disclose failures (Cora and AS starts above the 0.5% rule). That makes the problems below findable.

## Weaknesses, ranked

1. **[blocker] Which objective is "the loss Gensim minimizes"?** One symbol x̃ stands for two different read-outs of the table. The App. A.3 check validates the loss-counter read-out. The optimizer minimizes the update-consistent read-out. The two expected losses differ by 1.8–3.1%, about 500–750 times the check's 0.004% agreement, and the expected-BA optimum norm moves by 1.6%. (Comment 1.)
2. **[major] The update-level validation failed and is not reported.** T1 rule R1 at its pre-registered point P_g gives mean z² = 1.392, against a null of 19/17 = 1.118 for a 20-corpus t statistic, with cosine 0.967. Sec. II B instead reports the powerless test at the optimum. The "hub drift up to 0.35" is reported without a standard error, and the authors' own formula predicts at most 0.06 there. (Comment 2.)
3. **[blocker] Fig. 2(c) cannot separate shortfall from excess.** All six networks were trained on one reused corpus, which the paper itself shows adds an excess (Fig. 2(a)). Mid-degree ratios of 1.03–1.04 appear in every network. "No training part on AS Internet and Bitcoin OTC" may be cancellation. Binning by degree also mixes token counts that differ several-fold across networks. (Comment 3.)
4. **[major] Existence and uniqueness are misstated.** The window-1 reason given (the ±6 skip) is wrong, and the archived manuscript had the right proposition. Window 3 on BlogCatalog has the same pathology on 0.54% of pairs. Two starts agreeing in bin medians do not certify an optimum: in a toy case, stationary points within 1.1e-6 relative loss differ by 6.9% per node. (Comments 4–5.)
5. **[major] "Training alone draws the entire curve"** conflates the finite-corpus objective (Eq. 1) with optimization. For sparse realized counts that objective has no finite minimizer, so the reuse excess depends on the training budget by construction. (Comment 6.)
6. **[major] The gauge question is under-treated.** Balanced norms are non-local: they depend on how many other rows resemble a node's row. When rank M* < d, the fibre of exact minimizers is larger than GL(d). The 24% raw-versus-balanced discrepancy exceeds several of the effects claimed. (Comment 7.)
7. **[major] The expectation over corpora is conditional on Gensim's vocabulary tables**, and "the numbers of walks only rescale it" is false. (Comment 8.)
8. **[major] There is no theory of the remainder,** and Sec. III does not deliver the tests of candidate sources that Methods promises. (Comment 9.)
9. **[major] Credit:** Landgraf & Bellay (2017), and Zhang, Lu & Shai (2018), whom the authors' own audit flags; Levy, Goldberg & Dagan (2015) is still uncited (#53). (Comment 10.)
10. Minor points: how frequency enters the rank-d optimum, notation collisions, draft artifacts, the duplicated supplement section, and scope. (Comments 11–16.)

---

## Detailed comments

### 1. Two sigmoid read-outs; the validated one is not the one minimized [blocker]

**Location:** main.tex:169, App. A 1 (387–389), App. A 3 (448–451); PDF pp. 2, 6–7. Code: `scripts/sampled_target/check_loss_formula.py:57–60, 98`; `step1.py:84–85`; `blog.py:200–205, 369–371`.

**Problem.** App. A 1 says the table "evaluates σ at x̃ ≈ 0.996x − 0.030 … and we replace x by x̃ in Eq. (2)". Gensim 4.4.0 (`word2vec_inner.pyx:225–236`) reads the table at different arguments in its update and in its loss counter:

- **Update.** For both labels, f = EXP_TABLE[⌊83(x+6)⌋] and g = (label − f)α. The negative term therefore behaves like −log(1 − σ(x̃)) = −log σ(−0.996x + 0.030).
- **Loss counter.** Before the lookup it sets `f_dot = -f_dot` for negatives, so it accumulates −log σ(−0.996x − 0.030).

`check_loss_formula.py:98` uses the counter form (`gensim_loss_terms(-x)`). The solvers in `step1.py` and `blog.py` minimize J·softplus(−x̃) + N·softplus(x̃), the update form.

**Evidence.**

- `check_loss_readouts.py`, BA(500, 5), the App. A 3 setup: the two expected losses differ by 3.05% at the check's random N(0,1) scores and by 1.81% at the optimum. A check that agrees to 0.004% therefore *rejects* the update form as a description of Gensim's loss counter. It validates J, N and the counter's read-out, not the solver's objective.
- `check_readout_ba.py`, for a free score with r = 1/(1+k):

  | Read-out | Optimal score |
  |---|---|
  | Exact sigmoid | −1.6094 |
  | Gensim's actual update sign change on the table | −1.5904 |
  | Update form (solver) | −1.5858 |
  | Counter form | −1.6361 |

  The solver lands within half a table bin of Gensim's true fixed point, so the *optimizer is right* and the text and its validation are wrong. On the expected BA graph under Murray settings the norm is 1.259 with the update form, 1.279 with the counter form and 1.269 for Qiu et al. The inset of Fig. 1(c) shows exactly the differences this choice makes. The read-out alone moves the defaults optimum from 1.313 to 1.304 (0.7%), which is more than the 0.5% acceptance rule.

**Fix.**

- Define the target as the zero of Gensim's *expected update*, equivalently the minimizer of the potential whose derivative is the update. Write both read-outs explicitly.
- State that App. A 3 validates J and N through the loss counter, and that the update read-out rests on the source code.
- Replace "the loss Gensim minimizes" (abstract l. 20; l. 58, 125) with "the expected objective Gensim's updates descend". Gensim's reported loss is not that objective.
- Note in passing: the docstring of `t1_gradient.py:3` ("U*, V* minimizes E[L] built from Gensim's *loss* table") contradicts the solvers.

### 2. The gradient-level check failed at its pre-registered point; the hub drift lacks an error bar [major]

**Location:** main.tex:198–202 and the source comment at l. 202; `results/sampled_target/blog/defaults/t1.json`; `scripts/sampled_target/t1_gradient.py:12–19`.

**Problem.** The rule text (written 2026-12-02) defines R1 at P_g, a trained Gensim point: "mean z² ≤ 1.2". `t1.json` gives `gensim.mean_z2 = 1.392` (`R1_pass: false`) and cosines of 0.967 (U) and 0.964 (V). The draft's source comment reports "R1 passed at the optimum, mean z² 1.13". That moves the test to the point where the update is about 0.7% as large as at the trained point, so the test has little power.

The z statistic uses a standard error estimated from 20 corpora, so under the null z ~ t₁₉ and E[z²] = 19/17 = 1.118. The result at P* (1.126) is exactly null. The result at P_g (1.392) is a real excess of about 0.27, or roughly half a standard error per coordinate on average, which is significant over millions of coordinates. E21 in `evidence_inventory.md` lists this as a gap, but the paper is silent about it.

**R2.** The measured per-bin drift at the optimum is −0.139 (degree bin ≈ 713) and +0.348 (≈ 1342). The formula's drift for the same bins is +0.019 and −0.030. Adjacent bins with opposite signs, and an amplification of the per-corpus change at step 1e-5 by Σε/1e-5 ≈ 6.3×10³, suggest noise. Yet l. 201 states a real drift "by up to 0.35 over a full run".

**Fix.**

- Report the R1 failure.
- Repeat R1 at two step sizes (1e-5 and 5e-6). A discrepancy that scales with step size is a finite-step artifact of the linear-response test; one that does not means J or N is wrong somewhere.
- Report per-bin standard errors of δ_measured. Then either delete l. 201 or state that hubs are not at Gensim's fixed point. That second outcome would also qualify l. 298, "the falling branch … is the optimum".
- The sentence "If our solution is the minimum, training started from it should leave it in place" (l. 198) states a necessary condition only. Say so.

### 3. Fig. 2(c): reused corpora mix the two parts of the remainder [blocker for abstract l. 23]

**Location:** Fig. 2(c) caption (main.tex:277), l. 299–301, abstract l. 23; `results/paper_figs/fig2_ratios.json`.

**Problem.** Fig. 2(c) trains with "one corpus reused for 5 epochs". The paper's own Fig. 2(a) and l. 260 show that reuse adds an excess of up to 134% on the expected BA graph, largest where counts are low. A low-degree ratio near 1 can therefore be a shortfall cancelled by memorization.

**Evidence.**

- `fig2_ratios.json` shows ratios above 1 at intermediate degrees in every network: AS 1.037–1.039 (degrees 2–7), Bitcoin OTC 1.043 (degree 2), wiki-Vote up to 1.044, ca-AstroPh 1.026, BlogCatalog 1.028. The excess is present everywhere. "Within 4% of the optimum at every degree" on AS and Bitcoin is therefore not evidence of "no training part".
- Degree is the wrong abscissa for a training account. With 10 walks of 80 tokens from every node, a degree-1 node gets about 10 + 790/⟨k⟩ tokens. That is ≈ 22 on BlogCatalog, where ⟨k⟩ = 64.8 (computed, `blog_distances.py`). In a network with ⟨k⟩ ≈ 4 it is about 200 (AS Internet's ⟨k⟩ ≈ 4 is from memory, not checked).

**Fix.**

- Rerun Fig. 2(c) with fresh walks every epoch, the design of Fig. 2(b), on all six networks.
- Plot trained/optimal against expected token count (or count × Σ step sizes) as well as degree.
- Pre-register a collapse test: if update count drives the shortfall, the six fresh-walk curves should collapse on that axis. This turns "we cannot yet predict which a given network will show" (l. 301) into a tested statement.
- Until then, drop "to nothing" from the abstract.

### 4. Window 1: wrong reason; window 3 differs in degree, not kind [major]

**Location:** main.tex:290–294; PLAN §0.3 and §3.3; supp. Fig. S2 (window 3); `blog.py:51–55`.

**Problem.** The text says the ±6 skip "leaves the loss unchanged as such scores drift further, so the window-1 optimum is not unique". App. A 1 says the skip is *not* modelled in Eq. (2), so it cannot be the reason for any property of that optimum.

The correct statement is the one in the archived manuscript (`paper/archive/20261207_norm-turnover/main.tex:716–727`, proposition "Loss convergence and balanced norms"): if J_ij = 0 < N_ij for some pair, the unrestricted infimum is not attained. Minimizing sequences send those scores to −∞, and the total balanced norm diverges (tr (MM^T)^{1/2} = ‖M‖_* ≥ ‖M‖_F). With the skip modelled as a clamp, as `blog.py` does for the Murray setting, the minimizers form a continuum. Both statements are needed, and the current text gives neither.

**Evidence.**

- *BlogCatalog* (`blog_distances.py`, 400 BFS sources): 99.4% of ordered pairs lie beyond distance 1, 39.1% beyond 2, and **0.54% beyond 3**; none lie beyond 4 in the sample. At window 3 without deletion shortcuts, 0.54% of pairs have J = 0, which is the same pathology. The reported D = 3.1e-4 negative weight below −6 at window 3 (`results/overnight/rules.json`) is consistent with those scores diverging.
- *Toy graph* (`check_existence.py`: Watts–Strogatz, n = 60, diameter 10, d = 8):

  | Window | Share of pairs with J = 0 | Behaviour as iterations grow 300 → 30 000 |
  |---|---|---|
  | 1, 2, 3 | 93%, 82%, 67% | the most negative score keeps falling (to −2 780 at W = 2, −4 037 at W = 3); per-node norm spread across starts reaches 70–236% |
  | 10, 12 (≥ diameter) | 0 | converges |

  At W = 1, rank 8 comes within 2.9e-8 of the full-rank infimum while scores reach about −650.

**Fix.** Restore the proposition. Report, per window, the share of pairs with J = 0 and their share of negative weight (computable from J, unlike "weight below −6 at the optimum", which depends on where the solver stopped). State that window 3 is accepted because that share is small, not because a minimizer exists. Correct the comment at `blog.py:53` ("Gensim never moves a score past ±6"): Gensim skips the pair's update, but u_i and v_j still move through other pairs.

### 5. "Exact optimum" on sampled graphs is an accepted numerical stationary point [major]

**Location:** abstract l. 20; main.tex:58, 191–203 (incl. "2 random starts (maybe we need ot increase it to 5)" and the TODO for Table S1); Fig. 2 captions.

**Problem.** On a sampled graph the rank-d problem is non-convex (weighted logistic PCA). A minimizer exists when every N_ij > 0 pair also has J_ij > 0, because the loss is then coercive on a closed set. It need not be unique. The acceptance rule (two starts, degree-bin medians within 0.5%) cannot detect per-node non-uniqueness, and "exact" is reserved in the repository's own rules (CLAUDE.md, "Rules for the paper") for results "derived or computed without training".

**Evidence** (`check_uniqueness.py`, full support, W = 12): at d = 8, five starts reach stationary points (‖∇‖ ≤ 3e-5) whose losses agree to 1.1e-6 relative (Δ ≤ 0.0017 on 1 601.95). Their per-node balanced norms differ by up to **6.9%** and their bin medians by 1.8%. At d = 4 the five starts coincide.

**Fix.**

- Call it a "numerical minimizer". Keep "exact" for the expected BA graph, where the minimizer is in closed form.
- Use at least 5 starts. Report the per-node spread (not only bin medians), the gradient norm, and the gap to the full-rank lower bound Σ_ij[J softplus(−x*) + N softplus(x*)]. The gap shows how hard the rank constraint binds; it is not a global certificate.
- Fill Table S1.

### 6. "Training alone draws the curve" on the expected BA graph [major]

**Location:** abstract l. 21–22; main.tex:96–97, 258–261; Fig. 1(c).

**Problem.** With a reused corpus, Gensim descends Eq. (1) with the realized n⁺ and redrawn negatives (E[n⁻ | corpus] = k q_j(n⁺_{i·} − n⁺_ij)). It does not descend Eq. (2). The paper's own l. 261 attributes most of the curve to "memorization of the reused corpus", which is approach to the *finite-sample* objective. That objective's target has degree-dependent noise, of order KL(Ĉ_i ∥ q) ≈ H(q) − log m_i (`analysis/norm_theory_notes.md` §2).

On a BA graph with 10⁴ nodes, a degree-5 node has about 400 tokens and so about 2 400 positive pairs (two sides × Σρ_r = 3 at shrinking window 5) spread over 10⁴ contexts. Most n⁺_ij in low-degree rows are therefore 0. By the argument of Comment 4, Eq. (1) then has no finite minimizer at full rank. The reuse excess is therefore budget-dependent by construction (issue #50 makes the same point for the old experiments).

"Training alone" thus credits the optimizer with a property of the finite data. That runs against the paper's own thesis that norms can be read as properties of the data only through their optimal part.

**Fix.** Write trained − opt_E as (opt_corpus − opt_E) + (trained − opt_corpus), or, since opt_corpus may not exist, show that the reuse excess grows without bound with epochs while the fresh-walk excess does not. Reword the abstract to: "on this graph the optimum is flat; the degree dependence of trained norms comes from fitting one finite corpus, plus a 5–12% part we cannot explain".

### 7. Gauge: non-locality, the larger fibre when rank M* < d, and the size of raw–balanced differences [major]

**Location:** main.tex:183–188, 238, 249; App. B (454–473); Fig. 1(c); PLAN §2 ("A gauge-free length is still open (E37, E40)").

**(a) Balanced norms are not node-local.** ‖u_i‖² = [(MM^T)^{1/2}]_ii depends on the other rows of M.

- `check_gauge_locality.py`: M = [[1,0],[0,0]] gives node 1 a norm of 1. Adding an identical second row, M = [[1,0],[1,0]], gives 0.841.
- For a block of m identical rows a, orthogonal to the rest, the balanced norm is (‖a‖²/m)^{1/4}. Equal score rows in blocks of 10 and 160 give 2.648 and 1.324.

So "embedding norms can be read as properties of the graph" (abstract l. 26) needs the caveat that the balanced norm of i is not a function of i's scores. The authors' E39/E40 (small-community nodes longer in balanced norms, not in centred score norms) is exactly this multiplicity effect. Gensim's raw vectors inherit the same non-locality to the extent training stays near balanced, so this is interpretive, not a reason to drop balancing.

**(b) The fibre is larger than GL(d) when rank M* < d.** On the expected BA graph, M* = 𝟏a^T and d = 100. Then u_i = u_0 + z_i with z_i ∈ null(V) is an exact minimizer for any z_i. `check_readout_ba.py` builds raw centre norms from 4.8 to 22.9 with degree-dependent z_i, and UV^T = 𝟏a^T to 2e-16. Line 238, "Every node thus has the same optimal vector and the same norm", holds only in the balanced gauge (l. 249 says so; l. 238 does not). Line 183 should say the symmetry group is GL(d) only when rank M = d.

**(c) Size.** Raw norms are "up to 24% smaller" (l. 188), and factor_balance.md reports per-node errors up to 12.45%. These exceed the effects the paper interprets: "within 4%" on AS and Bitcoin, the 5–12% "unexplained" excess, the 0.5% acceptance rule. The literature curves the paper sets out to explain are raw norms.

**Fix.**

- Add a node-local, gauge-free length to Figs. 1(c), 2(b) and 2(c): the score-row norm ‖M_i·‖, or its q-weighted version (Σ_j q_j M_ij²)^{1/2}. State which conclusions survive. E14 already says the fall of the optimum holds "for every split with exponent ≥ 0.25"; put that in the text.
- Justify balancing by the gradient-flow argument as it actually applies. Gensim does not "start balanced" (V = 0). Its imbalance U₀^TU₀ ≈ n/(12d²)·I ≈ 0.09·I (BlogCatalog) is about 1e-4 of the final Gram, so gradient flow would end nearly balanced, and the observed 8–16% imbalance comes from finite steps.

### 8. The expectation is conditional on the vocabulary tables; "walks only rescale" is false [major]

**Location:** main.tex:141, 151, 176–177; App. A 2 (402–403).

**Problem.** q_j ∝ c_j^α, κ_i(c_i, C) and the `min_count` set are all functions of the same random corpus, so N_ij = k q_j(c)(row_i − n⁺_ij) is not linear in independent counts. Eq. (2) with Eqs. (3)–(4) is E[L | vocabulary tables], with the tables plugged in from one `build_vocab` corpus (`step1.py:4–5`, `t1_gradient.py:48`, `train_fresh.py:51`).

"The numbers of walks and epochs only rescale it" (l. 177) is false whenever `min_count` > 1: more walks change which nodes survive. The paper's own Fig. 1 caption is a counterexample: "the minimum count removes 12% of BlogCatalog nodes" at Murray settings, and that share depends on n_w.

For BlogCatalog degree-1 nodes, with about 22 tokens each, a Poisson-level fluctuation gives a relative error in q_j of about 0.75/√22 ≈ 16%. The seed-to-seed range of 0.002 on the expected BA graph is reassuring only because counts there are ≥ 400.

**Fix.** Say "conditional on Gensim's vocabulary tables". Correct l. 177. Report the variability of BlogCatalog's optimum (per node, low-degree bins) across 3–5 vocabulary corpora.

### 9. No theory of the remainder; Methods promises tests that Results does not run [major]

**Location:** main.tex:205–207, 179–181, 297–301; abstract l. 25 ("need help here").

**Problem.**

- Line 206–207 lists the candidate sources (corpus, step size, early stopping, initialization, ±6 skip) and says "Section III tests which of them produces it". Sec. III tests only corpus reuse (Fig. 2(a)) and epochs (Fig. 2(b)).
- The only mechanism stated is l. 181, "frequency sets how often the node is updated". The repository holds an exact statement that should be in the paper (E28): node i's centre loss is M_i·f(u_i; p(·|i), V). With V fixed, gradient flow traverses the same path at speed ∝ M_i.
- The repository also holds the failures that bound this account: clock-law failures E22, E23 and the 12-04 overnight run; failed linear-relaxation descriptions E27. With E20 (noise-free training ends further short), they show the shortfall is deterministic under-optimization, but not a per-node clock.
- "Low-degree nodes are under-optimized" therefore follows from the epochs series, not from any per-node curvature or frequency argument. The cross-network pattern (Comment 3) is not predicted by degree.

**Fix.** Either cut l. 206–207's promise or run the tests (step size at matched Σε, as in PLAN's E47; initialization scale; skip versus saturation). State E28 as a lemma, with its scope (V fixed), and the failed clock tests as a stated gap. Add the pre-registered collapse test of Comment 3.

### 10. Credit [major; extends #53 with new items]

- **Landgraf & Bellay (2017), arXiv:1705.09755**, "word2vec Skip-Gram with Negative Sampling is a Weighted Logistic PCA" (abstract checked). Section II B describes exactly this rank-d weighted logistic problem but cites only general weighted-low-rank results (Srebro & Jaakkola; Gillis & Glineur, l. 193). Cite it where the rank-d problem is introduced.
- **Zhang, Lu & Shai (2018), CIKM**, "Improve network embeddings with regularization". The authors' own audit says it shows on BlogCatalog that high-degree norms plateau and low-degree norms overtake after about 10 iterations, and recommends citing it where training dependence is discussed (`analysis/norm_prior_work.md:16, 96, 122`; I did not read the paper). That is the qualitative content of Fig. 2(b), on the same network. It is absent from main.tex and references.bib.
- **Levy, Goldberg & Dagan (2015), TACL 3:211** (PDF read). Sec. 3.2 gives word2vec's dynamic-window weights (W−r+1)/W, i.e. ρ_r in Eq. (3); "dirty" subsampling before windowing, i.e. App. A 2's premise; deletion of rare words before windowing, i.e. `min_count`; and context-distribution smoothing PMI_α (their Eq. 3), the α-dependence in l. 180 and Eq. (6). The paper derives the exact expected counts and the rank-d optimum, which is new, but l. 140 ("That limit requires α = 1, fixed windows, no subsampling") presents these ingredients as unaddressed. #53 tracks this citation for the old Corollary 9, and the omission persists in the rewrite and now also covers Eq. (3) and App. A.

### 11. The centre's frequency does enter the rank-d optimum [minor]

Line 180 is careful ("Without the rank limit … the center's frequency cancels"). Line 181 and Sec. III B ("Its frequency therefore scales its share of the loss without changing the best score") invite the reading that the optimum carries no frequency effect. At rank d the weights couple rows. `check_frequency_weight.py` scales one node's centre row of J and N by c ∈ {0.1, 1, 10}, leaving its unrestricted target row unchanged, and re-solves at d = 4. Its balanced norm moves 2.484 → 2.473 → 2.383 (4%), and the relative row-fit error 0.38 → 0.23. Add a sentence: in the optimum, frequency enters through the weights of a weighted low-rank fit. This matters for Q2, why the optimum falls with degree.

### 12. Notation [minor]

| Symbol | Collision | Location |
|---|---|---|
| k | number of negatives (l. 128, 251 "−log k") and degree k_i (l. 227, same paragraph as 251); T_k in Eq. (A2) where k means "kept" | |
| C | total retained count (A1, l. 401), the constant in J = C p p^T (l. 242), and the corpus 𝒞 | |
| c_j | "frequency" (l. 128) and "count" (l. 401) | |
| P, Q | transition matrix and SVD factor (App. B l. 472); q is also node2vec's parameter (l. 170) | |
| p | p(j\|i) (l. 180), kept-token law p_j (l. 241), node2vec's p (l. 170) | |
| m | BA parameter (l. 196) and number of kept tokens (Eq. A3) | |
| t | step index (Eq. 3) and subsampling threshold (A1) | |
| E | edges (2E, l. 227) and path matrices E^{(g)}_m | |
| x̃ | both the table argument (App. A 1) and the unrestricted per-entry optimum (l. 180, 192, Eq. 6); x̃_ij and x̃*_ij name the same quantity (l. 180) | |

Undefined: n (number of nodes, first used l. 249), D in P = D⁻¹A (l. 155), 𝟏 (l. 249, 411), s₀ ("walk starts").

Eq. (6) gives the read-out argument. State the score itself, x* = (x̃* + 0.030)/0.996.

### 13. Draft artifacts and inconsistencies [minor]

- Line 25 "(need help here)"; l. 195 "2 random starts (maybe we need ot increase it to 5)"; l. 291 "passes passes".
- Line 129 ("a fixed number of walkers … for each node") contradicts the Fig. 1 caption ("10n walks … started in proportion to degree").
- Fig. 1 caption l. 80 says "80 steps"; the code uses 80 tokens, i.e. 79 steps (`scripts/step0/ba_corpus.py:9, 23`).
- The remainder is defined per node as a difference (l. 205), but plotted as a ratio of bin medians (Fig. 2(c)) or a relative excess of bin means (l. 260). The median of ratios is not the ratio of medians. Use one definition.
- Solver-start agreement is 0.27% (Fig. 2 caption), 0.34% (supp. Fig. S2) and "5 starts" (E11) against "2 starts" (l. 195).

### 14. The supplement duplicates App. A 2 [minor]

supp.tex:52–80 restates Eqs. (A3)–(A4) almost verbatim, under the same labels. Keep the derivation in one place. The supplement adds only the truncation rule (l. 80), which belongs in App. A 2.

### 15. Scope of "the optimum" [minor]

The ±6 *skip* and the integer-83 read-out are Gensim's. word2vec.c, from memory, saturates the gradient beyond ±6 rather than skipping it. The optimum is therefore implementation-specific at the 1% level: 1.259 against 1.269 on the expected BA graph comes entirely from the read-out. Say so wherever "skip-gram" is used generically (title, l. 18, 125).

### 16. Code comment [minor]

`blog.py:53`: "Gensim never moves a score past ±6" is false (see Comment 4). The clamp correctly models a zero contribution to the update.

---

## Derivation-check table

| Item (location) | Verified? | How |
|---|---|---|
| Eq. (1) corpus loss; pair orientation (input = Gensim's loop context, output = loop centre) | Yes | `word2vec_inner.pyx:204–240` (gensim 4.4.0 copy in the repo's `.cache`) |
| Eq. (2) by linearity | **Conditional** | Exact given fixed q, κ and `min_count` set; these are corpus-dependent (Comment 8) |
| Eq. (3), incl. ρ_r = (W+1−r)/W, non-stationary s₀ | Yes, exact | Brute-force enumeration of walks × reduced-window draws, κ = 1: rel. error ≤ 1e-14 (`check_pair_counts.py`); pyx:567–581 |
| Eq. (4), collision skip (not redrawn) | Yes, exact | pyx:219–221 (`continue`); brute force: rel. error ≤ 6.2e-13 |
| Eqs. (A2)–(A4) with deletion, a κ = 0 node, shrinking W = 2, 3, 4 | Yes, exact | Brute force over walks × keep patterns × window draws: rel. error ≤ 7.6e-13 |
| κ = 1 reduction of (A4) to (3) | Yes | Algebra and brute force |
| (A1) keep probability, (sample_int+1)/2³² | Yes | Gensim keep rule `sample_int ≥ random_int32` |
| Index constant 83 | Yes | Compiled C: `((0x3E8 / 6) / 2)` |
| x̃ ≈ 0.996x − 0.030 | **Partly** | Correct as the half-bin mean for the *update*; within 0.005 of the table's true sign change. The *loss counter* reads negatives at −x (Comment 1) |
| App. A 3 check | **Validates J, N and the counter read-out, not the solver's objective** | `check_loss_readouts.py`: the two read-outs differ by 1.8–3.1% |
| Eq. (5), expected-graph transition | Yes | Algebra |
| J = C p p^T, N, Eq. (6) | Yes | Kept tokens i.i.d. given the keep pattern; algebra |
| Rank-one ⇒ rank-d optimum, unique in M | Yes | Strictly convex separable loss, attainable at rank 1 |
| Balanced norm (‖a‖²/n)^{1/4} | Yes | SVD; numeric (`check_readout_ba.py`) |
| −log k and √(log k) (Qiu case) | Yes | Algebra; 1.2686 |
| Norms 1.304 / 1.259 / 1.275; score range [−2.3, −0.8] | Yes | Reproduced: 1.3045 / 1.2592 / 1.2746; [−2.27, −0.82] |
| "Every node has the same optimal vector" (l. 238) | **Only in the balanced gauge** | Raw-gauge exact minimizers with norms 4.8–22.9 |
| (B2), uniqueness up to rotation, QR route | Yes | Algebra; QR route vs direct square root: 6e-7 |
| Gradient flow conserves UᵀU − VᵀV | Yes | Standard (Du et al. 2018) |
| "Numbers of walks only rescale" (l. 177) | **No** | `min_count` counterexample (Fig. 1 caption) |
| Window-1 non-uniqueness via the ±6 skip (l. 290–291) | **No (wrong reason)** | Zero-positive pairs ⇒ infimum not attained; `check_existence.py` |
| Window 3 well posed | **Not established** | 0.54% of BlogCatalog pairs beyond distance 3 (`blog_distances.py`) |
| Optimum accepted by two starts agreeing in bin medians | **Not a certificate** | `check_uniqueness.py`: 6.9% per-node spread at 1.1e-6 relative loss gap |
| Frequency cancels (l. 180) | Unconstrained only | `check_frequency_weight.py`: 4% at rank 4 |
| Optimum is a rest point of Gensim's mean update (l. 198–202) | **Mixed** | R1 at P*: null-consistent (1.126 vs 1.118). R1 at P_g: fails (1.392). R2 hub δ lacks SE |

## Questions to the authors

1. Which read-out does each figure's optimum use? I read the update form in `step1.py`, `blog.py` and `optimum_ba.py`. Is any number computed with the counter form?
2. Does the R1 excess at P_g shrink when the step is halved?
3. What are the per-bin standard errors of δ_measured in R2? How many nodes are in the top two bins?
4. At window 3 under defaults, with deletion shortcuts, what share of pairs has J = 0, and what share of negative weight do they carry?
5. What is the per-node spread across solver starts on BlogCatalog at window 5 (the TODO Table S1)?
6. Do AS Internet and Bitcoin OTC still show no low-degree shortfall with fresh walks every epoch?
7. Does the trained/optimal ratio collapse across networks when plotted against expected token count rather than degree?
8. On the expected BA graph, does the reuse excess keep growing with epochs, as the absence of a finite minimizer of Eq. (1) predicts?
9. Do the conclusions of Figs. 1(c), 2(b) and 2(c) hold in the score-row norm ‖M_i·‖?
10. How much does BlogCatalog's optimum (low-degree bins) vary across vocabulary corpora?

## Recommendation

**Major revision.** The exact pair-count machinery is a real and correct contribution, and the expected-BA null model is useful. As written, though, the central methodological claim ("the exact optimum of the loss Gensim minimizes") is validated against a different objective. Its only update-level test failed and goes unreported. The window-1 argument is wrong. The cross-network claim in the abstract rests on a design that cannot separate the two parts of the remainder. Most fixes are textual or cheap; Comments 2, 3 and 7 need new runs.

**Confidence: 4/5.** I am confident about the derivation checks, the read-out issue, existence, and the gauge points. I am less sure whether the R1/R2 discrepancies are finite-step artifacts or formula errors. That needs the authors' rerun.

---

## ACTION ITEMS

| ID | Severity | Location | Problem | Proposed fix | Type | Effort |
|---|---|---|---|---|---|---|
| R5-01 | blocker | main.tex:20, 58, 125, 169, 387–389, 448–451; `check_loss_formula.py:98` vs `blog.py:204` | One x̃ for two read-outs. App. A 3 validates the loss-counter read-out; the solver minimizes the update read-out. 1.8–3.1% loss and 1.6% norm differences | Define the target as the zero of the expected update; write both read-outs; restate what A 3 validates; fix the `t1_gradient.py:3` docstring | PR | S |
| R5-02 | major | main.tex:198–202 and source comment; `t1.json`; `t1_gradient.py:12–19` | R1 failed at its pre-registered point P_g (mean z² 1.392 vs null 1.118; cos 0.967), unreported; R2 hub drift 0.35 reported without SE against a formula prediction ≤ 0.06 | Report R1; rerun at two step sizes; add per-bin SEs; then delete or qualify l. 201 and l. 298 | ISSUE | M |
| R5-03 | blocker | Fig. 2(c), main.tex:277, 299–301, abstract l. 23 | Reused corpus: excess and shortfall can cancel (mid-degree ratios 1.03–1.04 in all six networks); degree binning mixes token counts | Fresh-walk runs on all six networks; plot against expected token count; pre-registered collapse test; soften the abstract until then | ISSUE | L |
| R5-04 | major | main.tex:290–294; PLAN §0.3; `blog.py:53` | Window-1 reason wrong (skip not in Eq. 2); real cause is zero-positive pairs. Window 3 has 0.54% such pairs on BlogCatalog | Restore the archived proposition (archive main.tex:716–727); report zero-J share and its negative weight per window; caveat window 3; fix the code comment | PR | S |
| R5-05 | major | abstract l. 20; main.tex:58, 191–203 | "Exact" for a non-convex numerical stationary point; 2 starts with bin-median acceptance; toy shows 6.9% per-node spread at a 1e-6 loss gap | Rename to "numerical minimizer"; ≥ 5 starts; per-node spread, gradient norm, full-rank lower-bound gap; fill Table S1 | PR + ISSUE | M |
| R5-06 | major | abstract l. 21–22; main.tex:96–97, 258–261 | "Training alone draws the curve" credits the optimizer with finite-corpus fitting; Eq. (1) likely has no finite minimizer | Three-way decomposition, or show the reuse excess grows with epochs; reword the abstract | PR + ISSUE | S + M |
| R5-07 | major | main.tex:183–188, 238, 249; App. B | Balanced norms non-local (multiplicity); fibre larger than GL(d) when rank M* < d; raw–balanced differences (24%) exceed the effects claimed | Add score-row-norm robustness to Figs. 1(c), 2(b), 2(c); state the fibre; qualify l. 238; correct the "start balanced" argument | ISSUE | M |
| R5-08 | major | main.tex:141, 151, 176–177 | Expectation conditional on vocabulary tables; "walks only rescale" false under `min_count` | Reword; report the optimum's variability across 3–5 vocabulary corpora on BlogCatalog | PR + ISSUE | S + M |
| R5-09 | major | main.tex:205–207, 297–301; abstract l. 25 | Methods promises tests of each remainder source that Sec. III does not run; no stated theory; E28 missing | Run the tests or cut the promise; state E28 as a lemma with its scope; list the failed clock tests as a gap | PR + ISSUE | S / M |
| R5-10 | major | main.tex:47, 50–58, 140, 161, 180, 193–194; App. A 2; references.bib | Uncredited: Landgraf & Bellay 2017; Zhang, Lu & Shai 2018; LGD 2015 still uncited (#53), now also for ρ_r, dirty subsampling and del | Cite each and say what is new (exact walk-corpus counts, rank-d optimum) | PR | S |
| R5-11 | minor | main.tex:179–181; Sec. III B l. 236–237 | Frequency enters the rank-d optimum via weights (4% in the toy) | Add one sentence | PR | S |
| R5-12 | minor | l. 128, 170, 180, 196, 227, 242, 251, 401, 409, 416, 472; Eq. (6) | Notation collisions (k, C, P/Q, p, m, t, E, x̃) and undefined n, D, 𝟏, s₀ | Rename (e.g. K negatives, d_i degree, κ-subscripts "keep"/"del") and define symbols; give x* in Eq. (6) | PR | S |
| R5-13 | minor | l. 25, 129, 195, 205, 260, 291; Fig. 1 l. 80; Fig. 2 and S2 captions | Draft artifacts; walk-start and steps/tokens inconsistencies; remainder defined as a difference but plotted as ratios; start counts inconsistent | Clean up; one remainder definition across text and figures | PR | S |
| R5-14 | minor | supp.tex:52–80 | Verbatim duplicate of App. A 2 | Keep one copy; move the truncation rule into App. A 2 | PR | S |
| R5-15 | minor | Title; l. 18, 125, 170, 380–389 | The optimum is Gensim-specific (skip, integer-83 read-out) | Add a scope sentence | PR | S |
| R5-16 | minor | `scripts/sampled_target/blog.py:53` | "Gensim never moves a score past ±6" is false | Fix the comment | PR | S |

Effort: S ≤ half a day; M ≈ 1–2 days or short CPU/GPU runs; L = multi-network GPU training.

Check scripts (all in `<scratch>/round/r5/`): `check_pair_counts.py`, `check_readout_ba.py`, `check_loss_readouts.py`, `check_existence.py`, `check_uniqueness.py`, `check_frequency_weight.py`, `check_gauge_locality.py`, `blog_distances.py`; outputs in `outputs.txt`.
