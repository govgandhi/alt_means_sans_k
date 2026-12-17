# Referee report (Reviewer 1: contribution, novelty, framing, related work, venue fit)

**Manuscript:** "Using networks to explain why embedding norms rise and fall with frequency" (PRE regular article, Network Science for Understanding AI collection per repo `CLAUDE.md`; I could not find the collection's call by web search). Worktree sha `85cb58c`: `paper/current/main.tex` (main.pdf pp. 1–8), `supp.tex` (supp.pdf pp. 1–3).
**Date:** 2026-12-17. Deadline 2026-12-31.
**Scope:** contribution and novelty against prior work, citation accuracy, whether the headline claims follow from the evidence, title–content fit, scope, venue, and PRE compliance. Missing sections and polish are out of scope except where they change a claim.
**Check scripts** (read-only against the worktree), in `<scratch>/round/r1/`: `lp_endpoint_share.py` (reads `results/step0/runs/blog_A_s0.npz` from the main checkout, where it is gitignored), `shortfall_endpoint_share.py`. Primary sources I fetched are in `r1/dl_*/` and listed at the end.

---

## Summary

For DeepWalk-style skip-gram trained with Gensim on random walks, the authors write the corpus-averaged loss in terms of exact expected positive and negative pair counts (finite walks, shrinking window, negative exponent α, subsampling and minimum count through a token-deletion recursion, Gensim's sigmoid table). They minimize it numerically at the run's dimension, take balanced factors to fix the gauge, and call trained minus optimal norm the *remainder*. Four results follow:

1. On the expected Barabási–Albert graph every node has the same optimal vector, yet trained norms vary with degree; a fresh corpus per epoch removes most of this (Figs. 1(c), 2(a)).
2. On BlogCatalog at defaults (windows 3–10, fresh walks) the optimal norm falls with degree; trained norms match it at high degree and fall short at low degree, closing with epochs (Fig. 2(b)).
3. On five more networks (one seed, reused corpus) the low-degree shortfall appears on three and not on two (Fig. 2(c)).
4. Replacing trained vectors by the optimum "barely changes" link-prediction AUC (Fig. 3).

**The paper's actual contribution, in one sentence:** a Gensim-faithful, finite-rank minimizer of the expected SGNS loss on graphs, used as a reference to show that the falling branch of the norm–degree curve sits at the objective's minimizer on BlogCatalog while the rising branch is an unconverged low-degree shortfall on some networks (and a corpus-reuse excess on a flat-optimum null), and that at window 1 the objective does not fix the norms at all.

Measured against prior work, the second half of that sentence is largely known (Zhang, Lu & Shai 2018 on BlogCatalog; Oyama et al. 2023 App. G on text; Turian et al. 2010; Murray et al. 2023 SI S16), and the first half has close methodological precedents that are not cited (Levy, Goldberg & Dagan 2015; Landgraf & Bellay 2017; Fonarev et al. 2017; Melamud & Goldberger 2017). What remains new is the computed graph optimum itself, the node-by-node measurement it allows, the window-1 non-identifiability, and the expected-graph null. The current text does not claim these; it claims an explanation of the rise and fall that it does not deliver.

---

## Strengths

1. The expected-loss construction is explicit and checked against Gensim's own loss to 0.004% (App. A3, l.445–451), including the token-deletion recursion for subsampling and minimum count (App. A2). This is a reusable tool.
2. The expected-graph null (Sec. III B, l.226–261) cleanly separates an objective with no degree information from trained norms that carry it, and the fresh-corpus control (Fig. 2(a)) shows most of the variation is corpus reuse.
3. The window-1 result (l.290–294) is concrete and consequential: at Murray et al.'s setting 79% of the negative weight sits on pairs that never co-occur, so the objective leaves most scores unfixed. This bears directly on a published reading.
4. The paper states its gaps (l.25, l.280, l.301) instead of covering them with a fitted story.

---

## Weaknesses, ranked

1. **Blocker: the novelty claim ignores direct precedents.** The real-graph headline (low-degree norms are short because training has not reached them; the ordering reverses with more training) was shown on BlogCatalog with DeepWalk, node2vec, and LINE by Zhang, Lu & Shai (CIKM 2018, Fig. 2), on Wikipedia text by Oyama et al. (2023, App. G), and anticipated by Turian et al. (2010) and Murray et al. (2023, SI S16). The machinery (count-weighted logistic loss at rank d; Gensim's dynamic window, "dirty" subsampling, rare-word deletion, smoothed negatives; Σ^{1/2} eigenvalue weighting) has precedents in Levy & Goldberg (2014), Levy, Goldberg & Dagan (2015), Landgraf & Bellay (2017), Fonarev et al. (2017), and Melamud & Goldberger (2017). Only Levy & Goldberg and Oyama are cited, and Oyama only generically. The sentence "None of them separates a trained norm into what the objective fixes and what training adds" (l.57) survives only in a narrow, quantitative sense, which the paper must state.
2. **Blocker: the title asks "why norms rise and fall"; the paper answers neither half.** The fall is identified with the optimum, but why the optimum falls is "not explained" (Discussion l.338). The rise is described as unfinished training, but why low-degree nodes lag is "unexplained" (abstract l.25). The one exact construction where "training alone draws the entire curve" (abstract l.21) does not draw a rise-and-fall (Fig. 1(c): defaults rise, Murray settings rise, Schakel & Wilson settings fall), and most of what it draws is corpus reuse (Fig. 2(a)). The repo holds evidence for the fall (specificity: E34, E39, E42 in `analysis/evidence_inventory.md`) that the paper does not use.
3. **Major: the decomposition is a definition at the norm level, and norm agreement hides vector disagreement.** "Trained = optimal + remainder" (abstract l.22) holds by construction. The remainder pools finite-corpus estimation error (reused corpus), optimization error, and everything the expected loss omits (l.178: "or effects we did not account for"). Where norms match (high degree), the vectors do not: the part along the optimal vector plateaus at 0.85–0.95 and the part pointing elsewhere is 0.24–0.37 of the optimal length at epoch 20 for every degree (`analysis/overnight_spec.md`, "Length vs vector"). Since √(0.94² + 0.30²) ≈ 0.99 and √(0.88² + 0.52²) ≈ 1.02 (epoch 5, E32), the norm match at high degree is a cancellation of a parallel deficit against an orthogonal excess. "The falling branch of the trained curve is the optimum" (l.298) is therefore a statement about norms only.
4. **Major: the evidence base is narrower than the claims.** One real graph in depth (BlogCatalog, 5 seeds, Gensim SGD, window ≥3); five more at one seed with a reused corpus (Fig. 2(c), l.277) compared against fresh-walk results in Fig. 2(b); two of six optima fail the acceptance rule (l.278). The pre-registered "departure" rule on three model graphs (N = 5000) failed: none shows a shortfall (`analysis/overnight_spec.md`, rule 6), and the paper omits this. AS Internet has 7,840 degree-1 nodes and still no shortfall (`results/paper_figs/fig2_ratios.json`), which contradicts the plan's explanation that a graph shows the shortfall when many nodes sit far below the mean degree (PLAN §0 item 5). Two of the three motivating curves in Fig. 1 (hep-th text; Murray's window-1 vectors) lie outside the method.
5. **Major: the link-prediction section is not justified and could hardly detect the effect it tests.** It reuses the 2026-12-02 BlogCatalog runs that PLAN §0 item 9 says "must not be cited" (`scripts/linkpred_pilot/blog_1202.py`). Under the 12-06 design's own reading rule, the optimum's advantage is resolved on three of four graphs. AUC is blind to a uniform rescaling of norms (Cora: 13–35% short at every degree, ΔAUC −0.0004 to +0.0001), and nodes in the shortfall bins (29–34% of nodes) supply only 1–5% of test endpoints. The cosine gap (norm-free) exceeds the dot-product gap, so the differences that exist are directional.
6. **Major: the PRE payload is thin.** The results are ML-training diagnostics on one implementation. PRE readers will look for a network-level quantity that predicts where norms are identified and where training falls short. The repo already computes one (the share D of negative weight on pairs the objective sends below the cutoff) but uses it only as a caveat.
7. **Minor: several citations do not say what the text says** (Murray et al. l.46; Gao et al. l.318; Schnabel et al. l.47; Qiu et al. l.140). Details below.
8. **Minor: PRE compliance gaps** in data availability, dataset citation, funding, and reference formatting.

---

## Detailed comments

### A. Contribution and novelty

**1. Zhang, Lu & Shai (2018) is missing, and it anticipates Fig. 2(b).** (l.44–48, l.297–298; abstract l.19, l.23)
- *Evidence:* "Improve Network Embeddings with Regularization," CIKM 2018, doi:10.1145/3269206.3269320 (author copy read in full). On BlogCatalog, for LINE, DeepWalk, and node2vec, §1.2 and Fig. 2 report that high-degree nodes have larger norms in the first iterations, that their norms converge, and that low-degree nodes' norms "keep growing and surpass the norms of larger nodes." The repo's own ledger lists this paper as E2 and says to cite it (`analysis/norm_prior_work.md`, "Manuscript actions"). It is not in `references.bib`.
- *Problem:* the abstract's claim that data versus training "could not be decided" (l.19) and the intro's "Some studies point to training" (l.47) understate a direct, same-graph precedent.
- *Fix:* cite it at l.47 and in Sec. III C. State the addition precisely: the prior work shows the ordering changes with training; the computed optimum shows where it stops, node by node, and that at defaults the high-degree norms are already at it after 5 epochs.

**2. Oyama et al. App. G and Turian et al. (2010) are the textual precedents for "rising branch = undertraining".** (l.47)
- *Evidence:* Oyama et al. (EMNLP 2023) App. G compares 10 and 100 epochs on Wikipedia; at 10 epochs the norm of low-frequency words shrinks and the KL–norm relation breaks, which they attribute to insufficient optimization. Turian et al. (ACL 2010, section on training the C&W embeddings) note that rare words are updated rarely and their embeddings "will be concentrated around zero." Schnabel et al. (2015), cited at l.47, say only that rare words "might have shorter vectors resulting from fewer updates," citing Turian.
- *Fix:* cite Turian et al. as the origin, Oyama App. G for text, Murray et al. SI S16 for mobility (verified: "Organizations that appear rarely, however, will rarely be updated"), and Zhang et al. for graphs. Then the paper's contribution reads as the quantitative version.

**3. The methodological precedents for the expected loss are not cited.** (l.50–58, l.139–141, l.252, App. A)
- *Evidence:*
  - Levy, Goldberg & Dagan (TACL 2015, §3) name and analyze exactly Gensim's departures: dynamic context window (the shrinking window), "dirty" subsampling that deletes tokens before windows form and so enlarges windows, deletion of rare words before windows (minimum count), context distribution smoothing PMI_α with α = 0.75, and eigenvalue weighting eig = 0.5, which is the balanced factorization U = PΣ^{1/2}.
  - Landgraf & Bellay (arXiv:1705.09755) show SGNS is a weighted logistic PCA with count weights; Eq. (2) with J and N is that loss in expectation.
  - Fonarev et al. (ACL 2017) optimize the count-based SGNS objective directly over rank-d matrices and report it beats SGD-trained SGNS, which is the textual analog of computing the rank-d optimum and of Fig. 3's direction.
  - Melamud & Goldberger (ACL 2017) measure the gap between the full-rank optimum and its low-dimensional approximation on text.
  - Qiu et al. (WSDM 2018) assume negatives ∝ degree but note in a footnote that "a similar result could be achieved" with d^{3/4} (verified in the PDF). l.140 says the limit "requires α = 1."
- *Problem:* l.252 says Eq. (9) "extends [Davison et al.] to any negative-sampling exponent, to subsampling, and to Gensim's sampling rules." With i.i.d. tokens the α extension is PMI_α (LGD 2015) and subsampling only reweights p; this is a corollary, not a contribution.
- *Fix:* cite these five; present Eq. (9) as a remark; restate the technical contribution as the exact expected counts on graphs under Gensim's rules, including the token-deletion recursion (App. A2, which I did not find elsewhere), and their use as a node-level reference.

**4. What does exactness buy?** (Sec. II, abstract l.20)
- *Problem:* with walks started in proportion to degree (Fig. 1), s_t is stationary for every t, so Eq. (3) differs from Qiu et al.'s matrix only by the (L − r) weights; "finite walks" adds almost nothing there. On the BA null, the computed optimum differs from Qiu's by 2.8% in norm (1.304 vs 1.269, Fig. 1(c)). The paper never shows how much the full machinery changes the optimum on a real graph relative to the cheap alternative.
- *Fix:* on BlogCatalog at defaults, compare the computed optimum with (a) balanced rank-d SVD of log(J/N) and (b) the NetMF matrix at α = 1, per degree bin. If (a) is within a few percent, say so and simplify; if not, that difference is the paper's methodological result.

**5. The BA null has text analogs.** (Sec. III B)
- Valentini et al. (Findings EMNLP 2023) report frequency-dependent similarity in SGNS, GloVe, and FastText trained on shuffled corpora, the text analog of i.i.d. walk tokens. Cite it, and state plainly that the expected graph is a null with no structure (complete weighted graph with self-loops).

**6. Training-sets-the-norm theory is missing from the framing.** (l.42–48)
- Su, Ren & Veitch (arXiv:2606.30625, 2026) derive equilibrium embedding norms from update variability and radial drift in contrastive models; Kunstner et al. (arXiv:2402.19449) prove gradient descent fits rare classes slowly, which is the rising branch; Draganov et al. (ICML 2025, already cited) show norms govern convergence speed. Yokoi et al. (EMNLP 2020) read norm as word importance. Wilson & Schakel (2015) is in `references.bib` but never cited, although it is the controlled precedent for norm at fixed frequency. These belong in one related-work paragraph.

**7. The estimation/optimization split is standard.** (l.175–181, l.205–207)
- Bottou & Bousquet (NIPS 2007) decompose excess error into approximation, estimation, and optimization terms. The paper's "remainder" pools the last two: reusing one corpus makes training target that corpus's optimum (estimation), and stopping early leaves optimization error. Citing the frame and splitting the remainder into these two parts would make "added by training" precise (see item 9).

### B. Soundness of the decomposition and the headline claims

**8. "Exact optimum" is a computed local minimizer.** (abstract l.20, l.191–202)
- The text itself cites NP-hardness (l.193), runs "2 random starts (maybe we need ot increase it to 5)" (l.195), accepts on bin medians, and reports that at the BlogCatalog solution Gensim's average update would still move hub norms by up to 0.35 (l.201). Use "computed minimizer of the exact expected loss" throughout and report the gap to the full-rank lower bound (loss at x = log J/N) as a certificate.

**9. The norm-level remainder conflates estimation and optimization, and hides directions.** (l.205–207, l.298, Fig. 2)
- *Evidence:* Weakness 3 above; Fig. 2(a) (reuse excess up to 134% vs ≤12% fresh, `results/paper_figs/fig1c_fresh.json`).
- *Fix (data exist):* (i) align trained to optimal balanced factors by orthogonal Procrustes (the balanced gauge leaves exactly O(d), App. B) and report the parallel and orthogonal parts by degree; (ii) on the BA null and BlogCatalog, solve the loss with the realized positive counts of the reused corpus and report expected optimum → corpus optimum → trained. Then "the rising branch is unfinished training" and "the BA curve is memorization" become measured statements.

**10. "Training alone draws the entire curve" overstates Fig. 1(c).** (abstract l.21, Fig. 1 caption l.72, l.258–259)
- None of the three Fig. 1(c) curves rises and falls; the defaults curve rises and flattens, with one hollow (<30 tokens) final point lower. With fresh walks the defaults excess is 6%→11%→7% across degree (`fig1c_fresh.json`, "b A"), a small inverted U that is unexplained. Reword to "trained norms vary with degree although every optimal norm is equal; most of the variation comes from reusing one corpus," and report the residual inverted U as a stated gap.

**11. The cross-network statement needs a protocol match and the negative results.** (l.299–301, Fig. 2(c))
- Fig. 2(c) uses one reused corpus and one seed for five of six graphs, Fig. 2(b) fresh walks and five seeds, and the text compares them directly (l.299). Rerun 2(c) with fresh walks and ≥3 seeds, report the failed departure rule on the N = 5000 model graphs, and list AS Internet (7,840 degree-1 nodes, no shortfall) as the counterexample that any explanation must handle.
- l.300: "within 4%" is false for Bitcoin OTC (ratio 1.043 in the second bin, `fig2_ratios.json`). Say "within 5%."

### C. Scope and overreach

**12. The title and abstract generalize to "embedding norms" in words, nodes, and mobility.** (title; abstract l.18, l.26)
- The decomposition needs a computable optimum, which text lacks (l.88) and window 1 lacks (l.290–293). So of the three motivating domains, only node embeddings at windows ≥3 are covered, with one trainer (Gensim SGD, linear decay). Stollenwerk & Stollenwerk (ACL 2025, from the repo ledger, not verified by me) report the optimizer can flip the sign of norm–frequency correlations; Kunstner et al. predict Adam narrows frequency gaps. PyG's `Node2Vec` uses Adam, resamples walks per batch, and draws negatives uniformly, all of which the expected-loss machinery can represent (α = 0).
- *Fix:* scope the title and abstract to random-walk skip-gram embeddings of graphs. Promote the window-1 result to a stated finding about Murray et al.'s setting. Optionally, one PyG/Adam run on BlogCatalog against its own optimum would test whether the rising branch is an SGD artifact.

### D. Link prediction (focus 6)

**13. The section uses set-aside runs and tests something the shortfall barely touches.** (Sec. III D, l.303–328; Fig. 3; abstract l.24; l.99)
- *Provenance:* BlogCatalog bars rescore the 12-02 runs (`scripts/linkpred_pilot/blog_1202.py`, docstring; `results/linkpred_pilot/BlogCatalog-1202/split0/split.json`: "10% (12-02 split)"). PLAN §0 item 9: "The runs stay in results/sampled_target/linkpred/ and must not be cited." PLAN §5.3 requires a staged, owner-gated design; `analysis/linkpred_design.md` is marked "DRAFT ... nothing has been run" and excludes cosine scores, which the paper reports.
- *Result under the design's rule:* the optimum beats the trained mean in every split on BlogCatalog (+0.0030 to +0.0045 dot; +0.0104 to +0.0107 cosine), wiki-Vote (+0.0035 to +0.0041; +0.0053 to +0.0057), and ca-AstroPh (+0.0004 to +0.0005; +0.0034 to +0.0035), against seed s.d. 0.0001–0.0007 (`results/linkpred_pilot/*/auc.json`). The design's "negligible below 0.005" threshold was "to be confirmed" and never was.
- *Sensitivity:* held-out edges drawn uniformly over edges and degree-corrected non-edges both pick endpoints with probability ∝ degree. On BlogCatalog, 40.3% of nodes have degree < 15, but they hold 4.3% of endpoints, and at most 8.3% of pairs touch one (`r1/lp_endpoint_share.py`); the kept spanning tree removes degree-1 test edges entirely. Using the Fig. 2(c) bins with ratio < 0.95, the shortfall nodes are 29–34% of nodes but ~2.3% (BlogCatalog), ~1.2% (wiki-Vote), and ~4.6% (ca-AstroPh) of endpoints (`r1/shortfall_endpoint_share.py`). AUC is also invariant to a uniform rescaling of norms, which is why Cora (trained norms 13–35% short at every degree) shows ΔAUC ≈ 0.
- *Attribution:* without a hybrid (trained directions with optimal norms and the reverse), nothing here is about norms; the larger cosine gap says the difference is directional.
- *Citation:* Gao et al. (arXiv:1802.03560) is about linear graph embeddings of nodes, with small norms from early stopping aiding generalization. "For embeddings of edges" (l.318) is wrong.
- *Fix (fits the deadline):* drop Sec. III D and abstract l.24, or move it to the SM with the result stated as "the optimum ranks held-out edges as well as or slightly better than trained vectors in every split," without the norm attribution. After the deadline: a node-averaged metric (per-node MRR), AUC stratified by the lower endpoint's degree, the norm-swap hybrids, and a fresh BlogCatalog split at 25%.

**14. The performance motivation contradicts the paper's own premises.** (l.41 vs l.60–65)
- l.41 says most applications compare nodes by cosine, which discards length (three of the six citations are by the authors); l.60–65 says downstream scores use the norms directly and that separating the parts benefits performance. The link-prediction result then finds no practical effect. Lead with interpretation (Murray, Schakel & Wilson, Oyama read the curve) and drop the performance claim.

### E. Citation accuracy (spot-checks against primary sources)

| Location | Text says | Source says | Verdict |
|---|---|---|---|
| l.44–45 | Schakel & Wilson: norm rises then falls; read as significance | §3.3: interval "initially shifts upwards ... Around a frequency of about 30, that trend reverses"; abstract proposes length with tf as significance | Correct. Add that S&W explain the fall by update averaging over contexts (§3.2), itself a training account |
| l.45–46 | Murray et al. read it as popularity and specialization; "nodes with long vectors have many neighbors close to each other..." | Main text (PMC10756268, Fig. 5): concave curve, prestigious universities have smaller norms; specificity tested and "do not support 'specificity' as the sole mechanism"; frequency and network connections "pivotal" | Misattributed: l.46 presents as Murray's reading a mechanism Murray tested and did not accept as sole cause |
| l.47 | Murray: rare items get fewer updates | SI S16: "Organizations that appear rarely, however, will rarely be updated" | Correct; cite SI S16 explicitly |
| l.47 | Schnabel et al.: rare items get fewer updates, stay short | §6: "might have shorter vectors resulting from fewer updates during training (Turian et al., 2010)" | Secondary and hedged; cite Turian |
| l.45 | Arora et al.: norm grows with frequency | Thm 2.2: log p(w) = ‖v_w‖²/(2d) − log Z ± ε | Correct |
| l.55 | Oyama: transformed norm ↔ KL | Abstract; §3.3 assumes perfect optimization | Correct; add App. G (comment 2) |
| l.140 | Qiu limit "requires α = 1" | Assumes P_N ∝ d_j; footnote: similar result with d^{3/4} | Overstated |
| l.252 | Davison et al. Lemma S9: block-constant optimum | arXiv v3: Lemma S9, M* = Π_C M̃*_α Π_Cᵀ under scenario (i) or (iii) | Correct |
| l.472 | Davison et al. Prop. S24: balanced factors unique up to rotation | Prop. S24 assumes M of rank exactly d | Correct for rank-d M; the BA optimum has rank 1 < d, so cite Eq. (21) for the norms there |
| l.318 | Gao et al.: "embeddings of edges" | Node embeddings; small norms from early stopping | Wrong object |
| l.54 | Davison & Austern: targets for other samplers | JMLR 24(138): unified subsampling framework, limits in terms of loss and dimension | Acceptable |

---

## Claims versus evidence

| # | Claim (location) | Backing in the paper | Verdict |
|---|---|---|---|
| A1 | Norms rise and fall with frequency for words, nodes, mobility; read as item properties (l.18) | Fig. 1(a); Schakel & Wilson, Murray, Oyama | Supported |
| A2 | Data vs training "could not be decided" because optimal norms were unknown (l.19) | — | Overclaim: Oyama App. G, Zhang et al. 2018 decided the rising branch qualitatively; Oyama gives an approximate optimum |
| A3 | "Exact optimum" of Gensim's expected loss at finite walks, low d, practical settings (l.20) | Sec. II, App. A; loss check 0.004% | Partly: the loss is exact; the minimizer is a numerical local one, unaccepted on Cora and AS Internet, undefined at window 1, not stationary for hubs (l.201) |
| A4 | Expected BA: identical optimal vectors, trained norms vary by setting; "training alone draws the entire curve" (l.21) | Fig. 1(c), Eq. (9) | First half supported (a corollary of PMI_α). "Entire curve" not supported: no rise-and-fall in Fig. 1(c); most variation is corpus reuse (Fig. 2(a)) |
| A5 | Curve = optimum + remainder (l.22) | Definition (l.205) | True by construction; not a finding |
| A6 | On real networks the optimum falls with degree (l.23) | BlogCatalog windows 3–10 (Fig. 2(b), S2); wiki-Vote in `compare.json` (not in paper) | Partly: shown for one graph; optimum shapes for the other five are not shown |
| A7 | Rising branch = where training has not yet brought low-degree nodes (l.23) | Fig. 2(b) epoch series, BlogCatalog only | Supported for BlogCatalog at defaults (norms only, see comment 9); anticipated by Zhang et al. 2018 |
| A8 | Across networks the remainder ranges from the whole rising branch to nothing (l.23) | Fig. 2(c), one seed, reused corpus | Descriptive and supported as stated; mixed protocol, 2/6 optima unaccepted, model-graph null omitted |
| A9 | Optimum barely changes link prediction (l.24) | Fig. 3 | Not supported as framed: consistent optimum advantage under the design's rule; test nearly blind to the shortfall; uses set-aside runs |
| A10 | Low-degree lag unexplained (l.25) | Stated gap | Honest; clock-law failure should be cited with it |
| A11 | Norms readable as graph properties only through the optimal part, for its settings (l.26) | — | Normative; the paper never shows what graph property the optimal norm reads |
| I1 | Random-walk methods perform well (l.37) | Citations | Supported |
| I2 | Most applications use cosine (l.41) | Six citations, three by the authors | Weak; and contradicts l.60–62 |
| I3 | Murray: long vectors = neighbors close; hubs with far neighbors shorter (l.46) | — | Misattributed (table E) |
| I4 | None of the prior work separates objective from training (l.57) | — | True only for a computed optimum; must credit the precedents in comments 1–3 |
| I5 | Prior optima only in limits a trained embedding does not reach (l.56) | — | Partly: the paper's optimum is also a limit (infinitely many corpora); finite L matters little with stationary starts (comment 4) |
| I6 | Separation benefits interpretability and downstream performance (l.65) | Sec. III D | Performance half contradicted by Sec. III D |
| I7 | The curve's shape depends on settings (l.96, Sec. III A) | Fig. 1(b) | Supported; but l.220 concludes "not set by the graph and the objective alone" right after l.219 concedes settings change the objective |
| I8 | It appears on a graph whose optimum has no degree information (l.96) | Fig. 1(c) | Supported as "varies with degree," not as the rise-and-fall curve |
| I9 | Reaching the optimum barely changes held-out predictions (l.99) | Fig. 3 | Training never reached the optimum; vectors were substituted. See A9 |

---

## Does the paper answer its title, and which story do the results support? (focus 4)

No. The results support this story: for DeepWalk-style SGNS trained with Gensim, (i) the objective's computed minimizer on BlogCatalog has norms that fall with degree; (ii) at defaults, high-degree norms reach it within 5 epochs and low-degree norms approach it slowly, so a run stopped early shows a rising branch, on some networks and not others, for reasons not yet known; (iii) reusing one corpus adds a separate excess that can draw a degree curve even where the objective is flat; (iv) at window 1 the objective does not determine the norms. That is a measurement and identifiability paper: "where the norm–degree curve comes from in random-walk embeddings, and when it can be read at all." The title should say that, or the paper should add the explanation of the optimum's fall (specificity, with Oyama and Wilson & Schakel credited and the gauge caveat from E37/E40).

**Venue.** In the PRE collection the topic is in scope. As a regular PRE article it needs a network-level result. The cheapest one is training-free: compute, across a dozen networks and windows 1–10, the share D of negative weight on pairs with J = 0 or optimal score below −6 (already defined in `analysis/overnight_spec.md`; 79% at window 1 on BlogCatalog, 3×10⁻⁴ at window 3, 0.18 on the assortative model graph). That maps where norms are fixed by the objective. A frozen test of a degree-class relaxation law (the negative-hit-corrected clock that closed most of the gap post hoc) would be the second. At an ML venue (TMLR, a NeurIPS workshop) the novelty bar against Levy, Goldberg & Dagan, Oyama, and Zhang et al. would be the same and the network angle worth less; I would stay with PRE and add the D map.

---

## PRE compliance (focus 7)

- **Data availability** (l.370–373): not one of APS's pre-scripted statements (mandatory since 2024). "Accompany this manuscript in the project repository" gives no URL or DOI. APS asks that every dataset be cited in the reference list with a persistent identifier: Figshare 13072790 (Murray et al.), KDD Cup 2003 hep-th, BlogCatalog (Tang & Liu), SNAP for wiki-Vote and ca-AstroPh, the Cora source, and AS Internet (as-22july06) and Bitcoin OTC, which have no source anywhere in the text.
- **Code:** Gensim version (4.4.0) and the patched `word2vec_inner` build appear only in source comments (l.393; repo `CLAUDE.md`); already tracked as #54 and still open in the current text.
- **Acknowledgments and funding:** commented out (l.366–368). PRE needs a funding statement; the authors must supply it.
- **Authors:** complete affiliations; one corresponding email. Fine.
- **References:** apsrev4-2 renders Qiu et al.'s title as "Unifying deepwalk, line, pte, and node2vec" (main.bbl); brace the acronyms. `hamilton2017representation` and `gao2018importance` are `@article` with `journal = {arXiv...}`; use `eprint`/`archiveprefix`. Missing DOIs: Qiu et al. (10.1145/3159652.3159706), Schnabel et al. (10.18653/v1/D15-1036), and several NeurIPS entries.
- **Supplement:** APS expects "See Supplemental Material at [URL] for ..." with a reference-list entry. Supplemental Fig. S1 (`supp.tex` l.21–31) describes raw lengths and the "published PNAS vectors of Fig. 1(a)," which no longer match Fig. 1, and the main text never references it.

---

## Questions to the authors

1. How different is the computed optimum on BlogCatalog from the balanced rank-d SVD of log(J/N), and from the NetMF matrix at α = 1, per degree bin?
2. With walks started at stationarity, what does "finite walks" change in J beyond the (L − r) weights?
3. After Procrustes alignment, how large is the orthogonal part of the trained vectors at high degree, and does the norm match survive a vector-level comparison?
4. Which statistic, computed without training, separates BlogCatalog, wiki-Vote, and ca-AstroPh from AS Internet and Bitcoin OTC? Why does AS Internet, with 7,840 degree-1 nodes, show no shortfall?
5. Why does Fig. 3 use the 12-02 BlogCatalog runs that PLAN §0 item 9 excludes, and which reading rule was fixed before the pilot runs?
6. With PyG `Node2Vec` (Adam, walks resampled per batch, uniform negatives), does a rising branch appear relative to that objective's own optimum?
7. At window 1, does any selection rule among the many minima (for example, minimum norm) reproduce Gensim's trained norms? If so, the window-1 case becomes an implicit-bias result.

---

## Recommendation and confidence

**Major revision; in its current framing I would recommend rejection at PRE.** The tool is sound and the window-1 and expected-graph results are useful. But the headline real-graph finding has a same-graph precedent the paper does not cite, the methodological precedents are missing, the title promises an explanation that the Discussion says is absent, the norm-level decomposition is a definition that hides vector-level disagreement, and the link-prediction section contradicts the plan and its own reading rule. Most of this is fixable by reframing and citation before 2026-12-31; the vector-level remainder, the corpus-optimum split, and the D map are each about a day with existing data and solvers.

**Confidence: 4/5.** I verified every precedent I rely on from its primary source (list below) and traced the numbers I quote to files in the worktree. I did not rerun any training or solver, did not verify Stollenwerk & Stollenwerk or the APS collection call, and did not read Davison & Austern beyond the abstract.

---

## Action items

| ID | Severity | Location | Problem | Proposed fix | Type | Effort |
|---|---|---|---|---|---|---|
| R1-01 | blocker | l.19, l.44–48, Sec. III C | Same-graph precedent (Zhang, Lu & Shai 2018) and textual precedents (Turian 2010; Oyama App. G; Murray SI S16) uncited or cited generically | Add to `references.bib` and cite at l.47 and Sec. III C; rewrite l.19 and l.48 to credit them and state the quantitative addition | PR | ≤1h |
| R1-02 | blocker | l.50–58, l.140, l.252, App. A | Methodological precedents uncited: Levy, Goldberg & Dagan 2015; Landgraf & Bellay 2017; Fonarev et al. 2017; Melamud & Goldberger 2017; Qiu et al. footnote on d^{3/4} | Cite; present Eq. (9) as a remark; restate the contribution as exact expected counts on graphs (incl. token-deletion recursion) used as a node-level reference | PR | ≤1h |
| R1-03 | blocker | Title, abstract l.18–26, Discussion l.336–340 | Title promises "why rise and fall"; neither half explained | Decide: (a) retitle and reframe around where the curve comes from and when it is identified; or (b) add the specificity explanation of the optimum's fall (E34/E39/E42) with Oyama and Wilson & Schakel credit and the gauge caveat | ISSUE | (a) ≤1h; (b) >1day |
| R1-04 | major | Abstract l.21, Fig. 1 caption l.72, l.258–259 | "Training alone draws the entire curve": Fig. 1(c) has no rise-and-fall; mostly corpus reuse | Reword; report the fresh-walk residual inverted U (6–11%) as a gap; cite Valentini et al. 2023 | PR | ≤1h |
| R1-05 | major | Abstract l.22, l.178, l.205–207 | Decomposition is a definition; remainder pools estimation and optimization error | Present as a definition; solve the loss with realized positive counts of the reused corpus (BA null, BlogCatalog) and report expected optimum → corpus optimum → trained; cite Bottou & Bousquet | ISSUE | ≤1day |
| R1-06 | major | l.298, Fig. 2 caption, abstract l.23 | Norm match at high degree is a parallel deficit cancelling an orthogonal excess (E32; overnight "Length vs vector") | Procrustes-align trained to optimal balanced factors; plot parallel and orthogonal parts by degree; scope l.298 to norms | ISSUE | ≤1day |
| R1-07 | major | l.299–301, Fig. 2(c) | One seed, reused corpus vs fresh in 2(b); 2/6 optima unaccepted; model-graph null (failed rule 6) omitted; AS Internet counterexample | Rerun 2(c) fresh, ≥3 seeds; report the model-graph null and the failed rule; state AS Internet as a counterexample | ISSUE | ≤1day |
| R1-08 | major | Sec. III D, Fig. 3, abstract l.24, l.99 | Set-aside 12-02 runs; optimum advantage resolved under the design rule; 1–5% of endpoints in shortfall bins; AUC blind to uniform scale; no norm attribution possible | Before deadline: drop, or move to SM with the result stated as "equal or slightly better in every split" and no norm claim. Later: per-node metric, degree-stratified AUC, norm-swap hybrids, fresh 25% BlogCatalog split | ISSUE | ≤1h now; >1day full |
| R1-09 | major | Title, abstract l.18 and l.26 | Generalizes to words and mobility; method excludes text and window 1 | Scope title/abstract to random-walk skip-gram graph embeddings at windows ≥3; promote the window-1 non-identifiability to a stated result | PR | ≤1h |
| R1-10 | major | Abstract l.20, l.191–202, Fig. 2 caption | "Exact optimum" is a numerical local minimizer | Rename; report gap to the full-rank lower bound; give starts and per-node spread per figure | PR (wording) + ISSUE (bound) | ≤1h / ≤1day |
| R1-11 | major | New subsection (venue) | No network-level, training-free result for PRE | Map D (share of negative weight on J = 0 or sub-cutoff pairs) across ≥10 networks and windows 1–10 | ISSUE | ≤1day |
| R1-12 | major | Sec. II | Value of exactness never shown on a real graph | Compare optimum with balanced rank-d SVD of log(J/N) and NetMF at α = 1, per degree bin, BlogCatalog defaults | ISSUE | ≤1day |
| R1-13 | minor | l.46 | Murray et al. misattributed | Rewrite: concave curve read via size and prestige; specificity tested and not the sole mechanism; rising branch from rare updates (SI S16) | PR | ≤1h |
| R1-14 | minor | l.318 | Gao et al. are node embeddings, not edge embeddings | Correct the description | PR | ≤1h |
| R1-15 | minor | l.47 | Schnabel et al. is a hedged secondary source | Cite Turian et al. 2010 as the source | PR | ≤1h |
| R1-16 | minor | l.140 | Qiu limit "requires α = 1" | Soften; cite their footnote and LGD 2015 PMI_α | PR | ≤1h |
| R1-17 | minor | l.290–292 | "Optimal scores below −6" at window 1, where the optimum is "not computed"; 79% is negative weight on never-co-occurring pairs | Reword to that definition | PR | ≤1h |
| R1-18 | minor | l.300 | "Within 4%" false for Bitcoin OTC (1.043) | "Within 5%" | PR | ≤1h |
| R1-19 | minor | l.41, l.60–65 | Cosine premise contradicts the performance motivation; self-citation-heavy | Lead with interpretation; drop the performance claim; diversify citations | PR | ≤1h |
| R1-20 | minor | l.42–48 | Training-sets-the-norm theory missing (Su, Ren & Veitch 2026; Kunstner et al. 2024; Yokoi et al. 2020; Wilson & Schakel 2015, already in bib) | One related-work paragraph | PR | ≤1h |
| R1-21 | minor | l.370–373 | Data statement not APS format; datasets uncited; AS Internet and Bitcoin OTC unsourced; no URL/DOI | APS pre-scripted statement; cite each dataset with identifier; archive code on Zenodo | PR (text) + ISSUE (archive) | ≤1h / ≤1day |
| R1-22 | minor | l.366–368 | No acknowledgments or funding statement | Authors add funding | PR | ≤1h |
| R1-23 | minor | `references.bib` | Qiu title casing; arXiv entries as `@article`; missing DOIs | Fix entries | PR | ≤1h |
| R1-24 | minor | `supp.tex` l.21–31 | Fig. S1 stale (raw lengths, PNAS vectors) and unreferenced | Regenerate for current Fig. 1 or drop | PR | ≤1h |
| R1-25 | minor | Sec. III C (generality) | One trainer (Gensim SGD) | One PyG `Node2Vec`/Adam run on BlogCatalog against its own optimum (α = 0) | ISSUE | ≤1day |

**Fits before 2026-12-31:** all PR items (R1-01, -02, -04, -09, -13 to -24) and R1-03(a), R1-08 (drop or move to SM), R1-10 wording; with existing data and solvers, R1-05, R1-06, R1-07, R1-11, R1-12 (about a day each; pick R1-06 and R1-11 first). **After the deadline or only if time remains:** R1-03(b), the full R1-08 redesign, R1-25.

---

## Sources verified for this report

- Zhang, Lu & Shai (2018), CIKM, doi:10.1145/3269206.3269320; full text: https://jlu.myweb.cs.uwindsor.ca/n2v.pdf
- Turian, Ratinov & Bengio (2010), ACL: https://aclanthology.org/P10-1040/
- Schnabel et al. (2015), EMNLP: https://aclanthology.org/D15-1036.pdf
- Schakel & Wilson (2015): https://arxiv.org/abs/1508.02297
- Murray et al. (2023), PNAS: https://pmc.ncbi.nlm.nih.gov/articles/PMC10756268 ; SI S16 via https://ar5iv.labs.arxiv.org/html/2012.02785
- Oyama, Yokoi & Shimodaira (2023), EMNLP: https://arxiv.org/abs/2212.09663 ; App. G via https://ar5iv.labs.arxiv.org/html/2212.09663
- Arora et al. (2016), TACL: https://arxiv.org/abs/1502.03520 (Thm 2.2 via ar5iv)
- Davison, Morgan & Ward (2024), NeurIPS: https://arxiv.org/html/2310.17712v3 (Lemma S9, Prop. S24)
- Davison & Austern (2023), JMLR: https://www.jmlr.org/papers/v24/21-0841.html
- Qiu et al. (2018), WSDM: https://arxiv.org/abs/1710.02971 (PDF read)
- Qiu et al. (2020), NeurIPS, matrix Chernoff bound for co-occurrence: https://arxiv.org/abs/2008.02464
- Levy, Goldberg & Dagan (2015), TACL, doi:10.1162/tacl_a_00134: https://aclanthology.org/Q15-1016/
- Landgraf & Bellay (2017): https://arxiv.org/abs/1705.09755
- Fonarev et al. (2017), ACL: https://arxiv.org/abs/1704.08059
- Melamud & Goldberger (2017), ACL, doi:10.18653/v1/P17-2026: https://aclanthology.org/P17-2026/
- Gao et al. (2018): https://arxiv.org/abs/1802.03560
- Valentini et al. (2023), Findings EMNLP, doi:10.18653/v1/2023.findings-emnlp.9: https://aclanthology.org/2023.findings-emnlp.9/
- Su, Ren & Veitch (2026): https://arxiv.org/abs/2606.30625
- Kunstner et al. (2024): https://arxiv.org/abs/2402.19449
- Draganov et al. (2025), ICML: https://proceedings.mlr.press/v267/draganov25a.html
- Yokoi et al. (2020), EMNLP, doi:10.18653/v1/2020.emnlp-main.236: https://aclanthology.org/2020.emnlp-main.236/
- Kobayashi et al. (2020), EMNLP, doi:10.18653/v1/2020.emnlp-main.574: https://aclanthology.org/2020.emnlp-main.574/ (norm-based analysis of Transformers; its abstract does not mention frequency, so cite it only after reading the body)
- Mimno & Thompson (2017), EMNLP, doi:10.18653/v1/D17-1308: https://aclanthology.org/D17-1308/ (SGNS geometry set by the positive/negative balance; optional)
- Wendlandt, Kummerfeld & Mihalcea (2018), NAACL, doi:10.18653/v1/N18-1190: https://aclanthology.org/N18-1190/ (instability of rare-ish words; optional)
- Chanpuriya & Musco (2020), KDD, InfiniteWalk: https://arxiv.org/abs/2006.00094 (optional)
- Bottou & Bousquet (2007), NIPS: https://papers.nips.cc/paper/3323-the-tradeoffs-of-large-scale-learning
- APS data availability policy: https://journals.aps.org/authors/data-availability-statements-pilot ; https://aps.org/about/news/2024/08/refreshed-data-availability-journals
