# Referee report — Using networks to explain why embedding norms rise and fall with frequency  (2026-12-07, draft commit d1b4672 + working-tree edits)

## Summary
The authors write the expected loss that Gensim's SGNS minimizes on random walks: pair counts for finite walks, shrinking windows, subsampling, minimum count and Gensim's sigmoid table. They minimize it numerically at rank d and call the trained norm minus the optimal norm the "remainder". On the expected Barabási–Albert graph the optimum is rank one and identical for all nodes, yet trained balanced norms vary with degree (Fig. 1d). On BlogCatalog at Gensim defaults with fresh walks (windows 3–10), the optimal norm falls with degree. Trained norms match it at high degree, fall short at low degree, and close in with more epochs (Fig. 2). On link prediction, trained and optimal vectors give AUCs within 0.0045 (dot score) and 0.011 (cosine) (Fig. 3). The paper concludes that the falling branch of the observed curve is the optimum and the rising branch is unfinished training.

## Recommendation
Major revision. The method is sound and potentially useful. The headline conclusion is worded for "real networks" and "the observed curve", but the evidence comes from one real graph, one family of settings and fresh-walk training, while the motivating curves are reused-corpus runs. The link-prediction claim is not tested against a rule fixed in advance.

## Major issues

1. **The headline is broader than its evidence.** The abstract says "On real networks, the optimal norm falls with degree" and "The falling branch of the observed curve is therefore the optimum" (main.tex l.22–24). Sec. III C (l.271) says this "on this graph". The optimum's shape is shown for BlogCatalog only, at Gensim defaults with windows 3–10, and with fresh walks every epoch (Fig. 2 caption). The "observed" curves of Fig. 1(a)–(c) are different on each count:
   - they are raw norms;
   - they were trained on one reused corpus;
   - they include Murray et al.'s window-1 setting, which Sec. III C (l.268–269) puts outside the method;
   - they include Schakel & Wilson settings. The authors' own plan records that at those settings, with a reused corpus, low-degree norms on BlogCatalog *overshoot* the optimum (+30%; PLAN.md §3.3, E17). That contradicts a general "rising branch = shortfall" reading.

   Fig. 3(a) shows a low-degree shortfall on three more graphs, but not the shape of their optimum.
   *Resolve:* word the abstract, Introduction and Sec. III C at their actual scope (one graph, defaults, fresh walks, windows ≥3), and state the Murray/window-1 exclusion in the abstract. Then either add the reused-corpus comparison at defaults (suggested; it tests whether the conclusion transfers to Fig. 1c), or drop "observed". Report the Schakel & Wilson case as a stated gap.

2. **"Exact optimum" on sampled graphs is a numerical local minimizer, and the uniqueness checks are inconsistent.**
   - The paper itself cites NP-hardness (l.183), yet keeps calling the result "exact" (abstract, Fig. 2 caption).
   - Starts per figure differ. Methods says 2 starts with a 0.5% rule on bin medians, with an author note about raising this to 5 (l.185). Fig. 2 used 3 starts (analysis/overnight_spec.md). Fig. 3's optimum is a single start (scripts/linkpred_pilot/fig_linkpred.py: "start 0").
   - Agreement of bin medians does not establish agreement node by node.
   - App. A1 promises the weight beyond ±6 "at each optimum" (l.360), but it is reported only for the sampled BA graph.
   - At window 3, pairs more than 3 steps apart have J=0, so their optimal score is −∞. That is the same mechanism that rules out window 1. The repo's rules.json gives D=3.1×10⁻⁴ for BlogCatalog w3. It is small, but it is not stated.

   *Resolve:* say "computed optimum of the exact expected loss", or show why it is global. Give the starts and the per-node agreement for every figure. Report the ±6 weight for each BlogCatalog window. Report the gap to the full-rank lower bound (the loss at x=log J/N) as a certificate (suggested).

3. **Statement types: the key results are descriptions, not tested predictions.**
   - No pass rule fixed in advance is cited for "approach from below and match at high degree" or "the shortfall shrinks" (Fig. 2).
   - The frozen rules for these BlogCatalog runs were the clock-law tests. Both failed (rules.json: strong_pass false, fallback_pass false). The paper does not mention that test.
   - The "departure" rule (overnight_spec rule 6) was written for model graphs, not for BlogCatalog.
   - Fig. 2's window-3, 5-epoch curve overshoots the optimum by up to 6.7% (fig2_numbers.json, r_max 1.067). The caption's "match it at high degree" does not say so.

   *Resolve:* either cite a rule written before the runs, or label these results as observations. Report the failed clock-law test as a stated gap next to "why low-degree nodes lag". Report the overshoot.

4. **The link prediction cannot support "barely changes", and as designed it could hardly detect a difference.**
   - The optimum beats the trained vectors in all 18 graph × split × score comparisons: wiki-Vote +0.0035–0.0041 (dot), BlogCatalog +0.0104–0.0107 (cosine), against seed SDs ≤0.0011. That is a consistent direction at 3–100 seed SDs, and "almost equally well" has no threshold fixed in advance.
   - ca-AstroPh sits at AUC 0.992, which is a ceiling.
   - Degree-corrected non-edges, and held-out edges themselves, concentrate on high-degree nodes, where trained ≈ optimal (Fig. 3a). The low-degree nodes that carry the shortfall hardly enter the test.
   - BlogCatalog holds out 10% and the others 25%.
   - The BlogCatalog bars rescore the 2026-12-02 runs (scripts/linkpred_pilot/blog_1202.py). The authors' plan (PLAN.md §0 item 9) says those runs "must not be cited".

   *Resolve:* fix a threshold for "no difference" before rerunning. Report AUC restricted to pairs that involve low-degree nodes (suggested; this tests whether the shortfall matters where it exists). Use the accepted multi-start optimum, and resolve the conflict over the 12-02 runs or replace them.

5. **Gauge: the claim about the observed raw curve rests on balanced norms.** Fig. 1(c) (raw norm / mean) and Fig. 2 (balanced) are different quantities, and the step from one to the other is never argued. *Resolve:* show raw vs balanced trained norms on BlogCatalog. The plan cites a rank correlation of 0.98–0.99 (E45), which belongs in the paper. Name the gauge in every norm sentence of the abstract.

6. **The novelty is not stated in one sentence, and the treatment of prior work is uneven.**
   - Expected finite-walk counts follow from linearity of expectation (l.141–149). A referee will ask what this adds beyond Qiu et al.'s finite-T sums and Davison & Austern's subsampling analysis. The answer (Gensim's exact settings, rank d, the decomposition) should be stated as the contribution.
   - "Such interpretations remain speculative and are not grounded in theory nor ... checked for artifactuality" (l.49) is unsupported, and the previous sentence itself cites training accounts in Murray et al. and Oyama et al.
   - Residual2Vec appears only in a citation list, although "degree biases walk embeddings" is its premise.
   - A referee may ask about Arora et al. (TACL 2016, RAND-WALK; vector norm related to log frequency in a generative model) and Mimno & Thompson (EMNLP 2017, SGNS geometry). Both from memory, not checked.

7. **Fig. 1(d), "training alone draws the entire curve": what "training" means needs stating.**
   - On the expected graph every token is an i.i.d. draw, so this is a null with no graph structure, which the paper should say.
   - By the paper's own number (l.264), most of the off-optimum part comes from reusing one corpus (4–7× larger than with fresh walks). The remainder in Fig. 1(d) is therefore largely finite-corpus fitting, not optimization dynamics.
   - That 4–7× was measured against the superseded optimum 1.313, not 1.304 (source comment, l.266).

   *Resolve:* recompute the ratio against 1.304 and say that the Fig. 1(d) remainder is mostly corpus reuse. The authors have unreported evidence pointing the same way: on a sampled BA graph, fresh-walk norms are within 1% of the optimum (step1.json, C5). Report that as a scope statement.

## Minor issues
1. Leftover drafting: Discussion is a list of questions (l.307–311); "(need help here)" in the abstract; "2 random starts (maybe we need ot increase it to 5)" (l.185); "[Cora: pending.]" (l.283, and the dashed full-graph Cora line in Fig. 3a); "We can set degree, community, etc by construction" (l.87).
2. Fig. 1 legend says "M_ij = −log b"; the text says x_ij = −log k (l.77). Unify.
3. l.47: the Murray sentence is ungrammatical and lacks its final period. l.85: run-on sentence.
4. Methods (l.185) and the Fig. 2 caption disagree on the number of solver starts (2 vs 3).
5. l.186: "under 0.01% of the weight" holds separately for positive (0.0037%) and negative (0.0096%) weight. Together they come to 0.013%. Say "of each".
6. Eq. (4): Gensim's skip-gram updates the context word's input vector and samples negatives in place of the centre word. This is equivalent here only because J is symmetric. State it.
7. Supplement: the title is still "Working title", and Sec. S2 duplicates App. A2. Merge them or cross-reference.
8. Data availability: no archive or DOI, and scripts are not named per figure. Add a figure→script table.
9. Fig. 3(a) uses min–max bands over seeds and Fig. 2 uses s.e. Say why they differ, or unify.

## Checks performed
Numbers (paper vs file):

| # | Paper | File | Match |
|---|---|---|---|
| 1 | BA optima 1.304 / 1.259 / 1.275; seed range <0.002 (Fig. 1d) | results/step0/optimum_ba.json: 1.3041 / 1.2591 / 1.2751; max range 0.00125 (SW) | yes |
| 2 | √log 5 = 1.269 | qiu_level 1.26864 | yes |
| 3 | starts agree within 0.13%; ±6 weight <0.01% (l.186) | step1.json C2 0.00132; C3 3.7e-5 (pos), 9.6e-5 (neg) | yes (see minor 5) |
| 4 | Fig. 2 start agreement within 0.34% | fig2_numbers.json max start_spread 0.00341 | yes |
| 5 | reuse 4–7× (l.264) | flat_repeat_test.json o2_ratio 0.150–0.250 → 4.0–6.7× | yes, but vs old optimum 1.313 |
| 6 | loss check 0.004%, 1.64 SE (App. A3) | stage0/defaults loss_check.json: max rel 3.45e-5, max \|z\| 1.638 | yes |
| 7 | "1.4% without read-out" | not in either loss_check.json | not checked |
| 8 | AUC diff ≤0.0045 dot (wiki/Blog 0.003–0.0045; AstroPh 0.0005); ≤0.011 cosine; seed SD ≤0.0011 | auc.json: 0.0030–0.0045; 0.0004–0.0005; ≤0.0107; ≤0.00107 | yes |
| 9 | BlogCatalog 10 312 nodes / 333 983 edges; 12% removed at min count 50 | — | not checked |

Citations:
- Gao et al. 2018: abstract checked. Generalization correlates with norm, and small norms come from early stopping. Consistent with l.289.
- Oyama et al. 2023: abstract checked. Squared norm encodes the KL divergence from the unigram distribution. Consistent with l.57.
- Schakel & Wilson 2015: abstract checked. It does not state the rise and fall attributed to it at l.45; body not checked.
- Not checked: Murray et al. (incl. SI S16), Davison et al. 2024 Prop. S24, Gillis & Glineur (NP-hard at rank one, from memory plausible), Srebro & Jaakkola, Qiu et al., Qin & Rohe, Jin, Aiyappa et al., Schnabel et al.

Figures inspected in main.pdf: Fig. 1 (p.2), Fig. 2 (p.5), Fig. 3 (p.6). Supplemental Fig. S1 was not opened.

## Note to the editors (collection fit)
The paper uses network models to explain what a widely used learning method encodes and why. It separates the objective's optimum from the effect of finite training, which fits the collection's "how AI systems learn" and "graph-based models" themes directly. Outside embeddings, the takeaway is that a learned feature can be read as a property of the data only through the optimum. A statistical-physics-of-learning referee will push on optimum uniqueness and the training dynamics left unexplained. A network-science referee will push on the one-real-graph scope. A graph-ML referee will push on the link-prediction design and on novelty over Qiu et al. and Davison et al.
