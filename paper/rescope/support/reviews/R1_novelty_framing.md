# R1: novelty, framing, related work. Reframe proposal v1 (2026-12-18)

Basis: reframe_v1.md, main.tex (grep of intro/related work, lines 20–58, 218–298), the 2026-12-17 meta-review. No web search was run in this review. Every prior-work claim below is marked as checked in main.tex, from memory, or not checked.

## Summary
The proposal replaces "trained = optimum + remainder" with a four-rung ladder (O∞ → O_d → O_C → T), keeps angle as a "review" section, and makes norm the new result. The ladder fixes the definitional objection only if O_C exists and is computed. Today O_C is "NEW, not computed yet", and 4b and 4d depend on it. With 13 days left, the structure promises a three-step decomposition for six networks that the evidence cannot yet support. The norm result (the optimal norm reads specificity, not degree; on the expected BA graph the curve comes from the corpus) is the real contribution. The formulation should serve it, not be the headline.

## Strengths
1. The exact finite-walk/Gensim pair counts (brute-force verified to about 1e-13, per meta-review) are a reusable exact result that NetMF's infinite-walk limit does not give.
2. Expected-BA null: the optimum carries no degree information, so any degree curve is non-data by construction. Clean and physics-style.
3. The fresh-corpus control (Fig. 2(a)) already measures one rung, sample vs. optimization, with data.
4. Window-1 exact statement (79% of negative weight sits on pairs the objective leaves unfixed): a falsifiable consequence for Murray-type curves.

## Weaknesses (ranked)
1. **O_C does not exist yet.** Rungs 2 and 3 are measurements only after O_C is computed and accepted. Without it the ladder is a relabelled remainder: O_d→T is still "trained − optimum".
2. **O_C needs a precise definition.** It takes an "expectation only over per-pass randomness" but conditions on the realized walks. For window shrinkage, subsampling and negatives that is well defined. But the target counts J_C and N_C then depend on the corpus, and minimizing them at rank d is a second numerical optimization with its own acceptance problem (the two-start objection in T-028 carries over). Give an explicit formula for J_C and N_C and the acceptance rule before any claim.
3. **Calling the sample step part of training is a category error.** Walk reuse is a data-sampling choice. It belongs to the estimator, not to the optimizer. Govind is right that it is in the pipeline, but the paper's question (PLAN 1.5: data vs. training) then has three answers, not two. Call it "sample" explicitly and never fold it into "training" in the title or abstract. Old claims such as "training alone draws the curve" must go.
4. **The angle "review" dilutes the paper and invites a novelty attack.** Degree cancelling at α=1 and community setting direction are already in Davison et al. 2024 (cited for Lemma S9, main.tex:256) and Kojaku 2024 (checked in main.tex citations). Qin–Rohe 2013 and Jin 2015 are not cited in main.tex (grep found neither). A PRE referee will read a full section of restatement as padding. E10 (17 of 20 communities, 3 fail) is a mixed result that adds no new physics.
5. **4d over-promises.** Six networks × three steps needs O_C per network plus fresh-walk, multi-seed runs. The earlier panel flagged one seed and reused corpora (T-024). This will not be done well by 12-31.
6. **Prior art for the corpus-vs-population split is unaddressed.** Finite-sample PMI estimation and the bias of SGNS/PMI on sparse counts, and implicit regularization or early stopping in matrix factorization, are known themes. The proposal names none of them.

## Numbered comments
1. *Proposal, ladder table, O∞ "reduces to Levy–Goldberg / NetMF".* Correct only in the limit. State precisely which assumptions differ: finite walks, shrinking window, subsampling, α, rank d. Otherwise a referee will say "this is NetMF". Fix: one sentence listing the differences, with counts.
2. *Steps 1–3, "each a measurement, not a definition".* The claim holds only if each object has an independent acceptance criterion. O_d already failed rules reported as passed (T-022). Fix: report every rung's acceptance outcome as written, including failures.
3. *4a, "norm reads specificity, not degree".* The relation to Oyama et al.'s KL result (main.tex:55) is where novelty will be contested. Oyama relates norm to KL at word level. Your addition is the exact rank-d optimum on graphs. Fix: state the difference in one sentence. Also show a same-degree/different-specificity contrast at the optimum, not in trained vectors.
4. *4b, "O_C should reproduce it — tested prediction".* Good, but the pass/fail rule must be written and dated before solving, with a numeric threshold (e.g. O_C recovers ≥X% of the fresh-vs-reused gap in each bin).
5. *4c.* "Shortfall shrinks with epochs" is the training effect Schnabel/Oyama/Murray already point to (main.tex:47). Fix: claim only its size relative to O_C, and say plainly that you do not predict it (a stated gap).
6. *Sec. 5, link prediction.* The pre-written rule says the optimum is better (T-023). Report it as written or drop it. Do not keep a softened version.
7. *Intro, "optimum at practical settings was unknown".* Too strong. Davison et al. 2023/2024 give asymptotic optima for other samplers. Fix: "had not been computed at finite walks, Gensim's sampling rules and rank d".
8. *Zhang–Lu–Shai 2018 (CIKM) on BlogCatalog.* Flagged by the previous panel as uncredited (T-008). The proposal lists it in the intro. Cite exactly what they show, and do not imply first observation.
9. *Gauge.* Balanced norms are not node-local, and raw–balanced differences reach 24% (T-027). Some rung differences may be smaller than the gauge effect. Fix: report each step's share in both gauges, at least in the supplement.
10. *Titles.* Both overreach. "Where random-walk embeddings put degree and community" promises angle novelty that the paper does not deliver. "Three steps from graph to embedding" commits to 4d. Within evidence scope: **"Which part of a skip-gram network embedding's norm comes from the graph, the walk sample, and training"** or the shorter **"Norm and frequency in random-walk embeddings: exact optimum versus training"**. If O_C is not done, use the second and drop "sample".

## Missing or under-credited prior work
| Reference | Verified | What it already shows (basis) |
|---|---|---|
| Levy, Goldberg & Dagan 2015, TACL "Improving distributional similarity…" | no (from memory) | Hyperparameters (subsampling, context-distribution smoothing α, window) explain most of the SGNS-vs-PMI gaps. That is a pipeline-vs-objective split for words. Still uncited (T-008). |
| Qin & Rohe 2013 (NeurIPS, regularized spectral clustering under DCSBM) | no (from memory); absent from main.tex | Degree correction and normalization separate degree from community direction. The angle section restates this. |
| Jin 2015 (SCORE, Ann. Stat.) | no (from memory); absent from main.tex | Ratios of eigenvectors remove degree heterogeneity. Same point as above. |
| Landgraf & Bellay 2017 (arXiv, "word2vec skip-gram with negative sampling is a weighted logistic PCA") | no (from memory; raised by 12-17 panel) | Low-rank weighted-loss view of SGNS: the O_d rung for words. |
| Arora et al. 2016 (TACL) | yes (cited main.tex:45) | Generative model in which norm grows with frequency. |
| Finite-sample/PMI-estimation-noise analyses of SGNS/GloVe (corpus optimum vs population optimum) | not checked | Named by the task. I cannot give a verifiable reference without a search. Authors must search before claiming O_C is new. |
| Implicit regularization of gradient descent in matrix factorization (e.g. Gunasekar et al. 2017) | no (from memory) | Optimization step biases toward low norm. Relevant to rung 3 and to "rare items stay short". |
| Davison et al. 2023/2024; Kojaku 2021/2024; Qiu 2018; Levy–Goldberg 2014; Oyama; Schakel; Murray | yes (cited in main.tex) | Already positioned. Davison 2024 Lemma S9 covers the BA special case for unigram negatives (main.tex:256). |

## One-sentence contribution test
Possible only as: "At the finite-walk, rank-d settings Gensim actually uses, the exact optimum's norm tracks context specificity and not degree, and the rising norm–frequency curve comes from fitting one reused walk corpus plus unfinished training, which we separate and measure." The second half holds only once O_C exists. Without it, the sentence stops at "and the rest is training plus corpus, not separated".

## Recommendation
**Adopt with changes.** Headline = norm result, with formulation as the method. Cut the angle section to about one paragraph plus E9/E10 in the supplement. Make O_C the single new computation. Write its definition and pass/fail rule before running. If O_C is not accepted by about 12-24, fall back to three objects (O∞, O_d, T) plus the fresh-corpus control, and call the remainder "corpus + optimization, not separated". Confidence 4/5.

## What gets this rejected at PRE
- The ladder sold as new while O_C is missing or fails acceptance ("relabelled definition").
- The angle section read as a review without new results ("not novel beyond Davison/Kojaku/Qin–Rohe").
- Failed pre-written rules reported softly (T-022, T-023).
- Cross-network claims on one seed with reused corpora.

## ACTION ITEMS
| ID | Severity | Problem | Fix | Effort | Fits before 12-31? |
|---|---|---|---|---|---|
| R1-01 | blocker | O_C undefined/uncomputed; ladder collapses to definition | Formula for J_C, N_C; acceptance rule; compute on expected BA + BlogCatalog | 3–5 days | yes, if started now |
| R1-02 | blocker | Prediction 4b needs a dated numeric rule | Write it into the draft and owner-approve before solving | 0.5 day | yes |
| R1-03 | major | Sample step folded into "training" | Three named steps everywhere; purge "training alone" wording | 0.5 day | yes |
| R1-04 | major | Angle section dilutes and invites a novelty attack | One paragraph in main; E9/E10 in supplement; cite Qin–Rohe, Jin | 1 day | yes |
| R1-05 | major | 4d six-network decomposition unsupported | Restrict to 2 networks with multi-seed fresh runs; others descriptive | 2 days | partly |
| R1-06 | major | Corpus-vs-population prior art unsearched | Literature search (PMI estimation noise, finite-sample SGNS, implicit regularization); cite or state none found | 1 day | yes |
| R1-07 | major | Uncited precedents (Levy–Goldberg–Dagan 2015, Landgraf–Bellay 2017, Zhang–Lu–Shai 2018 precise claim) | Add with one-line positioning each | 0.5 day | yes |
| R1-08 | minor | "optimum was unknown" overclaim | Narrow wording (comment 7) | trivial | yes |
| R1-09 | minor | Gauge sensitivity of step shares | Report both gauges in the supplement | 1 day | yes |
| R1-10 | minor | Titles overreach | Use a norm-scoped title; drop "sample" if O_C fails | trivial | yes |
