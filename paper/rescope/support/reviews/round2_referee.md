# Round-2 referee report on rewrite_plan_v3.md (2026-12-18)

## Contribution in one sentence (from plan Sec. 2, "Novelty claim")
The authors compute the exact rank-d optimum of Gensim's SGNS loss at finite walk settings (O_d) and the rank-d optimum on the realized corpus (O_C), and split the norm-degree curve of trained DeepWalk vectors into rank, sample and optimization parts.

Is it new? Probably, but only narrowly. The parts are known: the full-rank optimum (Levy-Goldberg; NetMF), concentration of finite-walk counts (Qiu 2020), corpus vs population optimum (Hashimoto 2016 App. Thm 8; Zhang-Tang), norm vs frequency at the optimum (Arora 2016; Oyama 2023), training blamed for the rare-word shortfall (Oyama App. G; Murray SI). What is new is computing them exactly and putting them in one chain. PRE readers will take that only if the chain gives a number nobody had: "X% of the low-degree excess is sampling, Y% optimization". The plan does not yet commit to that number.

What I checked myself (web, this session): Hashimoto et al. TACL 4:273-286 (2016) exists, and its abstract matches "statistically consistent metric recovery" from random-walk co-occurrences; I did not open App. Thm 8. Fan arXiv:2610.05058: a search did not find it. **It cannot be cited until someone opens it.** The other references I took from research/prior_art.md and theory_check.md without checking.

## Verdict
**Ready with changes**, but only for the fallback paper. The O_C version is **not ready**. Confidence: moderate.

## Fatal (each would block acceptance)
F1. **O_C is not yet a measurement** (Sec. 1, 3 E4). E4 says there is no full-rank corpus minimizer and gives no proof that a rank-d one exists. On the realized corpus the unobserved pairs (common for low-degree nodes) are pushed to -inf, so O_C's norms for exactly the nodes in question may depend on the solver's stopping point or on regularization. In that case "the sample part" means "whatever our solver returned". Fix: either prove that a rank-d minimizer exists (or give a condition under which it does), or define O_C as a limit with an explicit small ridge, show the low-degree norms are stable as the ridge goes to 0, and freeze that stability check as R-OC0 before any run.
F2. **The fallback headline is not written down** (Sec. 7, "Fallback"). If O_C is dropped, the paper is "exact O_d vs trained T on two graphs, the gap is training plus sampling, with fresh-walk controls". That brings back the Oyama/Murray qualitative claim, now measured: 73-84% of the expected-BA excess goes away with fresh walks. That paper is still publishable in PRE if it is framed as an exact test that *falsifies* the optimum-side explanation of the low-degree curve. Fix: write the fallback abstract now and decide on 12-24 which version is submitted. Do not let the title depend on the decision ("no 'sample' if O_C fails").

## Major
M1. **The scope does not support the claim** (Sec. 5 III). The full split is done only on expected BA and BlogCatalog, while the title says "random-walk embeddings". Fix: scope the title and abstract to DeepWalk/Gensim SGNS. Label III.D (five networks, O_d vs T only) as a sweep of the optimization step only. Drop node2vec p,q and any wording that generalizes.
M2. **E1/E2 make expected BA a null model, not a test case.** The optimal norms are flat by construction, so the whole curve there is sampling plus training. That is a good control, but it means the substantive decomposition rests on one real graph (BlogCatalog). Fix: say so explicitly, and add one more real graph to the full split, or present BA as the null and BlogCatalog as the single case study.
M3. **The narrative reads as a list** (Sec. 3 E3, E5; III.C; IV). E3 (angles on DCSBM, with conditions) and E5 (window 1) do not serve the norm decomposition. III.C is a second paper, and angles = community is already known (Qin-Rohe). Fix: move E3/III.C to an appendix or cut them. Keep E5 only as a one-line boundary condition with its result file.
M4. **Sec. IV downstream is filler as planned.** "Cosine tasks are blind to norms by construction" is a tautology. A single link-prediction rule with few low-degree test endpoints will be underpowered. Fix: either compute the power at the low-degree endpoints before the run and report the outcome as written, or cut IV to one paragraph in the Conclusion.
M5. **Provenance holes** (Sec. 6.3). rules.json and blog stats.json are deleted in the working tree, the E34 runs are regenerated under the current corpus, and the Fig. 1(c) "<=0.6%" has not been rechecked. Several numbers in Sec. 4 cannot be traced today. Fix: no number goes in the draft until its file is tracked.
M6. **Seed rule** (Sec. 4, "Seeds"): ">2x corpus-seed SD" with only 3 corpora gives an SD estimate with roughly 50% relative error. Fix: use at least 5 corpora, or a bootstrap CI.

## Minor
- The balanced-gauge norm is not node-local (Sec. 1). Show the score-row norm as the primary readout in figures and the balanced norm as secondary, or justify the reverse.
- Mark Davison et al.'s venue and Appendix F as unread. Remove the Gensim-specific extension claims that rest on them, or check them.
- The SW high-degree excess of -25% is a [gap]. Keep it in the main text; do not move it to SI.
- State the start law in every caption (the 12-10 convention issue).

## Feasibility by 12-31
The O_C solver is not written. The rules R-OC0 to R-OC4 are not frozen and the provenance needs restoring. That leaves about 6 working days before a 12-24 decision point, for a solver whose minimizer may not exist (F1). I judge O_C in the submitted paper unlikely (my estimate, under 40%). Plan for the fallback by default and treat O_C as an upside.

## What to cut
III.C/E3 (to an appendix), most of Sec. IV, Fan 2026 until it is opened, node2vec generalization, and the five-network section beyond a single figure.
