# Meta-review, round 2026-12-17

Manuscript: `paper/current/main.tex` at `85cb58c` (main 8 pp.: text pp. 1–6, appendices pp. 6–7, references pp. 7–8; supplement 3 pp.), reviewed as an early draft for Physical Review E.
This is the first round on the rewritten manuscript promoted on 2026-12-07 (#71); the previous round reviewed the draft now archived in `paper/archive/20261207_norm-turnover/`.
Panel: five independent reviewers, one lens each, on Claude Opus at high effort.
None saw the others' reviews or the earlier round; each saw only the titles of the open issues.
The draft has no Discussion yet and the abstract carries a placeholder ("need help here"), so the panel got the early-draft prompt: soundness of methods and results, and what to fix before writing up.
`main` did not move while the panel ran (head still `85cb58c` at filing).

## Scores

| Reviewer | Lens | Recommendation | Confidence |
|---|---|---|---|
| R1 | Venue fit, novelty, framing | Major revision; rejection at PRE in the current framing | 4/5 |
| R2 | Statistics and methods | Major revision | 4/5 |
| R3 | Data processing and reproducibility | Major revision | 4/5 |
| R4 | Presentation (figures and tables only) | Major revision | 4/5 |
| R5 | SGNS theory and Gensim implementation | Major revision | 4/5 |

## Consensus

All five recommend major revision.
The machinery holds up: R5 matched the pair-count formulas (Eqs. 3, 4, A2–A4) to brute-force enumeration at about 1e-13, R2 and R5 reproduced the expected-BA optimum norms (1.304, 1.259, 1.275), and R3 reproduced the step-0 results (Fig. 1(b),(c), the BA optimum, and the stage-0 loss check) bit for bit.
The problems are in what the reported checks and comparisons show:

- Two validation checks are reported as passing although their own pre-written rules failed, and the loss check validates a different objective from the one the solver minimizes.
- The link-prediction section rests partly on runs the plan excludes, and the project's own reading rule says the optimum does better, while the text says "barely changes".
- The cross-network claim rests on one seed and a reused corpus, so the corpus-reuse excess and the low-degree shortfall can cancel.
- The remainder is defined as trained minus optimal and mixes fitting one finite corpus with unfinished optimization; "training alone draws the curve" credits training with the first.
- The inputs behind Figs. 2, 3, S2, and S3 are not in the repository; copies sit on cluster scratch whose quota ran out on 12-07.

Themes ranked by how many reviewers raised them independently (tracker IDs in brackets):

1. Fig. 2(c) and the cross-network claim (reused corpus, one seed, unaccepted optima, Bitcoin OTC at 4.3% called "within 4%", failed model-graph rule unreported, falling optimum plotted only for BlogCatalog): R1, R2, R3, R4, R5 [T-024].
2. Link prediction (12-02 runs, pre-written rule says optimum better, few test endpoints in the shortfall bins): R1, R2, R3, R4 [T-023].
3. Validation checks reported against their rules (T1 R1/R2, Appendix A read-out, omitted BlogCatalog loss checks, failed overnight rules): R2, R3, R5 [T-022].
4. The decomposition is a definition and the remainder pools corpus fitting with optimization error: R1, R2, R5 [T-025].
5. Figure inputs untracked, Fig. S1 stale, Data availability statement inaccurate: R2, R3, R4 [T-007, T-015].
6. Uncredited precedents (Zhang, Lu & Shai 2018 on the same graph; Levy, Goldberg & Dagan 2015; Landgraf & Bellay 2017): R1, R5 [T-008].
7. Balanced norms are not node-local, and raw–balanced differences (up to 24%) exceed several of the effects claimed: R2, R5 [T-027].
8. "Exact optimum" is a numerical minimizer from two starts; the window-1 exclusion gives the wrong reason: R1, R5 [T-028].
9. Fig. 1 uses degree-proportional walk starts while every optimum uses uniform starts; other undisclosed settings: R2, R3 [T-010].

## Previous round status

The 2026-11-12 round reviewed the archived manuscript.
Most of its points (T-001, T-003, T-004, T-011, T-012, T-013, T-017, T-018, T-020) concern sections, theorems, or tests that are not in `paper/current/` any more: the population theorems, the prospective test, and the context-mixing interventions.
The tracker keeps them open with a note, because nothing in the current draft fixes them and only the authors can set "won't address"; closing issues #50, #51, and #55 as not planned would do that.
Points that carry over to the new draft:

- T-002 (curve shapes depend on training budget): still open; R2-10 raises the same non sequitur at `main.tex:220`.
- T-005 (error bars): partly addressed; captions now say s.e. over seeds (`main.tex:79`, `:273`, `:275`), but bars are hidden in 94 of 95 Fig. 1 bins and five of six Fig. 2(c) series have one seed (R4-07).
- T-006 (fonts, colour): still open; new figures have text at 3.5–5.7 pt and reuse colours across meanings (R4-04, R4-05, R4-06).
- T-007 (figures not regenerable): still open with new evidence; Fig. S1 is a pre-rewrite figure, and Figs. 2(b), 2(c), 3, S2, and S3 read untracked `.npz` files (R3-01, R4-01, R4-12).
- T-008 (uncredited precedents): still open; Levy, Goldberg & Dagan 2015 is still uncited, and the panel adds Zhang, Lu & Shai 2018 and Landgraf & Bellay 2017.
- T-010, T-014, T-015 (settings, environment, release statements): still open; the Gensim patch and version are still undisclosed, and the Data availability statement promises files the repository does not hold.
- T-019 (scope): still open; title and abstract generalize to words and mobility from graph-only, window ≥ 3 methods (R1-09).

## What holds up

- The expected pair counts for finite walks with Gensim's shrinking window, subsampling, and minimum count (Eqs. 3, 4, A2–A4); R5 verified them against brute force.
- The expected Barabási–Albert graph as a null whose optimum carries no degree information, with optimum norms that two reviewers reproduced.
- The fresh-corpus control in Fig. 2(a), which shows that most of the Fig. 1(c) curve comes from reusing one corpus.
- The observation that at window 1 most negative weight sits on pairs the objective leaves unfixed (`main.tex:292`), which R1 suggests promoting to a stated result.

## Cross-cutting problems

### Validation checks reported against their rules (T-022; blocker)

- T1 (`main.tex:198–202`): rule R1 is defined at the trained point Pg (`t1_gradient.py:12–15`), where `results/sampled_target/blog/defaults/t1.json` gives mean z² 1.392 > 1.2 (`R1_pass: false`). The source comment at `main.tex:202` reports "R1 passed at the optimum, mean z^2 1.13", which is a different point. Rule R2 also failed (`R2_pass: false`; formula drift 0.062 > 0.05, measured drift 0.35). The meta-reviewer read `t1.json` and confirmed all three values.
- Appendix A.3 (`main.tex:448–451`) validates Gensim's loss counter, which reads negatives at −x; the solver (`step1.py:86–87`) minimizes the update read-out σ(0.996x − 0.030). R5 and R3 measure 1.4–3.1% loss differences and 0.9–1.6% norm differences between the two, above the 0.5% acceptance rule. The meta-reviewer confirmed the solver's read-out in `step1.py`; the size of the gap rests on R3's and R5's scripts (`scripts/r3/counter_vs_update_loss.py`, `scripts/r5/check_loss_readouts.py`).
- The BlogCatalog loss checks fail the 3-s.e. rule (3.9–4.5 s.e.) and are not reported (R3-05).
- Frozen overnight rules 1, 2, 5, and 6 failed and are unreported, including the model-graph test that found no low-degree shortfall (R2-03).

CLAUDE.md's first rule is that a failed test stays failed; these should be reported as written.

### Link prediction (T-023)

- `results/linkpred_pilot/BlogCatalog-1202/` holds the 12-02 runs that `PLAN.md:52` says must not be cited; R3 finds the `blog.py` hash behind them matches no commit and the split symlinks dangle.
- Under `analysis/linkpred_design.md:41–44` the optimum is better on wiki-Vote, ca-AstroPh, and BlogCatalog in every split (R3-06), and the cosine differences exceed the 0.005 "negligible" margin on two graphs. R2 finds the optimum better by more than 2 seed s.d. in 20 of 24 comparisons.
- Test pairs rarely touch the low-degree nodes where norms fall short (about 1–8% of endpoints, by R1 and R2), and the cosine score ignores norms, so the test can hardly see the effect it is meant to measure.

### Cross-network claim (T-024)

- Fig. 2(c) uses one reused corpus per network and one seed for five of six networks, while Fig. 2(b) uses fresh walks; the two parts of the remainder are superposed in (c) (R2-12, R5-03).
- Bitcoin OTC reaches 1.043 (`results/paper_figs/fig2_ratios.json`, checked by the meta-reviewer), so "within 4%" at `main.tex:272` and `:300` is false.
- AS Internet's and Cora's optima fail the 0.5% acceptance rule; Cora is still counted among the shortfall networks.
- "On real networks the optimum falls with degree" is plotted only for BlogCatalog (R4-02), and R2 finds AS Internet's optimum non-monotone.

### What the remainder measures (T-025)

The remainder is defined as trained minus optimal, so "optimum plus remainder" holds by construction.
On the expected BA graph, fresh walks remove most of the excess (R2: 73–96%), so most of Fig. 1(c) comes from fitting one finite corpus, not from optimization dynamics.
R1 and R2 propose the same fix: also solve the loss of the realized corpus, and report expected optimum → corpus optimum → trained.
Where norms match at high degree, the vectors do not (E32; R1-06).

## Compliance and veracity

- Veracity: the T1 and Appendix A reports (above) and "within 4%" are wrong as printed. The 134% excess at `main.tex:260` comes from a bin with fewer than 30 nodes; the largest excess from bins with at least 30 is 67% (R4-10; the meta-reviewer confirmed 1.337 and 0.669 in `results/paper_figs/fig1c_fresh.json`).
- Data availability (`main.tex:370–373`) says all code and data accompany the manuscript; the optima, trained vectors, splits, and scores are gitignored (`.gitignore:17`). R3 reports that the only copies are on laptops and on `/nobackup` scratch whose quota ran out on 12-07. This is the most time-sensitive finding: copying those files somewhere durable needs no decision.
- No acknowledgments or funding statement yet; APS requires both.
- Same-graph precedent: Zhang, Lu & Shai, "Improve Network Embeddings with Regularization," CIKM 2018, doi:10.1145/3269206.3269320, report on BlogCatalog that higher-degree nodes have larger norms early in training and that norms later converge. The meta-reviewer confirmed the paper and its BlogCatalog norm analysis from the CIKM record; the other proposed citations are listed with sources in R1 and R5 and need checking before use.

## Reviewer errors and disagreements

- The reviewer prompts suggested that `scripts/paper_figs/fig3.py` might be missing; it exists, and no report relies on that.
- R5 frames the Appendix A mismatch as a blocker and calls the solver's choice "the right one"; R3 frames it as major. Both agree the text should say what the check validates; the meta-reviewer files it under T-022.
- R1 recommends rejection in the current framing; R2–R5 do not. The difference is about framing (title and decomposition), not the soundness of the counts.
- R4's 134% → 67% point depends on R4's bin-count check, which the meta-reviewer did not rerun.
- No reviewer raised the length of the paper, as instructed.

## Already in flight

- PR #74 rescopes the plan to angle and norm, with the norm behavior as the main new result. The framing items (title, decomposition, scope) should wait for it; the veracity items do not depend on it.
- PR #70 archives the Nov 21 diagnosis; unrelated.
- Issues #52, #53, #54 already track figure legibility and regeneration, uncredited precedents, and release statements; this round adds evidence to them as comments.

## Triage

Must (before submission):
- Report T1 and the overnight rules as written; state what Appendix A validates; report the BlogCatalog loss checks [T-022].
- Copy every figure input off `/nobackup` and archive it [T-007, T-015].
- Rerun or drop the BlogCatalog link-prediction bars, and report the pre-written rule's outcome [T-023].
- Fix "within 4%" and caveat the unaccepted optima [T-024].
- Cite Zhang, Lu & Shai 2018 and Levy, Goldberg & Dagan 2015 [T-008].

Should:
- Fresh-walk, multi-seed Fig. 2(c), and the falling optimum for all six networks [T-024].
- Corpus-optimum split of the remainder [T-025].
- Score-row-norm robustness check for the balanced gauge [T-027].
- Rebuild or delete Fig. S1; fonts and colour encoding [T-006, T-007].

Defer:
- The training-free map of unfixed negative weight across networks and windows (R1-11), and the comparison of the optimum with rank-d SVD and NetMF (R1-12).
