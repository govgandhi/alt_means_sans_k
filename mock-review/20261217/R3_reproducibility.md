# Referee report (Reviewer 3: data processing, provenance, computational reproducibility)

Manuscript: "Using networks to explain why embedding norms rise and fall with frequency" (PRE, collection "Network Science for Understanding AI").
Version reviewed: worktree at `85cb58c`, `paper/current/main.tex` (PDF pp. 1–8) and `supp.tex` (pp. 1–3).
Scope: the manuscript is an early draft; I judge whether the computations behind each number and figure are sound, traceable, and releasable. Prose and missing sections are out of scope.
All checks below were run in scratch (`r3/`), never in the worktree. Check scripts: `scripts/r3/*.py` (listed at the end).

## Summary

The paper separates a skip-gram embedding's norm–frequency curve into the rank-d optimum of the expected loss Gensim minimizes (computed from the graph and the settings) and a remainder added by training. It shows the separation on an expected Barabási–Albert graph (flat optimum), on BlogCatalog at windows 3–10, on five further networks, and in a link-prediction comparison.

The step-0 part of the pipeline is in good shape: I rebuilt the exact BA optimum (`results/step0/optimum_ba.json`) bit for bit from scratch in about 35 s, the Appendix A stage-0 loss check bit for bit in 2.5 min, and `fig1c_fresh.json` and the step-0 rows of `raw_vs_balanced.json` exactly.
Everything after step 0 is a different story. The optimum itself, the trained vector sets behind Figs. 2(b), 2(c), 3, S2, and the pilot-network series of Figs. 1(a) and S3, and the link-prediction scores are gitignored `.npz` files that exist only on the authors' machines and on cluster scratch (`/nobackup` on ash and ember, not backed up). The BlogCatalog bars of Fig. 3 come from the 12-02 runs that `PLAN.md` §0.9 says must not be cited, made with a `blog.py` that matches no commit.
The rest-point test T1 is reported as a pass although its pre-written rules failed; the loss check that fails on BlogCatalog is omitted; and Appendix A validates a different function from the one the solver minimizes. The link-prediction conclusion contradicts the project's pre-written reading rule. Fig. S1 was built for a superseded Fig. 1.

None of this requires new science, but several items require recovering cluster files before they are lost, and one figure panel needs to be redone or dropped.

## Strengths

- Step-0 results are archived at the right granularity (per-run norms in `results/step0/runs/*.npz`) and regenerate exactly: `optimum_ba.json` rebuilt from `ba_corpus.py` + `optimum_ba.py` with the stock Gensim 4.4.0 wheel matches the committed file with max per-node difference 0.0 (`scripts/r3/compare_optimum_ba.py`); `fig1c_fresh.json` matches with max difference 0.0; Fig. 1(b), 1(c), and Fig. 3 regenerate and match the committed PDFs visually.
- The Appendix A stage-0 check (`scripts/sampled_target/check_loss_formula.py`) reproduces bit for bit: formula 18 840 601.5434, Gensim mean 18 840 956.4157, −1.638 s.e. (`r3/loss_check_stage0.log`).
- Provenance is recorded where it matters most for the BlogCatalog runs: `results/sampled_target/{blog,linkpred}/MANIFEST.txt` give host, date, library versions, and SHA-256 of every script and of `blogcatalog.mat`; I matched the `target.py` hashes to commits `2b13021` and `823f984`. `scripts/step0/fetch_data.py` checksums every download, and the vendored `scripts/linkpred_pilot/dclp.py` records upstream commit and licence.
- Pass/fail rules are written into script docstrings before runs (`t1_gradient.py:12–20`, `check_loss_formula.py:17`, `analysis/linkpred_design.md:41–44`), which is what makes the misreporting below checkable.

## Weaknesses, ranked

1. **The archive cannot reproduce the paper past step 0, and the core artifacts exist only on the authors' machines and unbacked-up cluster scratch.** Every optimum (`opt_s*.npz`), every BlogCatalog and link-prediction trained vector set, `results/overnight/blog/fig2_seeds.npz`, and all `results/linkpred_pilot/*/normal_s0.npz` are gitignored (`.gitignore:17` `*.npz`, with exceptions only for step 0 and older experiments). `scripts/linkpred_pilot/run_optimum.sh:26` records that the `/nobackup` quota ran out on 2026-12-07. The Data availability statement (`main.tex:371`) says the opposite.
2. **Fig. 3's BlogCatalog bars use runs the plan forbids citing, produced by uncommitted code.** `fig3.py:27` reads `results/linkpred_pilot/BlogCatalog-1202`, whose `split*/defaults` are dangling symlinks to `../src/splitK/defaults`, "copied from `ember:/nobackup/gogandhi/linkpred_run/results/sampled_target/linkpred/splitK/`" (`scripts/linkpred_pilot/blog_1202.py:8–9`). These are the 12-02 runs; `PLAN.md` §0.9: "The runs stay in `results/sampled_target/linkpred/` and must not be cited." `results/sampled_target/linkpred/MANIFEST.txt:1` says "+ uncommitted blog.py/train.py"; the recorded `blog.py` hash `aae993c9…` matches no commit in the repository.
3. **The rest-point test (T1) is reported as a pass; its pre-written rules failed.** `main.tex:198–201` (p. 4).
4. **Appendix A validates Gensim's loss counter, which is a different function from the objective the solver minimizes, and omits the failing checks on the paper's own graph.** `main.tex:448–451` (p. 7).
5. **The link-prediction conclusion contradicts the project's pre-written reading rule.** `main.tex:24, 326–328` (pp. 1, 6).
6. **Fig. S1 belongs to a superseded Fig. 1.** `supp.tex:20–31` (supp. p. 2).
7. **The sampled-BA validation numbers come from a non-default setting and measure different tails from the ones stated.** `main.tex:196` (p. 4).
8. **The training and solver environments are not pinned, and the Gensim patch is invisible to readers** (extends #54 with new evidence).
9. **Corpus rules differ between Fig. 1 and Figs. 2–3, and several "Gensim defaults" departures are undisclosed.**
10. Minor traceability, consistency, and hygiene items (detailed comments 10–16).

## Detailed comments

### 1. Data availability and archive completeness (blocker)

Location: `main.tex:370–373` (p. 6); `.gitignore:17–40`; `paper/current/README.md`.
Problem: "All code and generated data needed to reproduce the figures accompany this manuscript in the project repository." For Fig. 2(b), 2(c), 3 (upstream), S2, and S3 this is false. Committed `.npz` directories (`git ls-files '*.npz'`) are `results/step0/runs` (85), `results/step0/runs_fresh` (15), and unrelated older experiments; nothing under `results/sampled_target/`, `results/overnight/`, or `results/linkpred_pilot/`.
Evidence:
- Unmodified `scripts/paper_figs/fig1.py` on a clean checkout fails with `FileNotFoundError: .../results/linkpred_pilot/wiki-Vote/normal_s0.npz` (my mirror run). Fig. S3 (`fig1.py --raw`) fails the same way.
- `fig2.py:15–16` inputs: `results/overnight/blog/fig2_seeds.npz` ("extracted on ash", `figure_paper_fig2.py:9`), `results/sampled_target/blog/defaults/{setup,normal_s*,opt_s*}.npz`, `results/linkpred_pilot/NAME/{normal_s0.npz,defaults/opt_s*.npz}`: none tracked. Only summaries (`fig2_ratios.json`, `fig2_numbers.json`, `stats.json`) are committed.
- Of the 14 entries in `results/paper_figs/raw_vs_balanced.json`, the 8 step-0 entries recompute exactly; the other 6, including the 0.998 upper end of the quoted Spearman range (AS Internet), cannot be recomputed from the archive (`scripts/r3/raw_vs_balanced_partial.py`).
- No permanent archive, URL, or DOI exists; `main.tex:373` defers it.
Fix: before submission, (i) pull every `opt_s*.npz`, `normal_s*.npz`, `setup.npz`, `fig2_seeds.npz`, test-pair and split file behind Figs. 2–3 off `/nobackup` now, (ii) deposit them (Zenodo or Figshare; float32 `U`, `V` for BlogCatalog at d = 100 is about 8 MB per vector set), (iii) add a `MANIFEST` mapping every figure panel and every number to the deposited file and the script, and (iv) replace `main.tex:371–373` with the DOI and a licence line per dataset.

### 2. Fig. 3 BlogCatalog: forbidden runs, uncommitted code, dangling inputs (blocker)

Location: Fig. 3 (p. 6), `main.tex:306–321`; `scripts/paper_figs/fig3.py:27`; `results/linkpred_pilot/BlogCatalog-1202/`.
Problem: see Weakness 2. Two further consequences: the BlogCatalog split differs from the other three graphs (10% held out with a random spanning tree versus 25% via Aiyappa et al.'s splitter; `main.tex:320` comment "10% on blogcatalog because rerunning it took time"), and the design document `analysis/linkpred_design.md:1–3` is still "DRAFT… nothing has been run", with its gate (`:33–36`, trained versus optimal norm curves on the training graphs) never produced; I found no gate output in `results/linkpred_pilot/` or `scripts/linkpred_pilot/`.
Evidence: `ls results/linkpred_pilot/BlogCatalog-1202/src` → no such directory; `readlink split0/defaults` → `../src/split0/defaults`; hash comparison loop over `git log --all -- scripts/sampled_target/blog.py` finds no match for `aae993c9`.
Fix: either rerun BlogCatalog with the committed `split.py`/`gensim_pilot.py` pipeline at 25% (the same code as the other three graphs) and archive its inputs, or drop the BlogCatalog bars until then. Update `PLAN.md` if the owner decides to keep them.

### 3. The T1 rest-point test is misreported (major)

Location: `main.tex:198–202` (p. 4); `results/sampled_target/blog/defaults/t1.json`; rules in `scripts/sampled_target/t1_gradient.py:12–20`.
Problem: the text says "The average change is indistinguishable from sampling noise, and 0.7% of its size at a vector set Gensim had trained to. The exception is nodes above degree about 400…". The pre-written rules say otherwise.
Evidence:
- R2 (`|bin mean of delta| <= 0.05` in every bin, formula-based) failed: `t1.json` `opt.delta_formula.max_abs = 0.062`, `R2_pass: false`. The measured drift is far larger (0.348 at degree 1342, −0.139 at degree 713), and in those bins formula and measurement disagree in sign and size (formula −0.030 and 0.019).
- R1 (formula = Gensim's average update, `mean z^2 <= 1.2` at the trained point Pg) failed: `gensim.mean_z2 = 1.39`, `R1_pass: false`, cosine 0.967. This is the inventory's E21 "Gap", absent from the paper. The 0.7% ratio (`update_norm_opt_over_gensim = 0.0073`) is computed from that formula.
- "Indistinguishable from sampling noise" is not what was computed. At P*, `mean_z2 = 1.126` tests the measured mean update against the formula's update, with cosine 0.036 (U) and 0.018 (V) between them (`t1_gradient.py:114–124`); no test against zero exists.
Fix: report R1 and R2 as failed, with the numbers. Add the test the sentence claims (measured mean update at P* versus zero, per coordinate z, and per degree bin). State the hub drift as a stated gap. This is a ≤1-day change if the `t1_mc_w*.npz` sums are still on the server; otherwise a short GPU rerun.

### 4. Appendix A checks the wrong function, and omits the BlogCatalog failures (major)

Location: `main.tex:448–452` (p. 7), `main.tex:387–389`; `scripts/sampled_target/check_loss_formula.py:57–60, 98`; `results/sampled_target/blog/{defaults,sw}/eval.json`.
Problem (a), function: the appendix says the expected loss "with x̃" was compared with Gensim's loss. The script compares Gensim's *loss counter* with a formula that copies the counter's convention: exact 1000-bin table, index `int((x+6)*83)`, |x| ≥ 6 dropped, and negatives read at −x (`gensim_loss_terms(-x)`, line 98). The solver minimizes Σ J softplus(−x̃) + N softplus(x̃) with x̃ = 0.996x − 0.030 for both terms (`blog.py:37`, `optimum_ba.py:10–12`), which matches Gensim's *update* rule, where a negative's sigmoid is read at +x. The two functions differ.
Evidence (`scripts/r3/objective_conventions.py`, `counter_vs_update_loss.py`, Appendix A graph: BA N = 500, m = 5, d = 20):
- At the check's `svd` vectors, a linearized counter (positives at 0.996x − 0.030, negatives at −(0.996x + 0.030)) matches the table formula to 4 × 10⁻⁶; the solver's objective differs from it by −1.59% (stage 0) and −1.44% (defaults). The appendix attributes a 1.4% gap to dropping x̃; the solver's objective, which keeps x̃, is itself 1.4–1.6% from the validated function, and the exact sigmoid is 1.7% from it.
- Minimizing each convention from the same start moves balanced-norm bin medians by up to 0.92% (stage 0) and 0.90% (defaults), above the paper's 0.5% acceptance rule; the exact sigmoid moves them by 0.16% and 0.11%. The appendix check therefore cannot tell the solver's objective from an alternative that changes the optimum by more than the stated tolerance.
Problem (b), omitted failures: on BlogCatalog, the graph of Fig. 2, the same check fails its 3-s.e. rule at defaults and at Schakel & Wilson settings: formula − Gensim = 21 243 ± 5 470 (3.9 s.e.), 12 166 ± 2 947 (4.1 s.e.), 12 121 ± 2 912 (4.2 s.e.) at defaults; 4.3–4.5 s.e. at S&W (`eval.json`, `passed: false` ×6). Commit `823f984` traces the 1e-4 residual to Gensim's shrinking window ("cause not found", `analysis/blogcatalog_split_findings.md:34–36`). The appendix reports only the N = 500 graph, where both settings pass.
Problem (c), provenance of the supporting check: the brute-force count that supposedly agrees with the formula (−1.7 s.e.) is not committed. The only committed `mc_pairs.json` (`results/sampled_target/blog/murray/mc_pairs.json`) was run at a setting its own docstring excludes (min_count 50 drops 914 nodes; `mc_pairs.py:9`) and reads −1264 s.e.
Problem (d), pre-registration: the pass rule was fixed in advance, but x̃ was introduced after the first run failed by 1.4% (`analysis/sampled_target_stage0_protocol.md:10–12`). That is a legitimate correction derived from Gensim's source; it should be described as such.
Fix: rewrite A.3 to say the check validates J and N through Gensim's loss counter; state the counter/update convention difference and its size; report the BlogCatalog results with their s.e. as a stated gap; delete or relabel `murray/mc_pairs.json` and commit the `d_nosample` brute-force result. For a check of the minimized objective itself, compare the solver's gradient with Gensim's mean update at the BlogCatalog optimum (this is T1; see comment 3).

### 5. Link prediction: the pre-written rule says "optimum better" (major)

Location: abstract `main.tex:24`; `main.tex:326–328` (p. 6); Fig. 3; rule in `analysis/linkpred_design.md:41–44`.
Problem: the text concludes that trained vectors and the optimum "predict held-out edges almost equally well" and that the shortfall "barely changes which held-out edges are ranked first". The project's own reading rule ("Resolved if it has the same sign in all 3 splits and exceeds twice the trained seed s.d. in each. A resolved difference below 0.005 AUC is reported as negligible") gives a different answer.
Evidence (`scripts/r3/linkpred_rule.py` on the committed `auc.json`):

| Graph | Score | d = optimum − trained, per split | 2 × seed s.d. | Rule outcome |
|---|---|---|---|---|
| wiki-Vote | model | +0.0035, +0.0035, +0.0041 | ≤ 0.0014 | optimum better, < 0.005 |
| wiki-Vote | cosine | +0.0057, +0.0053, +0.0055 | ≤ 0.0017 | optimum better, ≥ 0.005 |
| ca-AstroPh | model | +0.0004, +0.0005, +0.0004 | ≤ 0.0002 | optimum better, < 0.005 |
| ca-AstroPh | cosine | +0.0035, +0.0035, +0.0034 | ≤ 0.0002 | optimum better, < 0.005 |
| BlogCatalog† | model | +0.0042, +0.0045, +0.0030 | ≤ 0.0013 | optimum better, < 0.005 |
| BlogCatalog† | cosine | +0.0105, +0.0104, +0.0107 | ≤ 0.0021 | optimum better, ≥ 0.005 |
| Cora | model | −0.0004, −0.0000, +0.0001 | ≤ 0.0004 | unresolved |
| Cora | cosine | +0.0005, +0.0005, +0.0010 | ≤ 0.0006 | unresolved |

All the paper's numbers (0.0045, 0.003–0.0045, 0.0005, 0.011, 0.0011, 0.485, 2.0%) match `auc.json`. The issue is the reading: all 18 split-level differences on the three resolved graphs (3 splits × 2 scores) favour the optimum, and two cosine differences exceed the project's own negligibility threshold. The 0.005 threshold is marked "to be confirmed" in the design.
Fix: report the rule and its outcome per graph and score; replace "barely changes" in the abstract and Sec. III D with the resolved direction and size. Note that Cora's optimum fails the 0.5% acceptance rule on two splits and that start 1 of split 2 stopped unconverged (`fig3.py:6`).

### 6. Fig. S1 is stale (major)

Location: `supp.tex:20–31` (supp. p. 2); `scripts/step0/bin_support.py:18–21, 40`; `paper/current/figures/bin_support.pdf`.
Problem: the caption says S1 shows "every node behind each bin of Fig. 1". The script plots raw length/mean for text and BlogCatalog and uses the published PNAS vectors with organization size on x (`bin_support.py:18–19`), with bins imported from the superseded `figure_paper.py` (line 40). Current Fig. 1(a)–(b) plot balanced norm/mean, use walks on the organization network (`real_A` runs, x = strength), and add wiki-Vote, ca-AstroPh, and Cora, none of which appear in S1. S1 marks bins with fewer than 10 nodes hollow and says Fig. 1 omits them; Fig. 1 marks bins with fewer than 30 hollow. Panels are titled "PNAS settings", a label the main text no longer uses. The committed PDF is byte-identical to `results/step0/bin_support.pdf`, last changed 2026-12-01, before the Fig. 1 remake (`248970f`, 12-07).
Fix: port `bin_support.py` to `scripts/paper_figs/style.py` bins and the `balanced_norm` field, add the pilot networks, and drop the published-vector panel or label it as such. Effort ≤ 1 day for the step-0 series; the pilot series need the missing `normal_s0.npz` (comment 1).

### 7. Sampled-BA solver checks: wrong setting, wrong tails (major)

Location: `main.tex:196` (p. 4), source comment `main.tex:197`; `scripts/sampled_target/step1.py:37–38, 88–90, 264–266`.
Problem: "On a sampled Barabási–Albert graph (n = 10⁴, m = 5, d = 100), the starts agree within 0.13%, and pairs with |x| ≥ 6 carry under 0.01% of the positive and of the negative weight." The cited `results/sampled_target/step1/N10000/step1.json` is the `stage0` setting (fixed window, exponent 1, no subsampling; `step1.py:37–38`). The surrounding text implies Gensim defaults. C3 measures only positive weight at x ≤ −6 and negative weight at x ≥ +6 (`step1.py:88–89`), the opposite of "|x| ≥ 6".
Evidence: at defaults (`results/sampled_target/step1/defaults/N10000/step1.json`) the starts differ by 0.16% and `pos_below_m6 = 8.4 × 10⁻⁴` (0.084%), eight times the quoted bound; the other two tails are unmeasured. On BlogCatalog defaults the positive weight beyond +6 is 3.2 × 10⁻⁴ (`results/overnight/blog/defaults/stats.json`). Three scripts use three definitions of "weight beyond ±6" (`step1.py` C3; `eval.json` `beyond_6`; `stats.json` `*_beyond_*`).
Fix: quote the defaults run, report all four tails with one definition, and add Supplemental Table S1 (`main.tex:203` TODO) generated by a script from the per-graph files.

### 8. Environment pinning and the Gensim patch (major; extends #54)

Location: `main.tex:125` (Gensim cited without version); `pyproject.toml` (`dependencies = []`); `uv.lock`; `scripts/build_control_gensim.py`; `CLAUDE.md` "Environment".
Problem: `uv.lock` pins only pytest, ruff, and their dependencies; numpy, scipy, matplotlib, networkx, gensim, and torch are absent. The experiment environment is defined by `analysis/negative_sampling_control_requirements.txt` plus a source patch to Gensim 4.4.0 (`sdot_ptr`/`dsdot_ptr`: `except -1 nogil` → `noexcept nogil`; Gensim PR #3668). The solver environment `.venv-toy` (torch on GPU) has no requirements file; `MANIFEST.txt` records torch 2.14.1+cu126 on ember and `MEMORY.md:95` records torch 2.15 cu132 on ash. Overnight runs (Fig. 2(b), S2) were launched from `/nobackup/gogandhi/alt_smooth` with a Python from a different checkout (`scripts/overnight/launch.sh:5–6`) and have no manifest.
New evidence for #54:
- The stock PyPI wheel (gensim 4.4.0, CPython 3.13.17, macOS arm64) fails the project's BLAS check: `our_dot_float(1, −1) = 0.0` (`scripts/check_control_gensim.py`). `train.py` refuses to run on it (`require_correct_blas`), so a reader with stock Gensim cannot run the pipeline at all.
- With the guard stubbed, retraining `ba_A_s0` on a bit-identical regenerated corpus hits the bug 26 times ("Exception ignored in our_dot_float") and gives per-node norms within 1.8 × 10⁻⁴ (relative) of the committed run; the two are not bit-identical (`scripts/r3/retrain_stock_gensim.py`, `r3/retrain_stock.log`). The scientific effect appears negligible; exact reproduction appears to need the patched build.
Fix: state Gensim 4.4.0, the patch, and its measured effect in Methods; ship one lock file (or `uv` project group) for the experiment environment and one for the solver (torch version, CUDA), and a manifest for the overnight runs. Let `train.py` accept a documented `--allow-stock-gensim` flag so a reader can reproduce to 2 × 10⁻⁴.

### 9. Corpus rules differ between figures; undisclosed departures from "Gensim defaults" (major)

Location: Fig. 1 caption `main.tex:80`; Fig. 2 caption `main.tex:274–277`; `scripts/step0/corpora.py:57`; `scripts/sampled_target/blog.py:86–107`; `scripts/linkpred_pilot/gensim_pilot.py:30–44`.
Problems:
- Walk starts: Fig. 1 BlogCatalog walks start in proportion to degree (`corpora.py:57`); Fig. 2 and Fig. 3 walks start 10 at every node (`blog.py:90`). The optimum depends on the start distribution (`main.tex:176`). The decomposition of Sec. III C is therefore computed for a different corpus law from the curve it is said to explain in the abstract and Fig. 1(b); the evidence inventory (E19) notes the degree-1 bin differs because of this. The lowest bin is where the quoted 0.69 shortfall sits.
- Vocabulary: every `blog.py`-based run (Figs. 2(b), 2(c), 3) builds Gensim's vocabulary, hence q and κ, from a separate corpus drawn with seed 12345 and then trains on a different corpus (`blog.py:107`, `283–286`). This keeps q identical between optimum and training, which is sensible, but it is a departure from what a Gensim user does and is not stated.
- "Gensim defaults": the runs use `sg=1` and `workers=1` (`train.py`, `blog.py:106`); Gensim's defaults are CBOW and 3 workers. The paper never says skip-gram is set explicitly or that training is single-threaded, which is what makes it deterministic.
- "Full graphs" (`main.tex:277`): the five pilot networks are symmetrized, self-loops removed, and restricted to the largest component (`gensim_pilot.py:30–44`); wiki-Vote has 7 066 nodes after this (`results/linkpred_pilot/wiki-Vote/split0/split.json`).
- Fig. 2(b) training is chunked into ⌈100/E⌉ pieces per epoch with a matched linear step size (`scripts/overnight/train_run.py:5, 114–123`); probably harmless, but not a plain `model.train` call and not stated.
- "Walks of 80 steps" (`main.tex:80`): the code uses 80 tokens (79 steps).
Fix: state each rule once in Methods; either compute the BlogCatalog optimum for degree-proportional starts (one GPU target + solve) or say explicitly that Fig. 2 uses a different corpus law from Fig. 1(b).

### 10. Solver starts and acceptance are inconsistent (minor)

Location: `main.tex:195` ("we run 2 random starts (maybe we need ot increase it to 5)"); captions `main.tex:276–278, 310`.
Evidence: BlogCatalog window 5 used 5 starts; windows 3, 7, 10 used 3 (`results/overnight/blog/*/stats.json`); BlogCatalog-1202 used 3; the pilot networks and sampled BA used 2. Two of six networks in Fig. 2(c) fail the 0.5% rule (Cora 0.56%, AS Internet 0.64%), yet `main.tex:300` draws a conclusion from AS Internet without the caveat. Five of six networks in Fig. 2(c) have one training seed. The solver stopping rule (`blog.py:18–19`: float32 stage, then float64 until no bin median moves by more than 10⁻⁵ for 3 L-BFGS rounds) is not in the paper.
Fix: one number of starts per graph class, stated; a table of starts, spreads, and stopping; do not draw conclusions from unaccepted optima.

### 11. Numbers without a script output (minor)

- 29 555 hep-th titles and abstracts (`main.tex:73`): no committed file contains it.
- 7 024 organizations (`main.tex:73`): the seed-0 count after the minimum-count cut; seeds give 7 002–7 032 (`results/step0/checks.json` `kept`), and the walk network has about 8 400 nodes before the cut (`scripts/step0/README.md` limitations: 16% removed). Say "about 8 400 organizations, 7 000 after the minimum count".
- 79% at window 1 (`main.tex:292`): only in prose (`analysis/blogcatalog_split_findings.md:56`), and it is the negative weight on never-co-occurring pairs, a lower bound on the statistic D quoted for windows 3–10 (`analysis/overnight_spec.md:27–28`). Compute D at window 1 with the same script.
- "Without the read-out x̃, they differ by 1.4%" (`main.tex:451`): only in `analysis/sampled_target_stage0_protocol.md:11`.
- "peak in the same or an adjacent degree bin" and "most at the lowest and highest degrees" (`main.tex:188`): `raw_vs_balanced.json` records only `same_peak_bin_all_seeds` (false for hep-th B and BlogCatalog A) and min/max ratios.
- "within 4%" for Bitcoin OTC (`main.tex:272, 300`): `fig2_ratios.json` max ratio 1.043.

### 12. Stale labels and comments (minor)

- `main.tex:268`: "results/overnight/fig2_numbers.json (a), results/paper_figs/fig2_ratios.json (b)" are now panels (b) and (c).
- `raw_vs_balanced.py:58` labels its BlogCatalog row "Fig. 2b"; it is the reused-corpus run of Fig. 2(c).
- `fig1.py:2–15` docstring: "(a) organizations: s.e. over organizations" and Murray-factor inputs describe the dead `murray()` path (lines 77–88 are never called).
- `check_loss_formula.py:13` says "0.996 x − 0.024"; the paper and `blog.py:37` use −0.030 (the floor average adds −0.006).
- Fig. 2(a) legend has no entry for the dashed Qiu et al. line the caption describes.

### 13. Entry points do not build the paper (minor)

`make step0` (`Makefile:17`, `scripts/step0/run_all.sh:42`) ends by drawing the superseded `results/step0/fig1_problem.pdf` with the older `figure_paper.py`; `scripts/paper_figs/fig1.py` is never called. `make all` calls `snakemake` with no Snakefile in the repository. No target builds Figs. 1–3 or S1–S3, and `results/README.md` describes the old manuscript. Add one `make paper-figs` target that rebuilds every figure from archived inputs and fails loudly on a missing file.

### 14. Data sources and licences (minor)

- BlogCatalog is fetched from a copy in the DeepWalk repository at commit `abe220b6` (`scripts/step0/README.md` data table) and cited only as Tang & Liu (2009); no licence is stated for the data. Counts as stated (10 312 nodes, 333 983 edges) agree with every committed derivative (`blog_A` runs: 10 312 vocabulary entries; `BlogCatalog-1202/split0/split.json`: 300 585 + 33 398 edges; one component); the `.mat` itself is not in the archive and I did not download it. `blogcatalog_corpus.py:28–29` asserts symmetry and no self-loops, which is the right check.
- The link-prediction graphs have no fetch script and only a truncated checksum ("sha256 939b1bb4…", `gensim_pilot.py:4`); no URL or DOI appears in the repository or the paper.
- hep-th (KDD Cup 2003) and the Murray et al. deposit (CC BY 4.0) need licence lines in the Data availability statement.

### 15. Hard-coded paths and repository hygiene (minor)

`/nobackup/...` in `scripts/overnight/{launch,gpu_lane,retry}.sh`, `scripts/linkpred_pilot/{run_linkpred,run_optimum}.sh`, `scripts/sampled_target/track_step1_split.sh`; `~/.codex/worktrees/...` in `scripts/generate_hub_animation.py:11` and `build_hub_animation_html.py:5`. Tracked `scripts/__pycache__/*.cpython-39.pyc`; 87 legacy notebooks; `results/sampled_target/blog/diag_report.txt` is a committed empty file. None of these produce paper numbers, but they will ship in the archive unless a release manifest excludes them.

### 16. Things I checked that hold

Every other number in the abstract, results, and captions traces to a committed file and matches (table below). Fig. 1(b), 1(c), and Fig. 3 regenerate from committed inputs and match the PDFs visually; Fig. 2(a)'s data regenerate exactly.

## Number-tracing table

| # | Claim | Location | Source | Found | Matches |
|---|---|---|---|---|---|
| 1 | 7 024 organizations | `main.tex:73`, p. 3 | `results/step0/runs/real_A_s0.npz`, `checks.json` | yes | seed 0 only (7 002–7 032); network ≈ 8 400 before cut |
| 2 | 29 555 titles and abstracts | `main.tex:73` | none | no | — |
| 3 | BlogCatalog 10 312 nodes, 333 983 edges | `main.tex:73` | `runs/blog_A_s0.npz`; `BlogCatalog-1202/split*/split.json` | yes | yes (raw `.mat` not archived) |
| 4 | Optimum norms 1.304, 1.259, 1.275 | `main.tex:76` | `results/step0/optimum_ba.json` | yes | yes; rebuilt bit-identical |
| 5 | Seed-to-seed range < 0.002 | `main.tex:76` | same | yes | yes (0.0007, 0.0003, 0.0012) |
| 6 | √(log 5) = 1.269 | `main.tex:77` | `qiu_level` 1.26864 | yes | yes |
| 7 | Trained curve above optimum at every degree | `main.tex:78` | `results/paper_figs/fig1c_fresh.json` | yes | yes (min excess +3.5%) |
| 8 | Min count removes 12% of BlogCatalog nodes, degree ≤ 3 and half of degree 4 | `main.tex:84` | `runs/blog_{A,B}_s*.npz` | yes | 11.5–11.7%; degree 3: 96–99%; degree 4: 49–52% |
| 9 | Spearman 0.975–0.998 | `main.tex:188`; S3 caption | `results/paper_figs/raw_vs_balanced.json` | yes | yes; 6 of 14 rows not recomputable |
| 10 | Same or adjacent peak bin | `main.tex:188` | same | partly | "adjacent" not recorded |
| 11 | Raw up to 24% smaller | `main.tex:188`; S3 | same, `ratio_min` 0.757 | yes | yes |
| 12 | 2 random starts | `main.tex:195` | `stats.json`, `auc.json`, `step1.json` | yes | no: 2, 3, or 5 by graph |
| 13 | Sampled BA starts within 0.13% | `main.tex:196` | `step1/N10000/step1.json` C2 | yes | value yes; setting is stage 0 (defaults: 0.16%) |
| 14 | \|x\| ≥ 6 under 0.01% of positive and negative weight | `main.tex:196` | `step1.json` C3 | yes | no: wrong tails; defaults 0.084% |
| 15 | 20 fresh corpora, small step | `main.tex:199` | `t1.json` (20, 1e-5) | yes | yes |
| 16 | Change indistinguishable from noise | `main.tex:200` | `t1.json` `opt.mean_z2` | yes | no: z is against the formula; R1 at Pg and R2 failed |
| 17 | 0.7% of size at trained point | `main.tex:200` | `t1.json` 0.0073 | yes | yes (formula failed R1) |
| 18 | Degree ≳ 400 drift up to 0.35 | `main.tex:201` | `t1.json` `delta_measured` | yes | yes (0.348; also −0.139) |
| 19 | Scores between −2.3 and −0.8 | `main.tex:250` | `optimum_ba.json` `score_range_gensim` | yes | yes (−2.285, −0.817) |
| 20 | Excess up to 134% → at most 12% | `main.tex:260` | `fig1c_fresh.json` | yes | yes (133.7 → 11.6); regenerated exactly |
| 21 | Remaining excess 5–12% | `main.tex:261` | same | yes | yes (A 6.0–10.9, SW 4.6–11.6) |
| 22 | AS Internet, Bitcoin OTC within 4% | `main.tex:272, 300` | `fig2_ratios.json` | yes | Bitcoin 4.3%; AS unaccepted |
| 23 | Fig. 2(b) starts within 0.27% | `main.tex:276` | `fig2_numbers.json["5"]` 0.275% | yes | yes |
| 24 | Cora 0.56%, AS 0.64% | `main.tex:278` | `fig2_ratios.json` | yes | yes |
| 25 | 79% at window 1 | `main.tex:292` | analysis note only | prose | different statistic |
| 26 | 0.03% at window 3, ~0 at 5+ | `main.tex:292` | `results/overnight/rules.json` D | yes | yes |
| 27 | 0.69, 0.83, 0.73, 0.65 | `main.tex:299` | `fig2_ratios.json` | yes | yes |
| 28 | Cora PA 0.485 | `main.tex:310` | `subelj-cora-cora/auc.json` | yes | yes (0.4852) |
| 29 | Cora starts up to 2.0% on two splits | `main.tex:310` | same, `optimum_start_gap` | yes | yes (0.43, 1.96, 1.29%); one start unconverged |
| 30 | Seed s.d. ≤ 0.0011 | `main.tex:311` | `auc.json` | yes | yes (0.00107) |
| 31 | 10% / 25% held out | `main.tex:312, 321` | `split.json` | yes | yes |
| 32 | AUC differences ≤ 0.0045; cosine ≤ 0.011 | `main.tex:327` | `auc.json` | yes | values yes; reading contradicts rule |
| 33 | Table index ⌊83(x+6)⌋, x̃ = 0.996x − 0.030 | `main.tex:387–388` | derivation; `blog.py:37` | yes | yes |
| 34 | Loss check within 0.004%, 1.64 s.e. | `main.tex:450` | `results/sampled_target/{stage0,defaults}/loss_check.json` | yes | yes; stage 0 reran bit-identical, defaults reran at 60 corpora (1.9 s.e.) |
| 35 | 1.4% without read-out | `main.tex:451` | protocol note only | prose | not recomputable; the solver's own objective is 1.4–1.6% from the validated function (comment 4) |
| 36 | S2 starts within 0.34% | `supp.tex:39` | `fig2_numbers.json` (w3 0.341%) | yes | yes |
| 37 | S1: 4 000 bootstrap, 51 nodes | `supp.tex:26–28` | `bin_support.py:51` | yes | yes (figure stale, comment 6) |

## Figure-tracing table

| Figure | Script | Inputs | Committed? | Regenerates from archive? | Matches printed? |
|---|---|---|---|---|---|
| 1 | `scripts/paper_figs/fig1.py` | `results/step0/runs/*` (yes), `optimum_ba.json` (yes), `results/linkpred_pilot/{wiki-Vote,ca-AstroPh,subelj-cora-cora}/normal_s0.npz` (no) | partly | crashes; (b), (c), and 3 of 6 series in (a) after skipping missing files | (b), (c) and those series match visually |
| 2(a) | `fig2.py` | `results/step0/runs_fresh/*` (yes) | yes | yes (`fig1c_fresh.json` exact) | yes |
| 2(b) | `fig2.py` | `results/overnight/blog/fig2_seeds.npz` (no; extracted on ash) | no | no | not checkable |
| 2(c) | `fig2.py` | `results/sampled_target/blog/defaults/*.npz`, `results/linkpred_pilot/*/{normal_s0,defaults/opt_s*}.npz` (no) | no | no | only `fig2_ratios.json` summary |
| 3 | `fig3.py` | `results/linkpred_pilot/*/auc.json` (yes); upstream scores, vectors, optima (no); BlogCatalog upstream on `ember:/nobackup` via dangling symlinks | top level only | yes from `auc.json` | yes visually |
| S1 | `scripts/step0/bin_support.py` | step-0 runs (yes), PNAS factors (fetchable) | yes | probably (not run) | built for the superseded Fig. 1 |
| S2 | `scripts/overnight/figure_paper_fig2.py` | `fig2_seeds.npz` (no), `stats.json` (yes) | no | no | not checkable |
| S3 | `fig1.py --raw` | as Fig. 1 | partly | crashes | (b) and 3 series checkable |

## Questions for the authors

1. Are the `opt_s*.npz`, `normal_s*.npz`, `setup.npz`, split, and test-pair files behind Figs. 2(b), 2(c), and 3 still on ash and ember after the 12-07 quota event? Which are already lost?
2. Which commit of `blog.py` produced the 12-02 link-prediction runs? Can the `aae993c9` file be recovered from ash?
3. Does the T1 measured update at P* differ from zero (per-coordinate z against 0), and per degree bin?
4. The loss counter reads negatives at −x. Why validate the minimized objective against the counter instead of against Gensim's mean update?
5. Is the Fig. 3 rule in `analysis/linkpred_design.md:41–44` the rule you intend to report? If the 0.005 threshold changes, was that decided before seeing `auc.json`?
6. Why do Fig. 1 and Fig. 2 use different walk-start laws on BlogCatalog, and does the 0.69 lowest-bin ratio change with degree-proportional starts?
7. Which licence covers the BlogCatalog copy you redistribute, and will the archive include the `.mat` or only the fetch script?

## Recommendation and confidence

Recommendation: major revision. The step-0 results are reproducible and well archived; the BlogCatalog, multi-network, and link-prediction results are not reproducible from the repository today, two validation results are reported against their own pre-written rules, and one link-prediction panel rests on runs the plan excludes.
Confidence: 4 of 5 (I reran the Appendix A check, the BA optimum, one training run, and every committed-input figure; I could not run the GPU solver or inspect any optimum file, because none is archived).

## Deadline triage (submission 2026-12-31)

Fits before the deadline: R3-01 (if the cluster files still exist), R3-03, R3-04, R3-05, R3-06, R3-07, R3-08, R3-09 (disclosure), R3-11 through R3-18. R3-02 fits only as "drop the BlogCatalog bars" unless the 25% rerun is queued this week (one training graph, 5 seeds, 3 splits, 2 starts). R3-10 (optimum for degree-proportional starts) and the R3-09 lock files can follow submission if the paper states the limitation.

## Action items

| ID | Severity | Location | Problem | Proposed fix | Type | Effort |
|---|---|---|---|---|---|---|
| R3-01 | blocker | `main.tex:370–373`; `.gitignore:17`; `/nobackup` on ash, ember | Optima, trained vectors, `fig2_seeds.npz`, splits, and scores behind Figs. 2(b), 2(c), 3, S2, S3 are not archived; copies only on laptops and on scratch whose quota ran out 12-07; Data availability statement false (extends #52) | Copy all inputs off `/nobackup` now; deposit with DOI; panel→file→script manifest; rewrite statement with DOI and per-dataset licence | ISSUE | >1day |
| R3-02 | blocker | Fig. 3; `fig3.py:27`; `results/linkpred_pilot/BlogCatalog-1202/` | BlogCatalog bars are the 12-02 runs PLAN §0.9 forbids citing; `blog.py` hash `aae993c9` matches no commit; `split*/defaults` symlinks dangle | Rerun BlogCatalog with the committed 25% pipeline and archive inputs, or drop the bars; update PLAN if kept | ISSUE | >1day |
| R3-03 | major | `main.tex:198–202`; `t1.json`; `t1_gradient.py:12–20` | T1 reported as pass; R2 failed (0.062 > 0.05), R1 failed at trained point (z² 1.39); "indistinguishable from noise" untested (z vs formula, cos 0.04) | Report R1/R2 failures; add test of measured update vs zero per bin; state hub drift as gap | PR | ≤1day |
| R3-04 | major | `main.tex:448–451`; `check_loss_formula.py:57–60, 98` | Appendix A validates Gensim's loss counter (negatives at −x); solver minimizes update convention; gap 1.44–1.59% in loss, 0.9% in optimal norms (> 0.5% rule) | Rewrite A.3 to say the check validates J, N; state convention gap and size; add gradient-level check | PR | ≤1day |
| R3-05 | major | `main.tex:450`; `results/sampled_target/blog/{defaults,sw}/eval.json`; `blog/murray/mc_pairs.json` | BlogCatalog loss checks fail 3-s.e. rule (3.9–4.5 s.e.) and are omitted; committed brute-force file is an invalid run (−1264 s.e.); valid `d_nosample` result not committed | Report BlogCatalog results as stated gap; delete or relabel `murray/mc_pairs.json`; commit `d_nosample` result | PR | ≤1h |
| R3-06 | major | `main.tex:24, 326–328`; `analysis/linkpred_design.md:41–44` | Pre-written rule gives "optimum better" on wiki-Vote, ca-AstroPh, BlogCatalog (18/18 split-level differences); cosine ≥ 0.005 on two graphs; paper says "barely changes" | Report rule outcomes per graph and score (`scripts/r3/linkpred_rule.py`); revise abstract and III D | PR | ≤1h |
| R3-07 | major | `supp.tex:20–31`; `bin_support.py:18–21, 40` | Fig. S1 built for superseded Fig. 1 (raw norms, published PNAS vectors, old bins, hollow < 10); last changed 12-01 | Port to `paper_figs/style.py` bins and balanced norms; add pilot networks; fix caption | PR | ≤1day |
| R3-08 | major | `main.tex:196–197`; `step1.py:37–38, 88–90` | Quoted solver checks are stage-0 setting; C3 measures opposite tails; at defaults 0.084% > 0.01% | Quote defaults; one definition, all four tails; generate Table S1 by script | PR | ≤1day |
| R3-09 | major | `main.tex:125`; `pyproject.toml`; `uv.lock`; `.venv-toy`; `scripts/overnight/launch.sh:5–6` | Lock pins no scientific package; Gensim 4.4.0 + BLAS patch undisclosed; stock wheel fails BLAS check and `train.py` refuses it; stock retrain differs ≤ 1.8e-4; torch env unpinned (2.14.1 vs 2.15); overnight runs have no manifest (extends #54) | State version, patch, and measured effect; lock files for experiment and solver envs; `--allow-stock-gensim` flag; manifest for overnight runs | ISSUE | >1day |
| R3-10 | major | `main.tex:80, 274–277`; `corpora.py:57`; `blog.py:90, 107` | Fig. 1 uses degree-proportional starts, Figs. 2–3 uniform; vocabulary from separate seed-12345 corpus; sg=1, workers=1 undisclosed; "full graphs" are LCCs; chunked training in Fig. 2(b) | State each rule in Methods; compute BlogCatalog optimum for degree-proportional starts or state the mismatch | ISSUE | >1day |
| R3-11 | minor | `main.tex:195, 300`; captions `:276–278, 310` | Starts 2/3/5 by graph vs "2"; conclusions from unaccepted AS optimum; unconverged Cora start; stopping rule absent | One stated start count; table of starts, spreads, stopping; caveat or drop AS/Cora claims | PR | ≤1h |
| R3-12 | minor | `main.tex:73, 188, 272, 292, 300, 451` | 29 555, 79%, 1.4%, "adjacent bin", "most at lowest/highest" have no script output; 7 024 is seed 0 after cut; Bitcoin 4.3% vs "within 4%" | Emit each number from a script into a JSON; fix 7 024 and "within 4%" wording; compute D at window 1 | PR | ≤1day |
| R3-13 | minor | `main.tex:268`; `raw_vs_balanced.py:58`; `fig1.py:2–15, 77–88`; `check_loss_formula.py:13`; Fig. 2(a) legend | Stale panel letters, labels, dead code, −0.024 vs −0.030, missing Qiu legend entry | Fix comments, labels, docstrings; delete `murray()`; add legend entry | PR | ≤1h |
| R3-14 | minor | `main.tex:80` | "80 steps" vs 80 tokens (79 steps) in code | Say "80 tokens" | PR | ≤1h |
| R3-15 | minor | `Makefile:7–8, 17`; `run_all.sh:42`; `results/README.md` | `make step0` draws superseded Fig. 1; `make all` needs missing Snakefile; no target for paper figures; results README stale | Add `make paper-figs` that rebuilds every figure from archived inputs; remove dead targets; rewrite results README | PR | ≤1day |
| R3-16 | minor | `scripts/step0/README.md`; `gensim_pilot.py:4`; `main.tex:372` | BlogCatalog from DeepWalk repo copy, licence unstated; pilot graphs lack fetch script and full checksum; no URLs or licences in paper | Fetch script with full SHA-256 for pilot graphs; licence and source URL per dataset in Data availability | PR | ≤1h |
| R3-17 | minor | `scripts/overnight/*.sh`, `scripts/linkpred_pilot/*.sh`, `generate_hub_animation.py:11`, `build_hub_animation_html.py:5` | Hard-coded `/nobackup` and `/Users/...` paths in scripts behind paper runs | Parameterize via env vars with repo-relative defaults | PR | ≤1h |
| R3-18 | minor | `scripts/__pycache__/*.pyc`; `notebooks/` (87); `results/sampled_target/blog/diag_report.txt` | Tracked bytecode, legacy notebooks, empty result file would ship in archive | Release manifest that includes only paper inputs; untrack `.pyc` and the empty file | PR | ≤1h |

## Check scripts and logs (scratch)

- `scripts/r3/compare_optimum_ba.py`: rebuilt vs committed `optimum_ba.json` (max difference 0.0).
- `scripts/r3/raw_vs_balanced_partial.py`: step-0 rows of `raw_vs_balanced.json` (exact); lists non-recomputable rows.
- `scripts/r3/lp_check.py`, `scripts/r3/linkpred_rule.py`: Sec. III D numbers and the pre-written rule.
- `scripts/r3/objective_conventions.py` (+ `.json`), `scripts/r3/counter_vs_update_loss.py`: loss-counter versus solver objective, and their optima.
- `scripts/r3/retrain_stock_gensim.py`, `r3/retrain_stock.log`: stock-Gensim retrain of `ba_A_s0`.
- `r3/loss_check_stage0.log`, `r3/loss_check_defaults60.log`: Appendix A reruns.
- `r3/regen_fig1-1.png`, `r3/fig3_compare.png`: regenerated versus committed figures.
