# Empirical correctness, causal support, and research potential

Audit of manuscript `paper/current/main.tex` at the coordinator-specified HEAD `76ccb5b`, the five assigned experiment scripts, their committed summaries, all 23,685 prospective outcome/prediction records, and all three main figures. No embedding experiment was retrained and no production source or frozen artifact was modified. This audit includes deterministic reconstruction of eight full walk corpora, all 80 controlled calibration allocations, nine prospective feature conditions, and bounded gradient/gauge checks. [Audit code](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.py>), [numeric checks](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_numeric_checks.py>), [provenance checks](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_provenance.py>).

## 1. Are the experimental implementations and figure descriptions correct?

### Takeaway

Two verified implementation defects materially weaken the experimental interpretation: context mixing does not preserve the realized marginal, and random-walk token counts undercount repeated visits. All three figure captions also misidentify the units used for standard errors. These findings do not erase the observed norm curves; they change what those curves establish. [Checks and raw diagnostic values](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

### Cited Findings

**E1 — Major: deterministic rounding destroys the intended marginal-preserving intervention.** The population identity `c T(lambda)=q` is correct. The implementation first constructs that probability matrix and then independently rounds each row to its integer center budget with largest remainders. That operation does not preserve column totals. The training noise distribution is then recomputed from these altered column totals. [Allocation implementation](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:198>), [rounding algorithm](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_exact_center_exposure.py:113>).

- At equal exposure (`beta=0`, 240 pairs per center), seed 0, the realized marginal differs from its intended value by total variation 0.201 at lambda=1/3, 0.310 at lambda=2/3, and 0.371 at lambda=1. Full mixing removes **390 of 600 context nodes** from the positive-context and negative-sampling support. Across five seeds, the full-mixing marginal TV is 0.368–0.377 and 387–390 nodes disappear. This is substantial mass movement, not harmless rounding. [Allocation results](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).
- The original stored maximum component error, 0.003243055555555556, obscures the scale of the error when typical probabilities are around 1/600. The reconstruction reproduces this maximum and the stored maximum row error **exactly**, tying the diagnosis to the original experiment. [Original summary](</Users/fjb5wj/Documents/alt_means_sans_k/results/turnover_surface/summary.json>), [comparison](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_provenance.json>).
- At `beta=1, lambda=1`, seed 0, intended KL is zero for every node, but empirical mean KL is 0.361852 and its maximum is 1.250174 because different row budgets produce different rounded distributions. Thus full mixing does **not** remove all empirical specificity outside the equal-exposure condition. [Allocation results](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).
- The code stores both intended and empirical KL, but the response-surface model and Fig. 1B use **intended** KL. They therefore describe a different context distribution from the one trained. [Stored fields](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:1134>), [model covariates](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:309>), [figure](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:967>).
- What survives: at equal exposure and full mixing all rounded rows are identical, so empirical KL really is zero and the reported flat norm curve is a valid independence endpoint. However, the comparison also changes the negative marginal radically; it does not isolate specificity while holding that marginal fixed. [Allocation code](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:215>), [reported curve](</Users/fjb5wj/Documents/alt_means_sans_k/results/turnover_surface/summary.json>).

**Repair:** keep negative noise fixed throughout the factorial experiment; use an expected-loss trainer for exact probability interventions, or jointly round/allocate a contingency table with prescribed row and column totals and document approximation error in total variation and KL. Plot and fit the actual training-distribution KL. Use a sufficiently large budget if preserving full support is required. Merely increasing the number of graph seeds will not repair this deterministic bias.

**E2 — Major: walk token counts are counts of walk incidence, not token occurrence.** `counts[walk] += 1` uses buffered NumPy advanced indexing. Repeated indices in one walk are incremented once. Calling the original function on the deterministic walk `[0,1,0,1,0]` returns `[1,1]`, whereas actual token counts are `[3,2]`. [Bug](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_norm_frequency.py:164>), [minimal reproduction](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

| Reconstructed corpus | True token count | Returned count | Total undercount |
|---|---:|---:|---:|
| Configuration seed 0 | 900,000 | 802,813 | 10.799% |
| Direct BA seed 101 | 900,000 | 805,170 | 10.537% |
| Clustered seed 201 | 900,000 | 800,067 | 11.104% |
| NetScience seed 301 | 568,500 | 471,919 | 16.989% |

All five configuration seeds undercount by 10.74–10.88%. For NetScience seed 301 the largest absolute retention-probability error is 0.144056 at the strongest threshold. The error is not a common scaling that cancels under normalization: visit repetition depends on node and local structure. [Full count diagnostics](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

The downstream scope matters:

1. **Literal Gensim training at fixed epochs remains valid.** It receives the unmodified walks and independently counts every token. The erroneous `counts` are used for diagnostics, expected retained-token budgets, and the earlier gauge illustration, not supplied to Gensim as vocabulary counts. [Training wrapper](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_norm_frequency.py:227>), [Gensim 4.4.0 source, vocabulary scan](https://github.com/piskvorky/gensim/blob/4.4.0/gensim/models/word2vec.py#L504).
2. **Fig. 2A and the quoted retained-token budgets are incorrect.** Mean five-epoch expected retained counts across five graph seeds at thresholds 0.0003/0.001/0.003 are reported as 2,317,913/3,466,170/3,897,394; corrected values are 2,599,576/3,883,724/4,367,626. Original buggy totals reproduce to floating-point precision. [Budget computation](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_gensim_threshold_sweep.py:306>), [reconstruction](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_provenance.json>).
3. **The corrected rounded epoch schedule remains 8/6/5 for all five configuration seeds.** Therefore the recorded budget-matched embedding runs themselves need not change because of this bug. Approximate token-budget matching still is not exact positive-pair-budget matching, as the manuscript already acknowledges. [Recomputed schedules](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).
4. **Prospective external thinning is directly affected.** It applies retention probabilities computed from the erroneous counts. The resulting training task therefore differs from standard Gensim frequency-based retention. Reconstruction of the first seed of each target family at all three thresholds exactly reproduces frozen degrees, pairs, retained tokens, and KL, establishing that the defect affects the actual stored dataset. [External thinning](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/prospective_norm_turnover.py:272>), [nine exact feature matches](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_provenance.json>).

**Repair:** use `np.add.at(counts, walk, 1)` or add `np.bincount(walk, minlength=n)` and assert that total counts equal the total walk lengths. Preserve the old outcomes as a version of a different retention protocol. Corrected prospective claims need a new explicit freeze and appropriately unseen evaluation; relabeling a retrospective rerun as the original prospective test would be incorrect.

**E3 — Confirmed reporting error: uncertainty bars are not standard errors across graph seeds.** Fig. 1A–D and Fig. 2A–C use the shared function `std(values_in_bin)/sqrt(number_of_nodes_in_bin)` after pooling graph seeds. Fig. 3A–C independently uses that same formula. Fig. 1E–F and Fig. 2D have no error bars. No plotted routine computes five seed-level bin means and their SE. All three captions say the errors are over five graph/walk/optimizer seeds. [Shared estimator](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_exact_center_exposure.py:285>), [Fig. 1 callers](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:937>), [Fig. 2 callers](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_gensim_threshold_sweep.py:190>), [Fig. 3 estimator and caller](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/prospective_norm_turnover.py:424>).

Recomputing prospective errors from five replicate means shows ratios of replicate SE to plotted node SE ranging from 0.13 to 1.90. Thus it is incorrect to say the present error bars are uniformly too small; they measure the wrong variation, and the direction varies. For NetScience, nodes are repeated across runs on the same observed graph and do not supply independent graph replicates. [Per-bin means, counts, and both SEs](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

**Repair:** choose common degree bins, show each graph's mean curve, aggregate at the graph-seed level, and distinguish NetScience optimization/walk uncertainty from between-network variation. Assess peak uncertainty at the replicate level, especially for flat curves.

**E4 — Correct implementations worth preserving.** A numerical finite-difference check of the original mini-batch SGNS trainer across three update steps, including repeated center/context indices and negative collisions, matches center and context vectors to 2.8e-12. The balanced norm matches a direct full-score SVD and is invariant under a nonorthogonal factor gauge change to 1.8e-15. Exact center allocations preserve their total budget. [Numeric test and results](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_numeric_checks.py>), [results](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_numeric_checks.json>).

The mini-batch trainer is a valid stochastic gradient method for its stated loss; it is not identical to Gensim. Gensim skips negative draws that coincide with the positive target and uses its own online update ordering/sigmoid approximation, while the controlled trainer includes collisions and accumulates a simultaneous batch gradient. These are legitimate implementation differences, not evidence that either trainer is broken. [Controlled trainer](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_exact_center_exposure.py:209>), [Gensim negative routine](https://github.com/piskvorky/gensim/blob/4.4.0/gensim/models/word2vec_inner.pyx#L190).

### Inferences

The main controlled experiment needs repair before it can establish clean separation of exposure and context specificity. The failure of its scalar quadratic response cannot be taken as a clean test of empirical KL sufficiency because its fitted KL covariate differs from the empirical training KL. These are conclusions from the implementation and deterministic reconstructions, not from retraining corrected models.

### Gaps

The controlled, exact-exposure, and literal-Gensim directories contain summaries and figures but no `node_results.csv`; their raw norm observations cannot be independently recomputed or their per-seed curves checked without retraining. The two predicted CSVs for the controlled interpolation are also absent. The `.gitignore` excludes all CSV files. Consequently, the manuscript's statement that all generated data needed for the figures accompany the repository is not currently met. [Data-availability paragraph](</Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:972>), [ignore rules](</Users/fjb5wj/Documents/alt_means_sans_k/.gitignore:1>).

## 2. Does the predictive result survive direct checking?

### Takeaway

Yes, as a prediction result for the actual externally thinned training procedure: the frozen records and all headline numerical metrics are internally consistent. A diagnostic post-hoc ablation also shows a substantial predictive gain from combining exposure and KL. However, absolute norm calibration fails on NetScience, and the evidence is narrower than a universal or causal two-variable law. [Raw rows](</Users/fjb5wj/Documents/alt_means_sans_k/results/prospective_validation/outcomes.jsonl>), [recomputation](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

### Cited Findings

**P1 — Confirmed:** all four recorded freeze hashes match the protocol, human protocol, calibration rows, and frozen predictions. All 23,685 outcome keys are unique, match all 23,685 prediction keys, and every frozen field is unchanged in outcomes. The outcome-file hash matches its stored summary. Refitting the prescribed two-feature ExtraTrees model on the calibration rows reproduces every frozen prediction exactly in the audit environment. [Freeze manifest](</Users/fjb5wj/Documents/alt_means_sans_k/results/prospective_validation/freeze_manifest.json>), [hash and row checks](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

The recomputed primary metrics are pooled Spearman **0.880554785**, median absolute peak-bin error **0**, and **8/9** peaks within one bin. All three families have nondecreasing observed pooled peak degrees. The declared four criteria therefore pass on the recorded outputs. [Evaluation summary](</Users/fjb5wj/Documents/alt_means_sans_k/results/prospective_validation/summary.json>), [independent recomputation](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

**P2 — Per-condition evidence, including failures:** metrics below use every raw row within the specified family/threshold. Peak degrees are geometric degree-bin means, not necessarily observed integer degrees. [Full per-bin records and counts](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

| Family | Threshold | Node rows | Predicted peak degree | Actual peak degree | Rank rho | R² for norm level |
|---|---:|---:|---:|---:|---:|---:|
| BA | 0.0003 | 3,000 | 5.00 | 3.29 | .810 | .614 |
| BA | 0.001 | 3,000 | 6.77 | 6.77 | .935 | .793 |
| BA | 0.003 | 3,000 | 6.77 | 6.77 | .916 | .790 |
| Clustered | 0.0003 | 3,000 | 4.00 | 4.00 | .776 | .433 |
| Clustered | 0.001 | 3,000 | 6.34 | 6.34 | .903 | .771 |
| Clustered | 0.003 | 3,000 | 6.34 | 13.41 | .885 | .752 |
| NetScience | 0.0003 | 1,895 | 1.66 | 4.00 | .842 | −.998 |
| NetScience | 0.001 | 1,895 | 4.00 | 4.00 | .810 | −1.353 |
| NetScience | 0.003 | 1,895 | 6.34 | 5.00 | .506 | −.453 |

For NetScience, negative R² means the frozen predictor is worse in squared error than predicting the mean of that test condition; the latter is a diagnostic yardstick, not an available prospective predictor. Mean predicted vs observed norms are 4.199 vs 3.823, 4.683 vs 4.177, and 4.954 vs 4.580. The manuscript acknowledges overprediction, but the consistently negative R² makes the magnitude and limitation clearer. The pooled rho is not wholly a pooling artifact: eight of nine condition rhos exceed .775. [Raw condition comparisons](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

**P3 — Diagnostic ablation, explicitly post hoc:** I used the original calibration outcomes only, kept 400 trees, minimum leaf size 40, random seed 20260813, and `n_jobs=1`, and used all available features at each split (`max_features=1` for one-feature models, 2 for the original model). No hyperparameter search was performed. Existing target outcomes were already available during this audit, so these are retrospective checks, not new prospective evidence. [Audit implementation](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.py>), [source/data hashes](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_provenance.json>).

| Inputs | Pooled target rho | Median peak-bin error | Peaks within one bin |
|---|---:|---:|---:|
| Log pair exposure only | .591 | 1 | 5/9 |
| KL only | .670 | 2 | 2/9 |
| Log degree only | .178 | 1 | 5/9 |
| Log pair exposure + KL | .881 | 0 | 8/9 |

This directly supports an incremental predictive contribution from the pair of features in the recorded data. It does not prove causal sufficiency or make these three baselines exhaustive. The combined model is not best in every condition: KL alone slightly improves rank correlation at the strongest threshold for all three families, and exposure alone slightly improves the weakest-threshold NetScience rho (.530 vs .506). [Detailed ablation results](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

**P4 — Sound separation, incomplete freeze coverage.** Leave-one-seed-out calibration groups all thresholds from a given graph seed together, avoiding leakage from other threshold versions of the same graph. Target embeddings are not used to fit the predictor; target graph/corpus features are available before training, which is appropriate for this prediction task. However, the hash manifest does not hash code or environment, and the evaluator uses current Config/constants rather than loading/checking the frozen protocol's training settings. It validates pair counts and KL but would not detect changing embedding dimension, epoch count, learning rate, or optimizer settings. Hash equality establishes current consistency; a local timestamp and `target_outcomes_present_at_freeze: false` are not external proof of chronology. No evidence of actual chronological violation was found. [Cross-validation](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/prospective_norm_turnover.py:395>), [manifest construction](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/prospective_norm_turnover.py:655>), [evaluation](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/prospective_norm_turnover.py:883>).

**P5 — Coarse peak criterion:** requesting six degree-quantile bins produces only 4 effective bins for BA, 5 for clustered graphs, and 6 for NetScience because tied boundaries are deduplicated and empty bins omitted. For BA, the lowest bin contains 1,775 of the 3,000 rows. An error of one bin is therefore a broad tolerance, and the clustered weakest-threshold miss from 6.34 to 13.41 still counts as a one-bin success. Per-replicate peak bins differ for some conditions: BA strongest `[0,2,0,0,0]`, clustered weakest `[4,4,4,3,4]`, NetScience weakest `[3,3,4,4,3]` using shared bins. Peak uncertainty is unreported. [Binning and peak definition](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/prospective_norm_turnover.py:424>), [raw per-replicate reconstruction](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

### Inferences

A worthwhile result survives: two measurable properties of an untrained corpus predict a substantial part of learned norm ordering across these graph families. Strong absolute calibration is limited to the synthetic targets. The stronger claim of a universal function of exposure and scalar KL is not supported, and the manuscript appropriately disavows that claim. The two-feature ablation increases confidence that this is more than merely predicting a threshold-specific overall norm, while the failed NetScience calibration identifies a real next question.

### Gaps

The manuscript has no fresh-target ablation protocol, uncertainty interval on peak location, or multiple independent empirical networks. Its dependencies are ranges in PEP 723 headers, while the project `pyproject.toml` has no runtime dependencies and `uv.lock` does not lock the experiment stack. Audit runtime was Python 3.12.12, NumPy 2.4.1, SciPy 1.17.1, NetworkX 3.6.1, sklearn 1.8.0, Matplotlib 3.10.8; this is recorded, not asserted to be the historical environment. The project scripts request Python>=3.13, but the inspected functions used here also executed in the audit's Python3.12 environment. [Project environment](</Users/fjb5wj/Documents/alt_means_sans_k/pyproject.toml>), [runtime and hashes](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_provenance.json>).

## 3. What causal and research threads are defensible and worth pursuing?

### Takeaway

The highest-value path is a clean finite-graph, finite-capacity, finite-training study with explicit noise distributions and a precisely defined norm observable. Existing experiments contain useful exposure effects and predictive transfer, but do not yet disentangle all these levels. [Manuscript mechanism and experiments](</Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:752>).

### Cited Findings

**C1 — Exposure intervention also changes the noise law.** In the main factorial experiment `q=cT`; changing beta changes `c`, hence `q`. Even before rounding, the unrestricted population score `log(T_ij/(k q_j))` consequently changes across exposure conditions. Thus this is an intervention on exposure allocation *and* the comparison distribution. [Definition](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:199>).

**A cleaner existing result should be preserved:** `simulate_exact_center_exposure.py` holds negative sampling fixed at stationary pi while changing center exposure. Its stored summary reports highest-bin raw norms 5.489 proportional vs 3.474 equal exposure, with paired difference +2.015. The equal-exposure curve there is weakly unimodal (peak degree6, rho −.182), rather than the strong monotone decrease (rho −.758) highlighted in the current main experiment. These are reported results only: raw rows are missing, and the earlier experiment has different dimensions/epochs/budget, so their differences cannot be attributed solely to q. [Fixed-noise call](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_exact_center_exposure.py:592>), [earlier summary](</Users/fjb5wj/Documents/alt_means_sans_k/results/exact_center_exposure/summary.json>).

**C2 — Prospective KL is relative to the positive-pair marginal, but the negative law is the retained-token marginal.** Gensim builds its negative table from token counts. Boundary positions of short retained walks contribute fewer pairs than interior tokens, so token and pair marginals differ. From the actual stored raw counts, their total variation ranges from .004 to .050; the largest mismatch is NetScience at the strongest subsampling threshold. This is additional to the familiar issue that external thinning changes the token distribution before Gensim builds its vocabulary. [Pair statistics](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/prospective_norm_turnover.py:230>), [training](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/prospective_norm_turnover.py:294>), [Gensim noise construction](https://github.com/piskvorky/gensim/blob/4.4.0/gensim/models/word2vec.py#L758), [raw-count comparison](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_checks.json>).

A noise-relative information quantity such as `D_KL(T_i || nu)` or the discrepancy between token and pair marginals may explain transfer failures better than `D_KL(T_i || q_pair)` alone. This is a proposed test, not an established explanation.

**C3 — Population proxy, realized graph, and optimizer are not interchangeable.** The theoretical cancellation concerns the population probability matrix. Experiments train on a realized sparse graph with neighbor-specific support and on finite-rank factors. They do not compare graph-ensemble mean operators with realized-graph operators, nor do they vary training time to convergence, capacity, or fixed-target weighting. [Graph KL formula and finite-training narrative](</Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:752>), [fixed experimental settings](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:77>).

Even if q and each conditional row are fixed, center exposure c weights row losses in a shared finite-rank model. Cancellation of c in an unconstrained score optimum does not imply that a rank-constrained optimum is invariant to c. And realized-graph specificity can survive infinite walk sampling; it is not merely noise from too few sampled pairs. These are mathematical scope inferences, not demonstrated mechanisms for the observed curves. They motivate separating structural sampling, representational capacity, and optimization time.

**C4 — Gauge control is a valuable thread.** The balanced norm routine is correct, and recorded raw/balanced outcomes have the same qualitative classifications in all nine prospective conditions; NetScience's weakest-threshold peak moves by one bin under balancing. However, balancing removes factorization indeterminacy for a fixed score matrix; it does not remove optimizer effects on the score matrix or identify the centered/transformed norm from information geometry with the ordinary raw norm. [Balanced routine](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_exact_center_exposure.py:194>), [raw and balanced summaries](</Users/fjb5wj/Documents/alt_means_sans_k/results/prospective_validation/summary.json>), [gauge numerical verification](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm turnover correctness and potential/empirical_numeric_checks.json>).

### Inferences

Recommended order of work:

1. **Repair the scientific instrument before broadening claims.** Correct counting, specify and hold noise fixed when isolating exposure, preserve marginals in the realized specificity intervention, archive original outputs, and save all per-node/per-seed records. This is required corrective work.
2. **Separate transient dynamics from finite-capacity loss weighting.** On a small graph with exactly specified pair probabilities, compare training trajectories and convergence across exposure schedules while tracking both raw and balanced norms, scores, and loss. Cross capacity with exposure, and explicitly distinguish the expected graph from a sampled graph. A result predicting when a turnover appears or disappears would provide a sharper mechanism than current post-hoc two-force language.
3. **Keep the two-feature predictor as a promising diagnostic.** Freeze the baseline comparisons and training settings before genuinely new graphs; report condition-specific norm error as well as rank and coarse peak metrics. The post-hoc ablation already suggests substantive predictive value worth testing cleanly.
4. **Use transfer failure as an experiment.** NetScience's high rank correlation but poor absolute calibration is a concrete failure to investigate, including noise-relative information, graph support/degree correlations, and capacity. Do not simply rescale using target outcomes and then claim prospective quantitative accuracy.
5. **Broaden context/window/optimizer only after the above.** Present experiments use one-step contexts, 24 or64 dimensions, a narrow family of BA-derived degree distributions, and one empirical graph. Adding many datasets without a corrected causal intervention would increase volume more than understanding.

### Gaps

No current experiment establishes that exposure must eventually stop growing, and none is needed for the proposed qualitative competition. Conversely, a chain-rule decomposition for an assumed `F(log exposure, KL)` is descriptive unless that F and its partial derivatives are independently justified. The empirical work demonstrates curves and predictive associations for specified training procedures; a necessary, universal mechanism remains open. [Chain-rule discussion](</Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:792>).

Reproduction commands for this audit, from the repository root:

```sh
MPLCONFIGDIR=/tmp/empirical-audit-mpl python3 'research_notes/Norm turnover correctness and potential/empirical_checks.py'
MPLCONFIGDIR=/tmp/empirical-audit-mpl python3 'research_notes/Norm turnover correctness and potential/empirical_numeric_checks.py'
MPLCONFIGDIR=/tmp/empirical-audit-mpl python3 'research_notes/Norm turnover correctness and potential/empirical_provenance.py'
```

These write only `empirical_*.json` next to the scripts. The provenance file records hashes of the manuscript, experiment source, original prospective records, and audit scripts. Output reports include full per-condition and per-bin arrays, raw sample counts, both uncertainty estimators, seed-level peaks, allocation errors, token-count discrepancies, and every diagnostic ablation result.
