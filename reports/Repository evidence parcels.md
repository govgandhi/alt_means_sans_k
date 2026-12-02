# What the repository can actually support

This catalog separates **35 work parcels** from the question of which paper to write. Each parcel distinguishes its usable claims from unfinished or invalid components, shows its evidence, and identifies the missing step before a stronger claim would be justified. It includes successful results, counterexamples, failed predictions, unfinished methods, and results worth recovering from old notebooks. It does not select an overarching thesis or assess literature novelty anew.

The audit covered **all 87 tracked project notebooks and their 1,178 cells**, saved outputs, the relevant local implementations and figures, and **16 modern result families**. Vendor dependencies and duplicate worktree copies are excluded from that notebook count. The current manuscript evidence comes from the combined checkout `tmp/issue29-balance`; legacy evidence comes from the original notebooks. Notebook cell numbers in the source notes are zero-based. Copies and reused output are not counted as replications. This is not a claim to have recovered every external checkpoint or inspected every historical Git revision. Detailed provenance and the complete file-by-file dispositions are linked at the end.

**Evidence status matters.** “Exact” means a mathematical statement with its stated assumptions, checked by derivation and bounded checks where applicable. “Replayed” means the original computation was run again; “reaggregated” means the saved node-level outputs were independently recalculated, without retraining every model. “Recorded” means an actual notebook result whose source was inspected, but whose original inputs or execution state are missing. “Blocked” means an identified problem prevents the scientific inference. Infrastructure and unfinished pilots remain work products, but are not findings. None of these labels establishes novelty.

## Full parcel index

| ID | Specific contribution | What it can be used for | Status |
|---|---|---|---|
| P01 | The same population network has different radial laws under different operators | Specify what a representation preserves or removes | Exact, conditional on model |
| P02 | Walk kernels have a precise spectral bridge before the logarithm | Connect network diffusion to spectral representations | Exact |
| P03 | Explicit row-error assumptions transfer population geometry to sample geometry | State sufficient conditions for reliable radii/directions | Conditional bounds; spectral specialization |
| P04 | Balanced norms remove coordinate ambiguity; native norms only approximately agree | Define and audit the geometric observable | Exact + reaggregated |
| P05 | Realized-graph SGNS targets differ from the population proxy | Explain the change of target before optimization | Exact + checked graph calculations |
| P06 | Context KL changes with windows but does not generally order norms | Bound what “specificity explains radius” can mean | Checked computations + exact counterexamples |
| P07 | One objective permits incompatible near-optimal balanced norm shapes | Establish an objective-level identification limit | Exact construction, independently checked |
| P08 | Filtering slows exposure growth without reversing it | Constrain explanations based on token frequency | Exact retention law |
| P09 | Exact center allocation changes the norm curve at fixed noise | Isolate a substantial exposure intervention | All 20 original fits replayed |
| P10 | Exposure/context grid spans curve shapes; its simple response model fails | Demonstrate possibilities and reject one predictive approximation | All 95 fits replayed; exploratory repair |
| P11 | Fixing negative noise preserves most tested peaks, with exceptions | Test whether sampler changes are necessary | Corrected paired comparisons |
| P12 | A peak survives with subsampling switched off | Reject subsampling as a necessary cause | Corrected, reaggregated |
| P13 | Training schedule and prior history change the finite-trained curve | Establish a dynamical contribution to geometry | Controlled trajectories and forks |
| P14 | Widening contexts from five to ten weakens the norm decline | Connect a controlled target intervention to learned geometry | Reaggregated, bounded stability |
| P15 | Tiny objective gaps coexist with balanced-norm drift | Separate loss fit from settled geometry | Checked diagnostic |
| P16 | Exposure/KL transfers ranking better than a simpler comparator, but not every peak | Specify the actual predictive value added | Corrected transfer + reproduced baselines |
| P17 | Corrected runtime and archived controls define which results are admissible | Make modern evidence traceable; avoid reviving invalid endpoints | Infrastructure + explicit historical exclusions |
| P18 | Alt-Means implements a thresholded pair objective with practical resolution controls | Connect an algorithm to interpretable choices | Source-checked mechanism + recorded sweeps |
| P19 | Legacy recovery succeeds in some regimes and loses in others | Delimit method utility | Recorded paired outcomes |
| P20 | K-means can split almost-aligned planted communities | Diagnose partition errors without assuming their cause | Recorded case study |
| P21 | Normalization changes recovery, with a reversal at high mixing | Show that norm treatment matters to this decoder | 200 recorded paired comparisons |
| P22 | Metric choice changes neighbors; unit normalization creates an exact equivalence | Design and interpret radial/angular controls | Exact identity + reproduced toy |
| P23 | Pair-score and pseudo-label diagnostics expose what a clusterer starts with | Test an algorithmic premise before judging its partition | Diagnostic asset + recorded purity |
| P24 | Several metric-comparison claims fail because the optimizers are inconsistent | Prevent invalid conclusions; identify repairable comparisons | Source audit; scientific inference blocked |
| P25 | Older hyperparameter maps supply leads, not controlled norm results | Recover robustness experiments if needed | Surviving plots; missing raw tables |
| P26 | Image, text and multiplex applications remain distinct pilots | Identify concrete extensions without inflating evidence | Unfinished or blocked |
| P27 | Custom trainers and legacy tooling expose intervention points | Reuse implementation work with a clear validation boundary | Infrastructure; exact score restrictions |
| P28 | Effective-rank results contradict the proposed “cosine is lowest-dimensional” explanation | Constrain a complexity-based mechanism | Recorded spectra; bounded formula replay |
| P29 | Both angles and norms can contain community-pair signal | Distinguish information removal from training constraints | Recorded LFR aggregates |
| P30 | Structural fixtures separate degree, role and community questions | Supply targeted tests and limited observations | Recorded examples; generator caveats |
| P31 | Strong label decodability can coexist with failed unsupervised partitioning | Separate information present from decoder success | Recorded ablation/checkpoint results |
| P32 | Score-normalizer/rewiring ideas are not yet a completed mechanism test | Preserve useful diagnostics and exact missing steps | Partial observations; blocked analyses |
| P33 | Angular synchronization works for signed phases; embedding-to-circle transfer is unfinished | Separate a valid reconstruction method from a proposed bridge | Exact demonstration + recorded comparisons |
| P34 | Strong subspace alignment can coexist with different radial trends | Motivate separating community space from norm geometry | Recorded, independently valid calculation |
| P35 | One degree-normalization perturbation is radial to first order | Start a sharper radial/angular error decomposition | Exact term; incomplete full expansion |

## Population operators, geometry and identification

### P01 — The same population network produces different radial laws

**Claim.** Under the diagonal-inclusive degree-corrected stochastic block model (DCSBM) proxy, “degree in radius, community in direction” has a different mathematical meaning for different representations. With propensity \(\theta_i\), block mass \(s_a\), and expected degree \(\delta_i=\theta_i\kappa_a\), the complete normalized-adjacency eigenspace satisfies

\[
\|u_i\|^2=\frac{\theta_i}{s_a}=\frac{\delta_i}{s_a\kappa_a}.
\]

Raw adjacency and minimal exact factors of stationary walk-pair probabilities instead have rows \(u_i=\theta_i c_a\): their radii grow linearly with expected degree within a block. In each representation, nonzero normalized rows are block-specific.

**The SGNS contrast is equally concrete.** For ordered population SGNS with negative proposal \(q_j\propto\delta_j^\alpha\), the finite free-score target is \(H_{ab}+(1-\alpha)\log\theta_j\). Its minimal exact center factors are block-constant for every \(\alpha\); context factors are affine in log propensity. At \(\alpha=1\), both sides are block-constant. Thus a network's degree heterogeneity need not appear in the ideal center norms. [Proofs and conditions](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/paper/current/main.tex>); [T01–T02 evidence](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_current.md>).

**Checked / use.** Exact block/node fixtures agree to residuals below \(5.69\times10^{-14}\). This parcel is a representation dictionary: it lets an argument say which operator carries which information, before invoking training. It connects to P05 when moving from the ensemble proxy to an actual graph and P03 when moving from population rows to estimated rows.

**Boundary.** Complete nonzero eigenspaces, minimal exact factors, positive relevant probabilities and the specified noise convention matter. Dropping dimensions or the trivial eigenvector changes directional assertions; removing loops changes the exact proxy. Ordered center/context statements do not transfer unchanged to combined symmetric scores. These results do not prove trained SGNS convergence or clustering superiority. Existing spectral theory, shifted-PMI identities and prior unigram cancellation must retain their attribution.

### P02 — A precise spectral bridge exists before the logarithm

**Claim and evidence.** For symmetric adjacency \(A\) with positive degrees, let \(T=D^{-1}A\), \(S=D^{-1/2}AD^{-1/2}\), and \(C=(\sum_{r=1}^{w}T^r)D^{-1}\). Then

\[
D^{1/2}CD^{1/2}=\sum_{r=1}^{w}S^r.
\]

The rescaled pre-log walk kernel shares an eigenbasis with normalized adjacency, with a window-dependent eigenvalue filter. This identity was numerically reproduced on a fixed graph. A related linearized representation \(R=D^{-1/2}\Gamma\Phi\Gamma^\top D^{-1/2}\) gives a generalized eigenproblem \(DRU=U\Phi\) for \(U=D^{1/2}\Gamma\), not generally an ordinary eigendecomposition of \(R\). [G12 derivation and sources](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_geometry.md>); [T10 qualification](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_current.md>).

**Use and connections.** This supplies the legitimate operator-level starting point for linking walk embeddings to spectral community structure. P01 provides the population radial geometry; P34 contains a separate numerical lead about learned subspaces.

**Boundary.** Congruence is not similarity. Elementwise logs, empirical contexts, negative sampling, truncation and optimization remain additional steps. Eigenvalue filtering can reorder modes, so shared eigenvectors do not automatically give identical leading subspaces. Full PSD factorizations can agree up to rotation even when their displayed formulas differ; truncation on heterogeneous degrees can break that agreement. No learned-norm law or unknown-community-count estimator follows.

### P03 — There are explicit transfer bounds, but not a general trained-SGNS guarantee

**Claim.** If aligned sample rows have error at most \(\varepsilon_i\) around population rows of radius \(\rho_i>\varepsilon_i\), radius error is at most \(\varepsilon_i\), direction error at most \(2\varepsilon_i/\rho_i\), and pairwise cosine error is bounded by the sum of the directional errors. If the population directions are separated enough relative to those errors, nearest-direction classification succeeds.

**A more specific completed bridge.** The issue-28 work translates the propensity convention into that used by an existing spectral consistency theorem. With relative row error \(\zeta<1\), relative radius error is at most \(\zeta\), squared-radius error at most \(2\zeta+\zeta^2\), and direction error at most \(2\zeta\). Within-community squared-radius ratios approximate expected-degree ratios between factors \(((1-\zeta)/(1+\zeta))^2\) and its reciprocal. The specialization requires fixed community count, controlled block sizes/propensities, a nonvanishing relevant eigengap, and minimum proxy degree growing faster than \(\log n\). [Issue-28 findings and checks](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/issue28_spectral_transfer/findings.md>).

**What has actually been checked.** The deterministic implications and parameter translation were checked; this audit did not independently re-prove the cited concentration theorem. An exact ten-node example also has zero angular error but nonzero radial error, refuting a universal claim that lower degree must worsen angular recovery. The full-support score-loss certificate evaluated for modern window-ten fits is numerically uninformative: permitted radius errors are 127.5–226.4 against target RMS about 2.83–2.84. [T07/G14 detail](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_current.md>).

**Use / gap.** P01 plus an estimator-specific useful error bound can become a positive interpretability result. That bound is still missing for trained low-rank SGNS. The existing certificate's weakness is not evidence that the fits are unstable. P35 supplies a narrower developable error mechanism.

### P04 — Balanced norms define a score-based observable; native training only approximately matches it

**Claim.** Invertible transformations of factors \(U,V\) preserve \(M=UV^\top\) while changing their norms and angles. Canonical balanced center radii instead satisfy \(r_i^2=[\sqrt{MM^\top}]_{ii}\), removing this coordinate ambiguity. Equal-rate Euclidean gradient flow on a score-only loss conserves \(U^\top U-V^\top V\); exact balance implies the canonical Gram matrix, including for rank-deficient factors.

**Empirical content.** Across 20 corrected five-epoch native Gensim controls, raw-versus-balanced norm-vector discrepancies are **0.55–1.15%**, but individual relative discrepancies reach **12.45%**. Relative Gram imbalance is **7.86–16.3%**. The audit recalculated all saved norm discrepancy vectors; the original factor replay checked graph, walk, initialization and final-factor hashes. [Derivation and diagnostic definitions](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/analysis/factor_balance.md>); [full results](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/results/factor_balance/summary.json>).

**Use / connections.** Use balanced norms for P07/P14/P15 when the claim should concern scores rather than an arbitrary factor gauge. The measured agreement supports broad raw/balanced agreement in these particular controls.

**Boundary.** Flow conservation preserves existing imbalance; it does not attract arbitrary initialization to zero imbalance. Simultaneous finite updates add an order-\(\eta^2\) term, and Gensim is sequential. Aggregate agreement is not a per-node bound, convergence, or structural validity. It does not automatically validate historical sweeps or later schedules. The flow identity is attributed prior theory, not a new project theorem.

### P05 — Realized-graph targets already contain degree effects before training

**Claim.** For a simple graph, one-step contexts and stationary collision-allowing noise give edge score optima \(\log[\operatorname{vol}(G)/(k d_i d_j)]\), while nonedges have optimum \(-\infty\). Row context KL is \(\log[\operatorname{vol}(G)/d_i]-\operatorname{mean}_{j\sim i}\log d_j\). These differ from the block-constant population target; one-block population KL is zero.

**Two necessary qualifications are derived.** At fixed contexts \(P\) and noise \(q\), center exposure cancels from the unrestricted optimum \(\log[P_{ij}/(kq_j)]\), but still weights a constrained low-rank fit. Recomputing \(q\) from the positives changes the target as exposure changes. Gensim's skipped collisions instead yield ideal negative weights \(kc_iq_j(1-P_{ij})\); the corresponding score is \(\log[P_{ij}/(kq_j(1-P_{ij}))]\). Degree-one positive pairs can then have a positive infinite optimum.

**Evidence / use.** Direct matrix and weight checks reconstruct the historically labelled “population” KL slope as **−0.9941285280913252**: it was a statistic of five realized configuration graphs. This parcel connects P01's ensemble statement to actual targets and keeps custom SGNS and Gensim comparisons honest. [Audit and exact examples](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/analysis/issue20_realized_graph_audit.md>).

**Boundary.** The near −1 slope is not universal; a star can have constant KL despite unequal degrees. These graphs are not independent-edge DCSBM draws. Gensim's actual sigmoid approximation/cutoff adds a further implementation distinction. Nothing here alone orders norms; P06 supplies the counterexample.

### P06 — KL is a controlled context statistic, not a general norm law

**Positive result.** Holding uniform exposure and stationary noise fixed, exact averaging windows 1, 2, 5 and 10 reduce mean KL and weaken its negative degree slope on each of five 600-node graphs. Seed-zero slopes are **−1.001848, −0.911038, −0.507271, −0.236647**; mean KL is **4.550455, 3.032963, 1.347689, 0.555008**. No embedding training is involved.

**The counterexamples are part of the parcel.** Uniform window-average KL is not generally monotone: a two-node edge gives \(\log2,0,0.056633\) at windows 1, 2, 3, and a connected aperiodic graph also violates monotonicity. Adding an edge can increase a node's KL. More decisively, a reversible two-state chain gives KLs **(0.114740, 0.000739)** but balanced center norms **(1.245488, 1.481548)** under the exact finite SGNS target: the ordering reverses. Direct SVD and the matrix-square-root formula agree. [All definitions, chains and graph calculations](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/analysis/issue20_realized_graph_audit.md>).

**Use / connections.** This makes specificity a measurable target-level variable while delimiting the mechanism claim. P14 tests a context intervention in trained geometry; P16 tests predictive usefulness. Neither can be promoted to a general monotone KL-to-norm law using this parcel.

**Boundary.** The norm counterexample is a weighted self-looped chain, not the experimental simple-graph family. It rules out universality, not local approximations under additional assumptions. The five-graph window trend remains a valid scoped computation.

### P07 — Objective accuracy does not generally identify even normalized balanced norm shape

**Boundary proposition.** For unrestricted logistic scores with finite weights \(p^+\ge0\), \(p^->0\), strictly positive \(p^+\) everywhere gives a unique finite optimum; loss convergence then forces scores and canonical balanced norms to converge. Any zero-positive pair forces that entry toward \(-\infty\) along an unrestricted minimizing sequence. Total squared balanced radius diverges because it equals the nuclear norm, which bounds the Frobenius norm.

**Stronger project construction.** One fixed four-node triangle-plus-pendant SGNS objective admits rising, falling and peaked balanced norm–degree profiles arbitrarily close to its loss infimum. The profiles have equal overall RMS at each tolerance and retain different RMS-normalized shapes. Negative definite score matrices allow prescribed positive profiles through their diagonal; excess loss is bounded by \((35/16)e^{-s}\). All nine saved matrices, covering tolerances \(10^{-2},10^{-6},10^{-10}\), were independently checked for loss, SVD radii, equal RMS and the tolerance inequality. At \(10^{-6}\), gaps are approximately \(4.286\times10^{-7}\). [Proof](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/paper/current/norm_geometry_supplement.tex>); [construction data](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/results/norm_identifiability/exact/exact.json>).

**Use.** This is a complete obstruction to inferring norm-profile shape from objective accuracy alone, beyond factor-gauge ambiguity. It stands independently of the observed inverted-U. P04 defines the balancing; P15 is a separate practical symptom.

**Boundary.** The exact construction uses dimension four and unrestricted scores. It shows existence, not what SGD selects, and is not a rank-24 divergence theorem. Full support does not guarantee a unique rank-constrained optimizer. Divergence is total, not necessarily every node; equal-RMS profiles can grow with tighter tolerance. Literature novelty remains unconfirmed.

### P08 — Subsampling slows frequency growth without reversing expected exposure

**Claim.** Under the implemented Gensim retention rule, expected retained tokens scale as \(p\) below the cutoff and as \(\sqrt{tp}+t\) above it. Above \(p=((3+\sqrt5)/2)t\), the log elasticity is \(1/[2(1+\sqrt{t/p})]\), increasing from approximately 0.309 toward 0.5. Frequent nodes still have **more**, not fewer, expected retained tokens.

**Evidence / use.** This is algebra from the retention probability, not an empirically fitted exponent. It constrains a proposed explanation: filtering compresses exposure differences, but cannot by itself justify decreasing exposure with frequency. It connects to the imposed allocations in P09/P10 and to the no-filter control in P12. [Retention calculation and implementation](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/scripts/simulate_exact_center_exposure.py>); [T08 scope](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_current.md>).

**Boundary.** Retained tokens are not the same as positive-pair counts after windowing and thinning. A chain-rule explanation of a peak also needs a valid norm response function with the assumed derivative signs. That response has not been derived; P10 records the failure of one declared approximation.

## Controlled modern training and prediction

### P09 — Exact center allocation materially changes the curve at fixed stationary noise

**Claim and evidence.** On five paired 600-node graphs, replacing degree-proportional center counts with exactly equal counts changes a strongly increasing norm curve into one with a high-degree decline. The negative proposal stays stationary and fixed. Context-only thinning has a much smaller effect in this control.

| Allocation and context treatment | Low-bin raw norm | High-bin raw norm | Degree–norm Spearman |
|---|---:|---:|---:|
| Proportional, unthinned | 3.3110 | 5.4891 | .96159 |
| Proportional, thinned | 3.3291 | 5.4695 | .96125 |
| Equal, unthinned | 4.0722 | 3.4744 | −.18247 |
| Equal, thinned | 4.0832 | 3.4614 | −.19604 |

**Checked.** All **20 original fits** were replayed unchanged, recovering **12,000 node rows**; every summary field matches within \(1.78\times10^{-15}\). Conditions use dimension 32, five negatives, five epochs, 180,000 pairs/epoch and learning rate .025→.0025. Equal allocation supplies 300 center events/node/epoch. Balanced readouts agree in direction. [Original design](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/scripts/simulate_exact_center_exposure.py>); [isolated replay and per-graph evidence](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/exact_center_reproduction/>).

**Use / boundary.** This is a clean fixed-noise exposure intervention, distinguishable from P10. It constrains any account based only on graph degree. It does not prove a transient-only effect or convergence: constrained fitting still weights rows by exposure. Integer pair allocation slightly changes contexts (maximum coordinate discrepancy .004854), and equalized curves retain a weak peak around degree six. Context-only thinning is not literal token deletion. P13 uses a different trainer and must not be treated as a matched replication.

### P10 — A graded grid generates several shapes, but its declared global predictor failed

**Claim.** A custom exposure/context pipeline produces decreasing, peaked and increasing finite-training curves. With no context mixing, raw low→high bin norms are **3.5068→2.2972** at exposure exponent \(\beta=0\), **3.2214→2.9537** at \(\beta=1/3\) with a small interior maximum 3.3147, **2.861→3.960** at \(\beta=2/3\), and **2.4960→4.8016** at \(\beta=1\). Sublinear exposure therefore does not guarantee a peak.

**Checked and intervention limits.** The complete 95-fit original grid and holdouts were replayed, yielding **57,000 node records** and maximum summary difference \(2.14\times10^{-14}\). Conditions use five 600-node graphs, dimension 24 and four epochs. Unlike P09, the negative proposal is the realized context marginal and changes with allocation. At full intended mixing, finite allocation can remove hundreds of context nodes from the noise support; with proportional allocation the realized KL remains .1589–1.2502 rather than zero. Equal allocation/full mixing flattens the curve near .9488, but this is not a fixed-noise KL-only intervention. [Original grid](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/scripts/simulate_turnover_surface.py>); [recovered outputs](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/turnover_reproduction/>).

**The failed prediction belongs with the successes.** For the strongest held-out threshold, the global quadratic exposure/KL model predicted peak degree **16.044** rather than **7.731**; node RMSE was **.41024**, \(R^2=-2.18956\), and rank correlation **−.67333**. A later degree-bin interpolation recovered the peak with curve RMSE about .013, but was selected after the failure.

**Use / gap.** This supplies possible curve shapes and a falsified simple response model, not a phase diagram or derived mechanism. P14 removes major allocation/noise confounds; P16 evaluates a different flexible predictor. The post hoc interpolation is a lead, not independent confirmation.

### P11 — Changing negative noise is unnecessary for most tested peaks, but robustness has exceptions

**Claim.** Corrected paired controls show that a filtering-dependent negative proposal is not necessary for the calibration turnover. In the fully corrected comparison, retained versus fixed-raw noise preserves all **15/15** calibration peak bins in both raw and balanced readouts. On individual target runs, **39/45** bins agree; pooled family/threshold curves agree in **8/9** cases. Balanced interior peaks change **33→31** among individual target runs, with two specified peaks disappearing.

**Evidence and control.** The first 45-model sampler study held legacy-thinned positives and initialization fixed to isolate the negative-table intervention. The later full correction uses 30 calibration and 90 target fits with corrected counting, tables and runtime. These are distinct controls, not duplicate samples. [Calibration control](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/results/negative_sampling_control/README.md>); [corrected targets and exceptions](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/results/negative_sampling_revalidation/README.md>).

**Use / connections.** This rules out one necessity claim for the tested calibration pattern while recording how far it transfers. P12 removes the necessity of filtering itself; P13 establishes schedule sensitivity.

**Boundary.** Matching a peak bin does not mean identical curves or amplitudes. Fixing the proposal does not fix accepted negatives because collisions are skipped. It does not isolate exposure from contexts, establish a universal peak, or explain the inverted-U. The lost balanced peaks and shifted NetScience bins must accompany a robustness statement.

### P12 — Subsampling is not necessary for a peak under the original schedule

**Claim.** All five corrected unfiltered Gensim runs have an interior maximum in raw and balanced binned norms after five epochs. The pooled raw peak is at degree **7.7311**, with a peak-to-highest-bin drop **.243978**. Across individual graphs, raw drops are **.194733–.273929** and balanced drops **.129584–.210897**.

**Evidence.** Twenty fits cross five graphs with filtering off/.0003/.001/.003. They use fixed raw walks, vocabulary, initialization and raw-count negative proposal, 600 nodes, dimension 64, window one and five negatives. The unfiltered runs use all **4.5 million tokens** across five epochs, with learning rate .025→.0001. The audit reaggregated all 12,000 node records. Strong filtering .0003 yields no individual raw interior peaks; .001 and .003 each yield five. [Protocol](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/analysis/subsampling_origin_protocol.md>); [raw outcomes](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/results/subsampling_origin/outcomes.csv>).

**Use / boundary.** This directly rejects “subsampling creates the turnover” as a necessary-cause claim in this setting. It supports “subsampling changes the shape/location.” Peaks are descriptive bin maxima, not formal unimodality tests. Degree ties leave six occupied bins from eight requested quantiles; five epochs are not convergence. P13 is needed before interpreting the curve as a settled structural property.

### P13 — Learning-rate history changes the finite-trained curve

**Schedule result.** At 20 unfiltered epochs, decay to .0001 followed by that floor preserves interior maxima on **5/5** graphs; constant .0025 from initialization yields increasing six-bin curves on **5/5**. Raw and balanced readouts agree. Paired schedules consume identical token budgets. Balanced upper-bin gaps are **−.158338** versus **+.539224**, while smooth logistic diagnostic losses are **.384713** versus **.389260**.

**Shared-state fork adds a different result.** Reheating each peaked five-epoch state to .0025 for another 15 epochs still preserves all five peaks. Its balanced upper gap is **−.168099**, compared with **−.176020** at the fork and **−.158338** after staying at the floor. Thus the final rate alone does not determine the shape within this budget. Reheat loss .386902 is higher than the fork's .386216 on every graph; reheating did not improve that diagnostic.

**Checked / use.** The audit reconstructed 40 trajectory endpoints and ten fork endpoints; original five-epoch bridge matches are exact. Complete states, including RNG, were copied for the fork. [Trajectory protocol](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/analysis/training_trajectory_protocol.md>); [fork findings](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/analysis/window_training_exploration_findings.md>). This is a concrete dynamic contribution that can accompany P12 without invoking filtering as necessary.

**Boundary.** Equal tokens do not equal cumulative learning-rate exposure or optimization progress. All trajectory arms were still improving at checkpoints; Gensim's approximate sigmoid/cutoffs differ from the smooth diagnostic loss. This establishes bounded history dependence, not permanent trapping, hysteresis, two equilibrium phases or the PNAS mechanism. P14 changes contexts in a separate controlled optimizer.

### P14 — Windows five to ten weaken the learned decline under fixed exposure and noise

**Claim.** Widening exact contexts from five to ten weakens the high-degree balanced-norm decline in every paired graph/start, including after removing each fit's overall RMS scale.

| Window | Absolute upper-bin gap | RMS-normalized upper-bin gap | Fits passing repeated stability gates |
|---|---:|---:|---:|
| 5 | −.3258 ± .0155 | −.112947 ± .005360 | 7/10 |
| 10 | −.2173 ± .0123 | −.093384 ± .005299 | 10/10 |

**Design and checks.** Five graphs × two starts use dimension 24, equal exposure, fixed stationary noise, five collision-allowing negatives and exact expected logistic loss. L-BFGS continuation adds up to 3,000 iterations after the original 500, using score-preserving balanced restarts. Starts are averaged within graph; errors above are SE across five graphs. All 24,000 normalized node readouts were reaggregated. [Continued comparison](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/analysis/window_comparison_findings.md>).

**Use / connections.** Unlike P10, this is a fixed-noise intervention without sampled-pair rounding. It supports “context definition affects the decline.” Window ten has full positive support yet still declines; its unrestricted benchmark also has an upper gap **−.1460 ± .0082**. Exact missing pairs are therefore unnecessary for this particular declining branch.

**Boundary.** Three window-five fits fail strict stability; agreement is not global optimality or uniqueness. Widening changes probabilities and support together, so this is not a support-only test or proof of KL mediation. Normalized error to the unrestricted target remains about .05 at window ten. P06 supplies target statistics; P15 explains why the broader all-window trend was retired.

### P15 — Tiny objective gaps did not settle balanced norms

**Claim.** Two window-one fits have gaps at most **1.303×10⁻⁶** and **7.327×10⁻⁷** above the unrestricted infimum while their highest-degree balanced means change **5.01%** and **1.13%** over the final optimization block. Loss accuracy alone did not settle those norms.

**Evidence and negative result.** Short windows one/two pass **0/10** stability checks each. Normalized start-to-start node RMS differences are **.984–1.187** and **.487–.886**, compared with at most **.004512** and **.0000554** at windows five/ten. Continuation produces normalized upper gaps **+.007446, −.064479, −.112947, −.093384** across windows one/two/five/ten. The original claim of monotone attenuation across all four windows therefore does not survive. Every node, including large low-degree outliers, is retained. [Complete readouts](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/results/norm_identifiability/empirical/summary.json>).

**Use / boundary.** This is a practical diagnostic supporting the need for the distinction proved in P07; it also limits use of early smooth curves. The unrestricted infimum lower-bounds the rank-24 infimum, so the tiny gaps really bound suboptimality. However, intermediate factor matrices were not saved, so final-block drift uses recorded checkpoint norms. Both paired starts are not certified at the best tiny gaps; their disagreement alone is not a proof of two equally near-optimal solutions. Finite trajectories do not prove divergence or nonattainment.

### P16 — Exposure/KL adds within-curve predictive ranking, not uniform peak superiority

**Transfer result.** A calibration-trained predictor using log positive-pair count and context KL passes its declared aggregate criteria on BA, clustered power-law and NetScience targets under both corrected retained and fixed-raw noise. Target pooled Spearman correlations are **.874989/.872642**; median within-family/threshold correlations **.835173/.817481**. Eight of nine pooled peaks are predicted within one bin under each sampler.

**The comparator makes the contribution more specific.** With identical inherited ExtraTrees settings and calibration-only fitting:

| Noise | Inputs | Median within-curve rank correlation | Peaks within one bin |
|---|---|---:|---:|
| Retained | Exposure + KL | .835 | 8/9 |
| Retained | Degree + threshold | .285 | 9/9 |
| Fixed raw | Exposure + KL | .817 | 8/9 |
| Fixed raw | Degree + threshold | .284 | 8/9 |

The simple comparator passes the original aggregate criteria too. Pairs-only passes all criteria under raw noise but not retained noise; KL-only fails peak criteria. All 15 baseline fits were reproduced; corrected target correlations were recalculated from 23,685 rows. [Corrected transfer](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/results/negative_sampling_revalidation/README.md>); [full baseline comparisons](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/results/prospective_baselines/README.md>).

**Use.** The defensible added value is transferable **node ordering within curves**, rather than exclusive ability to find peaks. This complements P10's failed simple response model without establishing a mechanism.

**Failure boundaries.** Strong-filter NetScience peaks are missed by two bins and its mean norms are overpredicted by about .37–.53. Pooled peaks can misrepresent individual runs. Corrected validation is retrospective, despite frozen predictions before corrected outcomes; the comparator is post hoc. NetScience replicates repeat one graph, and node correlations are not independent-graph uncertainty. These are not causal mediation, absolute-geometry accuracy or a new prospective model-selection success.

### P17 — Repairs establish a trustworthy modern subset, not blanket validity of old results

**Completed engineering parcel.** Three confirmed problems were corrected: repeated-index increments undercounted walk visits; integer token keys were confused with vocabulary slots in negative tables; and Gensim BLAS exception declarations mishandled a legitimate dot product of −1. Source/runtime hashes, scalar checks, independent string-token references, deterministic paired runs and frozen-prediction checks are retained. [Checked trainer](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/scripts/gensim_training.py>); [control protocol](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/analysis/negative_sampling_control_protocol.md>).

**What this allows.** P11–P13/P16/P04 can cite the particular corrected pipelines and readouts actually checked. The runtime comparison has maximum absolute norm change .0647016 and no changed peak bins in its tested arms; that is sensitivity including recompilation, not attribution of each difference to one declaration.

**Historical material retained separately.** Early frequency controls, threshold/budget matching and the original prospective freeze remain auditable work. Their uniform-start/regular-graph training and retained-token-budget sweep have not been corrected and rerun. Some early summary-only families lack original node CSVs. Their mathematical identities survive through P04/P05, and corrected successors supply the empirical claims; unrevalidated endpoints remain historical. [Result-status inventory](</Users/fjb5wj/Documents/alt_means_sans_k/tmp/issue29-balance/results/README.md>).

**Boundary / use.** This parcel is reproducibility infrastructure, not an additional network-science finding. It prevents a repaired wrapper from silently validating every legacy notebook. P27 contains the older engineering assets and their different gaps.

## Clustering mechanisms and recovered legacy evidence

### P18 — Alt-Means has an explicit objective and implicit resolution choices

**Implemented mechanism.** Nearest-neighbor pairs supply positive pseudo-labels, random pairs negative labels, and a one-dimensional logistic classifier supplies a threshold. For positive classifier slope, local moves maximize within-cluster sums of \(z_i\cdot z_j-\rho\), where \(\rho=-\text{intercept}/\text{slope}\). Aggregation keeps vector sums and original-node counts. No final cluster count is prescribed. The move-gain calculation includes the necessary self-contribution subtraction. [Implementation](</Users/fjb5wj/Documents/alt_means_sans_k/scripts/similarity_scores.py>).

**Recorded empirical consequence.** A fixed-embedding sweep with 35.1 million positive classifier pairs changes the negative/positive ratio **1→.1→.01→.001→.0001**; proposed scores fall **.986498→.951459→.923558→.894254→.881586**, while k-means stays .897784. A separate 25-condition grid includes **67 clusters/score 1** at 100 neighbors and negative fraction .1, but **one cluster/score 0** at 2,000 neighbors and fraction .001. These negatives belong to the clustering classifier, not SGNS. [Extracted ratio table](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_classifier_ratio.csv>); [resolution grid](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_resolution_grid.csv>).

**Use.** This is an actual algorithmic component with a testable premise, not just an idea: P23 audits pseudo-label signal, P22 explains metric-dependent neighbors, and P19 shows recovery regimes. It also establishes that “K-free” does not mean parameter-free.

**Boundary.** These are saved sweeps with unseeded classifier/move randomness and missing input arrays; the grid's output disagrees with its current parameter block. Old neighbor helpers inconsistently interpret cosine. There is no threshold-calibration theorem, global optimality result or universal ratio choice. Fixed-intercept/custom-gradient attempts failed and do not fill that gap.

### P19 — The legacy recovery evidence contains both wins and losses

**Claim.** In stored LFR comparisons, the proposed method outperforms true-K k-means at some low-mixing settings and loses at higher mixing. The preserved 57 scores per method include:

| Mixing | Proposed: three saved runs | True-K k-means: same stored comparison |
|---|---|---|
| .10 | .991116, .998992, .989083 | .962716, .951105, .948721 |
| .50 | .531169, .433929, .487111 | .888521, .875715, .868542 |

The nominal setting is 10,000 nodes, mean degree ten, node2vec dimension 64/window ten. A separate one-graph-per-setting community-size-exponent pilot has proposed/k-means scores **.872748/1**, **.869914/.945444**, **.890779/.956417** at exponents 1, 1.5 and 2. It does not demonstrate a heterogeneity advantage. [Original score dictionaries, cells 6–7](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240109_netsci_abstract_figures/Plots from sadamori data.ipynb>); [C02 provenance](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_clustering.md>).

**Use / connections.** These concrete examples delimit where P18's heuristic can work and supply targets for a theory of recovery. They block a blanket “k-means fails, our method succeeds” claim.

**Boundary.** Original graphs, vectors, labels and frozen package revisions are missing. Earlier broad benchmarks mix oracle initialization, true K and untuned alternatives. The repository's `calc_esim` plug-in independence correction is not an exact finite-sample permutation correction. These are source-audited recorded comparisons, not a ready fair benchmark or a causal test of community-size variation.

### P20 — Some k-means splits preserve nearly the same direction

**Claim and evidence.** One saved embedding contains planted communities split into k-means groups with almost-aligned centroids. Ground-truth community 34 is verified in the saved output as the union of groups 65 and 258; their centroid cosines with the community centroid are **.9974** and **.9973**. Thirty split communities are listed, but others have much lower cosine values, so the pattern is not universal. The two example centroid norms differ by only **−.0081977356**. [Cells 17–30](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240102_visualizing_different_embeddings/Changing Number of Negative Samples.ipynb>).

**Use / connections.** This is a specific partition failure worth inspecting: angular alignment and Euclidean partition membership need not coincide. It motivates testing radial/angular dispersion in the errors from P19 and comparing with P22's metric geometry.

**Boundary.** The small norm difference does not establish that large radial separation caused the split. Original point arrays are absent; the degree diagnostic fails; another notebook repeats much of the same output and is not replication. A complete causal explanation would need the actual member vectors, assignments and within-community variation. It does not already support a degree-dependent failure mechanism.

### P21 — The normalization advantage reverses with mixing

**Claim.** A 200-pair saved LFR sweep compares normalized-vector/cosine and raw-dot versions on each loaded embedding. Normalization improves recovery over intermediate mixing but becomes worse at sufficiently high mixing.

| Mixing | Normalized mean | Raw-dot mean | Normalized wins out of ten |
|---|---:|---:|---:|
| .30 | .995554 | .999607 | 0 |
| .50 | .986210 | .945365 | 9 |
| .60 | .970890 | .843802 | 10 |
| .65 | .894916 | .673333 | 10 |
| .70 | .600843 | .479263 | 10 |
| .80 | .058839 | .120950 | 0 |

**Evidence and exact intervention.** All ten runs × twenty mixing values are explicit text rows, extracted without digitization. Nominal graphs have 10,000 nodes and mean degree 50; embeddings have dimension 64. Normalization changes neighbors, classifier features and the pair objective jointly. The normalized aggregation sums original pairwise cosines; it is not cosine between aggregate centroids. [All paired rows](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_normalization_200_pairs.csv>); [source, cell 7](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Changing Alt-Means Metric.ipynb>).

**Use / boundary.** This is a substantial recorded block showing that norm treatment affects this decoder. It pairs naturally with P18/P22, without explaining the inverted-U. Missing vectors and mutable dependencies prevent full reproduction; sampling is paired by embedding, not random seed. The final composite plot mislabels raw-dot scores as “Alt-Means – Euc”; use the extracted table or clean cosine/dot plot. Invalid Euclidean branches do not erase this narrower comparison.

### P22 — Neighbor selection makes metric choice concrete

**Reproduced example.** Five seeded two-dimensional Gaussian clouds have different directions and radii. Query 420 belongs to cloud five. Its nearest 50 points are all in cloud four by raw dot product, all in cloud five by Euclidean distance, and split **13/20/17** across clouds one/four/five by cosine. Dot/Euclidean neighbor Jaccard is zero. The original fixed seed was replayed with NumPy rankings. [Source fixture](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Making plot to show different metric neighbors.ipynb>); [checked raw outputs](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_checks.json>).

**Exact part.** For unit vectors, squared Euclidean distance equals \(2-2\cos\), and dot equals cosine. Pair rankings and ROC-AUC therefore agree, apart from numerical ties. Positive-radius permutation cannot change a direction-only probe's inputs. These identities were numerically checked and make some repeated metric comparisons redundant.

**Use / connections.** This explains why P18/P21's choices change candidate relationships, and supplies controls for P29/P31. A related saved synthetic-cloud comparison shows UMAP can alter metric-neighbor overlap, warning against reading high-dimensional neighbors from a projection.

**Boundary.** The toy is not a trained-network finding and does not decide the correct community metric. Ranking equivalence is not equality of clustering algorithms, centroids, loss functions or training trajectories. Removing norms after training differs from constraining training to a sphere.

### P23 — Pseudo-label purity and pair-score distributions are inspectable premises

**Recorded result.** A planted-partition/Laplacian example has a nearest-neighbor positive-pair within-community fraction **.9967201191** and final recovery score **.9298770527**. Its nominal design is 10,000 nodes, 50 groups, average degree 50, mixing .7, dimension 64 and 100 requested neighbors. A companion notebook records a similar result but does not introduce a distinct Potts algorithm. [Purity and partition cells 14–16](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240322_testing_heuristic/Testing Heuristic.ipynb>).

**Diagnostic asset.** Other notebooks extract within/between-community distributions of dot, cosine and Euclidean scores over all pairs or graph edges. In a one-dimensional nonzero spectral representation, cosine reduces exactly to the sign product ±1; that special plot shape is algebra, not a discovery.

**Use / connections.** These are ways to test P18's premise before judging the final partition. With preserved sampled pairs and score arrays, they could connect a threshold to known structural separation.

**Boundary.** Self-pairs were not explicitly removed, a connectivity retry exits prematurely, and raw pair tables are missing. Later distribution panels reuse stale labels; the histogram-overlap code drops between-community mass outside the within-community range. No quantitative full-support overlap or detectability-limit theorem is established. Varying block count also varies size, degree and spectral dimension. [C07–C08 audit](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_clustering.md>).

### P24 — Metric-comparison outputs do not establish metric superiority

**Completed audit finding.** Several custom clusterers do not optimize the metric named in their labels. Raw means are reused for L1 and cosine variants; dot “distances” are squared in restart selection, potentially penalizing a better positive dot score. Some Alt-Means Euclidean branches calibrate positive squared distances against negative dot products. One cosine version indexes original-node similarities with aggregate-node identifiers after merging. These are specific objective/update inconsistencies, not merely imperfect hyperparameters.

**What the saved results can and cannot say.** A later crossed training/decoder heatmap gives approximately **.60** for dot-trained/Euclidean-clustered, **.47** for dot/dot and **.35** for cosine/cosine at mean degree 50. These are integrals of recovery versus mixing, not ROC-AUC, and they do not support universal “matching metrics wins.” Earlier tables likewise remain outcomes of particular flawed implementations. The newer K-Means methods all receive the true K. A separate concentric-ring plot shows both true-K k-means and Alt-Means failing to recover those ring labels, but is an unseeded nongraph illustration. [C09 audit](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_clustering.md>); [G03 audit and heatmap](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_geometry.md>).

**Use / gap.** The crossed design is reusable; the performance ranking is blocked. Objective-consistent updates, restart criteria and frozen input tables are required. P21 remains a narrower salvageable normalized/raw comparison; this audit does not invalidate it by association. Reused tables and notebook copies are not extra replications.

### P25 — Older embedding sweeps are recoverable maps, not current controlled evidence

**What survives.** Saved figures compare dimensions 32–512, five embedding families, walk lengths 10–320 and windows up to 250. The dimension curves appear nearly overlapping; walk length ten is visibly poorer in an abstract composite; wider windows show earlier loss of clustering recovery in another panel. These observations concern **clustering scores**, not norm–degree slopes. [Dimension notebook](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231210_varying_embeddings/Changing Embedding Dim.ipynb>); [complete C10 source/figure inventory](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_clustering.md>).

**Use.** These supply already explored axes and leads for recovering a bounded robustness claim. Their value is the existing design and surviving plots, not an established explanation for modern training geometry. P14 is the separate controlled window result.

**Boundary.** Most raw CSVs live on an absent HPC filesystem. Plot titles and current source sizes disagree; walk/window loops draw new graphs inside parameter-specific directories. An early method loop uses comparison instead of assignment, so its nominal methods are not a valid comparison; a later notebook has real dispatch and is a distinct lineage. Recover the exact figure-generating revision, inputs and result tables before attaching causal or quantitative uncertainty claims.

### P26 — Three application pilots have distinct unfinished endpoints

| Pilot | Actual completed work | Present scientific limit |
|---|---|---|
| Dog images | ResNet18 features for 918 images from ten breed folders; saved k-means/proposed scores .764450/.169776 | Labels follow unsorted glob order while vectors follow sorted ImageFolder order; no filename join verifies alignment, and pretrained normalization is omitted. The comparison is blocked. |
| Text papers | Code to load embeddings and construct keyword labels | Embedding load fails; sparse labels become invalid object/all-zero assignments. No valid clustering result exists. |
| Multiplex reconstruction | Two 1,000-node LFR layers converted into a line-graph embedding/edge-clustering problem | No retained layer-recovery score; random reassignment changes overlap. UMAP mixing alone does not prove layers are unrecoverable. |

**Use / connections.** These are concrete potential applications of P18, with different targets and representations. They should remain separate from network-embedding theory and from each other. [C11 notebook links and exact obstacles](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_clustering.md>).

**Missing ingredients.** Images need a filename-to-label/vector join and correct feature preprocessing; text needs actual embeddings and validated labels; multiplex needs an edge-ID/layer-label table and a recovery baseline. None presently demonstrates general-purpose algorithm superiority or refutes the network-specific theory.

### P27 — The implementation history provides tools and exposes objective restrictions

**Assets.** Legacy code generates LFR graphs, dispatches embeddings, streams sweep results and implements similarity-threshold clustering. Later notebooks implement Torch, optimized Torch, C++ and sphere variants of node2vec. This provides concrete intervention points for changing scoring or constraints. It is not an already reproducible end-to-end system: cache names omit seed/parameters, some GPU launchers iterate characters of `cuda:1`, and the Snakemake tree is a template with commented rules. [C12 engineering inventory](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_clustering.md>).

**Exact usable restriction.** A bias-free score \(-\beta\|u-v\|\) with positive \(\beta\) cannot exceed zero, so its positive logistic term cannot fall below \(\log2\). Unit-sphere dot logits are bounded and depend on temperature. Thus a training-objective comparison needs scale, bias, noise and exposure specified, not merely metric names.

**Why the old trainer comparisons are unfinished.** Python Euclidean code scales positive but not negative scores; a C++ call detaches the trainable scale; saved outputs and current training selections disagree in places. The historical custom package/submodule is not available in this checkout, and a filename containing “spherical” does not establish its old defaults. [G02 trainer audit](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_geometry.md>).

**Use / boundary.** Reuse selected implementations only after freezing and validating their exact contracts. There is no supported scalability benchmark or fair cross-objective loss ranking. P17 supplies the separately checked modern runtime rather than retroactive approval of this history.

## Other geometry results, leads and developable theory

### P28 — Effective-rank outputs reject the proposed lowest-dimension explanation

**Recorded result.** The effective-rank notebook computes entropy of the centered covariance spectrum and separately the number of PCA components for 95% variance. At mean degree five and mixing .05, saved effective ranks are **30.786971 dot**, **18.521978 cosine**, **16.308103 Euclidean**, with ten valid records in each displayed group. Dot approaches nearly all 64 dimensions as mixing rises; Euclidean lies below cosine over broad saved ranges.

**Checked / use.** The entropy calculation's seeded Gaussian example was reproduced at **61.98788147473849**, and the actual plots were inspected. This is negative evidence against the notebook's conjecture “cosine wins because it has the lowest dimension.” It supplies a concrete complexity diagnostic and a constraint on explanations of P21/P24. [Notebook, cells 5 and 10](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20250312_why_cosine/Effective rank hypothesis.ipynb>); [G04 detail](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_geometry.md>).

**Boundary.** Original HPC embeddings are missing and some batch runs were empty or missing. Effective rank is not an estimator of community count or a detection threshold. No matched per-run relation between rank and recovery was established, and P24's performance comparison itself needs repair. The formula replay does not reproduce the trained-embedding ranks.

### P29 — The archive contains community signal in both angular and radial channels

**Recorded result.** In LFR aggregates at mean degree 50 and mixing .5, unconstrained dot-trained embeddings yield same-community pair AUC **.997457723 by cosine**, **.986853385 by dot**, and **.736597921 by negative norm difference**. At mixing .3, the same series' norm-difference AUC is **.805009076**. Thus “norms never contain community information” is contradicted by the saved observations.

**Sphere comparison.** The corresponding spherical dot-trained cosine AUC at mixing .5 is **.568877059**. Spherical runs retain strong separation in some low-mixing settings but do not uniformly improve recovery. Norm-difference AUC near .5 is structurally expected when every vector has unit length. [Saved interactive traces](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20250512_what_does_node2vec_encode/unconstrained_vs_spherical.html>); [extracted numeric series](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/geometry_plotly_series.json>).

**Use / connections.** This separates information present in a representation, information removed after training, and constraints imposed during training. P22 gives the exact postprocessing identities; P31 tests decoders more directly.

**Boundary.** These are recorded aggregates from nominal 10,000-node, 64-dimensional experiments, with up to ten unconstrained runs and three spherical runs. Graphs, embeddings and package versions are missing; no uncertainty or isolated causal sphere effect is established. Pair AUC is not a partition or unknown-K result. Norm signal could reflect size/exposure differences. One helper silently uses only dot-trained inputs despite accepting three arrays, and duplicate notebooks are not replications.

### P30 — Structural fixtures already separate several questions, with limited evidence

| Fixture | Specific saved result | What it can support |
|---|---|---|
| Five linked stars, 30 nodes | Hub–periphery norm Cohen's d about 3.65, 1.11 and 0.41 for dot, cosine and Euclidean training, respectively | A compact example that radial role separation depends on training. |
| Two peripheral groups plus hubs | Dot-trained periphery pair AUC .521512 by dot versus .695213 by cosine; true-K periphery ARI .584194 versus about −.000893 when clustering all nodes | Information among peripheral nodes can survive while the full point-cloud partition changes. |
| Heterogeneous two-block graph | An easy saved setting has pair AUC and true-K ARI 1 under all three objectives; Euclidean norm-difference AUC .858139 while others are near .5 | Degree heterogeneity does not automatically erase an easily separated community signal; radial information depends on representation. |

**Evidence / use.** These are three distinct test fixtures, not replications of one mechanism. The source notebooks and relevant cells are fully indexed in [G06–G08](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_geometry.md>). They can be reused to test role/community distinctions from P01 or decoder behavior from P31.

**Boundary.** Original trained arrays and pinned versions are absent. Stars confound role and degree, and the bridges connect leaves rather than hubs. Adding hubs changes several aspects of geometry together. The heterogeneous generator effectively clips probabilities above one; its nominal “block-strength” cases change density at fixed within/cross ratio. A copied stars t-test appears in the DSBM notebook and is excluded. These are exploratory observations and fixtures, not validated DCSBM theory tests, universal radius laws or causal radial interventions.

### P31 — Label information and unsupervised partition recovery are different outcomes

**Recorded ablation.** A core-periphery checkpoint gives direction-only fivefold logistic-probe accuracy **.954286**, direction-plus-norm **.955556**, and norm-only **.493016**. Scrambling directions lowers direction accuracy to **.491746**. Its symmetrized input–context same-community AUC changes from **.631644** to **.657120** under unit clamping and **.611739** under radius permutation; scrambling angles gives **.501197**.

**Separate decoder result.** A saved spherical checkpoint has direction-only accuracy **.965714** but K-Means ARI about **.000328** on raw vectors and **.000360** in the direction-clustering routine. Strong linear decodability therefore need not imply that the specified unsupervised decoder recovers the labels. [DBSM testing, cells 3 and 6](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20250904_testing_n2v_mod/DBSM testing.ipynb>).

**Use / connections.** This is a promising information-location parcel, sharper than “angles encode community, so clustering angles works.” P22 identifies invariances that should hold; P29 supplies other saved pair-information evidence.

**Boundary.** The actual checkpoint directory is absent, caching lacks configuration hashes, and different training arms use different rates. The probe is transductive within one graph, not graph-level generalization. Hubs receive labels without corresponding structural differences. These are recorded ablations, not independently reproduced causal training comparisons. An adjacent spherical notebook loads a different version from the one it generates and cannot corroborate the current difficult-SBM claim.

### P32 — The norm/normalizer notebook preserves hypotheses, not a finished explanation

**Surviving observations.** Early dense calculations record input/output row-log-sum-exp versus log-degree correlations **.5816/.6933**, and sphere values **−.2976/−.5777**. The saved correlation of column normalizer with \(-.75\log\) degree is **−.8381**, so it does not confirm the stated negative-degree prediction. An auxiliary random-walk sampler has exposure slope **.950205**, but it is not the training exposure measurement.

**What is unfinished or invalid.** Later blockwise log-sum-exp accumulates into `np.empty` memory; downstream results cannot support the proposed law. One sphere/PageRank panel uses a nonspherical factor. A nonlinear-dependence/degree-preserving-rewiring routine is defined but never called. Spectral prefix selection follows an ascending eigenvalue order, and largest-component filtering changes the supposedly matched graph statistics. [Norms and Degree notebook](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20250904_testing_n2v_mod/Norms and Degree.ipynb>); [G10 cell-level audit](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_geometry.md>).

**Use / missing ingredient.** These are specific diagnostic ideas for separating degree, exposure and score constraints. They could connect to P05's weighted optimum after the actual noise convention is specified. No completed rewiring result or new score-normalizer law is available. Repairing selected diagnostics is a prerequisite; the presence of code definitions is not evidence that those experiments happened.

### P33 — Signed angular synchronization is valid; the embedding-to-circle bridge is not complete

**Exact demonstration.** For a noiseless complete graph of signed phase differences, the Hermitian connection matrix is \(H=zz^*-I\), so its leading eigenvector recovers phases up to a global rotation. The repository implements this established method and the audit reproduced the identity.

**Recorded comparison.** Node2vec/Mercator pair-cosine Pearson/Spearman correlations are **.473905/.414580** on the LFR example and **.728858/.576741** on the SBM example; radial correlations are weaker at **.126718/.100697** and **.197233/.174398**. These are saved observations, with Mercator files, checkpoints and alignment inputs missing. [Angular work sources and checks](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_geometry.md>).

**Use / boundary.** The valid method is a reusable reconstruction component, and the comparisons motivate asking how angular information relates across representations. But `arccos(cosine)` gives unsigned separations, not signed phases; a deterministic three-angle example violates cycle consistency by 1.4 radians when used that way. A high-dimensional cosine Gram matrix need not admit a circle realization. Procrustes rotation of entire node-similarity matrices is not coordinate alignment, and linear rescaling cannot improve correlation. A specified fitting/sign-selection problem is still missing before claiming SGNS-to-hyperbolic reconstruction.

### P34 — Subspace agreement and radial agreement can come apart in the same saved example

**Recorded claim.** In a 1,600-node three-block heterogeneous example, a legitimate SVD-based comparison of the input embedding span and normalized-adjacency span gives principal cosines **.98947854, .98700569, .98349030**. The saved learned input-norm/degree Spearman correlation is **−.80006958**, while the spectral norm panel reports **+.329**. This is a concrete lead that community-space alignment need not imply the same radial law. [DCSBM Regularized Laplacian, cells 12–13](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20251106_reg_lap_DCSBM/DCSBM Regularized Laplacian.ipynb>).

**Important salvage.** The cell-12 calculation orthonormalizes via SVD and is independent of cell nine's invalid use of `eigh` on a generally nonsymmetric score matrix. The latter numbers are excluded. Related scripts that individually normalize transformed columns without reorthogonalizing do not compute valid principal cosines either.

**Use / connections.** This is a specific empirical lead connecting P02's operator distinctions to learned geometry. It should not be discarded because a neighboring calculation is wrong, nor promoted to a general spectral-equivalence theorem.

**Boundary.** Graph generation is unseeded, graph and embedding checkpoints are absent, K=3 is supplied, and `tau` is reset to zero: the result is not evidence about regularization. A later theory-versus-reality plot has broken largest-component node alignment and wrong mode selection and is excluded. Recover and rerun this particular valid calculation before making it central.

### P35 — A degree-normalization perturbation is radial at first order

**Exact ingredient.** For the complete population DCSBM eigenspace \(U\), projector \(\Pi=UU^\top\), and small diagonal relative-degree perturbation \(E_d\),

\[
[(I-\Pi)E_dU]_i=
\left[(E_d)_{ii}-\sum_{j\in a(i)}\frac{\theta_j}{s_{a(i)}}(E_d)_{jj}\right]u_i.
\]

The term \(-\tfrac12(I-\Pi)E_dU\) is therefore parallel to each population row and has zero angular tangent projection. The identity and raw counterexample rows were reproduced by the existing issue-28 checker. [Derivation](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/issue28_spectral_transfer/findings.md>); [reproducible check](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/issue28_spectral_transfer/check_transfer.py>).

**Use / connections.** This is a developable theoretical piece that separates one radial error mechanism from angular error, more specifically than P03's generic bound. It could help explain why lengths and directions have different sensitivities under normalized spectral estimation.

**Missing ingredient.** This is one term, not a complete perturbation theorem for sample eigenvectors. Adjacency noise, alignment, eigengaps and higher-order remainders remain. A controlled expansion is needed before asserting an actual error rate; applying it to SGNS requires an additional bridge. Novelty is not established. Its present value is a checked mathematical starting point, not a finished new general theorem.

## How the parcels can connect without choosing a paper for you

The IDs identify compatible premises, not a preferred narrative. P01–P03 can support a population-to-estimator argument **only when the required estimator error bound is supplied**. P04/P07/P15 address different levels of norm identification: gauge, objective, and observed optimization. P09/P11/P12/P13/P14 are different interventions and should keep their distinct trainers, noise conventions and budgets. P18/P21/P22/P23 connect a clustering objective to its pair information and normalization choices; P19/P24 limit the performance conclusions. P29/P31/P34 distinguish information in representations, decoding, and subspace geometry. P35 is an unfinished theoretical extension rather than an empirical explanation for those observations.

The principal unfilled connections are now concrete: there is no useful general row-error guarantee for trained SGNS, no derived exposure/KL norm response, no matched experiment isolating why the custom exact-center and native Gensim pipelines differ, no complete explanation of the PNAS inverted-U, and no validated universal metric/decoder superiority result. None is required merely to retain the other bounded parcels. They are the missing joints to acknowledge if a chosen sequence of arguments needs them.

## Coverage and evidence access

Every source card maps to one parcel in [parcel_index.json](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcel_index.json>). The complete notebook/result coverage, counts and link checks are in [coverage_summary.json](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/coverage_summary.json>), generated by [validate_coverage.py](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/validate_coverage.py>). This is exhaustive within the tracked project-notebook and modern result-family scope; missing external HPC datasets and uninitialized third-party submodules were identified rather than silently treated as inspected data.

| Detailed evidence source | Scope and contents |
|---|---|
| [Clustering cards C01–C12](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_clustering.md>) | 51 older notebooks, exact cell links, paired tables, algorithm variants, pilots, failures and source lineage |
| [Geometry cards G01–G15](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_geometry.md>) | 36 later/angular notebooks, extracted HTML series, spectral checks, ablations and invalid/unfinished calculations |
| [Current cards T01–T10, E01–E15, V01](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/parcels_current.md>) | Current theory, 16 modern result families, corrected protocols and original-setting replays |
| [Clustering coverage](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/coverage_clustering.json>) / [geometry coverage](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/coverage_geometry.json>) / [current coverage](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/coverage_current.json>) | Every assigned file's disposition and parcel mapping, including duplicates, empty notebooks and no-result scaffolds |
| [Original-setting replay manifest](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/replay_manifest.json>) | All 20 exact-center fits, 95 grid fits and 15 baseline comparisons, versions/hashes and numerical differences |
| [Modern independent checks](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/current_checks.json>) | Reaggregated corrected node data, trajectories/forks, windows, exact constructions and norm discrepancies |

The original notebooks, manuscripts and experimental outputs were not rewritten to make them agree with this catalog. Recovered data, bounded checks and original-setting replays are stored separately in the audit folder. Only the evidence selected for a future manuscript needs promotion through its specific remaining validation step; the catalog does not require repairing every historical pilot first.
