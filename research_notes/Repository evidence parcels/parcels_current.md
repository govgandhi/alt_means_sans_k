# Modern theory and experimental evidence parcels

Scope: the combined checkout `tmp/issue29-balance`, including its earlier simulation families, current manuscript, exact examples, corrected training, and archived failed claims. This is an ingredient catalog, not a proposed paper outline. Results below are premises you can use independently; connection notes specify which other premise makes a stronger argument. **Ready** means usable within the explicitly stated domain, not novel in the literature or independently replicated across environments. **Conditional** means a correct mathematical implication whose assumptions are not yet shown for trained embeddings. **Historical** means retained for audit but not usable as corrected scientific evidence.

All paths below resolve from the combined checkout unless linked to the present audit folder. Current independent checks are in [check_current_parcels.py](check_current_parcels.py) and [current_checks.json](current_checks.json). The checker recalculates curves from saved node readouts, including all 12,000 corrected subsampling rows, the 40 trajectory endpoints, the 10 fork endpoints, all 24,000 normalized-window node readouts, nine exact score constructions, 20 raw/balanced discrepancy vectors, and all 23,685 corrected target rows. These checks do not retrain those modern models or substitute for the original provenance checks. Complete original-setting replays recovered the previously missing raw rows: 20 exact-center fits (12,000 node rows) and 95 turnover-grid fits (57,000 node rows). Every original summary field reproduces within 1.78e-15 and 2.14e-14 respectively; differences are floating-point rounding only. All 15 baseline comparisons reproduce exactly. Source/output hashes, package versions, every difference and commands are in [replay_manifest.json](replay_manifest.json); [replay_current_parcels.py](replay_current_parcels.py) reproduces the recovery without changing original files.

## What exact theoretical statements can be used?

### T01 — The same degree-corrected network has different radial laws under different representations

**Reusable claim.** In the diagonal-inclusive DCSBM proxy, normalized-adjacency eigenvectors have radius proportional to the square root of expected degree within each community, whereas raw adjacency eigenvectors and minimal exact factors of stationary walk-pair probabilities have radius proportional to expected degree. In both cases, a nonzero row's normalized direction is community-specific.

**Complete mathematical content.** With propensity theta_i, block mass s_a and expected degree delta_i=theta_i kappa_a, the complete K-dimensional normalized eigenspace obeys `||u_i||²=theta_i/s_a=delta_i/(s_a kappa_a)`. With all K nonzero eigenvectors, within-community cosines are 1 and between-community cosines are 0. Raw stationary pairs factor as `J=Theta Z G Zᵀ Theta`, implying `u_i=theta_i c_a` for every minimal exact factorization. The multiplying block vector can differ between representations. Eigenvalue-weighted normalized embeddings retain the square-root radial law; their cross-community cosine equals `B_ab/sqrt(B_aa B_bb)` only in the PSD case. Dropping the trivial eigenvector or truncating dimensions preserves block dependence but does not preserve the right-angle assertion. Across blocks, degree recovery needs block calibration.

**Evidence and assumptions.** Full rank B for the complete K-dimensional spectral formula; positive propensities and degrees; nonzero community rows for normalization; minimal exact factors for the general ray lemma. Direct proofs in [main.tex](../../tmp/issue29-balance/paper/current/main.tex), sections Multiplicative block matrices, Normalized spectral embeddings, Raw random-walk pairs. Exact K=1 and K=3 fixtures in [audit_realized_graph.py](../../tmp/issue29-balance/scripts/audit_realized_graph.py) and [checks.json](../../tmp/issue29-balance/results/realized_graph_audit/checks.json) independently compare block and node formulas, with largest residual below 5.69e-14. Loop removal is an explicit perturbation, not covered by exact proxy equalities.

**Use.** A comparison of what “degree in radius, community in direction” actually means and which normalization changes it. Connect to T02 for the effect of SGNS normalization/logarithms, and T07 for what a noisy approximation would need.

**Cannot say / maturity.** Ready exact benchmark; established foundations (Qin–Rohe, Jin/SCORE) plus the walk-pair derivation, not a new universal embedding law. It is not a proof that trained SGNS recovers communities or that cosine outperforms Euclidean clustering. Prior attribution is documented in [issue31_prior_theory_audit.md](../../tmp/issue29-balance/analysis/issue31_prior_theory_audit.md).

### T02 — Ordered SGNS removes center propensity from the ideal target, even away from unigram noise

**Reusable claim.** For finite full-support population walk scores with ordered negatives `q_j ∝ delta_j^alpha`, the free score is `H_ab+(1-alpha)log theta_j`. Consequently every minimal exact center factor is block-constant for every alpha; context factors are affine in log propensity. At alpha=1 both sides are block-constant.

**Complete content.** The scalar optimum is `log(p⁺/p⁻)`. Window powers obey `(T^r)_ij=theta_j(W^r)_ab/s_b`. Substituting positive and negative weights yields the displayed score, whose column space lies in col(Z), hence rank at most K. Minimality gives center rows `c_a` and context rows `e_b+(1-alpha)log(theta_j)w`. A slope in a score or context vector does not imply an inverse-power norm law. Symmetric combined-orientation scores instead depend jointly on both propensities through a log of a sum, so the ordered context-only statement cannot be transferred unchanged.

**Evidence.** [main.tex](../../tmp/issue29-balance/paper/current/main.tex), SGNS theorem and both corollaries; K=1/K=3, alpha=.75,1,1.25 and windows1,2,5,10 fixtures in [realized graph checks](../../tmp/issue29-balance/results/realized_graph_audit/checks.json). [Attribution audit](../../tmp/issue29-balance/analysis/issue31_prior_theory_audit.md) confirms direct precedent for alpha=1 cancellation in Davison–Morgan–Ward Lemma S9, shifted PMI in Levy–Goldberg, and relevant NetMF identities.

**Use.** Identifies exactly what degree information the ideal learning objective removes or relocates; establishes that center and context embeddings cannot automatically be interpreted identically. Connect T01 → T02 to compare operators; T02 → T03 identifies why finite-graph results need not obey the proxy prediction.

**Cannot say / maturity.** Ready exact calculation with established attribution. Requires positive block-window probabilities; zeros lead to infinities. No theorem of finite-rank empirical convergence, no novelty claim for unigram cancellation, no ordinary node2vec bias or hierarchical-softmax result.

### T03 — Graph-conditioned SGNS targets and KL already depend on degree before training

**Reusable claim.** For a realized simple graph, one-step contexts and stationary collision-allowing noise give edge optima `log[vol(G)/(k d_i d_j)]`; nonedges have optimum −infinity. Its row KL is `log[vol(G)/d_i] - mean_neighbor(log d_j)`. These differ from the block-constant population KL, which is zero in the one-block proxy.

**Complete content.** At fixed conditional contexts P and noise q, positive center share c_i cancels from the unrestricted score `log[P_ij/(kq_j)]`, but still weights the constrained low-rank optimization problem. Recomputing q from the positive marginal makes exposure change the score target as well. Therefore “exposure only causes transient effects” is not justified. For Gensim's skipped collisions, the ideal negative weight is `k c_i q_j(1-P_ij)` and the finite scalar optimum is `log[P_ij/(kq_j(1-P_ij))]`. On one-step edges this replaces d_i by d_i−1; a degree-one positive pair has a +infinity optimum. This latter formula still idealizes Gensim's approximate sigmoid/cutoff.

**Evidence.** [audit_realized_graph.py](../../tmp/issue29-balance/scripts/audit_realized_graph.py), [issue20 audit](../../tmp/issue29-balance/analysis/issue20_realized_graph_audit.md), direct matrix and collision-weight tests. Historical “population” KL slope −0.9941285280913265 is actually a realized-graph pooled slope, independently reconstructed as −0.9941285280913252. These are five specific simplified configuration graphs, not independent-edge DCSBM samples.

**Use.** A concrete bridge from an ideal network ensemble to the actual target learned by an embedding. Explains why finite-graph degree effects do not automatically refute T02. Also forces comparisons of Gensim versus custom SGNS to specify their negative convention.

**Cannot say / maturity.** Ready exact identities and verified graph statistic. The approximately −1 slope is not universal and implies no norm ordering. A four-node star has constant one-step KL despite unequal degrees; T04 gives a direct KL/norm counterexample.

### T04 — Scalar context KL does not order balanced embedding norms in general

**Reusable claim.** Higher context KL need not imply a larger balanced center norm, even for a finite exact unrestricted SGNS score matrix.

**Evidence.** The reversible weighted two-state chain `P=[[1/5,4/5],[1/20,19/20]]`, stationary distribution `(1/17,16/17)`, k=5, gives KLs `(0.114740,0.000739)` but balanced center norms `(1.245488,1.481548)`: the ranking reverses. Both direct SVD and the diagonal of `sqrt(MMᵀ)` verify the norms. Full inputs and calculations: [issue20 audit](../../tmp/issue29-balance/analysis/issue20_realized_graph_audit.md), [audit script](../../tmp/issue29-balance/scripts/audit_realized_graph.py), [checks](../../tmp/issue29-balance/results/realized_graph_audit/checks.json).

**Use.** A rigorous limit on a proposed explanation: a scalar KL-to-norm law requires additional conditions. This makes E11's context intervention suggestive rather than a proof that KL alone mediates it; makes E14's predictive success insufficient for a causal norm law.

**Cannot say / maturity.** Ready counterexample. It is a weighted chain with self-loops, not the experimental simple-graph family. It does not refute local centered/transformed approximations such as the cited Oyama expansion, nor prove that KL is uninformative. No general novelty search was performed.

### T05 — Positive support gives a finite unique free-score target; missing positive pairs can cause norm divergence

**Reusable claim.** With fixed finite weights p⁺≥0 and p⁻>0, all p⁺>0 gives a unique finite unrestricted score minimizer, and loss convergence forces scores and canonical balanced norms to converge. If any p⁺=0, every unrestricted minimizing sequence sends that score to −infinity and total squared balanced center norm diverges.

**Proof package.** Scalar strict convexity and coercivity give the first result; separability gives the zero-positive tail. `sum_i r_i²=||M||_* ≥ ||M||_F` gives divergence. A direct two-node example has loss `2 log2 + log(1+exp(-t))` and balanced radii sqrt(t). [Main proposition](../../tmp/issue29-balance/paper/current/main.tex), [symbolic check](../../tmp/issue29-balance/scripts/check_sgns_norm_boundary.py).

**Use.** States a precise condition under which loss accuracy does or does not control finite norm geometry. Connect T03's missing graph pairs to E12's low-loss/drifting fits, without treating that empirical observation as the proof.

**Cannot say / maturity.** Ready elementary mathematical boundary; do not advertise it automatically as a new theorem. Divergence concerns the total, not every node. Unrestricted score minimization is essential: rank≤24 has an optimum under full positive support but need not have uniqueness or algorithmic convergence; in the sparse case the proposition does not prove rank-24 divergence or nonattainment.

### T06 — Arbitrarily good objective fit can permit incompatible normalized norm–degree shapes

**Reusable claim.** One fixed four-node SGNS objective permits rising, falling and peaked balanced norm–degree profiles arbitrarily close to the same loss infimum, with equal overall RMS and distinct normalized shapes.

**Complete construction.** Triangle plus pendant node, degrees `(3,2,2,1)`, uniform center share, one-step contexts, stationary noise, five collision-allowing negatives, dimension four. Put edge scores at their optimum; send nonedges negative; choose sufficiently negative diagonal entries proportional to the desired squared node profile. Diagonal dominance makes the symmetric score negative definite, so `sqrt(MMᵀ)=-M` and the diagonal directly sets squared balanced radii. One common diagonal scale gives equal RMS across profiles. Zero-positive negative mass is 35/16, bounding excess loss by `(35/16)exp(-s)`. The proof works for any finite family of strictly positive prescribed profiles, not only the three illustrated ones.

**Evidence.** [Supporting proof](../../tmp/issue29-balance/paper/current/norm_geometry_supplement.tex), [construction code](../../tmp/issue29-balance/scripts/window_training/exact_norm_profiles.py), [all nine score matrices](../../tmp/issue29-balance/results/norm_identifiability/exact/exact.json). Three profiles at tolerances 10^-2,10^-6,10^-10; gaps at 10^-6 are approximately 4.286×10^-7. The present checker independently recomputes every matrix's loss, SVD radii, equal RMS and tolerance inequality.

**Use.** A stronger obstruction than coordinate rescaling: even after balancing and removing global scale, near-optimal objective value alone cannot identify the shape. It can support claims about what cannot generally be inferred, independently of any observed inverted-U.

**Cannot say / maturity.** Ready exact project construction, literature novelty unconfirmed. It shows what solutions exist, not what SGD selects; does not prove arbitrary profiles in large rank-24 embeddings. RMS can grow as tolerance shrinks and losses need not be exactly equal. T05 explains the support mechanism; E12 is a separate practical symptom.

### T07 — Two conditional error bounds identify what a positive interpretability theorem would need

**Reusable claim.** Given a common-gauge aligned row error ε_i and population radius ρ_i>ε_i, norm error is at most ε_i, direction error at most 2ε_i/ρ_i, and a pair's cosine error at most the sum of these directional errors. Nearest known population directions recover labels if maximum 2ε_i/ρ_i is less than half their separation.

**Evidence.** Reverse triangle inequality and unit-vector normalization in [main.tex, Perturbation of radius and direction](../../tmp/issue29-balance/paper/current/main.tex). The supplementary full-support score-loss bound also gives `E≤(c+sqrt(c²+8c))/2`, c=lossgap/min curvature, and radius RMS error ≤(2/n)^(1/4)sqrt(E); see [supporting calculations](../../tmp/issue29-balance/paper/current/norm_geometry_supplement.tex).

**Use.** A reusable transfer step: if a future estimator-specific row error or useful curvature bound is proved, it converts into geometric or label accuracy. Low radius makes direction more sensitive at the same absolute error. Connect T01/T02 population rows to a future finite-data result.

**Cannot say / maturity.** Conditional. The manuscript does not supply the required sampling/optimization row-error bound. Its computed full-support certificate permits radius errors 127.5–226.4 against target RMS 2.83–2.84 and gives only the trivial sqrt(2) normalized bound on all ten window-ten fits. This certifies no useful accuracy; it is not evidence of instability. Actual target normalized errors .0505–.0537 exceed start-to-start differences, showing repeated-start agreement is not the same as unrestricted-target accuracy. [Full bound readouts](../../tmp/issue29-balance/results/norm_identifiability/empirical/summary.json).

### T08 — Subsampling reduces exposure growth; it does not make expected exposure decrease

**Reusable claim.** For Gensim's retention rule, expected retained tokens scale as p below the threshold cutoff and as sqrt(tp)+t above it. Above `p=((3+sqrt5)/2)t`, logarithmic elasticity is `1/[2(1+sqrt(t/p))]`, increasing from about .309 to .5. Exposure remains increasing in frequency.

**Evidence.** [Main manuscript, From population scores to trained norms](../../tmp/issue29-balance/paper/current/main.tex) and [keep probability implementation](../../tmp/issue29-balance/scripts/simulate_exact_center_exposure.py). This is direct algebra from the retained-token probability, not a fitted empirical exponent. The response chain rule can combine increasing exposure and decreasing KL into a peak only **if** a suitable norm response function exists with the assumed positive partial derivatives.

**Use.** Corrects a common mistaken explanation that frequent nodes receive fewer total updates after filtering, and motivates controlled changes in growth rate. Connect E01/E02 exposure interventions to E07's demonstration that filtering is not necessary for a peak.

**Cannot say / maturity.** Ready retained-token law; conditional mechanism. Retained tokens are not positive-pair counts after windowing; context changes and skip collisions matter. No derivation here establishes the response function or predicts the peak. E04 records failure of one declared response approximation.

### T09 — Balancing removes coordinate ambiguity; gradient-flow conservation does not guarantee native training is balanced

**Reusable claim.** For a fixed score M=UVᵀ, general invertible transformations preserve scores while changing norms and angles. Canonical balanced factors give radii squared `diag(sqrt(MMᵀ))`. Simultaneous equal-rate Euclidean gradient flow of a differentiable score-only loss conserves `UᵀU−VᵀV`; exact balance implies `UUᵀ=sqrt(MMᵀ)`, including rank-deficient factors.

**Evidence.** [Factor-balance derivation](../../tmp/issue29-balance/analysis/factor_balance.md), [supplement](../../tmp/issue29-balance/paper/current/supp.tex), [symbolic checker](../../tmp/issue29-balance/scripts/verify_factor_balance_math.py). The simultaneous discrete-step change is order η²: `η²(VᵀGᵀGV−UᵀGGᵀU)`. The identity is established prior theory (Du–Hu–Lee 2018), and uniqueness up to orthogonal rotation is credited to Davison–Morgan–Ward.

**Use.** Supplies the measurement definition needed by T05/T06/E11/E12 and explains why native norms require an audit (E15). It separates coordinate freedom from changes in the score matrix itself.

**Cannot say / maturity.** Ready attributed theory. Conserves existing imbalance; does not attract arbitrary initialization to exact balance. Random small U and zero V have relative imbalance one initially. Gensim sequential updates are not the displayed simultaneous-step update. Balanced factors do not imply settled scores or structural interpretation.

### T10 — A degree-dependent congruence is not an ordinary eigendecomposition under truncation

**Reusable claim.** For a linearized walk score `R=D^-1/2 ΓΦΓᵀD^-1/2`, the transformed columns `D^1/2 Γ` solve `DRU=UΦ`; they are not generally ordinary eigenvectors of R. With a full PSD factorization, alternative factors nevertheless have identical geometry up to orthogonal rotation. Truncation can select different subspaces when degrees vary.

**Evidence.** [main.tex, Relation to prior theory](../../tmp/issue29-balance/paper/current/main.tex), checked algebra; cited Kojaku representation and conditions. This is a correction of an interpretation, not a new empirical comparison.

**Use.** A precise premise for comparing spectral and factorization methods on heterogeneous graphs, and for interpreting truncated embeddings in legacy notebook studies.

**Cannot say / maturity.** Ready algebraic qualification. It does not measure how large the truncated discrepancy is or prove an advantage for one method. Regular degrees remove the distinction; degree concentration can make it small.

## Which experimental parcels support specific premises?

### E01 — Exact center counts change the degree–norm curve at fixed stationary noise

**Reusable claim.** In the custom SGNS experiment, replacing degree-proportional center counts by exactly equal counts changes a strongly increasing raw/balanced norm–degree relation into a relation with a high-degree decline. Context thinning has a much smaller effect in this particular control.

**Design.** Five 600-node simplified configuration graphs, BA-derived attachment-three degree sequences; same graph/initial seed and stationary negative proposal across four conditions; 180,000 positive pairs per epoch, dimension32, five negatives, five epochs, batch128, learning rate .025→.0025. Exact equal exposure is 300 positive center events/node/epoch, 1,500 total. Proportional counts range51–3846/epoch. Context-only thinning uses t=.001 and counts are imposed afterward; it is not literal word2vec token deletion.

| Condition | Raw low-bin norm | Raw high-bin norm | Spearman(degree,norm) |
|---|---:|---:|---:|
| Proportional centers, no context thinning | 3.3110 | 5.4891 | .96159 |
| Proportional centers, context thinning | 3.3291 | 5.4695 | .96125 |
| Equal centers, no context thinning | 4.0722 | 3.4744 | −.18247 |
| Equal centers, context thinning | 4.0832 | 3.4614 | −.19604 |

**Evidence.** [Exact-center script](../../tmp/issue29-balance/scripts/simulate_exact_center_exposure.py), [original summary](../../tmp/issue29-balance/results/exact_center_exposure/summary.json), and present isolated [full replay](exact_center_reproduction/). Raw mean absolute thinning effects are .05057 and .04789 for proportional/equal exposure; the proportional-minus-equal high-minus-low contrast is 2.77588 without thinning. Balanced readouts show the same direction. Original pooled-node error bars are not independent graph uncertainty; the replay retains all node rows for graph-level reconstruction.

**Use.** A clean fixed-noise demonstration that exposure allocation matters, and an empirical constraint on explanations based only on graph degree. Unlike E02, q is fixed across exposure conditions.

**Cannot say / maturity.** Ready finite-training controlled observation: the complete original-setting replay matches every summary value within 1.78e-15 and retains all 12,000 node rows plus per-graph curves. This is not converged optimization or proof that exposure only acts transiently; a rank constraint also weights approximation by exposure. Context distributions are rounded at different center counts, max coordinate allocation error .004854, so that residual change accompanies exposure. No universal disappearance of an interior peak: equalized curves still peak weakly around degree6.

### E02 — A graded exposure/context grid produces decreasing, peaked and increasing curves

**Reusable claim.** The same custom pipeline can produce all three broad norm–degree shapes as center exposure changes from uniform to proportional. Sublinear exposure does not guarantee a peak.

**Design.** Five same-family graphs, 600nodes, dimension24, four epochs, five negatives, 144,000 pairs/epoch, beta∈{0,1/3,2/3,1}, context mix lambda∈{0,1/3,2/3,1}, plus three held-out retention laws. Noise is the realized context marginal, **not fixed across this grid**.

| No mixing | Low→high raw norm | Shape supported |
|---|---|---|
| beta=0 | 3.5068→2.2972 | Declining |
| beta=1/3 | 3.2214→2.9537; max3.3147 at degree6 | Small interior peak, .0933 above low bin |
| beta=2/3 | 2.861→3.960 | Increasing despite sublinear exposure |
| beta=1 | 2.4960→4.8016 | Increasing |

**Evidence.** [Grid script](../../tmp/issue29-balance/scripts/simulate_turnover_surface.py), [original summary](../../tmp/issue29-balance/results/turnover_surface/summary.json), isolated [grid replay](turnover_reproduction/). Balanced readouts and centered score-row norms are also saved; these are additional responses, not independent replications.

**Use.** Establishes that the proposed exposure/context ingredients are sufficient to generate qualitatively different finite-training curves in this implementation. Provides a controlled reference for E07/E08, where literal Gensim behaves differently.

**Cannot say / maturity.** Scoped descriptive result, not a mechanism proof or a phase diagram. Changing beta also changes the noise marginal and rounding; the declining and rising branches cannot be assigned uniquely to specificity and exposure. The full95-fit replay recovered57,000node records and reproduced every original summary field within2.14e-14; per-graph raw/balanced curves and predictions are retained in the audit folder.

### E03 — Context mixing flattens curves, but the finite allocation changes the intervention

**Reusable claim.** At equal center exposure, full context mixing flattens the grid's norm curve to approximately .9488 in both extreme bins. This demonstrates sensitivity to context sampling at fixed exposure, not an isolated KL effect at fixed negative noise.

**Evidence.** E02's outcomes and [allocation audit](../../tmp/issue29-balance/analysis/issue20_realized_graph_audit.md). At beta=0,lambda=1, intended support is 360,000 pairs but the seed-zero realized support is126,000; 390 context nodes have zero negative mass. Every center receives the same rounded row, so empirical KL still vanishes. At beta=1,lambda=1, support is113,892 and realized KL ranges .1589–1.2502 despite intended KL zero. Across graphs387–390 noise contexts vanish in the uniform/full-mix condition. The response fit used intended KL, not the saved empirical KL.

**Use.** Supplies both an observed sampling sensitivity and an explicit explanation of what the intervention actually changes. Motivates E11's exact expected-loss/fixed-noise control.

**Cannot say / maturity.** Ready limitation audit plus scoped original observation. Cannot claim “changing specificity alone removes the branch,” fixed noise, or that intended and realized KL coincide. This is a finite pair allocator effect, not a coding error in its largest-remainder rule.

### E04 — The declared global response model failed; a later local interpolation recovered one curve

**Reusable claim.** A quadratic function of log exposure and scalar context KL did not predict the strongest held-out turnover, while an exploratory degree-bin-specific interpolation did substantially better.

**Evidence.** Strong threshold t=.0003: observed peak degree7.731, global prediction16.044 (highest bin); node RMSE .41024, R² −2.18956 and Spearman(actual,predicted) −.67333. The later interpolation has pooled-curve RMSE about .013 and the correct peak bin. [Full original summary](../../tmp/issue29-balance/results/turnover_surface/summary.json), [fitting and holdout code](../../tmp/issue29-balance/scripts/simulate_turnover_surface.py), [replay predictions](turnover_reproduction/).

**Use.** Negative evidence against the sufficiency of that simple global response model, and a concrete lead that degree-specific/local response structure matters. Distinguishes an unsuccessful declared prediction from a useful post hoc reconstruction.

**Cannot say / maturity.** Ready recorded failure, exploratory repair. The interpolation's form was selected after seeing the failure; it is not an independent prospective confirmation. Its success does not establish that exposure+KL is causally complete. Stronger flexible prediction is tested separately in E13/E14.

### E05 — Historical word2vec controls remain a research lead, not corrected evidence

**Parcel contents.** `norm_frequency_simulation` compared standard, uniform-start, no-subsampling and regular graphs, and illustrated gauge dependence. `gensim_threshold_sweep` compared three internal filtering thresholds under fixed epochs and approximate retained-token budget matching (8/6/5epochs). `prospective_validation` preserved the first freeze and target evaluation. These are substantive original work, but their empirical Gensim results were generated before counting/table/runtime corrections.

**What survives.** Their exact graph identity and gauge mathematics are separately usable (T03,T09). The original predictive freeze is an auditable historical event. Corrected no-filter/internal-threshold findings are E07, corrected transfer E13, corrected sampler robustness E06.

**Evidence and gap.** [Results status](../../tmp/issue29-balance/results/README.md), [historical frequency summary](../../tmp/issue29-balance/results/norm_frequency_simulation/summary.json), [threshold sweep](../../tmp/issue29-balance/results/gensim_threshold_sweep/summary.json). Uniform-start/regular-graph training and retained-token-budget-matched sweep have not been corrected and rerun. The early summary-only families also lack their original node CSVs in this checkout. Node-based SEs cannot be promoted to graph uncertainty. **Historical only** for those unrevalidated endpoints; no claim that budget matching establishes a mechanism or convergence.

### E06 — Fixing negative noise preserves many peaks, with measurable exceptions in transfer graphs

**Reusable claim.** Turnover in the corrected calibration data does not require the negative proposal to change with filtering. Broader targets preserve the overall pattern but not every peak bin or balanced interior-peak classification.

**Two distinct controls.** First,45models=5graphs×3thresholds×3noise arms (legacy-mapped, correctly retained, fixed raw counts), with identical legacy-thinned positives/init/settings within each triplet and corrected numerical runtime. Retained versus raw preserves every calibration peak bin for both norm readouts, but changes amplitudes. This first control intentionally retained the older thinning to isolate the table intervention. Second, full corrected counting/table/runtime revalidation has30calibration+90target fits, paired retained and fixed-raw noise, all original families/thresholds.

| Corrected comparison | Raw norm same peak | Balanced norm same peak | Interior balanced peaks retained→raw |
|---|---:|---:|---:|
| Calibration | 15/15 | 15/15 | 10→10 |
| Target individual runs | 39/45 | 39/45 | 33→31 |
| Pooled family×threshold curves | 8/9 | 8/9 | 7→7 |

Target raw interior classifications are35→35 with none lost/gained. Two balanced peaks disappear: direct BA seed104,t=.003 and clustered power-law seed203,t=.003. NetScience supplies several shifted peak bins.

**Evidence.** [Calibration control report](../../tmp/issue29-balance/results/negative_sampling_control/README.md), [all corrected exceptions and curves](../../tmp/issue29-balance/results/negative_sampling_revalidation/README.md), node outcomes and source-checked reports in those directories.

**Use.** Rules out changing noise as a necessary explanation of the tested calibration pattern; documents the scope of robustness beyond calibration. Connect E07 to remove subsampling necessity, E08 to expose schedule dependence.

**Cannot say / maturity.** Ready paired intervention, descriptive peaks. Same peak bin is not equal embeddings or identical curves. Nominal proposals fixed does not fix accepted negatives because Gensim skips collisions. These controls do not isolate exposure from context changes or explain a universal inverted-U.

### E07 — Subsampling is unnecessary for turnover under the original finite schedule

**Reusable claim.** All five corrected no-filter Gensim runs have an interior maximum in both raw and balanced binned norms after five epochs.

**Design.** 20native Gensim fits=5graphs×filter off/.0003/.001/.003; fixed raw walks, vocabulary, initial vectors, raw-count negative proposal across settings. 600nodes, dimension64, window1, five negatives, 900,000raw tokens/epoch, five epochs, original learning-rate decay .025→.0001. Counts, negative table and BLAS corrections active.

| Filtering | Individual raw interior peaks | Pooled raw peak degree | Peak−highest-bin norm |
|---|---:|---:|---:|
| Off | 5/5 | 7.7311 | .243978 |
| .0003 | 0/5 | 2.9847 (lowest bin) | .758533 |
| .001 | 5/5 | 6.0000 | .527165 |
| .003 | 5/5 | 7.7311 | .256983 |

**Evidence.** [All12,000node records](../../tmp/issue29-balance/results/subsampling_origin/outcomes.csv), [protocol](../../tmp/issue29-balance/analysis/subsampling_origin_protocol.md), independent reconstruction in current_checks.json. Off-condition graph-specific raw peak drops .194733–.273929; balanced .129584–.210897. All4,500,000tokens are used in each unfiltered run. Eight requested degree quantiles yield six occupied bins because of ties.

**Use.** A direct falsifier of the necessity claim “subsampling creates the turnover.” Permits “subsampling modifies location/shape,” not “subsampling is its sole origin.”

**Cannot say / maturity.** Ready finite-schedule result. Peaks are descriptive maxima selected from the same curves, not unimodality tests. Five epochs do not show convergence. Other thresholds change effective budgets and contexts. E08 is essential if claiming anything about training duration.

### E08 — Learning-rate history changes the curve even at matched epoch/token budgets

**Reusable claim.** At20epochs without filtering, the original decay schedule followed by its low floor retains interior maxima on all five graphs, whereas constant .0025 from initialization yields increasing six-bin curves on all five; both raw and balanced readouts agree.

**Design.** 40continuous trajectories=5graphs×4filter settings×2prespecified schedules; checkpoints1,2,5,10,20 plus initialization. Each paired schedule sees identical effective/raw token counts. Original arm .025→.0001 over5epochs then floor; constant arm .0025 throughout. All20 original-five-epoch bridges match exactly.

| No filtering at20epochs | Original+floor | Constant .0025 |
|---|---:|---:|
| Interior peaks | 5/5 | 0/5 |
| Pooled peak degree | 7.73 | 16.04 (last bin) |
| Mean idealized logistic loss | .384713 | .389260 |
| Balanced upper-bin gap, graph mean | −.158338 | +.539224 |

**Evidence.** [Full trajectories](../../tmp/issue29-balance/results/training_trajectory/README.md), saved raw node snapshots in `runs/`, [protocol](../../tmp/issue29-balance/analysis/training_trajectory_protocol.md), independent endpoint reconstruction in current_checks.json. Weak filtering .003 has the same endpoint contrast. Strong-filter constant-rate peaks are transient and gone by20; intermediate .001 has later interior peaks in all five.

**Use.** Establishes that graph+filtering do not uniquely specify the observed finite-trained radial profile, and supplies a concrete dynamical phenomenon to explain. Works with E07 without invoking subsampling as necessary.

**Cannot say / maturity.** Ready schedule intervention, not settled equilibria. Equal tokens are not equal cumulative learning-rate exposure or optimization progress. All40 loss trajectories still improve across checkpoints. Gensim uses approximate sigmoid and ignores scores outside(−6,6); expected logistic loss is a diagnostic, not its exact update rule. No statement of two dynamical phases or proof of a PNAS mechanism.

### E09 — Reheating a peaked embedding does not reproduce constant-rate training from initialization

**Reusable claim.** Copying each original peaked five-epoch training state and raising its subsequent rate from .0001 to .0025 for15epochs preserves the interior maximum in all five graphs, although constant .0025 from initialization has no interior maximum at20epochs.

**Evidence and design.** Complete states including RNG copied before either fork; same unfiltered corpus, initial fork geometry, token counts and random-stream endpoints. [Fork protocol and results](../../tmp/issue29-balance/analysis/window_training_exploration_findings.md); raw factors/snapshots under [schedule results](../../tmp/issue29-balance/results/window_training_exploration/schedule/). Balanced upper-bin gap: shared fork−.176020±.011883; floor20−.158338±.011638; reheat20−.168099±.011111; constant-from-start20+.539224±.025787. SE across five graphs. Present extraction independently reconstructs all10 fork endpoints.

**Use.** Shows that final learning rate alone does not explain the shape within this budget: preceding history matters. Distinct from E08 because it intervenes on a shared trained state.

**Cannot say / maturity.** Ready bounded-history observation. Reheating does not improve the smooth diagnostic loss: .386216 at fork, .384713 atfloor, .386902 at reheat; reheat loss is higher than the fork on every graph. Not proof of permanent trapping, hysteresis, separate optima or an isolated memory mechanism. Cumulative rate exposure differs; no convergence shown.

### E10 — Wider exact contexts weaken degree dependence in KL on these graphs, but not as a universal law

**Reusable claim.** On each of the five600-node graphs, mean KL and the negative slope of KL versus log degree weaken as exact averaging windows increase1→2→5→10, keeping uniform center exposure and stationary noise fixed.

**Evidence.** Seed0 slopes are −1.001848,−.911038,−.507271,−.236647; mean KL4.550455,3.032963,1.347689,.555008. All five follow this ordering. Atwindow10 every pair has positive context weight and KL still depends on degree. [Full20-condition table](../../tmp/issue29-balance/analysis/issue20_realized_graph_audit.md), [saved row matrices/statistics](../../tmp/issue29-balance/results/realized_graph_audit/), [deterministic reconstruction script](../../tmp/issue29-balance/scripts/audit_realized_graph.py). No embeddings or sampled walk corpus involved.

**Use.** A verified target-level context effect to compare with E11's trained norms. Supports a diffusion-based hypothesis in the chosen ensemble, not a norm theorem.

**Cannot say / maturity.** Ready scoped graph computation. Uniform lag-average KL is not generally monotone: a two-node edge has KLlog2,0,.056633 atwindows1,2,3; a connected aperiodic four-node graph also has an increasing2→3case. Adding an edge can increase a node's KL (star leaf log2→log(8/3)). Scaling population density leaves transition probabilities unchanged. These exact counterexamples are part of the same audit and prevent a universal density/window claim.

### E11 — Window5→10 weakens the learned high-degree norm decline under fixed exposure/noise

**Reusable claim.** With graph, equal exposure, stationary noise, dimension24 and negative convention fixed, widening exact contexts from5to10 weakens the balanced high-degree decline in every paired graph/start. The change survives removing each fit's overall norm scale.

**Design.** Fivegraphs×two starts×windows1,2,5,10; expected collision-allowing logistic objective, five negatives, no corpus rounding; L-BFGS initial500iterations and up to3000additional iterations with score-preserving balanced restarts. Starts averaged within graph; five graphs supply SE.

| Window | Absolute upper-bin norm gap | RMS-normalized upper-bin gap | Repeated-stability gates |
|---|---:|---:|---:|
| 5 | −.3258±.0155 | −.112947±.005360 | 7/10 |
| 10 | −.2173±.0123 | −.093384±.005299 | 10/10 |

**Evidence.** [Continued comparison](../../tmp/issue29-balance/analysis/window_comparison_findings.md), [normalized readouts](../../tmp/issue29-balance/results/norm_identifiability/empirical/nodes.json), [all checkpoints and factors](../../tmp/issue29-balance/results/window_training_continuation/), independent reaggregation in current_checks.json. Normalized lowest-to-highest gaps also attenuate−.250524→−.207838. Window10 has full support, so exact missing pairs are unnecessary for this declining branch. Its unrestricted full-rank benchmark still declines, upper gap−.1460±.0082 across fivegraphs.

**Use.** A controlled bridge from context definitions to trained geometry, stronger than E03's joint sampling intervention. Can support “contexts affect the decline,” including a scale-independent shape effect.

**Cannot say / maturity.** Ready bounded comparison, with three window5fits failing strict stability. Stability/repeat-start agreement is not global optimality or uniqueness. Widening changes positive probabilities and support jointly; not a support-only intervention, not proof of KL mediation or the whole inverted-U. Atwindow10 actual normalized distance to the unrestricted target remains about.05. Different window losses are different objectives and should not be compared as training progress.

### E12 — Near-optimal loss can coexist with continued balanced-norm drift; the earlier all-window trend was not robust

**Reusable claim.** Two window-one fits achieve objective gaps ≤1.303×10^-6 and7.327×10^-7 above the unrestricted infimum while their highest-degree balanced means change5.01% and1.13% over the final optimization block. Good objective value alone did not settle these norms.

**Evidence.** [Continued findings](../../tmp/issue29-balance/analysis/window_comparison_findings.md), full [condition summary](../../tmp/issue29-balance/results/norm_identifiability/empirical/summary.json). Unrestricted infimum is a lower bound on rank24infimum, so these are upper bounds on objective suboptimality. Across all40finalfits, short windows1/2 pass0/10stability checks each. Their normalized start-to-start node RMS differences are .984–1.187 and.487–.886, versus at most.004512 and.0000554 atwindows5/10. Every node is retained, including very large low-degree outliers.

**Retired claim.** The first500iteration endpoints showed progressively weakening absolute decline1→2→5→10, but all40hit their iteration cap. Continuation gives normalized upper gaps+.007446,−.064479,−.112947,−.093384. Therefore a monotone all-window norm law is unsupported. The old endpoints remain useful evidence of optimization sensitivity, not equilibrium curves.

**Use.** An empirical counterweight to equating training loss or apparently smooth binned curves with identified geometry. T05/T06 supply exact logical statements; this parcel supplies a practical example.

**Cannot say / maturity.** Ready diagnostic. Intermediate factors were not retained, so final-block drift relies on recorded checkpoint norms; final factors/readouts are independently reconstructable. Paired short-window starts are not both certified at the best single-start tiny gaps, so their disagreement is not by itself a two-near-optimal-solutions proof. No finite trajectory proves divergence or nonattainment at rank24.

### E13 — A fixed exposure/KL predictor transfers node ranking, but fails important absolute/peak details

**Reusable claim.** The calibration-trained log-positive-pair-count/context-KL predictor passes its declared aggregate criteria on BA, clustered power-law and NetScience targets after full correction under both retained and fixed-raw negative sampling; this supports predictive transfer within that pipeline, not a derived mechanism.

**Design.** ExtraTrees fitted only on five configuration calibration graphs and three thresholds; target families are new graph generators and one observed379-node NetScience graph. Five graph/walk/optimizer replicates per target threshold, but NetScience repeats one graph. Original predictions were frozen before original outcomes; corrected evaluation is retrospective, with corrected predictions frozen before corrected training. 30calibration+90targetembeddingfits;23,685targetrows.

| Metric | Corrected retained noise | Corrected raw noise |
|---|---:|---:|
| Median absolute peak-bin error | 0 | 0 |
| Peaks within one bin | 8/9 | 8/9 |
| Pooled node Spearman | .874989 | .872642 |
| Median within-family/threshold Spearman | .835173 | .817481 |

**Evidence.** [Full corrected report](../../tmp/issue29-balance/results/negative_sampling_revalidation/README.md), [node outcomes](../../tmp/issue29-balance/results/negative_sampling_revalidation/outcomes.jsonl), freeze/provenance manifests in the same directory. Current audit independently rederives pooled and all nine within-curve correlations.

**Failure details that belong with the result.** NetScience's strongest-filter peak is missed by two bins under both samplers; mean norms are overpredicted by approximately.37–.53 across its thresholds. In clustered targets, strong-filter pooled peak is interior despite only1/5individual interior peaks; weak-filter pooled peak is boundary despite4/5individual interior peaks. Aggregate criteria hide meaningful differences.

**Use.** A bounded predictive ingredient: corpus exposure and specificity contain transferable information about node norm ordering. E14 tests whether simpler features suffice.

**Cannot say / maturity.** Ready corrected retrospective transfer result. Not a new prospective success, accurate absolute geometry, independent real-network replication, causal mediation, or universal response law. One criterion counts ordering of observed peaks (ties allowed) and is not a predictor test.

### E14 — Exposure+KL improves within-curve ranking over degree+threshold, but not uniformly peak prediction

**Reusable claim.** Under identical frozen regressor settings and calibration-only fitting, exposure+KL ranks target node norms substantially better within family/threshold curves than degree+threshold; the simpler comparator nevertheless passes all original aggregate criteria and can localize more peaks.

| Corrected data, raw norm | Predictor | Within-curve median rho | Peaks within1bin |
|---|---|---:|---:|
| Retained noise | Pairs+KL | .835 | 8/9 |
| Retained noise | Degree+threshold | .285 | 9/9 |
| Raw noise | Pairs+KL | .817 | 8/9 |
| Raw noise | Degree+threshold | .284 | 8/9 |

**Other retained results.** Degree-only fails pooled correlation; KL-only fails peak criteria; pairs-only fails retained-noise criteria but passes all four in raw-noise targets (withinmedian.500). Balanced response shows the same main ranking advantage; it is secondary, not a primary pass/fail test. All15dataset×featurecombinations and all45replicatecorrelations per comparison are saved.

**Evidence.** [Complete baseline tables](../../tmp/issue29-balance/results/prospective_baselines/README.md), [calibration-only feature/model code](../../tmp/issue29-balance/scripts/prospective_baselines.py), present [full baseline refit](baseline_reproduction/). Tree settings400estimators,minleaf40,maxfeatures2,seed20260813 are inherited; features are log counts/degree/threshold and unlogged KL. Frozen pairs+KL predictions are used, with exact refit agreement checked.

**Use.** Precisely identifies what the two-input predictor adds: within-curve node ordering. Also makes the original pass criteria less persuasive as a mechanism test and supplies a concrete prespecification requirement for future transfer.

**Cannot say / maturity.** Ready post hoc comparator study, not a new prospective model selection exercise. Correlations pool five replicates within each curve and ranges are not CIs; no independent-node significance test. Does not prove information statistically independent of degree or a causal two-factor law.

### E15 — Native raw and balanced norms are close in aggregate but not guaranteed identical node by node

**Reusable claim.** Across the20corrected original-five-epoch Gensim controls, relative norm-vector differences are .55–1.15%, while individual relative discrepancies reach12.45% and relative Gram imbalance is7.86–16.3%.

**Evidence.** [Factor balance replay](../../tmp/issue29-balance/scripts/factor_balance.py), [all node norms/diagnostics](../../tmp/issue29-balance/results/factor_balance/summary.json), [derivation and scope](../../tmp/issue29-balance/analysis/factor_balance.md). Original graph/walk/init/finalfactor hashes match all20runs before acceptance. Diagnostic definitions: `||r-rbal||₂/||r||₂`, signed `(r_i-rbal_i)/r_i`, and `||UᵀU−VᵀV||F/||UᵀU||F`. Absolute imbalance grows from.407–.411 initially to~225–910. The current checker independently recalculates all norm-discrepancy vectors and maxima from the saved raw/balanced radii.

**Use.** Justifies treating broad raw/balanced curve agreement as an observed property for these controls, while keeping small/node-specific effects honest. Connect T09's exact balance theorem to actual training rather than assuming it applies.

**Cannot say / maturity.** Ready measured diagnostic. Small relative vector error is not a bound on each node, exact balance, convergence, or structural validity. Does not audit the old uncorrected sweep, custom minibatch pipeline or later schedules. The conserved-gradient-flow explanation is not quantitatively established for finite Gensim updates.

## What supporting work, unresolved gaps, and coverage must accompany these parcels?

### V01 — Repaired sampling/runtime and reproducibility machinery

Three confirmed implementation problems were addressed: repeated walk visits counted by advanced-index increment were undercounted; integer token keys were confused with vocabulary slots when constructing negative tables; Gensim BLAS exception declarations mishandled a legitimate dot product of−1. Corrected wrappers, source/runtime hashes, scalar BLAS checks, independent string-token references, deterministic paired runs, frozen prediction checks and full raw outcomes are reusable infrastructure, not an additional network-science finding. [Control protocol](../../tmp/issue29-balance/analysis/negative_sampling_control_protocol.md), [checked trainer](../../tmp/issue29-balance/scripts/gensim_training.py), [runtime checker](../../tmp/issue29-balance/scripts/check_control_gensim.py), [repeat checks](../../tmp/issue29-balance/scripts/check_revalidation_repeat.py).

The first unpatched negative-control sweep remains archived, and the corrected-runtime comparison reports maximum absolute norm change.0647016 with zero changed peak-bin assignments across its arms/readouts. This is sensitivity including recompilation, not attribution of every numerical difference solely to one declaration. Repairs do not automatically validate every old notebook or experiment using the wrapper.

### Unfilled slots, stated without choosing a narrative

- T01/T02+T07 do not yet give a useful finite-sample/optimization guarantee for trained geometry; an estimator-specific row bound or a useful restricted regime is missing.
- E01/E02 versus E07/E08 use different dimension, minibatch/native updates, positive-pair budgets, negative conventions and context generation. The exact beta=1,lambda=0 custom-training trajectory matching exercise has not been run, so their difference has no isolated explanation.
- E11 affects the declining component under equal exposure. E08/E09 affect full literal-word2vec curves. Combining them does not identify one complete inverted-U mechanism.
- T04 and E04 delimit specificity/response claims. E13/E14 provide prediction, not a derivation of a norm response function.
- T06 is a complete obstruction in four dimensions but not a generic rank24nonidentification result or a novel-theorem claim established against the literature.
- Legacy uniform-start/regular controls and old retained-token-budget matching still need corrected reruns before scientific use.
- Exact-center/grid replays recover their data and check the implementation, but do not turn descriptive binned maxima into formal shape tests or establish generality across graph families.
- No parcel claims to explain the empirical PNAS inverted-U, demonstrate a new clustering method's superiority, or resolve every notebook's reproducibility status. Other catalog files cover those separate domains.
