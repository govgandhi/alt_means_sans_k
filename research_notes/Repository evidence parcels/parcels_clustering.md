# Legacy clustering and application parcels

Audit scope: all 48 notebooks from 2023-10-30 through 2025-01-14 plus the three archive/kmeans notebooks, their local scripts, and linked legacy figure assets. Notebook cell numbers below are **zero based**. The coverage manifest gives every relative path, SHA256, inspection depth and disposition. The numbered source index at the end links the actual notebooks.

These are independent pieces, not a proposed paper narrative. “Saved observation” means the exact output is preserved and its producing source has been inspected, **not** that absent HPC embeddings were retrained or that the saved kernel state is known. No large experiment was rerun. Where code and output disagree, the numerical observation is not assigned the current code's parameters. “Score” below is the repository's `calc_esim`; its plug-in independence baseline squares expected contingency counts and should not be advertised as an exact finite-sample permutation correction.

## C01 — A concrete clustering mechanism without prescribing the number of clusters

**Usable claim.** The implementation supplies a complete route from vector similarities to a partition: nearest-neighbor pairs are positive pseudo-labels, random pairs negative labels; a one-dimensional logistic classifier supplies a similarity threshold; local moves and aggregation cluster vectors using that threshold without specifying a final cluster count. For fixed vectors and positive classifier slope, the local move calculation corresponds to maximizing within-cluster sums of `z_i·z_j − rho`, with `rho = −intercept/slope`. Aggregation retains vector sums and original-node counts.

**Evidence.** N00/N20 source, `scripts/similarity_scores.py` functions `proposed_method_labels`, `louvain`, `_label_switching_`; original implementation repeated in N48/N50 and `archive/kmeans/mu_change_test.py`. Explicit self-contribution subtraction makes the move gain consistent with the pair objective. The sampler, candidate search, threshold fitting and greedy optimization are separate stages; this is implementation-backed mechanism, not a global optimality theorem.

**What it accomplishes.** Provides an actual algorithmic ingredient that can be connected to an interpretable pair score. C03 shows that not specifying K does not eliminate resolution choices. C06 explains why metric choice changes which pairs are used.

**Limits / missing step.** Nearest-neighbor count, negative ratio, classifier regularization and candidate graph remain choices. No theorem here guarantees true communities, optimality, or statistical calibration. Old `find_knn` treats every non-`dotsim` string as Euclidean, including calls labelled `cosine`; later versions normalize only the database, changing returned similarity scales. A publication algorithm needs one frozen version and an explicit objective/candidate-search contract. `scripts/clustering_methods.py` is empty, not a second implemented method.

## C02 — Recovery depends on graph regime; there is evidence for both success and failure

**Usable claim.** In retained LFR experiments, the proposed pipeline can recover planted communities more accurately than true-K k-means at low mixing, but the ordering reverses at higher mixing. Existing work does not establish uniform superiority or an advantage caused by community-size heterogeneity.

**Concrete evidence.** N24 cells 6–7 preserve all 57 scores per method: three samples at each of 19 mixing values, nominal N=10,000, mean degree 10, degree exponent 3, community-size exponent 1, minimum community 50, node2vec window 10/dimension 64, loaded from the `lfr_sadamori` files.

| Mixing | Proposed, all three saved samples | True-K k-means, all three saved samples |
|---|---|---|
| .10 | .991116, .998992, .989083 | .962716, .951105, .948721 |
| .50 | .531169, .433929, .487111 | .888521, .875715, .868542 |

The earlier 21-row `archive/kmeans/mixing_parameter_testrun.txt` similarly retains proposed/k-means scores 1/.869398 at mixing .20, .881717/.795913 at .70, and .609874/.774466 at .75. Its generation script specifies N=100,000 and mean degree 50, but the text lacks seed/manifests, so this assignment is provisional. Do not pool it with N24.

N19's separate community-size-exponent pilot yields:

| tau2 | Proposed | K-means |
|---|---:|---:|
| 1 | .872748 | 1 |
| 1.5 | .869914 | .945444 |
| 2 | .890779 | .956417 |

N19 nominally holds N=10,000, mean degree 50, mixing .2, dimension 64 while drawing fresh graphs. It is one graph per setting, not a controlled estimate of heterogeneity's causal effect. N34's later heterogeneity example retains proposed .913139 but no matched k-means score.

**What it accomplishes.** Concrete successful recovery cases plus a boundary on the method's utility; supplies targets for a theory of when thresholded similarity reflects communities. Contradicts a blanket “k-means fails but our method succeeds” narrative.

**Maturity / gap.** Source-audited saved output; missing original graph/vector/label files and pinned dependency versions. Algorithm imports were mutable. Early broad baselines also include oracle true-K initialization or ground-truth belief-propagation initialization and mistuned density-clustering parameters, so their rankings cannot establish a fair benchmark. Recover the exact input artifacts and method revision before reporting comparative performance as a manuscript result.

## C03 — The classifier sampling choices act as practical resolution controls

**Usable claim.** On saved fixed-embedding sweeps, changing the negative-pair proportion or the positive nearest-neighbor pool changes recovery and the number of recovered clusters substantially. These are **clustering-classifier negatives**, not SGNS training negatives.

N21 cell 7 holds 35,100,000 positive pairs and retains:

| Negative/positive count | Negative count | Proposed score | K-means score |
|---|---:|---:|---:|
| 1 | 35,100,000 | .986498 | .897784 |
| .1 | 3,510,000 | .951459 | .897784 |
| .01 | 351,000 | .923558 | .897784 |
| .001 | 35,100 | .894254 | .897784 |
| .0001 | 3,510 | .881586 | .897784 |

Source parameters: N=100,000, mean degree 50, mixing .1, node2vec dimension 64, window 10, walk length 80, 10 walks; 350 requested neighbors returns up to 351 including self. The classifier and local move randomness were not seeded; the labels dictionary depends on earlier kernel state.

N26 cell 17 independently retains a full 25-condition neighbor-count × negative-fraction table. Examples: 100 neighbors and fraction .1 produces score 1 and 67 clusters; 2,000 neighbors with fraction .001 produces score 0 and one cluster; at 2,000 neighbors, fraction 1 produces .886 and 51 clusters. At 1,000 neighbors, fraction .001→1 changes .675/34 clusters to .955/60 clusters. Adjacent output records 67 truth communities and 252,895 edges, inconsistent with the notebook's current mean-degree-5 parameter block; **do not attribute the grid to that current block**.

**What it accomplishes.** Demonstrates empirically that apparently “K-free” recovery has a resolution mechanism. Helps distinguish an embedding failure from a classifier-threshold failure. Supports studying the induced `rho`, not declaring the ratios principled from these trials. Depends on C01; provides a plausible downstream confound for C02.

**Limits / next step.** No uncertainty estimates, calibrated optimum, or reason to select one ratio universally. Recover the grid's input hash and log fitted slope/intercept across replicated samplers. N35's fixed-intercept/custom-gradient experiments do **not** solve this: two saved variants score 0, another .206699; source/output intercept settings conflict and custom summed gradients become huge. This is an unsuccessful prototype, not a validated threshold derivation.

## C04 — A diagnosed way k-means can split planted communities

**Usable claim.** In one saved node2vec embedding, some planted communities are split into k-means groups whose centroids remain almost aligned with the original community centroid. This is evidence of a mismatch between the resulting Euclidean partition and that particular ground truth, not proof that every split is caused by vector norms.

**Evidence.** N21 cells 17–24 list 30 split communities and their centroid cosines. For ground-truth community 34, cell 19 verifies that the union of k-means groups 65 and 258 equals the community; cell 23 gives cosines .9974 and .9973. Other retained split communities have much lower cosines (e.g. .5343/.5968/.4447/.4937/.5232/.3591), so the phenomenon is not universal. Cell 30 gives the difference between the norms of centroids 65 and 258 as −.0081977356: this is **not sufficient evidence of a large radial separation**. N23 repeats much of this analysis but has incompatible current graph parameters and reused scores; it is not an independent replication.

**What it accomplishes.** A concrete diagnostic/example motivating separate checks of directions, lengths and cluster identity. Can connect C02's errors to C06's geometry without asserting a complete mechanism.

**Maturity / gap.** Saved observation, original point-level arrays absent. No statement about degree dependence follows: the degree diagnostic errors, and another cell subtracts one from graph degree without demonstrating self-loops. A complete result would preserve the members and vectors for this split and compare within-community angular/radial variance against the k-means assignments.

## C05 — Normalizing the vectors changes the recovery curve, with a sign reversal

**Usable claim.** For a stored 200-pair LFR sweep, the normalized-vector/cosine pipeline achieves higher recovery than the raw-dot pipeline over intermediate mixing, but becomes worse at sufficiently high mixing. The result is conditional on this pipeline and does not establish that cosine is universally preferable.

**Evidence.** N36 cell 7 explicitly prints 200 rows: ten runs × twenty mixing values .05–1.00, evaluating both methods on each loaded embedding. The extracted CSV preserves every row; no graph digitization is involved. Nominal graph: N=10,000, mean degree 50, degree exponent 3, community-size exponent 1, minimum community 50, maximum degree floor(sqrt(10N)), maximum community ceil(sqrt(10N)); node2vec dimension 64, window 10, walk 80, ten walks.

| Mixing | Normalized mean | Raw-dot mean | Paired normalized wins / 10 |
|---|---:|---:|---:|
| .30 | .995554 | .999607 | 0 |
| .50 | .986210 | .945365 | 9 |
| .55 | .981382 | .868038 | 10 |
| .60 | .970890 | .843802 | 10 |
| .65 | .894916 | .673333 | 10 |
| .70 | .600843 | .479263 | 10 |
| .75 | .302821 | .333753 | 1 |
| .80 | .058839 | .120950 | 0 |

**Code meaning.** Normalization changes the pair features used to fit the classifier, candidate neighbors, and pair objective together. The normalized branch then uses dot products of unit input vectors and sums during aggregation: its objective is the sum of original pairwise cosines, not cosine between aggregate centroids. This distinction salvages the normalized-vs-raw comparison even though other metric branches are invalid. Separate random samplers mean it is matched by embedding, not matched by random seed.

**What it accomplishes.** A reasonably substantial saved empirical block linking norm treatment to usable community information. It can support a norm/angle distinction and a need to specify the decoder. It does not test whether norms themselves are at a training optimum, nor explain the degree–norm inverted-U.

**Limits / next step.** Source-audited saved output, not reproduced training. Recover exact vectors and frozen implementation to make this publishable. **Do not reuse the final composite figure blindly:** N36 cells 12–13 label `proposed_dot` as “Alt-Means – Euc”, while another dot curve comes from a separate older file. Euclidean/Manhattan branches also compare different quantities for positives and negatives. The clean cell-8 cosine/dot plot and extracted paired table are the defensible evidence.

## C06 — Similarity choice selects different neighbors; normalizing removes one distinction

**Usable claim.** Dot product, cosine similarity and Euclidean distance encode distinct neighbor preferences when vector norms vary; on unit vectors, Euclidean and cosine rankings agree because squared distance is `2 − 2 cosine`.

**Reproduced evidence.** N40 cell 0 fixes seed 42, five Gaussian clouds centered at (10,10), (30,10), (10,30), (30,30), (20,20), 100 points each, standard deviation .5. Query index 420 belongs to the fifth cloud. Recomputing its 50 neighbors with float32 NumPy gives:

| Metric | Counts from clouds 1,2,3,4,5 |
|---|---|
| Dot | 0,0,0,50,0 |
| Cosine | 13,0,0,20,17 |
| Euclidean | 0,0,0,0,50 |

The query is included if its metric selects it. Dot/Euclidean neighbor Jaccard is 0; cosine/Euclidean is .149425. The normalized distance identity holds numerically to max error 5.05e−7. These checks reproduce source calculations with NumPy rankings instead of FAISS; they are not a trained-network experiment.

**What it accomplishes.** A clean explanatory/control ingredient for why C03/C05 are substantive choices. It does not show which similarity is “correct” for network communities. This elementary geometry is not offered as a novel theorem.

**Related saved result / projection limit.** N40 cell 11 compares metric-neighbor overlaps for diagonal-Gaussian synthetic clouds fitted to community-wise 64D moments and their UMAP projection. Stored average Jaccards (dot/cos, dot/Euclidean, cos/Euclidean) are (.355271,.247347,.768940) in 64D and (.047164,.044618,.394908) after projection. This is a narrower claim that that visualization does not preserve metric-neighbor agreement; it is not a universal dimensionality effect or the original embedding itself. Cell 3 prints the **last node's** matrix, not an average; cell 9 has inconsistent index dimensions and must not be used. N38/N43 correlation heatmaps are exploratory companions, not extra replications.

## C07 — Pair-score distributions can be compared with ground-truth community structure

**Usable claim.** The repository contains a reusable diagnostic for within-community versus between-community distributions of cosine, dot and Euclidean scores, both over all pairs and restricted to graph edges. On two-block Laplacian embeddings with one retained coordinate, cosine necessarily collapses to the sign product ±1; this is dimensional algebra, not a surprising empirical discovery.

**Evidence and conditions.** N38/N39/N43 implement pair extraction and edge filtering. N39 explores 2/4/8-block SBMs (1,000 nodes per block, within-edge probability .1, between .04) using Laplacian dimension K−1 and node2vec dimension 64. Saved figures show distributions, but the underlying arrays are absent. Because K changes node count, degree and Laplacian dimension jointly, the panels do not isolate community number. Later cells reuse old `community_labels` after regenerating networks; their within/between selections are invalid until labels are refreshed.

**What it accomplishes.** A concrete way to ask whether a chosen pair score separates community membership before selecting a clusterer. Can be combined with C01's threshold interpretation and C06's unit-vector identity.

**Limits / gap.** The histogram “overlap area” implementation bins from the within-community range and silently drops between-community mass outside it while renormalizing; its reported overlap is not a valid full-support coefficient. Recompute on shared support with frozen arrays. N43 also has a stored 10,000×10,000 graph despite current N=1,000; do not attach that output to the visible parameters. This parcel is a diagnostic capability plus conditional algebra, **not a validated quantitative distribution-separation result**.

## C08 — The nearest-neighbor pseudo-label heuristic has a direct purity check

**Usable claim.** In a saved planted-partition/Laplacian example, the constructed nearest-neighbor positive set is predominantly within the planted groups; the subsequent partition has high agreement. This supplies empirical support for the pseudo-label heuristic in that setting, rather than a theorem that it operates at the detectability limit.

**Evidence.** N31 cell 14 prints within-pair fraction .9967201191; cell 16 gives score .9298770527. Source nominally uses N=10,000, 50 equal groups, average degree 50, mixing .7, Laplacian dimension 64, requested nearest neighbors 100 (101 including self). Positive edges are the undirected nearest-pair set minus randomly sampled negative pairs, with self-pairs not explicitly removed. N32 repeats essentially the same approach, recording within/between ratio 315.522637 and score .9349704. Despite its title, it introduces no independently implemented Potts method.

N31's saved mixing sweep (.70–.90) shows recovery degrading as its plotted between/within ratio rises; the figure marks `1 − 1/sqrt(mean degree)` but does not derive or verify an exact threshold. Sweeps over 100–500 neighbors draw fresh graphs rather than holding the graph fixed.

**What it accomplishes.** Connects an algorithmic assumption to an observable diagnostic. It can explain why a classifier has useful signal without establishing unsupervised generalization from pseudo-labels.

**Limits / gap.** Source-audited saved outputs, no raw pair table. The generator exits its connectivity retry loop even when disconnected, and fixed-neighbor self-pairs bias purity upward. Preserve sampled pairs, remove/report self-pairs, retain graph seeds and distinguish edge-weighted versus node-weighted purity before making a broad detection statement.

## C09 — Naively swapping clustering metrics is not a reliable test of metric suitability

**Usable claim.** The saved metric-changing implementations demonstrate that metric substitution changes outputs, but their objective/update inconsistencies prevent using those changes as evidence that a particular metric inherently improves or harms community recovery. This is a concrete methodological negative result from inspecting the implementations.

**Evidence.** N37/N42/N45/N46 reuse arithmetic centroid means for all metrics. Means are not the coordinatewise-median update for L1; cosine's constrained optimal representative requires the appropriate normalized sum. Dot-product “distance” is squared for initialization and best-run selection, which need not select the best dot-similarity objective. Euclidean mean updates are coherent, but the multi-metric comparison is not. In N44, the precomputed original-node cosine matrix is indexed by aggregate-node identifiers after merging; this cannot represent similarities between the new aggregates. Its reported cosine failures therefore do not establish that cosine is a bad community kernel.

**Retained observations, not metric conclusions.** N42 cell 4 stores scores Euclidean .962951, cosine .912792, dot .758122, Manhattan .944945 on its loaded example. Its later “misidentified nodes” use direct numeric label inequality instead of permutation-invariant matching, so the claimed 15.5% outlier fraction is invalid. N37's toy plot stores ARI .69/.92/.53/.70/.00 for Euclidean/cosine/dot/Manhattan/Jaccard; these remain outcomes of those specific implementations and one initialization, not optimized objective comparisons. N46 logs completed multi-run jobs but their external result files are not local.

**What it accomplishes.** Identifies exactly what cannot be used to decide between norm/angle decoders. C05 is a narrower salvageable normalized-vs-raw pair-objective comparison, not subject to the same invalid Euclidean branch. Missing step: implement objective-consistent alternatives and match initialization/termination controls, then recompute on the same inputs. No repair or new experiment was silently performed here.

**Separate geometric failure example.** N33 cell 6's saved three-ring plot visibly shows true-K k-means cutting rings into angular sectors and Alt-Means merging the two larger rings while fragmenting the inner ring. This is a valid illustration that neither pipeline recovers those concentric labels in that run. Radii/samples are unseeded, no agreement scores survive, and circles are not graph-derived embeddings; it cannot establish a network-recovery limit. N47's “inhomogeneity” notebook has broken/undefined plotting inputs and no outputs, so supplies no further evidence.

## C10 — Embedding hyperparameter maps are a recoverable experiment design, with limited surviving results

**Usable claim.** Existing figures record that the recovery curves can depend on embedding family, window and walk length; one saved dimension sweep appears comparatively insensitive across 32–512 dimensions. These are descriptive observations of surviving plots, not presently reproducible causal estimates.

**Evidence.** N15–N18 contain generation/evaluation loops over dimensions 32/64/128/256/512, five embedding families, walks 10/40/80/160/320, and windows including 10/20/50/100/250. The dimension and method PNGs in `results/Changing Embedding Dimension` and `results/Changing Embedding Method` were visually inspected. The dimension curves nearly overlap; the method figure varies by decoder. N22's abstract composite displays a markedly poorer walk-length-10 curve, and earlier recovery loss for wider windows in its window panel. **These concern clustering scores, not norm–degree slopes** and cannot substitute for the later controlled SGNS window experiments.

**Why limited.** Most `result_stream.csv` inputs live on an absent `/nobackup/gogandhi` filesystem. Plot titles say N=1,000 while several current sources specify N=10,000. Walk/window experiments use parameter-specific directories and generate new graphs inside those loops; those contrasts change graph draws as well as embedding settings. N17 retains an interrupted/missing-directory run. An early method comparison in N03 writes `emb_params['method'] == method` instead of assignment, so its five supposedly different methods are not a valid comparison; N16 uses the later real dispatch and is a separate lineage.

**What it accomplishes.** Supplies the experimental axes, existing plotting infrastructure, and concrete leads for recoverable results. The dimension figure can motivate a bounded robustness check; the context/window figure can motivate questions, not prove the later U-shape mechanism. Recover CSVs with input hashes, identify the figure-generating revision, and document graph/embedding reuse before promoting these panels.

## C11 — Image, text and multiplex extensions are separate application prototypes

These are distinct potential uses of the clustering machinery, not evidence for the network-embedding theory. Keeping them together prevents their existence from being mistaken for three validated applications.

| Prototype | What is actually present | What it can presently support | Exact obstacle |
|---|---|---|---|
| Dog images (N28–29) | ResNet18 average-pool vectors, 918 images from 10 breed folders; stored k-means .764450 vs proposed .169776 | Working feature-extraction/clustering route and a retained outcome requiring revalidation | Labels come from an unsorted glob while vectors come from sorted ImageFolder order; no filename join verifies alignment. Resizing/ToTensor omit pretrained normalization. Scores cannot yet establish an application comparison. |
| Text papers (N30) | Attempts to load large external paper vectors/keyword metadata | Data access and label-construction prototype only | Embedding load FileNotFound; stale shape output does not make data available. Sparse DataFrame conversion leaves object cells and `idxmax` displays all-zero labels; summed keyword memberships are not unique labeled-paper count. No valid clustering result. |
| Multiplex reconstruction (N25) | Two independent LFR layers on 1,000 vertices each, mean degree 6; randomly assigns overlapping edges to one layer; forms line graph, embeds it, clusters edge vectors | Concrete reduction of edge-layer assignment to clustering and qualitative failed pilot | No retained quantitative layer-recovery score; UMAP mixing alone does not prove indistinguishability. Edge reassignment changes the original overlap structure. Needs an edge-ID/layer-label table and recovery comparison. |

**Broader purpose.** These could test transfer beyond planted communities after their specific integrity gaps are fixed. None currently establishes general-purpose superiority or resolves the PRE theoretical question. A failure here is not evidence against network-specific theory without checking the representation and target labels.

## C12 — The engineering history provides reusable pieces, not an already reproducible end-to-end pipeline

**Usable asset.** N02/N27/N49 and `scripts/nets_and_embeddings.py` generate/load LFR networks and several embedding families; HPC scripts implement repeated sweeps and streaming CSV output; N06–N14 document generator, parallelization and GPU problems. N04/N07 are density-clustering smoke tests. N00/N20 are implementation walkthroughs. The `workflow` tree is an unfilled Snakemake/project template: its rules are commented out; it does not reconstruct the paper's analyses.

**Concrete limitations.** Cache names omit seed and some graph/walk parameters, so a filename alone cannot certify the intended input. Some parallel launchers iterate the string `cuda:1`, passing characters as device identifiers; notebook outputs include missing files, graph-tool ignored-argument warnings, and interrupted runs. Archive notebook N50 has identical sources to N00; archive `mu_change_test.py` is byte-identical to the notebook-folder script. N48/N49 are older path variants, not additional independent replications.

**Use.** Salvage the sampler, objective, diagnostics and result-stream format while retaining provenance warnings. No runtime/scalability result is justified by these logs alone. This parcel does not require repairing all historical code before writing: only the exact pieces selected for a manuscript need a clean frozen pipeline.

## Reproduction and raw evidence

Run `python3 extract_clustering.py` to extract every notebook source/output and PNG into `clustering_extracted` (stdlib only). It writes a separate extraction inventory, leaving the reviewed coverage manifest intact. Run `check_clustering_parcels.py` with NumPy to extract all quantitative tables and reproduce the small neighbor calculation. This audit used Python/NumPy versions recorded in `clustering_checks.json`; the full notebook environments are not reconstructed.

Machine-readable outputs: `clustering_normalization_200_pairs.csv`, `clustering_normalization_summary.csv`, `clustering_classifier_ratio.csv`, `clustering_resolution_grid.csv`, `clustering_legacy_mu.csv`, and `clustering_checks.json` (including the complete N24 dictionaries and split-centroid cosine list). These are saved-output extraction or explicitly labelled small reruns, not new evidence from large training.


## Notebook source index

- N00: [notebooks/20231030_result_replication/result_replication.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231030_result_replication/result_replication.ipynb>). Implementation and example with nonmonotone execution counts/mixed outputs; archive source duplicate.
- N01: [notebooks/20231108_changing_mu/Changing the mixing parameter.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231108_changing_mu/Changing the mixing parameter.ipynb>). Historical mixing sweep, external data; trace archive text separately.
- N02: [notebooks/20231108_changing_mu/creating and embedding LFR nets.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231108_changing_mu/creating and embedding LFR nets.ipynb>). Generation/loading prototype; no independent scientific result.
- N03: [notebooks/20231116_adding_alternative_methods/Adding Methods for Comparison.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231116_adding_alternative_methods/Adding Methods for Comparison.ipynb>). Method additions; method loop comparison uses == not assignment; broad benchmarking unfair oracle/default choices.
- N04: [notebooks/20231116_adding_alternative_methods/Testing DBSCAN.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231116_adding_alternative_methods/Testing DBSCAN.ipynb>). HDBSCAN smoke test on make_blobs, no transferable result.
- N05: [notebooks/20231116_adding_alternative_methods/testing_similarity_scores_scripts.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231116_adding_alternative_methods/testing_similarity_scores_scripts.ipynb>). Parallel scoring pipeline logs and plots; mutable external dependencies.
- N06: [notebooks/20231209_debugging_parallelizaton/LFR_network_creation_error.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231209_debugging_parallelizaton/LFR_network_creation_error.ipynb>). LFR generation failed with missing network.dat; no result on cause.
- N07: [notebooks/20231209_debugging_parallelizaton/Testing DBSCAN.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231209_debugging_parallelizaton/Testing DBSCAN.ipynb>). Single density-method smoke comparison; no tuned benchmark.
- N08: [notebooks/20231209_debugging_parallelizaton/experiment_2.1_10.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231209_debugging_parallelizaton/experiment_2.1_10.ipynb>). Interrupted generation/scoring; filename not source parameters.
- N09: [notebooks/20231209_debugging_parallelizaton/experiment_2.1_5.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231209_debugging_parallelizaton/experiment_2.1_5.ipynb>). Current parameters/output-folder/table disagree; retain only provenance warning.
- N10: [notebooks/20231209_debugging_parallelizaton/experiment_3_10.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231209_debugging_parallelizaton/experiment_3_10.ipynb>). Normalized embedding re-evaluation; missing CSV and stale result table.
- N11: [notebooks/20231209_debugging_parallelizaton/experiment_3_5.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231209_debugging_parallelizaton/experiment_3_5.ipynb>). Variant of normalized re-evaluation; source k5; missing CSV and stale table.
- N12: [notebooks/20231209_debugging_parallelizaton/experiment_3_50.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231209_debugging_parallelizaton/experiment_3_50.ipynb>). Variant of normalized re-evaluation; source k50; missing CSV and stale table.
- N13: [notebooks/20231209_debugging_parallelizaton/testing_similarity_scores_scripts_no_parallel.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231209_debugging_parallelizaton/testing_similarity_scores_scripts_no_parallel.ipynb>). Serial debugging; parameters/output folder and returned status disagree.
- N14: [notebooks/20231209_debugging_parallelizaton/testing_similarity_scores_scripts_parallel.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231209_debugging_parallelizaton/testing_similarity_scores_scripts_parallel.ipynb>). Parallel debugging; no controlled serial/parallel scientific comparison.
- N15: [notebooks/20231210_varying_embeddings/Changing Embedding Dim.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231210_varying_embeddings/Changing Embedding Dim.ipynb>). Dimension design and surviving artifact, external CSV absent.
- N16: [notebooks/20231210_varying_embeddings/Changing Embedding Methods.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231210_varying_embeddings/Changing Embedding Methods.ipynb>). Later embedding family dispatch; artifact survives, CSV absent.
- N17: [notebooks/20231210_varying_embeddings/Changing Embedding Walk Length.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231210_varying_embeddings/Changing Embedding Walk Length.ipynb>). Walk-length design; parameter-specific graph draws; incomplete run.
- N18: [notebooks/20231210_varying_embeddings/Changing Embedding Window Length.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231210_varying_embeddings/Changing Embedding Window Length.ipynb>). Window design; parameter-specific graph draws; no causal fixed-graph test.
- N19: [notebooks/20231222_understanding_code/Varying_tau2.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231222_understanding_code/Varying_tau2.ipynb>). Three explicit tau2 score pairs; fresh graph each, no replications.
- N20: [notebooks/20231222_understanding_code/modifying the algorithm.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20231222_understanding_code/modifying the algorithm.ipynb>). Annotated implementation; no additional independent experiment.
- N21: [notebooks/20240102_visualizing_different_embeddings/Changing Number of Negative Samples.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240102_visualizing_different_embeddings/Changing Number of Negative Samples.ipynb>). Negative classifier ratio table and split-centroid diagnostics retained.
- N22: [notebooks/20240102_visualizing_different_embeddings/Figure 1 for Abstract.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240102_visualizing_different_embeddings/Figure 1 for Abstract.ipynb>). Abstract composition of earlier external CSVs; no independent replication.
- N23: [notebooks/20240102_visualizing_different_embeddings/Properties of misclassified clusters.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240102_visualizing_different_embeddings/Properties of misclassified clusters.ipynb>). Split diagnostics largely repeat N21 with inconsistent current graph parameters.
- N24: [notebooks/20240109_netsci_abstract_figures/Plots from sadamori data.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240109_netsci_abstract_figures/Plots from sadamori data.ipynb>). 57 scores each proposed and kmeans survive; exact dictionaries extracted.
- N25: [notebooks/20240110_multiplex_reconstruction/Reconstructing Multiplex networks without prior information.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240110_multiplex_reconstruction/Reconstructing Multiplex networks without prior information.ipynb>). Line-graph multiplex prototype; no retained quantitative recovery score.
- N26: [notebooks/20240215_snakemake/Investigating underperformance for 10000N nets.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240215_snakemake/Investigating underperformance for 10000N nets.ipynb>). 25-condition resolution grid survives; execution-state graph parameters uncertain.
- N27: [notebooks/20240215_snakemake/generating_nets.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240215_snakemake/generating_nets.ipynb>). Unexecuted generation scaffold, not completed workflow.
- N28: [notebooks/20240226_image_embeddings/Doggo Data.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240226_image_embeddings/Doggo Data.ipynb>). Dog image loading/inspection, no clustering claim.
- N29: [notebooks/20240226_image_embeddings/Doggo Embeddings.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240226_image_embeddings/Doggo Embeddings.ipynb>). Dog image embedding prototype; label alignment and normalization unresolved.
- N30: [notebooks/20240227_text_embedding_sos/Getting Embedding Data of papers.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240227_text_embedding_sos/Getting Embedding Data of papers.ipynb>). Text pilot blocked by missing embeddings and invalid sparse labels.
- N31: [notebooks/20240322_testing_heuristic/Testing Heuristic.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240322_testing_heuristic/Testing Heuristic.ipynb>). Heuristic pair-purity and score observations; plot sweep but not threshold theorem.
- N32: [notebooks/20240322_testing_heuristic/Testing Potts Model.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240322_testing_heuristic/Testing Potts Model.ipynb>). Copy of heuristic analysis, no distinct implemented Potts objective.
- N33: [notebooks/20240426_kmeans_faults/Ways kmeans fails.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240426_kmeans_faults/Ways kmeans fails.ipynb>). Unseeded sphere/ring examples; ring failure visually inspected.
- N34: [notebooks/20240426_kmeans_faults/alt_means_ootb.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240426_kmeans_faults/alt_means_ootb.ipynb>). Out-of-box helper import/global-state failures; one proposed score but no matched comparator.
- N35: [notebooks/20240513_changing_binary_classifier/Modifying Logistic Regression.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240513_changing_binary_classifier/Modifying Logistic Regression.ipynb>). Fixed-intercept/custom-gradient unsuccessful; no validated classifier improvement.
- N36: [notebooks/20240809_changing_clustering_metric/Changing Alt-Means Metric.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Changing Alt-Means Metric.ipynb>). 200 explicit paired cosine-normalized/raw-dot scores; good narrow comparison, final composite mislabels raw dot as Euclidean.
- N37: [notebooks/20240809_changing_clustering_metric/Changing K-Means Metric.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Changing K-Means Metric.ipynb>). Custom metric kmeans violates some update objectives; toy plot inspected.
- N38: [notebooks/20240809_changing_clustering_metric/Correlation of distances when calculating metrics.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Correlation of distances when calculating metrics.ipynb>). Metric correlations/distributions; overlap-support error; no raw arrays.
- N39: [notebooks/20240809_changing_clustering_metric/How does the pairwise distribution of distance scores look.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/How does the pairwise distribution of distance scores look.ipynb>). SBM size/dimension/family distribution exploration; stale labels in later cells.
- N40: [notebooks/20240809_changing_clustering_metric/Making plot to show different metric neighbors.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Making plot to show different metric neighbors.ipynb>). Fixed-seed nearest-neighbor example rerun; dimensional projection saved matrices audited.
- N41: [notebooks/20240809_changing_clustering_metric/Pairwise distance distribution for modified kmeans.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Pairwise distance distribution for modified kmeans.ipynb>). Single empty cell; no result.
- N42: [notebooks/20240809_changing_clustering_metric/Testing Outliers of Dot Similarity.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Testing Outliers of Dot Similarity.ipynb>). Custom metric comparison; outlier classification uses arbitrary label IDs.
- N43: [notebooks/20240809_changing_clustering_metric/Why does embedding behave weirdly for cosine sim.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Why does embedding behave weirdly for cosine sim.ipynb>). Correlation/distribution duplicate lineage; source/output size conflict.
- N44: [notebooks/20240809_changing_clustering_metric/Why does metric mismatch matter - Alt-Means.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Why does metric mismatch matter - Alt-Means.ipynb>). Invalid aggregate cosine matrix indexing; no fair metric conclusion.
- N45: [notebooks/20240809_changing_clustering_metric/Why does metric mismatch matter.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/Why does metric mismatch matter.ipynb>). Custom metric SBM illustration; no raw numerical result beyond plot.
- N46: [notebooks/20240809_changing_clustering_metric/modified kmeans lfr testing.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20240809_changing_clustering_metric/modified kmeans lfr testing.ipynb>). Metric-kmeans sweeps executed per logs; missing external result CSV; objective/selection bugs.
- N47: [notebooks/20250114_inhomogeneity_of_clusters/Showing Inhomogeneity of Clusters.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20250114_inhomogeneity_of_clusters/Showing Inhomogeneity of Clusters.ipynb>). Incomplete broken plot, no saved result.
- N48: [archive/kmeans/Changing the mixing parameter.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/archive/kmeans/Changing the mixing parameter.ipynb>). Older implementation/path variant of mixing sweep, not extra replication.
- N49: [archive/kmeans/creating and embedding LFR nets.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/archive/kmeans/creating and embedding LFR nets.ipynb>). Older generation/path variant, no independent result.
- N50: [archive/kmeans/result_replication.ipynb](</Users/fjb5wj/Documents/alt_means_sans_k/archive/kmeans/result_replication.ipynb>). Cell sources identical to N00, not independent evidence.

## Audit output links

- [coverage_clustering.json](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/coverage_clustering.json>)
- [clustering_checks.json](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_checks.json>)
- [clustering_normalization_200_pairs.csv](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_normalization_200_pairs.csv>)
- [clustering_normalization_summary.csv](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_normalization_summary.csv>)
- [clustering_classifier_ratio.csv](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_classifier_ratio.csv>)
- [clustering_resolution_grid.csv](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_resolution_grid.csv>)
- [clustering_legacy_mu.csv](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/clustering_legacy_mu.csv>)
- [check_clustering_parcels.py](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/check_clustering_parcels.py>)
- [extract_clustering.py](</Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Repository evidence parcels/extract_clustering.py>)
