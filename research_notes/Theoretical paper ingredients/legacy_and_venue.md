# Legacy geometry, clustering, and PRE fit

## What usable ingredients exist outside the recent norm experiments?

### Takeaway
The repository contains a substantial older research direction: separating radial and directional information and matching the embedding's training similarity to the downstream clustering geometry. This is valuable motivation and experimental infrastructure, but the inspected legacy results are exploratory rather than a ready, reproducible empirical contribution.

### Cited Findings
- The metric-comparison notebook explicitly compares dot, Euclidean, and cosine training with modified clustering metrics. A saved one-network example has mixed winners: Euclidean-trained embeddings with Euclidean clustering score 0.9925, whereas cosine-trained embeddings with cosine clustering score 0.9516. These are saved exploratory outputs, not rerun or verified benchmark estimates. They do not establish that cosine–cosine always wins. The notebook uses true community count for K-means. [Notebook, cells 7–15](/Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20250219_changing_n2v_metric/Modded%20K-Means%20on%20Modded%20N2V%20-%20ember%20final.ipynb)
- The custom clustering implementation averages raw vectors for every metric, uses squared chosen distances for initialization, and selects restarts with squared minimum distances even for negative dot-product scores. Thus its metric variants are not automatically optimizers of corresponding well-defined spherical or dot-product objectives. This is a concrete reason to audit algorithms before interpreting the comparison as a geometric law. [Same notebook, CustomKMeans cell 7](/Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20250219_changing_n2v_metric/Modded%20K-Means%20on%20Modded%20N2V%20-%20ember%20final.ipynb)
- The shared metric-change script computes unit-normalized X and immediately replaces it with raw embeddings; belief propagation receives ground-truth initial memberships, and several comparators receive true community counts. These are materially different information budgets, not a clean unknown-community-count comparison. [Script lines 313–361](/Users/fjb5wj/Documents/alt_means_sans_k/scripts/clustering_method_metric_change.py:313)
- A spherical-manifold notebook evaluates same-community classification using dot products, cosine, normalized Euclidean distance, and norm differences. Saved examples show angular/dot AUC 0.83–1.0 while norm-difference AUC is near 0.5. However later cells load a new pickle into `emb` while scoring still uses `embeddings`; file names also switch runs. These stored results cannot safely support a general empirical claim without reconstructing inputs and execution order. [Notebook cells 2–7](/Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20250210_modding_node2vec/N2V%20on%20Spherical%20Manifold.ipynb)
- The effective-rank notebook asks whether better cosine performance reflects lower intrinsic dimensionality and whether this can identify a detectability limit without clustering. It computes covariance entropy effective rank and PCA 95%-variance dimension over LFR mixing levels, average-degree settings 5/10/50, and ten nominal runs. Saved output explicitly skips many empty embeddings. Inputs are hardcoded `/nobackup/...` files, and the inspected checkout has no root data directory. It is an analysis prototype, not a demonstrated detectability theorem. [Notebook](/Users/fjb5wj/Documents/alt_means_sans_k/notebooks/20250312_why_cosine/Effective%20rank%20hypothesis.ipynb)
- The repository's workflow/Snakefile is a commented template, not an executable reproduction pipeline for these older experiments. [Workflow](/Users/fjb5wj/Documents/alt_means_sans_k/workflow/Snakefile)

### Inferences
- Broad ingredient: **task-relevant versus nuisance geometry**. Norms may carry exposure/degree while directions carry community information; normalization may help one task while discarding useful information for another. This is a coherent application of the present theory, but the legacy code does not yet establish it for trained SGNS.
- Broad ingredient: **matching the objective to the downstream geometry**. Changing training similarity is more than changing a clustering distance; it changes the optimization problem. A theory-driven comparison could be useful, but should be separated from an interpretability paper unless it supplies a single decisive consequence.
- Broad ingredient: **effective dimension as a structural diagnostic**. Interesting future hypothesis, currently lacking a link between spectrum, communities, noise, and threshold behavior. It competes with, rather than completes, the present norm-interpretability narrative if pursued fully.
- A bounded complement would be a corrected, paired raw-versus-balanced-versus-normalized community-recovery test on a controlled model, with identical information budgets and fixed scores/training where appropriate. Do not claim this experiment has been performed by the older notebooks.

### Gaps
- No clean-checkout reproduction of the legacy benchmark was performed; unavailable hardcoded input datasets and notebook state prevent accepting stored numerical values as final results.
- Unknown-K algorithm novelty/performance, robust cosine superiority, and detectability-transition claims are not established by inspected evidence.

## Can angular recovery or hyperbolic geometry supply a theoretical core?

### Takeaway
The angular direction is a meaningful separate candidate core, but presently less mature than the norm-interpretability story. The repository provides suggestive examples and an existing spectral-theory bridge; it does not establish a mapping from SGNS geometry to latent hyperbolic angles.

### Cited Findings
- SBM and LFR notebooks compare Mercator hyperbolic angles with node2vec similarities. Stored angular correlations are approximately Pearson 0.729/Spearman 0.577 for one SBM example and 0.474/0.415 for one LFR example; stored radius-versus-norm correlations are weak. These are descriptive single-example outputs, sensitive to centering, transformations and node-order alignment, not a correspondence theorem. [SBM notebook](/Users/fjb5wj/Documents/alt_means_sans_k/are_angles_important/SBM%20testing.ipynb); [LFR notebook](/Users/fjb5wj/Documents/alt_means_sans_k/are_angles_important/LFR%20Testing.ipynb)
- The standalone angular-synchronization demonstration generates true random angles, supplies noisy signed pairwise angle differences, and recovers aligned angles. It does not infer the required signed angle differences from node2vec cosine similarities. [Notebook cells 0–3](/Users/fjb5wj/Documents/alt_means_sans_k/are_angles_important/Angular%20Synchronization.ipynb)
- The earlier spectral-transfer investigation gives an attributed route from population community rays to finite-sample normalized-adjacency recovery under dense-enough DCSBM, fixed rank, bounded heterogeneity and spectral gap. It explicitly says this is an application of existing theory, not a new concentration theorem or SGNS result. It also identifies a checked first-order normalization perturbation that is radial rather than angular, while leaving adjacency noise and higher-order remainders uncontrolled. [Investigation](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/issue28_spectral_transfer/findings.md); [Checks](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/issue28_spectral_transfer/check_transfer.py)

### Inferences
- **Why normalization can reveal communities** is an explanatory foundation available now at the population spectral level. It is established background/application, not sufficient standalone novelty.
- A more ambitious core, **which aspects of learned geometry survive nuisance degree and training effects**, could join radial and angular questions. However one must test/prove angular stability too; norm instability does not imply angle stability.
- A hyperbolic mapping requires demonstrating that learned similarities actually admit a circle representation, resolving unsigned-angle/reflection information, and testing beyond planted dense communities. High-dimensional community rays need not lie on S1. Current synchronization examples do not solve these gaps.

### Gaps
- No theorem connecting the current SGNS score/factorization results to hyperbolic angle recovery or a reliable unknown-K clustering procedure was found.
- The novelty and complete stochastic remainder for the first-order radial perturbation lead have not been established.

## What does PRE and the named collection require?

### Takeaway
The subject is plausibly in PRE's scope, but theory plus simulations plus topical fit is not an acceptance recipe. The official criteria also ask for a significant, substantive contribution and interest to PRE readers.

### Cited Findings
- PRE explicitly includes networks and complex systems as well as computational physics, machine learning and AI. Its criteria require adding knowledge, a high-quality significant contribution, and an authoritative substantive addition to the literature. [Official PRE scope and criteria](https://journals.aps.org/pre/about)
- PRE welcomes detailed research articles and longer papers providing depth and authority; it does not state that every manuscript must pair a theorem with simulations. [Official PRE description](https://journals.aps.org/pre/about)

### Inferences
- For this paper the most convincing theoretical contribution would identify an interpretable structural quantity or a precise boundary where objective fitting ceases to determine that quantity, followed by experiments directly testing that boundary. A collection of correct known decompositions plus descriptive curves is less compelling.
- Conditional on the user's collection description, explaining learned representations through a controlled network model is a natural network-science-for-understanding-AI framing; promising applicability should not be presented as verified collection-specific acceptance guidance.

### Gaps
- Searches for the exact title and inspection of the official PRE collections page did not locate an official announcement for “Network Science for Understanding AI.” The named editors, detailed call, deadlines and any special criteria remain unverified in this search. [Official collection listing inspected](https://journals.aps.org/pre/collections)
