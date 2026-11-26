# SGNS saturation: mechanism and size-scaling evidence

The [November 26 follow-up](why_embedding_norms_peak.html#contexts) recovered all 76 missing ordinary-walk values. Across the same 35 regular-graph sweeps, the largest sampled balanced norm occurred at degree two under actual walks and at an interior degree under the imposed mixture. The initial numerical record below is preserved.

SGNS can have an inverted-U norm curve at its exact optimum, without a training schedule or stochastic updates.
In a controlled context-mixture model, the peak follows the size of the context pool: the network under global mixing, or the community under local mixing.
The same mechanism does not explain a growing hub automatically: none of the 18 fixed-background hub sweeps produced a qualifying raw-norm peak at the unrestricted SGNS optimum.
The rank-16 controls produced three qualifying peaks across 36 curves, all at degree two.

![SGNS saturation and the hub control](../results/sgns_saturation/sgns_saturation.png)

[PDF figure](../results/sgns_saturation/sgns_saturation.pdf) · [every hub size cell and initialization](../results/sgns_saturation/hub_grid.png) · [protocol and disclosed amendments](sgns_saturation_protocol.md)

The [globally centered hub-norm grid](../results/sgns_saturation/hub_centered_grid.png) checks the alternative origin suggested by centered community rays.

## 1. The SGNS mechanism

Let c_i > 0 be center exposure, P_ij the conditional context probability, q_j > 0 the negative proposal, and k the number of negatives.
The standard, collision-allowing SGNS loss for score m_ij is

$$
\ell_{ij}=c_iP_{ij}\log(1+e^{-m_{ij}})+kc_iq_j\log(1+e^{m_{ij}}).
$$

When P_ij > 0, its unique unrestricted score optimum is

$$
M^*_{ij}=\log\frac{P_{ij}}{kq_j}.
$$

This score-factorization starting point is established work; see [Levy and Goldberg (2014)](https://papers.nips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html).
Exposure cancels from this unrestricted optimum but weights a rank-constrained fit.
Our fits retain stationary center exposure.

Use a regular, undirected graph on S nodes, degree d, uniform q = 1/S, and the explicit context model

$$
P=\beta A/d+(1-\beta)J/S,\qquad 0<\beta<1.
$$

A fraction beta of contexts come from neighbors; the rest come from a fully mixed background.
This is an exact SGNS context model.
It also approximates geometric-window walks when mixing after the first step is sufficiently fast; it does not approximate a slowly mixing graph uniformly over degrees.

Writing p = d/S and c = beta/(1-beta),

$$
M^*=m_0J+\Delta(p)A,\qquad
m_0=\log\frac{1-\beta}{k},\qquad
\Delta(p)=\log(1+c/p).
$$

There are more distinct neighbors as d increases, while each neighbor's log contrast decreases.
With H = I-J/S, the exact centered squared score variation is

$$
\frac{\|(M^*H)_{i,:}\|^2}{S}
=p(1-p)\left[\log(1+c/p)\right]^2
\equiv F(p).
$$

The three terms have separate meanings: p counts occupied context positions, 1-p measures remaining contrast with unoccupied positions, and the squared logarithm accounts for probability dilution across neighbors.
F approaches zero at both p = 0 and p = 1.
For a loopless complete graph, p = 1-1/S; the excluded self-context leaves a finite-size remainder.

Score variation alone is insufficient to conclude that embedding norms peak.
There is an exact bridge here.
Fix the balanced factorization M = UV^T, so that for symmetric M the input Gram matrix is |M|.
If lambda_2,...,lambda_S are the nonconstant adjacency eigenvalues, the average squared distance from the embedding centroid is

$$
\overline{r_{\mathrm{centered}}^2}
=\frac{\Delta(p)}{S}\sum_{\ell=2}^{S}|\lambda_\ell(A)|.
$$

The raw squared norm adds the common-coordinate term |m_0+p Delta|.
For the vertex-transitive circulant graphs used here, all node norms equal the average.
These identities hold exactly and require no optimization.

For a random circulant graph at moderate density, a Gaussian approximation to its nonconstant spectrum gives

$$
\overline{r_{\mathrm{centered}}^2}
\simeq\sqrt{\frac{2}{\pi}}\sqrt{S}\sqrt{F(p)}.
$$

This spectral approximation predicts the peak by maximizing F, and predicts the S^(1/4) norm scaling in panel A.
It is not an exact statement for each finite graph.
For beta = 1/2, the stationary equation is

$$
(1-2p)\log(1+1/p)=\frac{2(1-p)}{p+1},
\qquad p_*\simeq0.140208.
$$

The derivative was verified with SymPy; the Fourier identities were checked against independent dense factorizations.
The constant 0.140208 depends on the context-mixture weight and the stated spectral approximation.
It is not a universal SGNS constant.

## 2. Community size enters through the context distribution

For K = n/s equal blocks, let B indicate membership in the same block and let A contain only within-block edges of degree d.
Use

$$
P=(1-\tau)\left[\beta A/d+(1-\beta)B/s\right]+\tau J/n.
$$

The global-context fraction tau makes all scores finite.
This is an explicit controlled context model on isolated blocks; it is not an ordinary walk on a connected simple graph.
The neighborhood contrast becomes

$$
\Delta_s=\log(1+c_{\mathrm{eff}}/p),\qquad p=d/s,\qquad
c_{\mathrm{eff}}=
\frac{(1-\tau)\beta}{(1-\tau)(1-\beta)+\tau s/n}.
$$

For small tau, c_eff is almost independent of n.
The exact norm of the component remaining after subtraction of the block centroid uses the same adjacency spectral formula with S replaced by s.
Its predicted peak is therefore approximately 0.14s for beta = 1/2.

This calculation separates the community direction from within-community variation.
Writing gamma for the difference between the within-block nonneighbor score and the outside-block score, the squared community-centroid component is

$$
r_{\mathrm{community}}^2=(1-1/K)(\gamma+p\Delta_s).
$$

It increases with p because

$$
\frac{d}{dp}\left[p\log(1+c/p)\right]
=\log(1+c/p)-\frac{c}{p+c}>0.
$$

In this model, the inverted U belongs to variation within a community, while community separation persists.
A claim that the full norm measures community strength would conflate these components.

## 3. What the experiments establish

All exact calculations use k = 5 and balanced factors.
An interior maximum qualifies only if it exceeds both endpoint norms by at least 5% of its height.
Peak locations are measured on the frozen degree grids.

| Experiment | Result | Scope |
|---|---|---|
| Global context mixture, n = 128 through 8192, five seeds per size | 35/35 raw-norm curves have qualifying peaks; fitted scaling d_peak proportional to n^1.063, seed-bootstrap interval 0.992–1.108 | An SGNS optimum can have a structural norm peak without training |
| Local context mixture, s = 128, 256, 512 crossed with n = 1024, 2048, 4096 | 45/45 within-community residual curves qualify at tau = 0.01; scaling exponent for s is 1.152, interval 0.946–1.332; peak locations are identical across n on this grid | Community-size scaling for the specified norm component and context model |
| Initial smaller local pools | At tau = 0.01, 24/45 curves qualify; none at s = 32 | The larger-pool experiment is a disclosed follow-up, and the finite-size failures remain in the data |
| One growing hub in a fixed simple SBM background, n = 128, 256, 512 crossed with s = 32, 64; three seeds per cell | 0/18 qualifying raw-norm peaks for geometric windows; 0/18 for uniform windows of lags 1–10 | Filling a hub's neighborhoods does not by itself generate the full U in these exact SGNS optima |
| Rank-16 expected SGNS, two starts per hub target | 3/36 qualifying raw-norm curves; all peaks at degree two | No robust network-size or community-size peak scaling in this fitting control |
| Globally centered hub norms | 5/18 exact geometric-window curves, 1/18 exact window-10 curves, and 5/36 fitted curves qualify; every qualifying peak is at degree 2–7 | Changing the origin produces some small-degree peaks, without a consistent size law across the factorial grid |

The bootstrap resamples the five graph seeds jointly across sizes; its intervals describe seed variation in these ensembles.
The local n coefficient is zero to numerical precision because all three network sizes give identical grid maxima; this does not estimate a universal zero effect.
The local peak fractions range from 0.102 to 0.203 across seeds and community sizes.

The hub intervention holds the background edges fixed and adds distinct neighbors in a nested order, initially favoring the hub's community.
Its own degree deliberately changes, and selected neighbors' degrees and stationary noise change accordingly.
Once the local pool is exhausted, additional edges must reach outside it.
Panel F shows the resulting loss of alignment with the hub's community in the centered embedding; it does not establish a sharp universal angular threshold.

The earlier fixed-degree proposal would instead preserve every node's degree while rewiring edges to change community mixing.
That can isolate mixing, but community recovery across mixing regimes is already central to [Kojaku et al. (2024)](https://arxiv.org/html/2306.13400v2).
The present test asks whether a norm extremum follows a physical size scale under two different degree interventions.

## 4. Numerical checks and limitations

- There are 564 exact hub evaluations across the two kernels, with no support failures and a maximum discrepancy of 1.34e-15 between evaluated loss and the analytic unrestricted optimum.
- There are 282 geometric-window hub targets and 564 rank-16 fits.
  Of those fits, 447 meet the prespecified gradient and final norm-drift criteria; 117 remain unresolved at the iteration cap.
  Both starts pass on 187 targets.
  The starts' balanced hub norms differ by less than 5% on 258/282 targets; the median difference is 1.02%, and the largest is 53.4%.
  These controls do not prove a unique rank-constrained optimum.
- The initial and extended geometric-circulant calibrations together retain 76 failed numerical evaluations at very small context probabilities.
  Incomplete curves are explicitly ineligible for a global-peak claim, even if their resolved portion has a peak.
  The headline size-scaling estimates use the complete context-mixture calculations.
- The local result concerns the component after subtraction of its community centroid.
  The files also retain raw and globally centered norms and the community component.
  The figure labels the component to prevent substitution of one norm definition for another.
- Uniform multiplication of all edge weights changes weighted degrees but leaves random-walk contexts, stationary noise, and SGNS targets unchanged; a test verifies this negative control.
  The mechanism concerns distinct context occupancy, not edge-count scaling alone.
- These are standard collision-allowing SGNS experiments.
  Gensim's collision skipping, finite corpus, subsampling, and approximate/clipped updates are outside this implementation.
  The controlled mixtures, regular-graph density sweeps, and single-hub interventions also differ from a heterogeneous graph containing many hubs simultaneously.

## 5. Implication for the paper

The defensible mechanism is **saturation of distinct context profiles**.
SGNS's logarithmic probability dilution competes with the number of distinct contexts and the remaining unoccupied fraction.
The relevant capacity can be n or s, depending on where the context distribution mixes.

The calculations provide an exact score decomposition, an exact bridge to balanced embedding norms, and a conditional size-scaling prediction that succeeds in its controlled setting.
They also show why a structural downturn does not suffice to explain an observed inverted U.
The current growing-hub evidence supports the downturn and loss of community alignment; it leaves the rising branch of the manuscript's curve unexplained.

A broader paper could organize its claims around the shared offset, community centroids, and within-community variation, and ask which component carries degree information in each regime.
The exact spectral formula and the separation of the two saturation mechanisms are candidate contributions.
Their bibliographic novelty has not been established by an exhaustive literature review.
This experiment does not justify describing every observed norm peak as a network-size or community-size law.

## Reproduction and artifacts

From the repository root, using the pinned requirements:

```bash
uv run --no-project --with-requirements analysis/sgns_saturation_requirements.txt python -m pytest -q tests/test_sgns_saturation.py
uv run --no-project --with-requirements analysis/sgns_saturation_requirements.txt python scripts/sgns_saturation.py calibration
uv run --no-project --with-requirements analysis/sgns_saturation_requirements.txt python scripts/sgns_saturation.py calibration-large
uv run --no-project --with-requirements analysis/sgns_saturation_requirements.txt python scripts/sgns_saturation.py hub --workers 3
uv run --no-project --with-requirements analysis/sgns_saturation_requirements.txt python scripts/sgns_saturation.py fit --workers 3
uv run --no-project --with-requirements analysis/sgns_saturation_requirements.txt python scripts/sgns_saturation.py summary
uv run --no-project --with-requirements analysis/sgns_saturation_requirements.txt python scripts/plot_sgns_saturation.py
```

The hub and fit stages resume by skipping completed output files.
For an independent rerun, pass the same fresh `--output` directory to every stage and the plotting script.
The saved-artifact test checks the repository's default output directory; the other tests do not require artifacts.

- `results/sgns_saturation/calibration*.json.gz`: all calibration curves and numerical failures, including the small-pool failures and all three tau settings.
- `results/sgns_saturation/hub/`: every exact hub readout, target and adjacency hashes, neighbor orders, and connected-background rejection counts.
- `results/sgns_saturation/fit/`: both initializations, losses, gradients, restart drift, and context reconstruction error for every fit.
- `results/sgns_saturation/factors/`: all 32 fitted factor pairs for n = 256, s = 64, seed = 0, with hashes checked against the records.
- `summary.json` and `figure_metrics.json`: peak classifications, fit stability, start agreement, and scaling estimates.

Artifacts retain file hashes captured during the run.
The protocol subsequently gained the disclosed numerical and size-extension amendments, and the code received reporting and formatting changes; the hub generation and fitting procedure remained unchanged.

Validation completed: 14 tests passed, including independent gradients, dense-versus-Fourier identities, direct walk-series checks, and saved-factor objective checks.
Ruff checks passed; both nontrivial derivatives were verified with the math-verification skill's SymPy helper.
