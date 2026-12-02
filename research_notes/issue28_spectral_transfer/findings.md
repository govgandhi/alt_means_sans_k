# Spectral transfer feasibility for issue 28

Option 1 is feasible as an application of existing spectral-clustering theory. It can justify the transfer of the manuscript's population radius and direction results to an empirical normalized-adjacency embedding. It does not establish a new concentration theorem, a universal low-degree disadvantage in angular accuracy, or a result about trained SGNS. The main manuscript and bibliography have not been changed by this exploration.

## The estimator and the closest result

Use the full, unweighted set of K eigenvectors associated with the K largest absolute eigenvalues of

\[
\widehat S=\widehat D^{-1/2}A\widehat D^{-1/2}.
\]

The reference is the manuscript's proxy
\(S=\mathcal D^{-1/2}\Omega\mathcal D^{-1/2}\), with
\(\Omega=\Theta ZBZ^\top\Theta\) and \(\delta_i=(\Omega\mathbf1)_i\).
The population row norm is
\(\rho_i=\sqrt{\theta_i/s_{g_i}}\).

Su, Wang, and Zhang, *Strong Consistency of Spectral Clustering for Stochastic Block Models*, IEEE Transactions on Information Theory 66(1), 324–338 (2020), DOI [10.1109/TIT.2019.2934157](https://doi.org/10.1109/TIT.2019.2934157), is the closest source. Theorem 3.5 and Corollary 3.1 of the [May 2019 preprint](https://arxiv.org/pdf/1710.06191#page=18) control relative row error and normalized directions for the degree-corrected model. Section 3.2 uses estimated degrees and allows indefinite block structure. Set its regularization parameter to zero. Its loopless adjacency convention and diagonal proxy discrepancy are explicitly accounted for in the proof of Lemma 3.1, Appendix B, PDF page 36. The theorem assumes sufficiently large n and gives an almost-sure asymptotic statement, not an immediately usable confidence interval at n=600.

## Translation into the manuscript's parameters

The source normalizes propensities to sum to the community size, whereas the manuscript permits arbitrary block scaling. Write \(n_a=|\{i:g_i=a\}|\) and \(m_a=s_a/n_a\). Define

\[
\theta_i'=\theta_i/m_{g_i},\qquad B'_{ab}=m_am_bB_{ab}.
\]

Then \(\sum_{g_i=a}\theta_i'=n_a\), the entire matrix \(\Omega\) is unchanged, and

\[
\sqrt{\theta_i'/n_{g_i}}=\sqrt{\theta_i/s_{g_i}}=\rho_i.
\]

With the source's normalized block matrix denoted by \(B_0'\), direct substitution gives

\[
(B_0')_{ab}=\frac{n}{\sqrt{n_an_b}}\mathcal B_{ab},
\]

where \(\mathcal B\) is the manuscript's normalized block operator. The two spectral gaps therefore refer to the same nonzero eigenvalues after the source's community-size weighting. These identities are checked in `check_transfer.py`.

One clean sufficient regime is a sequence of independent-edge, loopless Bernoulli DCSBMs satisfying:

- Fixed K and community sizes bounded above and below by constant multiples of n/K.
- Community-normalized propensities \(\theta_i'\) bounded between positive constants independent of n.
- Valid edge probabilities and a full-rank block matrix.
- The smallest absolute nonzero eigenvalue of S bounded below by a positive constant.
- \(\delta_{\min}/\log n\to\infty\), where \(\delta_{\min}=\min_i\delta_i\) uses proxy degrees.

These are sufficient conditions, not claimed to be necessary. Under them, the source's Assumptions 11–13 hold eventually: normalized block entries and propensity ratios stay bounded, while the minimum-degree terms tend to zero. The diagonal proxy contribution is also asymptotically controlled. The assumptions are stronger than the manuscript's current population assumptions and must be stated if this corollary is added.

## A defensible candidate corollary

The following is our specialization and elementary consequence of the cited theorem, not an independent new concentration result. Under the sufficient regime above, an orthogonal alignment O exists such that, almost surely for all sufficiently large n,

\[
\zeta_n:=\max_i\frac{\|\widehat u_iO-u_i\|}{\rho_i}
\le C\sqrt{\frac{\log n}{\delta_{\min}}}\longrightarrow0.
\]

Here C depends on the fixed regularity bounds and spectral separation. In the source's more general expression, inverse spectral-gap factors and heterogeneity factors remain explicit; they cannot be hidden in a constant if those quantities deteriorate with n.

For \(\zeta_n<1\), the reverse triangle inequality and the manuscript's deterministic normalization lemma yield

\[
\max_i\left|\frac{\|\widehat u_i\|}{\rho_i}-1\right|\le\zeta_n,
\qquad
\max_i\left|\frac{\|\widehat u_i\|^2}{\theta_i/s_{g_i}}-1\right|
\le2\zeta_n+\zeta_n^2,
\]

\[
\max_i\left\|\frac{\widehat u_iO}{\|\widehat u_i\|}
-\frac{u_i}{\rho_i}\right\|\le2\zeta_n.
\]

The angular statement is already essentially the source's Corollary 3.1. The squared-radius statement is a useful consequence for this paper's degree question. Since

\[
M_a:=s_a\kappa_a=\sum_{g_i=a}\delta_i,\qquad
\delta_i=M_{g_i}\rho_i^2,
\]

the oracle-calibrated value \(M_{g_i}\|\widehat u_i\|^2\) approximates \(\delta_i\) with relative error at most \(2\zeta_n+\zeta_n^2\). This requires the true block and its expected degree mass; it is not a new deployable degree estimator. Within a known community, calibration cancels in ratios:

\[
\left(\frac{1-\zeta_n}{1+\zeta_n}\right)^2
\le
\frac{\|\widehat u_i\|^2/\|\widehat u_j\|^2}{\delta_i/\delta_j}
\le
\left(\frac{1+\zeta_n}{1-\zeta_n}\right)^2.
\]

This establishes uniform recovery of the relative radial geometry. It does not guarantee a strict ranking of arbitrarily close node degrees at finite n.

## Why the low-degree interpretation changes

The existing deterministic lemma compares errors at equal absolute row error. The matched theorem instead bounds absolute row error by a multiple of \(\rho_i\). Inserting that bound cancels the apparent local \(1/\sqrt{\theta_i}\) penalty. Minimum degree still controls the global guarantee, but the bound does not rank individual nodes' actual angular errors by degree.

There is an exact counterexample to a universal angular disadvantage. For a connected graph with K=1, the unit leading normalized-adjacency eigenvector has entries \(\sqrt{d_i/\operatorname{vol}(A)}\). Every normalized row is +1 after a common sign choice, so all directional errors are zero even when degrees differ. For K>1, take block-diagonal B and a realization with each community connected. The full K-dimensional embedding has exact community directions after alignment, again regardless of degree. Such dense block-diagonal model sequences can satisfy the sufficient regime above.

The script supplies a concrete K=2, ten-node realization with unequal degrees, exact directions, and nonzero radial errors. It lists every node's propensity, proxy expected degree, realized degree, and errors. This finite example checks the algebraic distinction; it is not a simulation validating an asymptotic probability bound.

## Why the two initially suggested sources are not direct substitutes

Abbe, Fan, Wang, and Zhong's [Theorem 2.1 and Assumption A2](https://arxiv.org/pdf/1709.09565#page=11) require a row/column independence structure and use the expectation of the observed matrix. Random degree normalization couples entries and does not commute with expectation. Their theorem cannot simply be cited with normalized adjacency substituted for the input matrix.

Cape, Tang, and Priebe's [Theorem 3.7](https://arxiv.org/pdf/1705.10735#page=12) is a valid deterministic perturbation tool, but applying it still requires controlling the relevant normalized-noise terms. It does not itself supply the DCSBM concentration argument. A coarse operator-norm error, divided by a population row norm of order \(n^{-1/2}\), can remain useless even in dense models. The estimator-matched result avoids this detour.

## Scientific value and a narrower research lead

The immediate value is moderate: one attributed corollary would make the population-to-sample connection explicit and repair the gap in Section VIII. It is suitable supporting theory or an appendix. It should not be promoted as the paper's main novelty, and it does not address the sparse SGNS experiments, their optimization, or norm turnover. The current experiment families also are not the independent-edge DCSBM sequence assumed here.

A more informative extension would distinguish radial from angular perturbations. For the full population eigenspace, put \(\Pi=UU^\top\) and let \(E_d\) be a small diagonal relative-degree perturbation. The part of the first-order subspace perturbation attributable to degree normalization is

\[
-\tfrac12(I-\Pi)E_dU.
\]

For node i in community a,

\[
[(I-\Pi)E_dU]_i=
\left((E_d)_{ii}-\sum_{g_j=a}\frac{\theta_j}{s_a}(E_d)_{jj}\right)u_i.
\]

This term is radial and its projection onto the row's angular tangent space vanishes. The identity is checked by the script. It concerns one first-order term, not the full eigenvector error: adjacency noise and higher-order remainders still matter. Its novelty has not been established. A controlled remainder and comparison with existing normalized-Laplacian expansions would be needed before making it a manuscript contribution.

## Decision

Pursue option 1 as a short, attributed spectral stability corollary with explicit assumptions. Replace the unconditional-sounding low-degree interpretation with the distinction between a deterministic sensitivity statement and an estimator-specific stochastic rate. Keep issue #28 open until the corollary is incorporated and checked in the manuscript. No manuscript changes, PR, merge, or issue closure were made during this exploration.

Reproduction: run `python3 research_notes/issue28_spectral_transfer/check_transfer.py` from the repository root. Dependency versions and inputs are recorded in the script; the output is `check_transfer.json`. Symbolic identities, parameter translation, the exact counterexample, and the first-order radial identity pass. These checks do not reproduce the proof of the cited concentration theorem.
