# Does shortening hubs explain sparse community recovery?

**Changing vector lengths rescued much of the community signal in a spectral embedding. The explicit stochastic-gradient penalty produced almost no such rescue in matched SGNS fits.** On the same 20 sparse graphs, giving the spectral vectors their Gensim lengths raised recovery from below 0.001 to 0.161. Giving Gensim vectors their spectral lengths reduced recovery from 0.272 to 0.001. In the separate, direct intervention on 40 graphs, deliberately halving the lengths of the highest-degree tenth reduced recovery by 0.0166 (paired 95% interval −0.0275 to −0.0070). [Figure](../results/community_radius/recovery.pdf) · [Graph-level scores](../results/community_radius/graph_effects.tsv)

## The reciprocal swaps

Recovery is chance-adjusted element-centric similarity between two recovered groups and the two planted groups. A score of one is perfect. Each row below averages the same 20 independent 1,024-node graphs at expected degree five, just above the two-community detectability threshold. We give Euclidean K-means the true group count and the same ten pairs of starting nodes. A swap gives each node its counterpart’s length while keeping its direction from the original embedding's origin. No coordinate alignment is needed.

| First fit → second fit | Both first | First directions, second lengths | Second directions, first lengths | Both second | Mean effect of second lengths [95% interval] |
|---|---:|---:|---:|---:|---:|
| Full-gradient SGNS → same fit with penalty | 0.2799 | 0.2855 | 0.2853 | 0.2845 | +0.0024 [−0.0057, +0.0103] |
| Full-gradient SGNS → native Gensim | 0.2799 | 0.2822 | 0.2818 | 0.2723 | −0.0036 [−0.0106, +0.0033] |
| Linearized node2vec matrix → native Gensim | 0.0001 | 0.1609 | 0.0012 | 0.2723 | +0.2159 [+0.1759, +0.2551] |
| Positive-part SGNS matrix → native Gensim | 0.0013 | 0.0532 | 0.0359 | 0.2723 | +0.1442 [+0.1202, +0.1658] |

The first two comparisons use rank 64, the same initialization, and the actual positive pairs of the native one-epoch fit, averaging 8,359 per node. Both full-gradient fits integrate over all five negative draws with repeated and discarded targets handled explicitly. We match cumulative training time and use each native batch's learning rate for the penalty. Native Gensim also processes examples in sequence, samples individual negatives and uses its native sigmoid approximation. Its difference from the plain fit was −0.0076 [−0.0256, +0.0077]. These are finite-time fits.

**The penalty shortened hubs and ordinary nodes almost equally.** Their geometric-mean lengths fell by 3.53% in the top degree decile and 3.57% in the middle quintile. The total recovery change was +0.0046 [−0.0081, +0.0185]. Using penalized lengths gave +0.0057 on plain directions and −0.0008 on penalized directions. After unit normalization the difference was −0.0023 [−0.0100, +0.0052]. With 50 K-means starts the radial effect was +0.0002, and balancing the factors gave +0.0028. The primary interval excludes a +0.02 recovery benefit from the exchanged lengths, our prespecified reference for practical importance. [Corpus-matching protocol](community_radius_bridge.md)

**The spectral radii had a much larger effect.** We formed the linearized node2vec matrix in Eq. (5) of Kojaku et al. on each realized graph, with ten equally weighted walk lags and the stationary noise law. We used its balanced rank-64 SVD. A second comparator took the positive part of the unrestricted SGNS log odds on the *actual* native corpus and applied the same rank truncation. For both matrices the squared-error SVD weights entries differently from SGNS. The linearized matrix also uses a different context law. Neither comparison isolates a training-step effect. [Published matrix derivation](https://arxiv.org/html/2306.13400v2) · [Matrix definitions and protocol](community_radius_matrix.md)

In the linearized embedding, the 99th-percentile length was 4.56 times the median, versus 1.17 in Gensim. The smaller K-means cluster contained 0.89% of nodes on average, versus 46.3% in Gensim. Nodes in that small spectral cluster had mean degree 2.65, compared with 5.07 outside it. Giving all vectors unit length yielded 0.177 for the spectral directions and 0.290 for Gensim, a paired difference of +0.113 [+0.073, +0.154]. Replacing only top-decile lengths after matching the overall scale gave +0.017 averaged across both swaps, compared with +0.216 for all nodes. Centering before exchange gave +0.209 for all nodes. The data implicate the spread of lengths across the network and also show that the two fits learned different directions.

## Why lengths can decide K-means

Write a node's vector as \(x_i=r_i u_i\), where \(r_i>0\) and \(u_i\) has unit length. After minimizing over cluster means, the squared error for a partition \(\mathcal C\) is

\[
J(\mathcal C)=\sum_i r_i^2-
\sum_{g\in\mathcal C}\frac{1}{|g|}
\left\|\sum_{i\in g}r_i u_i\right\|^2.
\]

The first term is common to all partitions. Each node’s length weights its contribution to its group’s vector sum. Uniformly scaling every length preserves the optimal partition. Rescaling a subset can change it.

For example, place \(m\ge2\) nodes at \(-1\), \(m-1\) nodes at \(+1\) and one node at \(+R\), \(R>1\). The signs identify the two communities perfectly. One-dimensional two-means can split between the two signs, with error \((m-1)(R-1)^2/m\), or isolate the long vector, with error \(4m(m-1)/(2m-1)\). The latter wins exactly when \(R>1+2m/\sqrt{2m-1}\). With 12 nodes per group the boundary is 6.004. Reducing the outlier from ten to two changes recovery from 0.005 to 1 with every direction fixed. Either a high- or a low-degree node can occupy that position. The experiment determines which nodes actually do.

For the measured swaps, let \(F_{ab}\) use directions from fit \(a\) and lengths from fit \(b\). The average radial effect is \([(F_{01}-F_{00})+(F_{11}-F_{10})]/2\). Its directional counterpart is \([(F_{10}-F_{00})+(F_{11}-F_{01})]/2\). They sum exactly to the total change. In the linearized-matrix comparison the two radial transfers were +0.161 and +0.271. Their difference shows why a single percentage attributed to length would hide a dependence on the directions.

## How the penalty and graph regime enter

For a smooth SGNS example, let context \(j\) occur \(m_j\) times after removing negative draws equal to the positive target. Let \(y_j\) be its positive count, \(w\) the input vector and \(v_j\) its context vector. Write \(e_j=m_j\sigma(w^\top v_j)-y_j\). The full squared example gradient is

\[
\|\nabla\ell\|^2=\left\|\sum_j e_jv_j\right\|^2+\|w\|^2\sum_j e_j^2.
\]

The modified full-gradient loss adds \(\eta\sum_e\|\nabla\ell_e\|^2/4\) to the summed loss at learning rate \(\eta\). The second term makes length costly in frequently encountered, poorly predicted examples. Its effect on community recovery still depends on relative lengths and directions. The small-step random-reshuffling theory motivates this penalty. Using it with the native learning-rate schedule is a tested approximation. [Smith et al.](https://arxiv.org/abs/2101.12176)

- **A shorter corpus gave the penalty more leverage on hubs.** With 32 positives per node and rank 16, hubs shortened about 3.0% relative to middle-degree nodes on the 40 primary graphs. The radial effect was +0.0026 [−0.0006, +0.0059]. Averaging over all negatives on the same positives gave 2.2% differential shortening and a radial effect of −0.0019 [−0.0049, +0.0008]. The whole fit gained +0.0057 [+0.0021, +0.0095] in that comparison.
- **Changing only hub lengths gave the opposite of the proposed gain.** In native Gensim, halving an equally large random subset changed recovery by +0.0005. Halving hubs was worse than this placebo by −0.0171 [−0.0293, −0.0061]. Doubling the random subset reduced recovery by 0.1175. Comparing a single large-step native epoch with four quarter-rate epochs gave a total change of −0.0115 and a radial change of −0.0037. The four passes resample windows and negatives. [Direct intervention](community_radius_dose.md)
- **Degree heterogeneity mattered.** In 20 additional graphs with deliberately stronger hubs, the short-corpus penalty improved total recovery by +0.0203 [+0.0053, +0.0376]. Its radial effect was +0.0061 [−0.0003, +0.0140]. With unit vectors the penalized directions gained +0.0110 [+0.0004, +0.0245]. This was a secondary condition.

## Scope and verification

The main design used 20 independent graphs in each of seven regimes, with edge probabilities \((c\pm\lambda\sqrt c)/n\) in the homogeneous model. Primary graphs had \(n=1{,}024\) or \(2{,}048\), \(c=5\) and \(\lambda=1.25\), above the asymptotic threshold of 1. With the original Gensim schedule, recovery at \(n=1{,}024,c=5\) was 0.009 below threshold (\(\lambda=0.8\)) and 0.867 at stronger signal (\(\lambda=1.8\)). On the primary 1,024-node graphs it was 0.272, compared with 0.300 for direct nonbacktracking spectral recovery, 0.324 for the Bethe Hessian and 0.363 for known-parameter belief propagation. Belief propagation met its convergence tolerance on 39/40 primary graphs. The published comparison used 100,000 nodes. These experiments identify contributions to finite-size recovery at known group count. [Published benchmark](https://arxiv.org/html/2306.13400v2) · [Archived Euclidean clustering](https://github.com/skojaku/community-detection-via-neural-embedding/blob/v1.0/workflow/community-detection/kmeans-clustering.py#L28-L36)

Intervals use 9,999 paired resamples of whole graphs, stratified by size when pooled. The compact corpus, exact-negative check and direct hub intervention were specified before examining recovery. The full-corpus and matrix comparisons followed. Exact enumeration checked both parts of the expected penalty gradient to \(1.2\times10^{-15}\). On one full-corpus example an independent, tighter integration at every native batch boundary changed radii by at most \(7.4\times10^{-6}\) in relative units and produced identical recovery. [Main design](community_radius_protocol.md) · [Exact-negative design](community_radius_noise_check.md) · [Numerical checks](../results/community_radius/checks.json) · [Native-corpus check](../results/community_radius/bridge_checks.json) · [All intervals](../results/community_radius/summary.json) · [Reproduction commands](../scripts/community_radius/README.md)
