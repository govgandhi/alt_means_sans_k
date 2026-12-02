# How vector lengths and directions shape sparse community recovery

**Bottom line:** On sparse stochastic block models near the detectability threshold, **vector lengths decide whether Euclidean K-means finds communities**, because extreme outlier lengths can hijack cluster centroids even when directions carry strong signal. However, **SGD's hub-shortening penalty does not explain why neural `node2vec` beats spectral matrix factorization**:

1. **Plain deterministic full-gradient SGNS already succeeds** (`0.280`, matching native Gensim's `0.272` on the exact same walks and initialization).
2. **Adding the SGD gradient penalty changes almost nothing** (`+0.0046` total, `+0.0024` from lengths alone; `+0.0002` with 50 K-means starts), and **directly halving hub lengths hurts recovery** (`−0.0166`, vs. `+0.0005` for halving random nodes).
3. **Spectral matrix factorization fails because of *low-degree* localized outliers, not hubs.** In the rank-64 linearized `node2vec` matrix, the top 1% longest vectors have mean degree `1.58` (`83%` degree ≤ 2, `0%` hubs) and sit `4.56×` above median length (vs. `1.17×` in Gensim). Replacing those spectral lengths with Gensim's lengths jumps recovery from `<0.001` to `0.161`; unit-normalizing gives `0.177` (and `0.231` at rank 64 / `0.281` at rank 4 under congruence truncation).

[Summary figure](../results/community_radius/recovery.pdf) · [Graph-level scores](../results/community_radius/graph_effects.tsv) · [Interactive explainer](why_embedding_norms_peak.html)

---

## 1. At-a-glance comparison on sparse graphs (`n = 1,024`, `c = 5`, `λ = 1.25`)

All neural and matrix rows average the same 20 sparse two-community graphs (just above the asymptotic detectability threshold `λ = 1`), evaluated by Euclidean K-means (`K = 2`, 10 shared starting-node pairs) and scored by chance-adjusted element-centric similarity (`1 = perfect`, `0 = chance`).

| Method (rank 64 unless noted) | Raw K-means | Unit-vector K-means | `q99 / median` length | What limits or drives performance |
|---|---:|---:|---:|---|
| Linearized `node2vec` matrix (`eigh(R)`) | `0.0001` | `0.1768` | `4.56` | Low-degree $D^{-1/2}$ outliers hijack K-means; truncation also loses direction quality |
| Linearized `node2vec` (congruence $D^{-1/2}\Gamma_r\Phi_r^{1/2}$) | `0.0005` | `0.2314` (`0.2809` at $r=4$) | — | Same low-degree length blow-up, but cleaner directions than `eigh(R)` |
| Positive-part SGNS matrix (same walks, SVD) | `0.0013` | `0.0562` | `1.73` | Unweighted Frobenius SVD + zero-clipping degrades both directions and lengths |
| **Plain full-gradient SGNS** (same walks, no penalty) | **`0.2799`** | **`0.3069`** | **`1.15`** | Degree-weighted logistic loss keeps lengths tight and learns clean directions |
| **Penalized full-gradient SGNS** (SGD penalty) | **`0.2845`** | **`0.3047`** | **`1.15`** | Virtually identical to plain SGNS (`+0.0046` total, `+0.0024` radial) |
| **Native Gensim `node2vec`** (1 epoch, annealed) | **`0.2723`** | **`0.2895`** | **`1.17`** | Matches plain full-gradient SGNS (`−0.0076 [−0.0256, +0.0077]`) |
| *Graph-only benchmarks* | Nonbacktracking `0.300` · Bethe Hessian `0.324` · Belief propagation `0.363` | — | — | Optimal sparse-graph references |

---

## 2. Length-swap experiments: separating direction from length

A **length swap** keeps every node's direction from one embedding (measured from that embedding's origin) and replaces its length with its counterpart's length from a second embedding. No axis alignment is required.

For directions from fit $a$ and lengths from fit $b$, let $F_{ab}$ be the recovery score. The **average radial effect** is $[(F_{01}-F_{00})+(F_{11}-F_{10})]/2$, and the **average directional effect** is $[(F_{10}-F_{00})+(F_{11}-F_{01})]/2$; together they sum exactly to $F_{11}-F_{00}$.

| First fit → second fit (20 graphs, `n = 1,024`, `c = 5`) | Both first ($F_{00}$) | 1st dir, 2nd len ($F_{01}$) | 2nd dir, 1st len ($F_{10}$) | Both second ($F_{11}$) | Mean radial effect `[95% CI]` |
|---|---:|---:|---:|---:|---:|
| Plain full-gradient SGNS → penalized SGNS | `0.2799` | `0.2855` | `0.2853` | `0.2845` | `+0.0024 [−0.0057, +0.0103]` |
| Plain full-gradient SGNS → native Gensim | `0.2799` | `0.2822` | `0.2818` | `0.2723` | `−0.0036 [−0.0106, +0.0033]` |
| Linearized `node2vec` matrix → native Gensim | `0.0001` | `0.1609` | `0.0012` | `0.2723` | `+0.2159 [+0.1759, +0.2551]` |
| Positive-part SGNS matrix → native Gensim | `0.0013` | `0.0532` | `0.0359` | `0.2723` | `+0.1442 [+0.1202, +0.1658]` |

### What the first two rows show: SGD regularization is not the mechanism

Both full-gradient fits share rank 64, identical initialization, the exact positive pairs observed by native Gensim (averaging `8,359` per node), exact integration over all five negative draws (with repeated and same-target draws handled explicitly), and matched cumulative training time using each native batch's learning rate.

- **No selective hub shortening:** The penalty shortened the top degree decile by `3.53%` and the middle quintile by `3.57%` (relative shift `+0.05%`). Node-by-node, the penalized full-gradient length shift correlated only weakly with native Gensim's actual shift from plain full gradient (Spearman `0.075 [0.054, 0.095]`).
- **No practical recovery gain:** Total recovery shifted by `+0.0046 [−0.0081, +0.0185]`. The radial effect (`+0.0024`, `+0.0057` on plain directions and `−0.0008` on penalized directions) excludes our prespecified `+0.02` threshold for practical importance.
- **Robust across readouts:** Balancing factors gave a radial effect of `+0.0028`; centering before swapping gave `+0.0042`; unit normalization gave `−0.0023 [−0.0100, +0.0052]`. With 50 K-means starts, plain (`0.3009`) and penalized (`0.3008`) were virtually identical (radial `+0.0002`, total `−0.0001`), while penalized unit directions scored slightly lower (`0.2993` vs. `0.3130`, difference `−0.0137 [−0.0311, −0.0016]`).
- **Plain full-gradient SGNS already matches native Gensim:** Native Gensim (sequential updates, stochastic negatives, sigmoid lookup) differed from plain full-gradient SGNS by `−0.0076 [−0.0256, +0.0077]`. [Corpus-matching protocol](community_radius_bridge.md)

### What the last two rows show: why the spectral matrix fails

We formed the linearized `node2vec` matrix in Eq. (5) of [Kojaku et al. (2024)](https://arxiv.org/html/2306.13400v2) on each realized graph (uniform 10-step walk window, stationary noise) and took its balanced rank-64 SVD (`eigh(R)`), plus a rank-64 SVD of the positive-part unrestricted SGNS log-odds matrix on the actual native corpus. [Matrix protocol](community_radius_matrix.md)

- **Low-degree outliers, not hubs, break K-means:** In the linearized embedding, the 99th-percentile length was `4.56×` the median (vs. `1.17×` in Gensim). The smaller K-means cluster held only `0.89%` of nodes on average (vs. `46.3%` in Gensim), with mean degree `2.65` (vs. `5.07` outside). Across all 20 graphs, the top 1% longest spectral vectors had mean degree `1.58` (`83.2%` degree ≤ 2, `0.0%` top-decile hubs), while degree-1 nodes averaged `10.65` in length versus `3.14` median and `2.31` for hubs (`Spearman(degree, length) = −0.545`).
- **Exchanging lengths rescues much of the signal — and depends on all nodes, not just hubs:** Giving spectral directions Gensim's lengths raised recovery from `0.0001` to `0.1609` (reversing it dropped Gensim from `0.2723` to `0.0012`). Centering before exchange gave `+0.209`. Replacing only top-decile hub lengths (after scale matching) gave just `+0.017`, confirming that the whole-network length spread (especially low-degree spikes) drives the collapse.
- **Directions and truncation also matter:** Unit-normalizing all vectors yielded `0.177` for `eigh(R)` versus `0.290` for Gensim (`+0.113 [+0.073, +0.154]`). Moreover, because Eq. (5) is a congruence $D^{-1/2}\Gamma\Phi\Gamma^\top D^{-1/2}$ rather than an eigendecomposition, truncating `eigh(R)` spends top spectral slots on $D^{-1/2}$-inflated low-degree modes; truncating the congruence factor $D^{-1/2}\Gamma_r\Phi_r^{1/2}$ instead raises unit-vector recovery to `0.231` at rank 64 and `0.281` at rank 4 (while still collapsing to `0.0005` raw at rank 64 due to the $D^{-1/2}$ lengths).

---

## 3. Geometric mechanism: why lengths can decide K-means

Write each node's vector as $x_i = r_i u_i$, with length $r_i > 0$ and unit direction $u_i$. Minimizing over cluster centroids, the K-means objective for a partition $\mathcal{C}$ is

$$
J(\mathcal{C}) = \sum_i r_i^2 - \sum_{g \in \mathcal{C}} \frac{1}{|g|} \left\| \sum_{i \in g} r_i u_i \right\|^2.
$$

The first term does not depend on the partition. In the second term, **every node's length weights its unit direction inside its cluster sum**. Uniformly scaling all lengths leaves the optimal partition unchanged, but stretching or shrinking a subset can flip it completely.

**Two-ray counterexample:** Place $m \ge 2$ nodes at $-1$, $m-1$ nodes at $+1$, and one node at $+R$ ($R > 1$). Every direction identifies the two planted communities perfectly. Splitting by sign gives squared error $(m-1)(R-1)^2/m$, whereas isolating the single long vector gives $4m(m-1)/(2m-1)$. Isolating the outlier wins whenever

$$
R > 1 + \frac{2m}{\sqrt{2m-1}}.
$$

For $m = 12$ nodes per group, the boundary is $R = 6.004$. Reducing the outlier from `10` to `2` jumps recovery from `0.005` to `1.000` without changing a single direction. Crucially, the algebra is agnostic to whether the long outlier is a hub or a localized low-degree node — **the experiment determines which nodes actually become outliers** (here, low-degree nodes in the spectral matrix).

---

## 4. Direct interventions, step-size controls, and degree heterogeneity

For a smooth SGNS example with context $j$ appearing $m_j$ times (after discarding negatives equal to the positive target), positive count $y_j$, input vector $w$, context vector $v_j$, and residual $e_j = m_j \sigma(w^\top v_j) - y_j$, the squared example gradient is

$$
\|\nabla \ell\|^2 = \left\|\sum_j e_j v_j\right\|^2 + \|w\|^2 \sum_j e_j^2.
$$

Adding $\frac{\eta}{4}\sum_e \|\nabla \ell_e\|^2$ ([Smith et al., 2021](https://arxiv.org/abs/2101.12176)) penalizes long vectors on frequent, hard-to-predict examples. Three additional checks test whether this helps community recovery:

- **Direct hub-halving hurts recovery (40 primary graphs, `n = 1,024` and `2,048`):** Halving only the highest-degree decile's lengths in native Gensim *reduced* recovery by `−0.0166 [−0.0275, −0.0070]`, whereas halving a random 10% placebo changed recovery by `+0.0005` (difference `−0.0171 [−0.0293, −0.0061]`). Doubling hub lengths gave `+0.0054 [−0.0035, +0.0138]`, whereas doubling a random tenth collapsed recovery by `−0.1175 [−0.1495, −0.0823]`. In sparse graphs, hubs have more neighbors and cleaner community directions, so downweighting them degrades K-means centroids. [Direct intervention protocol](community_radius_dose.md)
- **Smaller Gensim steps slightly *improved* recovery (40 primary graphs):** Comparing 1 large-step native epoch against 4 quarter-rate epochs (matched cumulative rate) gave a total change of `−0.0115 [−0.0238, −0.0001]` (radial `−0.0037 [−0.0083, +0.0002]`) — weaker SGD regularization performed slightly better, not worse (note that 4 passes resample windows and negatives).
- **Compact corpus & stronger degree heterogeneity:** With a shorter corpus (`32` positives/node, rank 16), the penalty did selectively shorten hubs by `~3.0%` relative to middle-degree nodes on the 40 homogeneous graphs, yet the radial effect remained tiny (`+0.0026 [−0.0006, +0.0059]`; `−0.0019 [−0.0049, +0.0008]` with exact expected negatives, total `+0.0057 [+0.0021, +0.0095]`). On 20 secondary **hub-rich DCSBM graphs** (10% hubs with `3×` propensity), the short-corpus penalty raised total recovery by `+0.0203 [+0.0053, +0.0376]`, mostly via directions (`unit_diff = +0.0110 [+0.0004, +0.0245]`, radial `+0.0061 [−0.0003, +0.0140]`); in native Gensim on those same hub-rich graphs, 1 large-step epoch vs. 4 small-step epochs gave `−0.0050 [−0.0179, +0.0074]`.

---

## 5. Scope, provenance, and verification

- **Graph regimes:** Seven cells of 20 independent two-block graphs with edge probabilities $(c \pm \lambda\sqrt{c})/n$. Primary cells: `n = 1,024` and `2,048` at `c = 5, λ = 1.25`. Controls at `n = 1,024`: below threshold (`λ = 0.8`, Gensim `0.009`), strong signal (`λ = 1.8`, Gensim `0.867`), denser graphs (`c = 10, 50`), and hub-rich DCSBM. Belief propagation converged on `39/40` primary graphs. The published benchmark of [Kojaku et al.](https://arxiv.org/html/2306.13400v2) used `100,000` nodes ([archived Euclidean clustering](https://github.com/skojaku/community-detection-via-neural-embedding/blob/v1.0/workflow/community-detection/kmeans-clustering.py#L28-L36)); these experiments measure finite-size recovery at known `K = 2`.
- **Prespecified vs. follow-up analyses:** The compact corpus, exact-negative check, and direct hub-halving intervention were fixed before examining recovery scores; the rank-64 full-corpus bridge and both matrix comparisons followed.
- **Numerical verification:** Paired 95% intervals use `9,999` whole-graph bootstrap resamples (stratified by size when pooled). Exhaustive enumeration verified both parts of the expected penalty gradient to `1.11 × 10⁻¹⁵`. Tighter adaptive integration at every native batch boundary changed radii by at most `7.31 × 10⁻⁶` relative and produced identical recovery.

[Main design](community_radius_protocol.md) · [Exact-negative design](community_radius_noise_check.md) · [Numerical checks](../results/community_radius/checks.json) · [Native-corpus check](../results/community_radius/bridge_checks.json) · [All intervals](../results/community_radius/summary.json) · [Reproduction commands](../scripts/community_radius/README.md)
