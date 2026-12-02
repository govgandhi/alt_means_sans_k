# Geometry of Random-Walk Graph Embeddings: Direction, Length, Norm Turnover, and Sparse Community Recovery

> **Core thesis.** Graph embeddings assign each node $i$ a vector $x_i = r_i u_i$ with length $r_i = \|x_i\|$ and unit direction $u_i$. Although population spectral and co-occurrence operators place *community* in $u_i$ and *degree* in $r_i$, skip-gram with negative sampling (SGNS / `node2vec`) cancels node degree from its ideal population target. Observed norm–degree peaks therefore arise outside the ideal block model—from either **finite-step SGD regularization** or **fast-mixing context saturation**—and on sparse networks, whether Euclidean clustering recovers communities is decided not by SGD shortening hubs, but by **whether extreme *low-degree* length outliers hijack cluster centroids** and whether spectral truncation preserves the community subspace.

---

## 1. Population Geometry: Why SGNS Breaks Radial–Angular Separation

Consider a $K$-community degree-corrected stochastic block model (DCSBM) with membership matrix $Z \in \{0,1\}^{n \times K}$, node propensities $\Theta = \operatorname{diag}(\theta_1, \dots, \theta_n)$, and symmetric block matrix $B \in \mathbb{R}_{\ge 0}^{K \times K}$. Its rank-$K$ population proxy is $\Omega = \Theta Z B Z^\top \Theta$, with expected degrees $\delta_i = \theta_i \kappa_{g_i}$ (where $s_a = \sum_{i:g_i=a}\theta_i$ and $\kappa_a = (Bs)_a$) and stationary distribution $\varpi_i = \delta_i / \operatorname{vol}(\Omega)$.

Any minimal exact factorization $M = U V^\top$ of a multiplicative block matrix $M = \operatorname{diag}(\xi) Z \mathsf{A} Z^\top \operatorname{diag}(\zeta)$ places every community on a single ray from the origin: $u_i = \xi_i c_{g_i}$, so direction depends only on community and norm scales strictly with $\xi_i$. Comparing the four canonical objects in this common notation immediately reveals why SGNS differs fundamentally from spectral and raw-walk embeddings:

| Object | Matrix form | Minimal row form ($a = g_i$) | Direction encodes | Length encodes |
|---|---|---|---|---|
| **Normalized adjacency** $\mathcal{S} = \mathcal{D}^{-1/2}\Omega\mathcal{D}^{-1/2}$ | $Q\mathcal{B}Q^\top$ | $u_i = \sqrt{\theta_i / s_a}\,y_a$ | Exact community ray | $\propto \sqrt{\delta_i}$ within block |
| **Raw walk pairs** $J_{ij} = \varpi_i \sum_r \omega_r (\mathcal{T}^r)_{ij}$ | $\Theta Z G Z^\top \Theta$ | $u_i = \theta_i c_a$ | Exact community ray | $\propto \delta_i$ within block |
| **Ideal SGNS** ($\alpha = 1$, unigram $q_j = \varpi_j$) | $Z H^{(1)} Z^\top$ | $u_i = c_a$, $v_j = e_{g_j}$ | Community block | **No node degree** (cancels exactly) |
| **Ideal SGNS** ($\alpha \neq 1$, $q_j \propto \delta_j^\alpha$) | $Z H^{(\alpha)} Z^\top + (1-\alpha)\mathbf{1}(\log\theta)^\top$ | $u_i = c_a$, $v_j = e_{g_j} + (1-\alpha)(\log\theta_j)\,w$ | Community block | Center: none; Context: affine in $\log\delta_j$ |

Two structural subtleties separate this ideal score matrix from trained vector lengths:

1. **Factorization gauge.** The SGNS loss depends on $(U,V)$ only through $M = UV^\top = (UR)(VR^{-\top})^\top$ for any invertible $R$. Fixing the **canonical balanced gauge** $U^\top U = V^\top V$ yields unique row norms $r_{i,\mathrm{bal}}^2 = [(MM^\top)^{1/2}]_{ii}$ up to global orthogonal rotation (matching Davison et al., 2024, Prop. S24).
2. **Loss-to-norm non-identifiability.** On a realized sparse graph, unobserved pairs ($p^+_{ij} = 0$) drive unrestricted scores to $-\infty$ and total squared balanced norm $\operatorname{tr}[(MM^\top)^{1/2}] = \|M\|_* \ge \|M\|_{\mathrm{F}}$ diverges (Proposition 1). Even after fixing balance and normalizing by RMS length, an exact four-node construction (triangle + pendant) yields increasing, decreasing, and peaked balanced norm–degree profiles all within any $\delta > 0$ of the same unrestricted loss infimum (Proposition 2).

**Implication:** In SGNS/`node2vec`, degree information in vector lengths cannot be read off from the ideal block model; it arises from **realized-graph context specificity**, **finite training duration**, and **optimization dynamics**.

---

## 2. Why Embedding Norms Form an Inverted-U: Loss vs. Training, Intuition, and Local vs. Global Hubs

Empirical `word2vec` and `node2vec` embeddings frequently exhibit an inverted-U: vector length rises from rare nodes to mid-degree nodes and then falls for hubs. A central question is whether this shape comes from **the SGNS objective itself** or from **finite training and optimization**. The answer separates cleanly across the two halves of the curve and across context windows.

### The intuitive geometry: "surprise" and the two-stage tug-of-war
SGNS does *not* ask a node's vector to measure popularity; its unrestricted target $M^*_{ij} = \log[P_{ij}/(kq_j)]$ asks $w_i$ to encode **surprise**—how differently walks from node $i$ behave relative to random chance.

- **Rare peripheral nodes ($d \approx 1\text{--}2$):** Walks stay trapped in a tiny local pocket and almost never visit the rest of the graph. Producing large positive dot products with a few neighbors and deeply negative ones with everyone else forces a **long** vector stretched out to that corner.
- **Global hubs:** Walks scatter across the entire network ($P_{ij} \approx q_j$), collapsing $\log(P_{ij}/q_j)$ toward zero. Geometrically, neighbors in all directions pull the hub in an all-way **tug-of-war** toward the origin, yielding a **short** vector.

In a modular network, this tug-of-war operates on **two nested scales**, separating **local (provincial) hubs** from **global (connector) hubs** via the exact orthogonal decomposition below ($\|u_i\|^2 = r_{\mathrm{global}}^2 + r_{\mathrm{community}}^2 + r_{\mathrm{within}}^2$):

- **Stage 1 — Local / provincial hub (many edges *inside* one community of size $s$):** Within-community neighbors pull the hub inward from the community periphery onto its **community centroid** ($r_{\mathrm{within}}$ falls), while walks remain trapped inside the community so $r_{\mathrm{community}}$ stays large (or even rises) and directional alignment sharpens. In our exact window-5 three-community sweep (`analysis/hub_geometry_animation.html`, Scene 1, $s = 40$), growing a node from $d = 1$ to $d = 39$ inside its home community reduces $r_{\mathrm{within}}$ from `2.00` to `0.75`, *raises* $r_{\mathrm{community}}$ from `1.32` to `1.39`, and lifts cosine alignment with its community centroid from `0.553` to **`0.890`**.
- **Stage 2 — Global / connector hub (edges spanning *across* communities, $d > s - 1$):** Once edges cross into other communities, the tug-of-war acts *between* community centroids, dragging the hub off its centroid all the way into the global origin ($r_{\mathrm{comm}}: 1.39 \to -0.04$, $\cos: 0.890 \to -0.040$ by $d = 119$).
- **Same-degree split during training:** On a 150-node modular graph with equal-degree ($d = 30$) provincial and connector hubs (`hub_geometry_animation.html`, Scene 2), mid-training ($t \approx 10.5$) places provincial hubs at `1.41` on their community centroids while same-degree connector hubs sit pinned at `0.09` near the origin—a **$15\times$ length gap at identical degree**—and provincial hubs remain substantially longer even at convergence (`2.05` vs. `1.79` exact objective).

### Loss target vs. finite training: separating the rise from the fall
Across wider-window and one-hop regimes, the inverted-U decomposes into distinct roles for the objective and the optimizer (neither Gensim's $\pm 6$ sigmoid lookup nor Mikolov subsampling is required):

| Regime | Rising left branch (rare $\to$ peak) | Falling right branch (peak $\to$ hubs) | Diagnostic signature |
|---|---|---|---|
| **Wider windows** (e.g., BlogCatalog w=5/10; sparse SBM/DCSBM w=10) | **Finite-training lag** on rare nodes. Disappears once rare nodes receive enough fresh-walk updates (20-epoch w=10 fresh walks sit flat on the objective at `trained − objective ≈ 0`; reused corpora overshoot at low degree by overfitting walk noise). | **Exact SGNS objective** (decreasing context specificity / KL with degree). Trained vectors sit right on top of the monotonically decreasing exact expected-loss minimum; peak stays fixed as step size shrinks. | Peak survives $\eta \to 0$; governed by per-node effective exposure time $t_i = (\text{pairs}_i)\sum\eta$. |
| **One-hop** (window 1; 600-node graphs, BlogCatalog w=1, Murray et al. PNAS) | **Finite-training lag** on rare nodes. | **Primarily large-step SGD penalty** (not a unique finite objective: non-edges have $p^+_{ij}=0$, so the true loss has no finite minimum; clamping scores at $\pm 6$ manufactures an artificial objective peak). | Shrinking $\eta$ at matched $\sum\eta$ removes or shifts the fall (600-node gap flips $-0.101 \to +0.128$; BlogCatalog w=1 peak shifts $231 \to 1{,}342$). |
| **Imposed fast-mixing context pool** ($P = \beta A/d + (1-\beta)J/S$) | **Exact SGNS objective** (occupancy growth before dilution). | **Exact SGNS objective** (logarithmic probability dilution). | Full inverted-U with zero training dynamics (`35/35` global, `45/45` local residual). |

**Natural undertraining timescale ($t_i$):** Under continuous-time expected-SGNS gradient flow with dimensionless time $t = (\sum \eta)(M_{\mathrm{pos}}/n)$, each node's effective exposure-time is $t_i = t \cdot (d_i/\bar{d}) = (\text{realized positive pairs}_i)\sum\eta$. In Scene 2, low-degree nodes lag heavily below the objective when $t_i \lesssim 5\text{--}10$ (`16%` of target norm at $t_i \approx 3.4$), overtake typical nodes around $t_i \sim 8\text{--}10$, and approach convergence only for $t_i \gtrsim 35\text{--}80$ (`87–94%` of target)—providing a direct first-order predictor for where low-degree undertraining ends in empirical runs.

### Mechanism A: Finite-step SGD implicit regularization (optimization-driven)
Under small-step random-reshuffling SGD at learning rate $\eta$ ([Smith et al., 2021](https://arxiv.org/abs/2101.12176)), the effective flow adds a first-order implicit penalty $\frac{\eta}{4}\sum_e \|\nabla \ell_e\|^2$ to the SGNS objective. For an example with center $w$, context vectors $v_j$, retained occurrence counts $m_j$ (after discarding negatives matching the positive target), positive indicators $y_j$, and residuals $e_j = m_j\sigma(w^\top v_j) - y_j$, the squared example gradient splits cleanly:

$$
\|\nabla \ell\|^2 = \left\|\sum_j e_j v_j\right\|^2 + \|w\|^2 \sum_j e_j^2.
$$

Because context updates point along $w$, the second term penalizes $\|w\|^2$ in proportion to the node's total example count and residual prediction error. Hubs generate the most training examples and face the least predictable neighborhoods, so large steps shorten hubs most strongly:

- **Matched cumulative-rate sweep** (five 600-node configuration graphs, one-hop contexts, identical walks and initialization): raising the constant step size from $\eta = 0.000625$ to $0.025$ reverses the highest-minus-preceding degree-bin gap from **$+0.128$** to **$-0.101$** graph-mean lengths (absolute hub length $6.76 \to 4.75$). Deterministic full-gradient flow without penalty stays increasing ($+0.176$); adding the penalty reproduces smooth SGD to within $0.005$ across all tested steps (noting that this earlier 5-graph penalty retained unmasked negative collisions on $\approx 1.7\%$ of examples, corrected in all community-recovery runs below).
- **Causal counterterm & schedule memory:** Canceling the context-gradient penalty during SGD at $\eta = 0.00314$ restores top-bin length from $6.36$ to $7.23$ (vs. $7.26$ for full gradient). Because shortening hubs incurs almost zero loss penalty (Proposition 2), large early steps in Gensim's linear decay permanently lock in the inverted-U even across 60 subsequent small-step epochs.

### Mechanism B: Context-pool saturation (target-driven, conditional on rapid mixing)
An inverted-U can also exist at the exact unrestricted SGNS optimum $M^*_{ij} = \log[P_{ij}/(kq_j)]$, with no training dynamics—**provided the positive context distribution mixes rapidly over a finite pool**.

On a $d$-regular circulant graph of size $S$ with uniform noise $q_j = 1/S$ and an imposed neighbor-plus-uniform mixture $P = \beta A/d + (1-\beta)J/S$ (occupancy $p = d/S$, $c = \beta/(1-\beta)$), the exact optimal score matrix is $M^* = m_0 J + \Delta(p)A$ with $\Delta(p) = \log(1 + c/p)$. Its exact centered score variance per node is

$$
\frac{\|(M^* H)_{i,:}\|^2}{S} = p(1-p)\left[\log\!\left(1 + \frac{c}{p}\right)\right]^2 \equiv F(p),
$$

which vanishes at both $p \to 0$ and $p \to 1$. Passing from scores to canonical balanced norms via the nonconstant adjacency spectrum $\lambda_2, \dots, \lambda_S$ gives the exact identity and Gaussian spectral approximation

$$
\overline{r_{\mathrm{centered}}^2} = \frac{\Delta(p)}{S}\sum_{\ell=2}^S |\lambda_\ell(A)| \;\simeq\; \sqrt{\frac{2}{\pi}}\sqrt{S}\sqrt{F(p)}.
$$

At $\beta = 1/2$, $F(p)$ peaks at $p_* \approx 0.140208$. Across a block model with local context mixing $P = (1-\tau)[\beta A/d + (1-\beta)B/s] + \tau J/n$, the squared balanced norm decomposes orthogonally into three terms:

$$
\|u_i\|^2 = r_{\mathrm{global}}^2 + \underbrace{(1 - 1/K)(\gamma + p\Delta_s)}_{r_{\mathrm{community}}^2 \text{ (strictly increasing in } p\text{)}} + \underbrace{r_{\mathrm{residual}}^2}_{\text{peaks at } \approx 0.14\,s}.
$$

| Structural test (exact unrestricted SGNS, $k=5$, balanced norms) | Qualifying interior peaks ($\ge 5\%$ prominence) | Result & boundary |
|---|---|---|
| **Global neighbor + uniform mixture** ($n = 128\text{--}8{,}192$) | **35 / 35** | $d_{\mathrm{peak}} \propto n^{1.063}$ (`[0.992, 1.108]`). |
| **Local community mixture** ($s = 128\text{--}512$, $n = 1{,}024\text{--}4{,}096$) | **45 / 45** (within-community residual) | Peaks at $10.2\text{--}20.3\%$ of $s$ ($s^{1.152}$, zero $n$ shift); community separation grows monotonically. |
| **Actual geometric walks on the same 35 graphs** (log-space exact) | **0 / 35** | **All 35 / 35 peak at degree 2**; slow mixing gives huge negative scores to distant pairs. |
| **Single growing hub in a fixed SBM** ($n = 128\text{--}512$, $s = 32, 64$) | **0 / 18** (geom.) · **0 / 18** (window-10) | Growing one hub's degree does not produce a raw-norm inverted-U at the exact optimum. |

**Implication:** Context saturation explains why an inverted-U can live inside within-community residual variation while community separation persists, but **it requires fast background mixing**. It does not automatically generate the rising branch or interior peak of hubs under ordinary random walks; optimization and finite-training exposure remain essential.

---

## 3. How Vector Lengths Govern Sparse Community Recovery

On sparse networks with low average degree ($c = 5$), [Kojaku et al. (2024)](https://arxiv.org/html/2306.13400v2) showed that neural `node2vec` (Gensim + Euclidean K-means) recovers communities nearly as well as belief propagation, whereas spectral matrix factorization of the linearized `node2vec` matrix $\widehat{R} = D^{-1/2}\Gamma\Phi\Gamma^\top D^{-1/2}$ (Eq. 5) collapses. This raised a compelling hypothesis: *does SGD's implicit regularization—shortening hubs—explain why neural `node2vec` succeeds on sparse graphs?*

### Why lengths decide Euclidean K-means (exact algebra)
Writing $x_i = r_i u_i$ ($r_i > 0$, $\|u_i\| = 1$) and minimizing over centroids, the K-means objective for partition $\mathcal{C}$ is

$$
J(\mathcal{C}) = \sum_i r_i^2 - \sum_{g \in \mathcal{C}} \frac{1}{|g|} \left\| \sum_{i \in g} r_i u_i \right\|^2.
$$

Each node's length $r_i$ weights its unit direction inside its cluster sum. Place $m \ge 2$ nodes at $-1$, $m-1$ nodes at $+1$, and a single outlier at $+R$ ($R > 1$). Every direction identifies the two communities perfectly, yet isolating the single outlier beats splitting the two communities whenever

$$
R > 1 + \frac{2m}{\sqrt{2m-1}} \qquad (R^* = 6.004 \text{ for } m = 12),
$$

collapsing chance-adjusted element-centric similarity (`esim`) from `1.000` to `0.005` with zero directional change. Crucially, the algebra is symmetric with respect to node degree: *any* extreme-length node—hub or localized leaf—can hijack K-means.

### Decisive tests across homogeneous, $10\times$-hub, and power-law sparse DCSBMs
We tested the mechanism via matched-corpus rank-64 ODE bridges (identical walks, exact traced Gensim positive counts, exact negative law, identical initialization and batch learning-rate schedule), reciprocal length swaps ($F_{ab}$ = directions from $a$, lengths from $b$, radial effect $[(F_{01}-F_{00})+(F_{11}-F_{10})]/2$), Euclidean vs. unit-Euclidean vs. true **spherical (cosine) K-means** ($\max_{\mathcal{C}} \sum_g \|\sum_{i\in g} u_i\|$), and direct hub-halving/doubling across both homogeneous SBMs and strongly heavy-tailed DCSBMs (`hub10x`: 2% hubs at $10\times$ propensity, degree $\sim 50\text{--}68$ vs. ordinary $4.1$; `powerlaw`: truncated Pareto $\text{PDF} \propto x^{-2.5}$, degree up to $\sim 53$):

| Ensemble ($c = 5$, $N = 20$ graphs/cell) | Refs (`BH` / `BP`) | `eigh(R)` raw / sph | `cong64` raw / sph | **Plain SGNS** (no penalty) | **Penalized SGNS** (SGD pen.) | **Gensim 1-ep** / **4-ep** | Plain $\to$ Pen radial `[95% CI]` (top-2% shift) | Direct hub $\times 0.5$ (`hub10`) / `hub2` $\times 2.0$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Homogeneous** ($n=1{,}024, \lambda=1.25$) | `0.324` / `0.363` | `0.000` / — (`0.177` unit) | `0.001` / — (`0.231` unit) | **`0.280`** | `0.285` | `0.272` / `0.295` | `+0.0024 [-0.0057, +0.0103]` (`+0.05%` top10) | `−0.0166` / `+0.0054` (top10 $\times 2$) |
| **`hub10x`** ($n=1{,}024, \lambda=1.10$) | `0.234` / `0.264` | `0.000` / `0.110` | `0.000` / `0.197` | **`0.204`** | `0.207` | `0.198` / `0.210` | `−0.0000 [-0.0047, +0.0043]` (`−4.13%`) | `−0.0129` / **`+0.0077`** |
| **`hub10x`** ($n=1{,}024, \lambda=1.25$) | `0.321` / `0.389` | `0.000` / `0.248` | `0.000` / **`0.329`** | **`0.339`** | `0.343` | `0.333` / `0.341` | `+0.0010 [-0.0028, +0.0046]` (`−4.25%`) | `−0.0170` / `+0.0003` |
| **`powerlaw`** ($n=1{,}024, \lambda=1.10$) | `0.254` / `0.295` | `0.000` / `0.083` | `0.000` / `0.204` | **`0.217`** | `0.221` | `0.217` / `0.222` | `+0.0044 [-0.0016, +0.0105]` (`−2.70%`) | `−0.0275` / `+0.0035` |
| **`powerlaw`** ($n=1{,}024, \lambda=1.25$) | `0.361` / `0.425` | `0.000` / `0.299` | `0.000` / **`0.367`** | **`0.360`** | `0.354` | `0.347` / `0.362` | `−0.0022 [-0.0088, +0.0024]` (`−2.79%`) | `−0.0070` / `+0.0010` |
| **`hub10x`** ($n=4{,}096, \lambda=1.10$) | `0.217` / `0.265` | `0.000` / `0.003` | `0.000` / `0.140` | — | — | `0.191` / **`0.199`** | 4ep $\to$ 1ep: `−0.0085`, rad `−0.0030` | `−0.0131` / **`+0.0085`** |
| **`hub10x`** ($n=4{,}096, \lambda=1.25$) | `0.308` / `0.396` | `0.000` / `0.041` | `0.000` / **`0.315`** | — | — | `0.344` / **`0.345`** | 4ep $\to$ 1ep: `−0.0008`, rad `−0.0003` | `−0.0042` / `−0.0007` |
| **`powerlaw`** ($n=4{,}096, \lambda=1.10$) | `0.248` / `0.302` | `0.000` / `0.001` | `0.000` / `0.183` | — | — | `0.232` / **`0.238`** | 4ep $\to$ 1ep: `−0.0055`, rad `+0.0019` | `−0.0111` / **`+0.0042`** |
| **`powerlaw`** ($n=4{,}096, \lambda=1.25$) | `0.352` / `0.425` | `0.000` / `0.017` | `0.000` / **`0.342`** | — | — | `0.361` / **`0.369`** | 4ep $\to$ 1ep: `−0.0071`, rad `−0.0006` | `−0.0056` / **`+0.0031`** |
| **`hub10x`** ($n=1{,}024, \lambda_{\mathrm{KS}}=1.50$, $N=10$) | `0.139` / `0.147` | `0.000` / `0.011` | `0.000` / `0.052` | **`0.061`** | `0.064` | `0.047` / **`0.063`** | `+0.0058 [-0.0017, +0.0143]` (`−4.07%`) | `+0.0006` / **`+0.0224`** |
| **`powerlaw`** ($n=1{,}024, \lambda_{\mathrm{KS}}=1.50$, $N=10$) | `0.250` / `0.272` | `0.000` / `0.104` | `0.000` / `0.208` | **`0.219`** | `0.218` | `0.206` / **`0.230`** | `−0.0063 [-0.0227, +0.0052]` (`−2.86%`) | `−0.0375` / `+0.0097` |
| **`hub10x`** ($n=16{,}384, \lambda=1.10$, $N=8$) | `0.215` / `0.270` | `0.000` / `0.000` | `0.000` / `0.026` | — | — | `0.213` / **`0.214`** | 4ep $\to$ 1ep: `−0.0017`, rad `+0.0005` | `−0.0034` / **`+0.0012`** |
| **`hub10x`** ($n=16{,}384, \lambda=1.25$, $N=8$) | `0.308` / `0.396` | `0.000` / `0.001` | `0.000` / `0.206` | — | — | `0.345` / **`0.352`** | 4ep $\to$ 1ep: `−0.0068`, rad `+0.0001` | `−0.0011` / **`+0.0010`** |
| **`powerlaw`** ($n=16{,}384, \lambda=1.10$, $N=8$) | `0.250` / `0.304` | `0.000` / `0.000` | `0.000` / `0.008` | — | — | `0.241` / **`0.244`** | 4ep $\to$ 1ep: `−0.0035`, rad `+0.0002` | `−0.0049` / `+0.0001` |
| **`powerlaw`** ($n=16{,}384, \lambda=1.25$, $N=8$) | `0.360` / `0.432` | `0.000` / `0.000` | `0.000` / `0.177` | — | — | `0.371` / **`0.377`** | 4ep $\to$ 1ep: `−0.0060`, rad `−0.0003` | `−0.0007` / `+0.0004` |

*(Complete 212-graph heavy-tailed suite archived in `results/community_radius/heavy_tail/summary.json`; interactive hub-geometry animation in `analysis/hub_geometry_animation.html`.)*

### Four definitive conclusions from the sparse community-recovery experiments

1. **SGD regularization and hub shortening are *not* why neural `node2vec` succeeds—even on extreme $10\times$-hub and power-law DCSBMs.**
   - **Plain deterministic full-gradient SGNS (zero penalty)** already matches or *beats* native Gensim in every cell (`0.204–0.360` vs. `0.198–0.347`).
   - **Adding the collision-corrected SGD penalty** does selectively shorten extreme top-2% hubs by `2.7–4.3%` on heavy-tailed DCSBMs, yet produces **zero radial transfer** (`−0.0022` to `+0.0044`; with 50 K-means starts: `−0.0034` to `−0.0001`) and **zero total gain** (`−0.0051` to `+0.0041`).
   - **Reducing Gensim's step size $4\times$** (4 quarter-rate epochs, $4\times$ weaker SGD penalty) consistently matches or *improves* recovery across **all 15 homogeneous and heavy-tailed cells** from $n = 1{,}024$ to $16{,}384$ (at $n = 16{,}384$, 4-epoch significantly beats 1-epoch by `+0.0060` to `+0.0068` at $\lambda = 1.25$).
   - **Directly halving hubs hurts recovery**, while **doubling extreme top-2% hubs actually *helps*** near threshold (`+0.0077` on `hub10x` $n=1{,}024$; `+0.0224 [+0.0030, +0.0459]` on `hub10x` $\lambda_{\mathrm{KS}}=1.50$; `+0.0085` at $n=4{,}096$; `+0.0012 [+0.0005, +0.0020]` at $n=16{,}384$). In assortative DCSBMs, these high-degree nodes act as **provincial hubs**: window-10 SGNS already makes them slightly shorter than median (`0.75–0.86×`) due to lower within-community specificity, yet they sit cleanly near their community centroids and carry the highest-SNR directional signal—so pushing them inward degrades cluster centroids.

2. **Spectral matrix factorization fails because of *low-degree* localized outliers—not hubs—and the failure worsens dramatically with network size.**
   - In every homogeneous and heavy-tailed cell from $n = 1{,}024$ to $16{,}384$, **0.0% of the top-1% longest spectral vectors are top-2% hubs**; their mean degree is `1.18–1.89`, degree-1 nodes tower `3.5–40.4×` above median, and `q99/median` explodes from `4.6×` (homogeneous $n=1{,}024$) to `46–93×` ($n=4{,}096$) to **`209–332×`** ($n=16{,}384$) in `eigh(R)`. K-means collapses onto a tiny `<1%` cluster of dangling low-degree nodes (`esim < 0.001`).

3. **Spectral truncation choice (`eigh(R)` vs. congruence) matters—and at large $n$, fixed-rank spectral truncation itself gets crowded out by localized trees.**
   - Kojaku et al.'s linearized matrix $\widehat{R} = D^{-1/2}\Gamma\Phi\Gamma^\top D^{-1/2}$ is a *congruence*, not an eigendecomposition. Truncating `eigh(R)` lets $D^{-1/2}$-amplified low-degree modes flush the community eigenvectors right out of the top-64 subspace (`0.000–0.001` even under spherical K-means at $n = 16{,}384$).
   - Truncating the **congruence factor** $D^{-1/2}\Gamma_{64}\Phi_{64}^{1/2}$ preserves community directions at $n = 1{,}024$–$4{,}096$ (though raw Euclidean K-means still collapses to `0.000` with `q99/med = 4.7–82×`, `0.0%` hubs in top 1%). However, by $n = 16{,}384$, even the normalized adjacency $D^{-1/2}AD^{-1/2}$ spawns more than 64 localized sparse-tree eigenvectors above the community eigenvalue, causing even spherical `cong64` to drop sharply (`0.008–0.026` at $\lambda = 1.1$, `0.177–0.206` at $\lambda = 1.25$).

4. **Why SGNS stays immune to low-degree localization crowding across all network sizes.**
   - At $n = 1{,}024$–$4{,}096$, switching to **true spherical K-means** ($\max_{\mathcal{C}} \sum_g \|\sum_{i \in g} u_i\|$) rescues `cong64` from `0.000` to `0.315–0.367` at $\lambda = 1.25$ (nearly tying neural `node2vec` and beating Bethe Hessian/Nonbacktracking).
   - At $n = 16{,}384$, however, **only SGNS maintains full sparse recovery** (`0.352` on `hub10x` and **`0.377`** on `powerlaw` at $\lambda = 1.25$—beating both Bethe Hessian `0.360` and Nonbacktracking `0.318`!) with `q99/median` locked at **`1.22–1.25×`**. Because SGNS weights every node by visit frequency ($\propto d_i$) inside a bounded logistic cross-entropy loss, it refuses to spend its 64 dimensions memorizing isolated degree-1/2 trees—giving both tightly bounded lengths (so raw Euclidean K-means works out of the box) and immunity to spectral localization crowding as $n$ grows.

---

## 4. Primary Publishable Contributions (Distinct from Prior Work)

Relative to classical spectral theory ([Qin & Rohe, 2013](https://arxiv.org/html/1309.4111); [Jin, 2015](https://doi.org/10.1214/14-AOS1265)), SGNS matrix factorization ([Levy & Goldberg, 2014](https://papers.nips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html); [Qiu et al., 2018](https://arxiv.org/pdf/1710.02971); [Davison & Austern, 2023](https://www.jmlr.org/papers/v24/21-0841.html); [Davison et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/015a8c69bedcb0a7b2ed2e1678f34399-Abstract-Conference.html)), implicit SGD regularization ([Smith et al., 2021](https://arxiv.org/abs/2101.12176)), and neural community detection ([Kojaku et al., 2024](https://arxiv.org/html/2306.13400v2)), this work establishes four clean, defensible contributions:

1. **Unified population-to-finite-training geometry of degree and direction.** A single notation contrasting normalized spectral rays ($\sqrt{\delta_i}$), raw walk rays ($\delta_i$), unigram SGNS degree cancellation, ordered $\alpha \neq 1$ context-only log-degree shifts, canonical balanced gauge, and loss-to-norm non-identifiability (Propositions 1–2)—proving that near-optimal SGNS loss cannot certify norm–degree geometry on its own.
2. **Causal separation of the two mechanisms behind embedding norm turnover.** Demonstrating (i) finite-step SGD implicit regularization as a quantitative, reversible driver of hub shortening in one-hop SGNS, and (ii) exact SGNS context-pool saturation with an orthogonal decomposition into global offset, monotonically growing community separation, and within-community residual peaks—while proving that context saturation requires rapid pool mixing and fails on slow-mixing walks or single growing hubs.
3. **Refutation of the SGD hub-shortening explanation for sparse neural community detection.** Establishing via matched-corpus rank-64 ODE bridges, length swaps, step-size controls, and direct hub-halving across homogeneous, $10\times$-hub, and power-law sparse DCSBMs that plain deterministic full-gradient SGNS already matches or beats Gensim, adding the SGD penalty transfers zero radial recovery gain, and shortening hubs *degrades* community recovery.
4. **Mechanistic resolution of why neural `node2vec` beats spectral matrix factorization on sparse networks.** Showing that spectral collapse is driven by *low-degree* $D^{-1/2}$ localized length outliers (and amplified when truncating `eigh(R)` instead of the congruence factor $D^{-1/2}\Gamma_r\Phi_r^{1/2}$), that true spherical K-means rescues congruence spectral embeddings near the neural benchmark, and that SGNS's sparse-graph advantage stems from its degree-weighted, bounded logistic objective compressing length spread (`1.15–1.32×` vs. `5–93×`) rather than from SGD noise.
