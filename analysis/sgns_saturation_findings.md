# When does an SGNS norm peak follow from graph structure alone?

**Bottom line:** An inverted-U norm–degree curve *can* appear at the exact, fully converged optimum of skip-gram with negative sampling (SGNS) — with no stochastic training or learning-rate schedule — **but only when the context distribution mixes quickly across a finite pool** (either the whole graph or a community). When contexts come from **actual random-walk paths**, or when a **single hub gains edges inside a fixed graph**, the exact SGNS optimum does **not** produce an inverted-U peak in raw balanced norm.

| Structural question | What happens at the exact SGNS optimum? | Evidence summary |
|---|---|---|
| **Can context saturation alone create a norm peak?** | **Yes** — under an imposed neighbor + uniform mixture. | `35/35` global-mixture curves qualify across `n = 128..8,192`; peak scales as $d_{\text{peak}} \propto n^{1.063}$ (`[0.992, 1.108]`). |
| **Can the peak track community size instead of network size?** | **Yes** — for the *within-community residual* norm under local mixing, while community separation itself keeps growing. | `45/45` larger-pool curves (`s = 128..512`, `n = 1,024..4,096`) peak at `10–20%` of $s$ ($s^{1.152}$ `[0.946, 1.332]`, zero $n$ shift). |
| **Do actual random walks on the same graphs peak inside?** | **No** — slow mixing assigns extreme negative scores to distant nodes, making degree-2 rings longest. | `0/35` ordinary geometric-walk curves qualify; **all `35/35` peak at degree 2** (including all 76 recovered low-probability rows). |
| **Does adding edges to one hub in a fixed graph produce a peak?** | **No** — raw balanced hub norms decline instead of turning over. | `0/18` raw-norm peaks under geometric windows and `0/18` under window-10 walks (`3/36` rank-16 fits peak, all at degree 2). |

![SGNS saturation and the hub control](../results/sgns_saturation/sgns_saturation.png)

[PDF figure](../results/sgns_saturation/sgns_saturation.pdf) · [Every hub cell and initialization](../results/sgns_saturation/hub_grid.png) · [Globally centered hub grid](../results/sgns_saturation/hub_centered_grid.png) · [Protocol and amendments](sgns_saturation_protocol.md) · [Interactive explainer](why_embedding_norms_peak.html#contexts)

---

## 1. How graph structure enters SGNS vector lengths

In standard collision-allowing SGNS, center node $i$ has exposure $c_i > 0$, conditional context distribution $P_{ij}$, negative-sampling law $q_j > 0$, and $k$ negatives per positive pair. The pointwise loss for score $m_{ij}$ is

$$
\ell_{ij} = c_i P_{ij}\log(1+e^{-m_{ij}}) + k c_i q_j\log(1+e^{m_{ij}}).
$$

Whenever $P_{ij} > 0$, the unique unrestricted score optimum ([Levy & Goldberg, 2014](https://papers.nips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html)) is

$$
M^*_{ij} = \log\frac{P_{ij}}{k q_j}.
$$

Center exposure $c_i$ cancels from this unrestricted target (though it weights rank-constrained fits). To map scores to well-defined vector lengths, we fix the **canonical balanced factorization** $M = UV^\top$ with $U^\top U = V^\top V$; for symmetric $M$, the input Gram matrix is $|M|$.

### The context-pool saturation mechanism

Consider a $d$-regular undirected graph on $S$ nodes with uniform noise $q_j = 1/S$ and an **explicit context-mixture model**:

$$
P = \beta \frac{A}{d} + (1-\beta)\frac{J}{S}, \qquad 0 < \beta < 1.
$$

A fraction $\beta$ of contexts are direct neighbors; the remaining $1-\beta$ are drawn uniformly from the whole graph. Writing occupancy $p = d/S$ and $c = \beta/(1-\beta)$, the exact score matrix is

$$
M^* = m_0 J + \Delta(p) A, \qquad m_0 = \log\frac{1-\beta}{k}, \qquad \Delta(p) = \log\!\left(1 + \frac{c}{p}\right).
$$

As degree $d$ grows, a node gains more distinct neighbors ($p$ rises), while each neighbor's log contrast $\Delta(p)$ dilutes and the remaining contrast with non-neighbors ($1-p$) shrinks. With centering matrix $H = I - J/S$, the exact centered squared score variance per node is

$$
\frac{\|(M^* H)_{i,:}\|^2}{S} = p(1-p)\left[\log\!\left(1+\frac{c}{p}\right)\right]^2 \equiv F(p),
$$

which vanishes at both $p \to 0$ and $p \to 1$.

**Exact bridge from scores to balanced norms:** Using the nonconstant adjacency eigenvalues $\lambda_2, \dots, \lambda_S$, the average squared distance from the embedding centroid satisfies the exact identity (requiring no optimization)

$$
\overline{r_{\mathrm{centered}}^2} = \frac{\Delta(p)}{S}\sum_{\ell=2}^S |\lambda_\ell(A)|,
$$

and the raw squared norm adds the shared offset $|m_0 + p\Delta(p)|$. For vertex-transitive circulant graphs, every node's norm equals this average. Under a Gaussian spectral approximation for random circulant graphs,

$$
\overline{r_{\mathrm{centered}}^2} \simeq \sqrt{\frac{2}{\pi}}\sqrt{S}\sqrt{F(p)},
$$

which predicts $S^{1/4}$ norm scaling and places the peak at the maximizer of $F(p)$. For $\beta = 1/2$ ($c = 1$), the stationary condition $(1-2p)\log(1+1/p) = 2(1-p)/(p+1)$ gives $p_* \simeq 0.140208$ (verified symbolically with SymPy and numerically against dense SVD). This fraction depends on $\beta$ and the spectral approximation; it is not a universal SGNS constant.

### Why actual random walks behave differently

The mixture $P = \beta A/d + (1-\beta)J/S$ approximates a multi-step walk **only if the walk mixes immediately after step one**. On sparse regular graphs (especially a degree-2 ring), an ordinary geometric walk $P = \frac{1}{2}T + \frac{1}{4}T^2 + \cdots$ mixes slowly: distant nodes receive exponentially tiny probabilities, creating huge negative scores in $M^*$. Representing those steep long-range contrasts requires large balanced vectors at low degree, so the global maximum shifts all the way down to degree 2.

---

## 2. Separating community direction from within-community variation

To see how community size $s$ enters without conflating it with total network size $n$, take $K = n/s$ equal blocks ($B$ = same-block indicator, $A$ = within-block $d$-regular edges) and the controlled local-mixing model

$$
P = (1-\tau)\left[\beta\frac{A}{d} + (1-\beta)\frac{B}{s}\right] + \tau\frac{J}{n},
$$

where the tiny global floor $\tau$ keeps all scores finite. (This is a controlled context-pool model on isolated blocks, not an ordinary walk on a connected graph.)

The neighborhood contrast $\Delta_s = \log(1 + c_{\mathrm{eff}}/p)$ now depends on **within-community occupancy** $p = d/s$, with $c_{\mathrm{eff}} = (1-\tau)\beta / [(1-\tau)(1-\beta) + \tau s/n]$ nearly independent of $n$ for small $\tau$. Consequently, the squared balanced norm decomposes orthogonally into three structural components:

1. **Shared offset** (global mean coordinate),
2. **Community-centroid component:** $r_{\mathrm{community}}^2 = (1 - 1/K)(\gamma + p\Delta_s)$, which **strictly increases** with $p$ because $\frac{d}{dp}[p\log(1+c/p)] = \log(1+c/p) - c/(p+c) > 0$,
3. **Within-community residual** (distance from the node's community centroid): obeys the exact spectral formula above with $S$ replaced by $s$, peaking near `0.14s` for $\beta = 1/2$.

**Structural takeaway:** In this model, **community separation grows monotonically with within-block degree**, while the inverted-U belongs exclusively to **within-community residual variation**. Treating a node's full raw norm as a proxy for community strength conflates these distinct components.

---

## 3. Complete experimental record

All exact calculations use $k = 5$ negatives and balanced factors. An interior peak qualifies only if it exceeds both endpoints on the frozen degree grid by at least `5%` of its own height.

| Experiment | Result | Interpretation & scope |
|---|---|---|
| **Global context mixture** (`n = 128..8,192`, 5 seeds/size) | `35/35` raw-norm curves qualify; $d_{\mathrm{peak}} \propto n^{1.063}$ (`[0.992, 1.108]`) | Structural SGNS norm peak exists without finite training. |
| **Ordinary geometric walks on same 35 graphs** (Nov 26 log-space follow-up recovering all 76 missing low-$p$ rows) | `0/35` qualify; **all `35/35` raw and centered curves peak at degree 2** (overlap error $\le 5.3 \times 10^{-7}$) | Slow-mixing walk paths eliminate the interior global peak. |
| **Local context mixture, larger pools** (`s = 128, 256, 512` × `n = 1,024, 2,048, 4,096`, `τ = 0.01`) | `45/45` within-community residual curves qualify; peaks at `10.2–20.3%` of $s$, scaling $s^{1.152}$ (`[0.946, 1.332]`), identical across $n$ | Peak tracks context-pool size $s$ for the residual component under local mixing. |
| **Initial smaller local pools** (`s = 32, 64, 128`, `τ = 0.01`) | `24/45` qualify; `0/15` at `s = 32` | Larger-pool run is a disclosed follow-up; finite-size failures retained. |
| **Single growing hub in fixed simple SBM** (`n = 128, 256, 512` × `s = 32, 64`, 3 seeds/cell) | `0/18` raw-norm peaks for geometric walks; `0/18` for window-10 walks | Growing one hub's degree inside a fixed graph does not generate a raw-norm inverted-U at the exact optimum. |
| **Rank-16 expected SGNS on hub targets** (2 starts/target) | `3/36` qualifying raw-norm curves, all at degree 2 (`447/564` fits pass stability criteria) | Low-rank compression does not create size-scaling hub peaks here. |
| **Globally centered hub norms** (alternative origin) | `5/18` exact geometric, `1/18` exact window-10, `5/36` rank-16 qualify; all at degrees `2–7` | Changing the origin yields a few low-degree peaks, but no consistent $n$- or $s$-scaling law. |

The hub intervention keeps background edges fixed and adds distinct neighbors in a nested order (~90% within-community until the local pool is exhausted, then outside). Once local neighbors saturate, additional edges spill across communities and reduce the hub's cosine alignment with its community centroid (Panel F), without producing a universal angular threshold.

---

## 4. Numerical checks and limitations

- **Exact hub verification:** `564` exact hub evaluations across both kernels, zero support failures, maximum discrepancy `1.34 × 10⁻¹⁵` between evaluated loss and the analytic optimum.
- **Rank-16 fit diagnostics:** Across `282` geometric-window targets (`564` fits from spectral and random starts), `447` met prespecified gradient and drift criteria and `117` hit the iteration cap; both starts passed on `187` targets. Balanced hub norms agreed within `5%` on `258/282` targets (median `1.02%`, max `53.4%`), so rank-constrained uniqueness is not guaranteed.
- **Scale-invariance negative control:** Multiplying all edge weights uniformly changes weighted degree but leaves random-walk contexts, stationary noise, and SGNS targets invariant (verified by unit test). Context saturation reflects *distinct context occupancy*, not raw edge-weight scaling.
- **Scope boundary:** These experiments use standard collision-allowing SGNS without Gensim's collision skipping, finite corpus noise, subsampling, or sigmoid clipping. Regular-graph sweeps and single-hub interventions also differ from heterogeneous graphs with many interacting hubs.

---

## 5. Implication for the paper

The defensible structural mechanism is **saturation of distinct context profiles**: SGNS's logarithmic dilution competes against distinct context occupancy and remaining unoccupied contrast, setting a scale ($n$ or $s$) only when the context distribution mixes fast enough over that pool. Crucially:

- The calculations give an exact orthogonal decomposition into **shared offset + community centroid + within-community residual**, showing that inverted-U saturation belongs to within-community variation while community separation persists.
- Because neither actual walks on regular graphs nor single growing hubs produce raw-norm peaks at the exact optimum, **context saturation alone does not explain the rising branch or empirical peak of heterogeneous-graph `node2vec` curves** — finite training and step-size dynamics remain essential.

---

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

Key outputs: `results/sgns_saturation/calibration*.json.gz`, `results/sgns_saturation/hub/`, `results/sgns_saturation/fit/`, `results/sgns_saturation/factors/`, `summary.json`, `figure_metrics.json`, and `results/norm_synthesis/verified.json` (14 passing pytest checks, SymPy-verified derivatives, and recovered log-space walk curves).
