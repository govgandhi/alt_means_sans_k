# Adversarial verification: spectral / latent-space / hyperbolic claims

Date: 2026-11-14. Sources downloaded under
`/private/tmp/claude-502/-Users-fjb5wj--claude-spares-spare-kfiD7W/48f38424-b2f2-4926-b6b7-e83dc3ae4bf2/scratchpad/litreview/downloads/verify_spectral/<n>/`;
text extracted with `pdftotext -layout` into `.../litreview/vs_text/`.

## 1. Zhang & Tang, arXiv 2101.07354 — PARTLY (math confirmed; venue/title/year and factorization wording differ)

Sources: arXiv v1 (18 Jan 2021) and v2 (24 Oct 2022) PDFs; Crossref record for DOI 10.1109/TPAMI.2023.3327631.

- Titles: v1 = "Consistency of Random-walk Based Network Embedding Algorithms" (JMLR-style preprint); v2 = "Exact Recovery of Community Structures Using DeepWalk and Node2vec". **Published title differs from both**: Crossref gives "A Theoretical Analysis of DeepWalk and Node2vec for Exact Recovery of Community Structures in Stochastic Blockmodels", IEEE TPAMI **vol. 46, no. 2, pp. 1065–1078, issue dated Feb 2024** (DOI registered 2023-10-25, i.e. early access late 2023). DOI in the claim is correct; "TPAMI 2023" is only the early-access year — cite as TPAMI 46(2) 2024.
- Negative sampling: v2 Sec. 2.1, Eq. (2.4): P_ns is "the empirical unigram distribution" of column sums of C (exponent 1, no 3/4). CONFIRMED.
- Population matrix: v2 Eq. (2.9) M0 = log[(2|P|/(κγ)) Σ_{t=tL}^{tU} (L−t) D_P^{-1} W^t], W = P D_P^{-1}, elementwise log; the window sum is (L−t)-weighted, normalized by γ = ½(L−tL−tU)(tU−tL+1). "Window-averaged co-occurrence ratio" is a fair loose paraphrase (it is a weighted sum, and the analysis assumes tL ≥ 2, Remark 5).
- DCSBM: v2 Appendix **A.4 "Strong recovery for DCSBM"** (dense regime) derives M0'' = D_P^{-1}ΘZΞ'ZᵀΘD_P^{-1} = ZΘ̃Ξ'Θ̃Zᵀ using θ_i/p_i constant within a community, hence **M0 = Z Ξ Zᵀ** (θ cancels; block-constant). **B.5** extends to the sparse regime. Main-text pointer: Remark 7 ("Section A.4 and B.5 in the Supplementary File"). CONFIRMED for v2. Note: **v1 (2021) explicitly had no formal DCSBM result** (v1 Sec. 4: "we had not provide formal theoretical results on consistency of node2vec embedding for DCSBMs"), only a Discussion remark that proofs should carry over.
- Homogeneity: Remark 7 and end of A.4: bounds hold "as long as max_i θ_i / min_i θ_i = O(1) and θ_i ∈ (0,1)". CONFIRMED (also requires θ_i ∈ (0,1)).
- Not SGD: Sec. 2.3 explicitly replaces SGD with matrix factorization; Eqs. (2.11)–(2.12): **truncated SVD** M̃0 = ÛΣ̂V̂ᵀ, with **F̂ = Û_d (unscaled left singular vectors) and F̂' = V̂_d Σ̂_d**. So "truncated eigen-factorization" is loosely right (Sec. 3.1 itself says "eigendecomposition"), but the precise object is a truncated SVD with all singular values on the context side — relevant for a norm review: their node embedding rows have no singular-value scaling. SGD node2vec appears only in simulations (Tables 1–2).

## 2. Hoff, Raftery & Handcock (2002), JASA 97(460):1090–1098 — PARTLY (projection half confirmed; "hubs at centre" half not in this paper)

Source: JSTOR-scan PDF with text layer from handcock.github.io (the UW copy is image-only). Venue/DOI as claimed (JASA 97, no. 460, Dec 2002, 1090–1098).

- **Sec. 2.2 "Projection Models" (p. 1092)**: each actor has a unit-length vector of characteristics v_i; per-node activity parameters are said to be equivalent to "latent vectors of various lengths": z_i = a_i v_i with a_i > 0 the activity level; log-odds(y_ij=1) = α + βx_ij + z_iᵀz_j/|z_j|. So length = activity, direction = characteristics: CONFIRMED. Precision: this is the *sender's* activity in a directed model (the receiver's length is divided out; motivated by an actor who sends many ties); a variant with the other normalization is mentioned for differential rates of *accepting* ties (OCR of that formula is garbled). The classroom example (Sec. 4.3) plots angle on a circle and symbol size increasing in vector magnitude.
- **"Distance model places hubs near the centre"**: NOT stated in this paper as a property of the model. The only related material is (i) the n-star illustration in Sec. 2.1 "Distance Models" (p. 1092; the star is d_2-representable by putting non-central actors in pairs on either side of the central actor), and (ii) Sec. 4.2 remark that the Medici family's average distance to others is the third smallest. Neither is a general statement that high-degree nodes sit at the configuration's centre. As attributed to Hoff et al. 2002, this half is WRONG/unsupported (the hub-centrality artifact is discussed in Krivitsky et al. 2009; see claim 3).

## 3. Krivitsky, Handcock, Raftery & Hoff (2009), Social Networks 31(3):204–213 — CONFIRMED (as an illustrated example, within clusters; "removes" is slightly strong)

Source: author PDF (UW, Raftery's page), journal-typeset, doi:10.1016/j.socnet.2009.04.001 printed on p. 204.

- **Sec. 4.2 "Example 2: A preferential attachment network with and without transitivity and community structure" (pp. 209–210; Fig. 6)**: for the simulated *clustered* network (150 nodes, Yule degree sequence), the latent-cluster model *without* random effects gives the "Green" and "Blue" clusters a hub-and-spokes shape — high-degree nodes in the middle, many low-degree nodes in a ring around them; the model *with* random sociality effects "addresses this" by assigning high/low sociality effects to high/low-degree nodes so they can be positioned together ("structure adjusted for degree").
- Also **Sec. 4.1 (Sampson's monks, Fig. 2)**: an unpopular monk (few in-ties) is pushed to the edge of his group without receiver effects and moves toward the group centre when receiver effects are added.
- Precision: (i) the hub-centre/periphery pattern is shown **within clusters**, not about the global configuration centre; (ii) it is demonstrated by example, not proved; (iii) for directed data the remedy is sender/receiver effects (Eq. 4), for undirected it is sociality effects; (iv) the paper says the effects "address" the artifact — "removes" is a mild overstatement.

## 4. Rubin-Delanchy, Cape, Tang & Priebe (2022), JRSSB 84(4):1446–1473 — CONFIRMED (a, b, c), with precision notes

Sources: arXiv 1709.05506v5 (16 Nov 2021) PDF; Crossref for 10.1111/rssb.12509 (JRSSB Series B 84(4), 1446–1473, issued 2022-06-03; authors match). Section/appendix labels below are from arXiv v5; the journal version may number its supplement differently (not checked).

- (a) **Sec. 2.1.3 "The degree-corrected stochastic block model"**: weight w_i ∈ [0,1], A_ij ~ Bernoulli(w_i w_j B_{Z_i Z_j}); GRDPG positions X_i = w_i v_{Z_i}, "on one of K rays emanating from the origin". The Introduction (arXiv v5 p. 2) states ‖X_i‖₂ ∝ w_i, so larger-magnitude positions "tend to have larger degree". CONFIRMED. Note: since Q ∈ O(p,q) is linear, ‖QX_i‖ = w_i‖Qv_k‖ — proportionality to w_i *within a ray* survives, but the per-community constant (cross-community norm comparison) does not.
- (b) **Sec. 2.2 "Identifiability"**: X identifiable only up to Q ∈ O(p,q) = {M : MᵀI_{p,q}M = I_{p,q}} (indefinite orthogonal group); when q > 0 these "can affect inter-point distances" (Fig. 4 shows hyperbolic rotations ρ_θ changing which points are closer). CONFIRMED, with the qualifier that this bites only when q > 0 (q = 0 reduces to O(d), which preserves norms and angles; O(p,q) also contains ordinary rotations). The paper's explicit wording is about inter-point distances; the angle consequence is shown in A.2.
- (c) **Appendix A.2 "Distortion under the degree-corrected stochastic block model" (Fig. 12, pp. 24–26)**: two 2-community DCSBM graphs (n = 5000, block matrix B(1) with one positive and one negative eigenvalue), same B, different weight distributions (uniform vs community-specific Beta). The hyperbolic angle arcosh(v1ᵀI_{1,1}v2) is a population quantity "not dependent on the node weights"; the two hyperbolic angles are identical while the Euclidean angles "visibly" differ. CONFIRMED — the appendix number (A.2) is right. Precision: the Euclidean-angle dependence on the degree distribution is demonstrated by one simulation, not derived; the hyperbolic construction is stated for signature p = 1, q ≥ 1.

## 5. Modell & Rubin-Delanchy (2021), arXiv 2105.00987 — CONFIRMED, but the 1/degree law is the *sparse-regime* result; no journal venue found

Source: arXiv v2 (4 May 2021) PDF, "Spectral clustering under degree heterogeneity: a case for the random walk Laplacian" (A. Modell, P. Rubin-Delanchy, Bristol). 22 pp.

- Degree-free concentration: Abstract and **Corollary 4.3** (Sec. 4): under the DCSBM, the random-walk spectral embedding (after alignment by Q) converges to K points ṽ_k = ρ_n^{-1/2} v_k / Σ_j w_j B_{k z_j} — community-only, no w_i. Theorem 4.1 gives uniform consistency (needs nρ_n = ω(log^{4c} n)). Precision: the d-dim embedding lives on a (d−1)-dim hyperplane; the first coordinate is dropped after alignment (Fig. 2 discussion); estimates are up to an identifiability transform Q.
- Variance ∝ 1/degree: **Theorem 4.2 / Corollary 4.3**: covariance Σ(z_i,w_i) = Σ_ℓ π_ℓ I_{p,q}Δ^{-1}Γ_ℓ(z_i,w_i)Δ^{-1}I_{p,q} / (w_i ω_{z_i}²). In the **sparse regime (ρ_n → 0)** Γ_ℓ does not depend on w, so the covariance scale is ∝ 1/w_i (Sec. 5.1: "inversely proportional to the weight parameter" in sparse graphs). In the **dense regime (ρ_n = 1)** Γ_ℓ contains (1 − wθ_ℓB_kℓ), so the relation is only "inversely related", not proportional. Claim is right only for the sparse regime.
- Venue: arXiv lists no journal reference; Crossref bibliographic search and a web search found no journal/proceedings version. Report as arXiv preprint (CANNOT-VERIFY any publication venue).

## 6. Park & Hao (2026), arXiv 2608.10845 — CONFIRMED (exists; result as stated, under an RDPG with PSD B)

Source: arXiv 2608.10845v1 (11 Aug 2026) PDF. Title: **"Spectral Embeddings of Degree-α Laplacians in Random Dot Product Graphs"**; authors **John Park (University of Hong Kong) and Ning Hao (University of Arizona)**; stat.ML. Preprint only (no journal ref).

- Family: Sec. 1, D^{-α}AD^{-α}, α ∈ [0,1]; α = 0 adjacency, α = 1/2 symmetric Laplacian, larger α = stronger normalization (attributed first to Ali & Couillet 2018 in a centred modularity form).
- Population: Sec. 3, L_α = T^{-α}PT^{-α}, X_α = T^{-α}X (T = expected degrees). **Corollary 1 (Sec. 4.1 "Population Geometry Under the DCSBM")**: rescaled population row → m_α(ϑ,k) = ϑ^{1−α} ν_k / γ_k^α, with γ_k = θ̄ Σ_m π_m B_km. Text: for α < 1 the centre is proportional to ϑ^{1−α}; at α = 1 the dependence disappears and community members share one centre. CONFIRMED.
- Precision: (i) the model is an RDPG — the DCSBM is embedded via Example 3 only when **B is positive semidefinite**, with θ ∈ (0,1]; (ii) the "community vector" is ν_k/γ_k^α, i.e. its length also depends on α through the community's mean expected degree; (iii) α = 1 here is D^{-1}AD^{-1}, not the random-walk Laplacian D^{-1}A of Modell & Rubin-Delanchy; (iv) the paper's main contribution is the second-order (covariance) result: in the sparse regime Σ_α depends on ϑ only through the factor ϑ^{1−2α}, and the conclusion is that no single α is uniformly best (abstract; Sec. 4.2+).

## 7. Zhang, Yang & Radicchi (2021) PRE 104, 044315 + companion PRE 103, 012305 — CONFIRMED (numbers exact; but the quantity is distance from the *geometric centre*, not the vector norm)

Sources: arXiv 2106.10198v1 PDF; the Supplemental Material linked from the arXiv abstract (homes.sice.indiana.edu/filiradi/Mypapers/SM_systematic.pdf, 12 pp.; I did not check whether the APS-hosted SM is identical); arXiv 2011.08103v2 PDF; Crossref for both DOIs.

- Titles: PRE 104, 044315 (22 Oct 2021) = **"Systematic comparison of graph embedding methods in practical tasks"**; companion PRE 103, 012305 (14 Jan 2021) = **"Model-free hidden geometry of complex networks"** (both Yi-Jiao Zhang, Kai-Cheng Yang, Filippo Radicchi).
- **SM Fig. S7 (SM p. 12; SM Sec. V "Connection to centrality measures")**: heat map of the "average absolute rank correlation" (Spearman) between centrality measures and a node's distance from the geometric centre, averaged over **13 real-world networks with 1000 < N < 5000**. Degree row, read from the rendered figure: Node2vec **0.24**, LE 0.43, HOPE 0.45, Isomap 0.64, Hydra 0.60, Poincaré maps 0.50, HyperMap **0.97**, Mercator **0.95**, HyperLink 1.00. CONFIRMED, figure number correct. SM text: no obvious relation between node centrality and distance r for Node2vec.
- Precision for a norm review: (i) for Euclidean methods r is Euclidean distance from the **geometric centre (centroid)**, not from the origin, so this is not the node2vec vector norm; (ii) node2vec was run with d = 128 (main text), presumably with the paper's default walk settings; (iii) for the hyperbolic methods r is the radial coordinate.
- Main text (Sec. II, p. 3) also says angular coordinates encode community structure and radial coordinates "often convey centrality information".
- Companion (arXiv 2011.08103, PRE 103, 012305): uses classical MDS of shortest-path distances (they note it is often called Isomap); abstract: distance from the geometric centre "is representative for its closeness centrality". CONFIRMED.

## 8. Gugelmann, Panagiotou & Peter (2012), arXiv 1205.1470 — CONFIRMED (Lemma 3.2, Eq. 3.10; strictly it is a ball-measure statement, degree follows)

Source: arXiv 1205.1470v1 PDF, "Random Hyperbolic Graphs: Degree Sequence and Clustering" (L. Gugelmann, K. Panagiotou, U. Peter). Published venue not checked here.

- **Lemma 3.2, Eq. (3.10)** (p. 8): μ(B_r(R) ∩ B_0(R)) = [2α e^{−r/2} / (π(α − 1/2))]·(1 ± O(e^{−(α−1/2)r} + e^{−r})). The text right after explains that a vertex at radius r is connected to every point in that intersection, so its degree is Binomial(n, that mass): expected degree ≈ n·2α e^{−r/2}/(π(α−1/2)) = Θ(n e^{−r/2}); O(1) when r ≈ R = 2 log n. CONFIRMED, with the constant 2α/(π(α−1/2)) and the α > 1/2 regime (model G_{α,C}(n), R = 2 log n + C). Precision: the lemma states the measure; the expected-degree reading is in the accompanying explanation (and is used later, e.g. Eq. 4.3, as O(n e^{−r/2})).

## 9. Papadopoulos et al. (2012) Nature 489:537–540 and Krioukov et al. (2010) PRE 82:036106 — CONFIRMED (both), with the exact forms below

Sources: arXiv 1106.0286v3 (18 Apr 2013; main text + SI) and arXiv 1006.5169v2 (10 Sep 2010) PDFs; Crossref confirms "Popularity versus similarity in growing networks", Nature 489(7417):537–540 (Sep 2012; Papadopoulos, Kitsak, Serrano, Boguñá, Krioukov) and "Hyperbolic geometry of complex networks", PRE 82(3):036106 (9 Sep 2010; Krioukov, Papadopoulos, Kitsak, Vahdat, Boguñá). Equation numbers are from the arXiv versions.

- Papadopoulos: birth time t is "the simplest proxy to popularity"; nodes get random angles on a circle (similarity); mapping birth time to radius via **r_t = ln t** (main text; Fig. 1). Precision: (i) with popularity fading, the radius drifts, r_s(t) = β r_s + (1−β) r_t with r_s = ln s, β ∈ [0,1]; (ii) for real networks, radii are inferred from observed degree via k_s(t) ∼ e^{r_t − r_s(t)} (SI, mapping-method section), angles by MCMC likelihood maximisation. CONFIRMED.
- Krioukov: **Sec. V "Heterogeneous topology implies hyperbolic geometry", Eq. (37): κ = κ0 e^{ζ(R−r)/2}**, i.e. r = R − (2/ζ) ln(κ/κ0); for curvature K = −1 (ζ = 1) this is exactly r = R − 2 ln(κ/κ0). R is fixed by Eq. (25), N = ν e^{ζR/2}; κ0 is the minimum expected degree (Eq. 32). The resulting radial density exponent is α = ζ(γ−1)/2. CONFIRMED; cite as Eq. (37), noting the general-ζ form.

## 10. Tifrea, Bécigneul & Ganea (2019), "Poincaré GloVe: Hyperbolic Word Embeddings", ICLR 2019, arXiv 1810.06546 — PARTLY (invariance argument confirmed; "fix using word frequency" is only one of two options, and the fix is centring + rotation per 2-D factor)

Sources: arXiv 1810.06546v2 (22 Nov 2018) PDF; ICLR 2019 poster page (iclr.cc/virtual/2019/poster/787) via web search; venue ICLR 2019 confirmed by ICLR and MPI records (OpenReview id Ske5r3AqK7).

- Loss: Sec. "GloVe in metric spaces", Eq. (3): J = Σ f(X_ij)(−h(d(w_i, w̃_j)) + b_i + b̃_j − log X_ij)², i.e. it depends on embeddings only through distances (plus biases).
- **Sec. 7 "Towards a principled score for entailment / hypernymy", paragraph "Invariance of distance-based embeddings to isometric transformations"** (pp. 4–5): Nickel & Kiela's norm-based is-a score rests on the intuition that the Euclidean norm encodes generality, but that choice "is not intrinsic" when the loss involves only distances; training is invariant to any isometry of D^n (e.g. hyperbolic translation), so "an isometry has to be found and fixed" before non-intrinsic use. CONFIRMED that the origin/norm is not intrinsic.
- The fix (Sec. 7, Algorithm 1, Fig. 2): in each D² factor of the product (D²)^n, (i) re-centre by Möbius-translating all words by m = (s+g)/2, the midpoint of the means of a "generic" set G and a "specific" set S, then (ii) rotate so the generic direction maps to (0,1), then map to H² so the second coordinate acts as a Gaussian σ. Two ways to pick G and S: **"Unsupervised 5K+5K"** — G = 5k most frequent, S = 5k least frequent of the 50k most frequent words (this is the word-frequency route); **"Weakly-supervised WN x+x"** — G/S from top/bottom WordNet levels. So "they fix it after training using word frequency" is PARTLY right: frequency is the unsupervised option; the best hypernymy results use the WordNet-based weak supervision (Sec. 9 discussion: supervision used only as post-processing). Also the fix sets a direction (rotation), not just an origin, and the generality readout is the H² second coordinate, not the vector norm.

## Verdict summary

| # | Paper | Verdict | Main correction |
|---|---|---|---|
| 1 | Zhang & Tang | PARTLY | Math right (App. A.4/B.5 of v2; unigram exponent 1; max θ/min θ = O(1)). Published as TPAMI **46(2):1065–1078, 2024** under a third title; factorization is truncated SVD with F̂ = Û_d (unscaled); v1 had no formal DCSBM result |
| 2 | Hoff et al. 2002 | PARTLY | Projection-model half right (Sec. 2.2; sender activity); "distance model puts hubs at centre" is not in this paper |
| 3 | Krivitsky et al. 2009 | CONFIRMED | Shown by example (Sec. 4.2, Fig. 6; also Sec. 4.1), within clusters; effects "address", not provably "remove" |
| 4 | Rubin-Delanchy et al. | CONFIRMED | (a) Sec. 2.1.3; (b) Sec. 2.2, only bites for q > 0; (c) App. A.2/Fig. 12 is a simulation demonstration |
| 5 | Modell & Rubin-Delanchy | CONFIRMED (sparse regime) | Cov ∝ 1/w_i only for ρ_n → 0; dense regime only inversely related; no journal venue found |
| 6 | Park & Hao 2026 | CONFIRMED | Corollary 1: m_α = ϑ^{1−α}ν_k/γ_k^α; RDPG with PSD B; α = 1 is D^{-1}AD^{-1} |
| 7 | Zhang, Yang & Radicchi | CONFIRMED | SM Fig. S7: 0.24 / 0.97 / 0.95 (13 networks); quantity is distance from centroid, not norm |
| 8 | Gugelmann et al. | CONFIRMED | Lemma 3.2 Eq. (3.10), constant 2α/(π(α−1/2)), α > 1/2 |
| 9 | Papadopoulos 2012; Krioukov 2010 | CONFIRMED | r_t = ln t (plus fading drift); Krioukov Eq. (37) κ = κ0 e^{ζ(R−r)/2} ⇒ r = R − (2/ζ)ln(κ/κ0) |
| 10 | Poincaré GloVe | PARTLY | Invariance argument right (Sec. 7); frequency-based G/S is only the unsupervised option (WordNet option also), fix = centring + rotation per D² factor |
