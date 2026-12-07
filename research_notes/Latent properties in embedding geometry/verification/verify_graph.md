# Adversarial fact-check: node-embedding norm/direction claims (verify_graph)

Date: 2026-11-14. Sources downloaded to
`/private/tmp/claude-502/-Users-fjb5wj--claude-spares-spare-kfiD7W/48f38424-b2f2-4926-b6b7-e83dc3ae4bf2/scratchpad/litreview/downloads/verify_graph/<n>/`
(text extracted with `pdftotext -layout`). Scripts in
`/private/tmp/claude-502/-Users-fjb5wj--claude-spares-spare-kfiD7W/48f38424-b2f2-4926-b6b7-e83dc3ae4bf2/scratchpad/litreview/verify_graph/`.

Verdict scale: CONFIRMED / PARTLY / WRONG / CANNOT-VERIFY.

---

## Claim 1 — Zhang, Lu & Shai (CIKM 2018, pp. 1643–1646, DOI 10.1145/3269206.3269320)

**Verdict: CONFIRMED for DeepWalk and node2vec; PARTLY for LINE. The constant-LR condition is stated for the Fig. 1
experiment and only implied for Fig. 2.**

Source: author-hosted camera-ready `https://jlu.myweb.cs.uwindsor.ca/n2v.pdf` → `downloads/verify_graph/1/n2v.pdf` (4 pp.; it
carries the ACM copyright block and the DOI). The ACM DL PDF (OpenAlex/S2 list it as bronze OA) returned a Cloudflare challenge /
HTTP 403, so it was not compared. Authors: Yi Zhang, Jianguo Lu (Univ. Windsor), Ofer Shai (Chan Zuckerberg Initiative).
- Sec. 1.1 / Fig. 1 (p. 1): BlogCatalog node classification, mean of 5 independently trained models, learning rate "fixed value of
  0.025 instead of a decaying learning rate", snapshot every 10^6 training samples. Text: performance rises "to the peak after
  five iterations, then drop[s] down continuously". From the render: DeepWalk peaks ≈ 5 and node2vec ≈ 4 iterations, but LINE
  peaks later (≈ 8–10). Declines are small: micro-F1 ≈ 0.398 → 0.389 (DeepWalk), 0.404 → 0.396 (node2vec), 0.376 → 0.368 (LINE),
  inside wide shaded bands (LINE especially). "Iteration" = one scan of the data (Sec. 1); the x-axes are log-scale.
- Sec. 1.2 / Fig. 2 (p. 2): four degree bins, ≤ 2² | 2²+1…2⁴ | 2⁴+1…2⁸ | ≥ 2⁸+1. Each bin is the average L2 norm of 25 randomly
  chosen nodes (no repeats stated), over iterations ≈ 0.1–50. Row 1 = embedding (input) vectors, row 2 = output vectors. Text
  (for all three algorithms): larger-degree nodes have larger norms "in the first few iterations", their norms "tend to converge",
  and the small nodes' norms "keep growing and surpass" them, after which performance degenerates.
  Fig. 2 render: DeepWalk and node2vec match exactly, in both rows. The ≥ 257 bin leads at 0.1 iterations and plateaus near 10
  (embeddings) or 12 (outputs); the ≤ 4 bin overtakes it at ≈ 2–4 iterations and reaches ≈ 25 (embeddings) or 38 (outputs) by 50.
  The final ordering is fully inverted (low degree > … > high degree).
  LINE is weaker on both counts: the top bin keeps rising (≈ 25 → 52) instead of plateauing; the mid bins overtake it at ≈ 1–5
  iterations but the ≤ 4 bin only at ≈ 20; and the final order is non-monotone (5–16 > 17–256 > ≤ 4 > ≥ 257).
- The learning-rate condition is stated in Sec. 1.1 for Fig. 1. Sec. 1.2 does not restate it for Fig. 2 (same set-up implied).

---

## Claim 2 — Davison, Morgan & Ward (NeurIPS 2024; arXiv 2310.17712v3, dated 22 Oct 2024)

**Verdict: CONFIRMED (all parts), with two precision notes.**

Source: `downloads/verify_graph/2/davison_v3.pdf` (+ Davison & Austern 2023, arXiv 2107.02363v4 = JMLR 24(138), `davison_austern.pdf`).

(a) Loss. Sec. 2.2: two vectors per node, centred ω_i and context ω̂_i (rows of U, V). Eq. (9) replaces −log P(v|u) by
−log σ(⟨ω_u, ω̂_v⟩) − Σ_l log σ(−⟨ω_u, ω̂_{n_l}⟩); Eq. (10) negatives ~ deg(v)^α / Σ deg^α ("commonly chosen as α = 3/4").
Eq. (11): for each centre v_j and each window partner v_i, the positive term uses ⟨ω_{v_j}, ω̂_{v_i}⟩ and the L negatives are paired
with the *centre* ω_{v_j} on the context side ω̂_{n_l}. Eq. (12): L_n(U,V) = Σ_{i≠j} −P_n((i,j)∈P) log σ(⟨u_i,v_j⟩) − P_n((i,j)∈N) log(1−σ(⟨u_i,v_j⟩)).
So each ordered pair has its own score ⟨u_i, v_j⟩, distinct from ⟨u_j, v_i⟩. The paper says it considers both U = V and untied
(balanced U^TU = V^TV) versions (Sec. 2.2, p. 6).

(b) Theorem S3 (App. C.2, p. 21): Eq. (S9) f_N(λ_i,λ_j) = l(k+1)/(E_W(1)E_W(α)) · [W(λ_i,·)W(λ_j,·)^α + W(λ_i,·)^α W(λ_j,·)]
(and (S8) f_P = 2k/(ρ_n E_W(1))). Proof: one line — "a consequence of (Davison and Austern, 2023, Proposition 26)", minus the
(1 − a_ij) rejection factor. Davison & Austern 2023 Prop. 26 (p. 27–28) has exactly this kernel, and their loss (Eq. 9, Sec. 2) is
ℓ(B(ω_i, ω_j)) with ONE embedding ω_i per vertex and B a symmetric bilinear form (⟨ω,ω′⟩ or a Krein product; Assumption 3) —
i.e. tied embeddings. (Prop. 26 text says "for Algorithm 3"; the random-walk sampler is Algorithm 4 — apparent typo in D&A.)
The self-contained derivation in App. E.1.2 (Proof of Thm S2, p. 38) shows where the symmetry comes from: Eq. (S128) defines
P((u,v)∈N) as P(∪_i (A_i(u)∩B_i(v|u)) ∪ (A_i(v)∩B_i(u|v))) — the union of BOTH orientations ("u on walk, v drawn from u" OR
"v on walk, u drawn from v"), giving (S134) ∝ g_i(λ_u)W(λ_v,·)^α + g_i(λ_v)W(λ_u,·)^α. That is the probability of the
*unordered* event, which is then used as the weight on the ordered score ⟨u_u, v_v⟩ in (12).

(c) Does the symmetric form follow from their own sampling scheme for the untied loss? No.
- Derivation: their own scheme (Eq. 11; also App. E.1 Eq. S105, p. 35) attaches negatives to the walk vertex u, which is the centre
  (input/U) side; the drawn vertex η goes on the context (V) side. The event A_i(v)∩B_i(u|v) produces the term
  log(1−σ(⟨u_v, v_u⟩)) — the transposed score — not ⟨u_u, v_v⟩. For DeepWalk started on a uniform edge, P(X_t = u) = deg(u)/2E
  for every t (App. E.1, pp. 34–35, and Eq. S130, p. 38), so the ordered weight is ∝ W(λ_i,·) W(λ_j,·)^α ∝ θ_i θ_j^α × (community factors).
  Positives ARE symmetric (each walk step is used in both orientations because the window is symmetric; the walk is reversible),
  but negatives are not "attached to both endpoints": the reverse orientation would need η itself to be a walk vertex.
- For tied U = V the loss only sees w_ij + w_ji, so the symmetric kernel is correct there (up to a constant factor); that is
  the D&A setting.
- At α = 1 the two kernels coincide up to a constant factor (S105 scheme: symmetric = 2× ordered; Eq.-11 scheme with
  2 centre slots per interior walk vertex: symmetric = (k+1)/k × ordered — this is precisely the (1 + k^{-1}) that appears in
  (S49)–(S51)). A constant factor only shifts M* by a constant. So the main DCSBM theorem (Scenario iii, α = 1) is unaffected.
- Simulation (`verify_graph/sim_davison_negatives.py`, seed 20261114; 2-block DCSBM, θ ∈ {0.5,1,2}, n = 600, k = 9, l = 5,
  2×10^5 walks; outputs `sim_davison_negatives_alpha0.75.out`, `..._alpha1.out`). Ordered (centre, negative) counts per node pair
  match (class-mean) deg_i·deg_j^α to within 0.7% in every cell under both Eq. 11 and S105 schemes, and are asymmetric:
  N(θ=0.5→1)/N(1→0.5) = 0.854 obs vs 0.848 ordered vs 1.000 symmetric; (0.5 vs 2) 0.717 vs 0.715 vs 1; (1 vs 2) 0.839 vs 0.843 vs 1.
  At α = 1 all ratios are 1.00 ± 0.007, as predicted.

Appendix F ("Minimizers for degree corrected SBMs when α ≠ 1", p. 47–48): (S209) M*_ij = log(… P_{c(i)c(j)} /
(… P̃P̃ · (θ_i^{α−1}P̃_{c(i)}^{α−1} + θ_j^{α−1}P̃_{c(j)}^{α−1}))) is the unconstrained (untied) minimiser of R_n(M) built from the
symmetric f_N (Lemma S8(b), (S46)–(S50)). (S210) M_E* = log(θ_i^{α−1}P̃^{α−1} + θ_j^{α−1}P̃^{α−1}); the paper notes the
entry-wise exponential is rank 2 but the entry-wise log is "a complicating factor" for finite rank — so the claim's
"rank obstruction" description is accurate (the phrase "rank obstruction" is the reviewer's, not the paper's). With the ordered kernel
θ_iθ_j^α instead, M*_ij = const + log P_{c(i)c(j)} − log P̃_{c(i)} − α log P̃_{c(j)} − (α−1) log θ_j: block part (rank ≤ κ) plus a
context-only column term (rank 1), so rank ≤ κ+1 and the obstruction disappears. Hence Appendix F describes the
symmetrised problem, not the ordered untied one.

Side note (not in claim): for Scenario (i) SBM with α ≠ 1 and unequal P̃_l, the closed form (S51) would also change (ordered
M̃*_lm ∝ log P_lm − log P̃_l − α log P̃_m, not symmetric), but it stays block-constant, so the weak-consistency conclusion is
unaffected; for the balanced SBM (S53–S55) P̃_l is constant and the two agree.

---

## Claim 3 — Kojaku, Radicchi, Ahn & Fortunato (Nat. Commun. 15:9446, 2024; arXiv 2306.13400v2, 1 Nov 2024)

**Verdict: CONFIRMED (both parts, both versions). No consistent alternative convention rescues Eq. (9) as written.**

Sources: `downloads/verify_graph/3/kojaku_v2.pdf` (arXiv v2; Methods = Sec. 4.1 "node2vec as spectral embedding", pp. 13–15)
and `downloads/verify_graph/3pub/pub.pdf` (published, Methods "node2vec as spectral embedding", pp. 6–7). Equations and
wording are identical in the two versions (checked from page renders, not just text extraction).

- Eq. (5): R̂ = (2m/T)[Σ_τ (D^{-1}A)^τ] D^{-1} − 1_{n×n}. Eq. (6): = 2m D^{-1/2}[(1/T)Σ(I−L)^τ − D^{1/2}1 1ᵀD^{1/2}/2m] D^{-1/2}.
  Eq. (7): R̂ = D^{-1/2} Γ diag(φ(λ)) Γᵀ D^{-1/2}, Γ = eigenvectors of L = I − D^{-1/2}AD^{-1/2}.
  Eq. (9) (rendered page: arXiv p. 15; published p. 7): "U := D^{1/2}Γ" (positive exponent), introduced as the linear
  transformation relating "the eigenvectors U of R̂" to Γ.
- Derivation: (D^{-1}A)^τ D^{-1} = D^{-1/2}(I−L)^τ D^{1/2}·D^{-1} = D^{-1/2}(I−L)^τ D^{-1/2}, so Eqs. (6)–(7) are correct and the
  natural factor is X = D^{-1/2}Γ (R̂ = X Φ Xᵀ). Eq. (9)'s D^{+1/2} is inconsistent with Eq. (7).
- Could another convention make D^{1/2}Γ right? I checked the obvious ones. D^{-1/2}Γ = right eigenvectors of D^{-1}A and
  generalised eigenvectors of R̂ (R̂ D X = X Φ). D^{+1/2}Γ = left eigenvectors of D^{-1}A, eigenvectors of D R̂, and the factor of
  D R̂ D = (2m/T)Σ_τ A(D^{-1}A)^{τ−1} − k kᵀ (a degree-weighted, autocovariance-like matrix, not R̂). Neither D^{±1/2}Γ is an
  eigenbasis of the symmetric R̂ itself, so "eigenvectors U of R̂" is loose under either sign. To get X = D^{1/2}Γ′ one would need
  Γ′ = D^{-1}Γ, the eigenvectors of D^{-3/2}AD^{1/2}, which is not a standard matrix. So within the paper's own definitions Eq. (9)
  looks like a sign typo (or a conflation with D R̂).
- Numerical check (`verify_graph/check_kojaku_eq7_eq9.py`, seed 7, sampled 2-block DCSBM, n ≈ 400, T = 10; output
  `check_kojaku_eq7_eq9.out`): Eq. (7) holds to 7e-13; replacing D^{-1/2} by D^{+1/2} is off by 2.6e3. R̂D·(D^{-1/2}Γ) = (D^{-1/2}Γ)Φ
  and D R̂·(D^{1/2}Γ) = (D^{1/2}Γ)Φ to 1e-14; neither is an eigenbasis of R̂ (relative residual ≈ 0.9–1.0).
- Why it matters for a norm review (not for their detectability result): a positive diagonal rescaling does not change entry signs,
  so the two-community detectability argument is unaffected. But the degree dependence of row norms flips: top-2 factor rows
  D^{-1/2}ΓΦ^{1/2} have log-norm vs log-degree slope −0.11 (roughly degree-free), while D^{1/2}ΓΦ^{1/2} give +0.89 (roughly ∝ degree).
- "Parallel" statement: CONFIRMED and located. arXiv v2 Sec. 4.1, p. 13 (published p. 6, right column, after Eq. 3): the two
  vectors u_i and v_i "are parallel to each other because R^{n2v} is symmetric", citing [82, 30, 62]. Precision note (my
  derivation, not in the claim): symmetry alone does not imply parallel factors. The loss depends only on UVᵀ, so (U, V) → (UM, VM^{-T})
  leaves it unchanged. Even for the balanced SVD factorisation, columns tied to negative eigenvalues are anti-parallel, and their own
  R̂ has φ(λ) ≤ 0 for 1 < λ ≤ 2 (their Fig. 4). The statement holds only for a balanced factorisation restricted to positive-eigenvalue
  directions (e.g. the top-C truncation when those φ > 0).

---

## Claim 4 — Huang, Silva & Singh (KDD 2021; arXiv 2110.12344)

**Verdict: PARTLY. PMI formula and Fig. 7 are right; the autocovariance scaling has the wrong power.**

Source: `downloads/verify_graph/4/huang.pdf`. Sec. 2.3 Eq. (12): U* = argmin_U ‖UUᵀ − R‖_F (tied factorisation). Sec. 4
"Insights on PMI vs autocovariance" (p. 7) assumes a two-cluster SBM with p ≫ q and "d large enough to approximate the similarities
well", so ‖u‖² = R_uu.

- PMI (Observation 3, p. 7): ‖u‖²₂ = log(π(u)[M^τ]_uu) − log π²(u) = log(2m[M^τ]_uu / deg(u)), with M = D^{-1}A (Eq. 2).
  The paper writes this as an equality under the large-d assumption; the claim's "≈" is fine. Argument: as [M^τ]_uu approaches
  deg(u)/m the norm "becomes constant", so PMI norms are "not directly related with node degrees". CONFIRMED.
- Autocovariance (Observation 2, p. 7): ‖u‖²₂ = π(u)([M^τ]_uu − π(u)) = (deg(u)/2m)([M^τ]_uu − deg(u)/2m). The paper says the
  first factor is proportional to degree and the second expresses community membership at scale τ. With their SBM step
  [M^τ]_uu ≈ deg(u)/m, ‖u‖² ≈ deg(u)²/4m², and the paper concludes "embedding norms are proportional to actual node degrees",
  i.e. ‖u‖ ∝ deg, not ‖u‖² ∝ deg. So "squared norm roughly proportional to degree" is WRONG as a statement of their conclusion.
  It is right only for the first factor (squared norm = degree × a community/return-probability factor).
- Fig. 7 (p. 8; checked from the page render): two scatter panels, BlogCatalog and Airport, x = max-normalised degree,
  y = ‖u‖₂ (norm, not squared; also appears max-normalised), blue = PMI, red = autocovariance. Autocovariance rises clearly
  with degree in both. PMI shows a vertical band at low degree (norms up to 1.0) and no positive trend; in Airport the PMI norms
  are visibly highest at the lowest degrees (a decreasing trend). The text says the autocovariance correlation "is significantly
  higher" than PMI's, but no correlation coefficient or test is reported anywhere, so "much stronger" is a qualitative/visual
  reading. The caption does not say whether these are factorisation or sampling embeddings. All experiments use d = 128
  (Sec. 3.2 "Experiment Setting"), far from full rank (n = 10,312 and 3,158).
- Precision note (mine): ‖u‖² = R_uu under a tied UUᵀ needs R ⪰ 0. The PMI matrix is generally indefinite, and
  log(2m[M^τ]_uu/deg u) < 0 whenever [M^τ]_uu < deg(u)/2m, so Observation 3 is a heuristic, not an exact identity for real graphs.

---

## Claim 5 — Murray et al. (PNAS 120(52):e2305414120, 2023; arXiv 2012.02785v3, 17 Nov 2023)

**Verdict: (a) CONFIRMED; (b) PARTLY (the ~1,000 figure is for U.S. organisations); (c) CONFIRMED in substance, one
mislocated sentence; (d) CONFIRMED.**

Sources: `downloads/verify_graph/5/murray_v3.pdf` (102 pp; main text + SI). Crossref metadata `downloads/verify_graph/5meta/crossref.json`.
The PNAS-hosted SI page returned only a bot-block stub, so SI figure labels were checked in arXiv v3 only.

**Authors** (arXiv v3 title page, matching Crossref): Dakota Murray, Jisung Yoon, Sadamori Kojaku (these three equal contribution),
Rodrigo Costas, Woo-Sung Jung, Staša Milojević, Yong-Yeol Ahn.

(a) Methods ("We used the word2vec implementation in the python package gensim", pp. 30–31): skip-gram negative sampling;
d = 300, w = 1 (best flux explanation; robust per Fig. S7); γ = 1.0 (original word2vec 0.75; "only trivially different", Fig. S8);
k = 5; f_min = 50 (gives 6,580 organisations for scientific migration); α = 0.025 (default); "iterate five times". All match.
Also relevant: they "only use the in-vector, v" (p. 30).

(b) Main text p. 17 (Fig. 5, p. 23): "Up to a point (around 1,000 researchers), the size of U.S. organization's vectors tends to
increase proportionally" to the number of researchers (mobile and non-mobile), then decreases. The ~1,000 threshold is stated
for the U.S. China's curve "closely mirrors" it, but in Fig. 5b China's loess peak sits visibly further right (≈10^3–10^3.5). Some
countries lack the falling part (Egypt). So "rises up to ~1,000 then falls" holds for the U.S., not as a general threshold.
Fidelity note on the paper itself: Fig. 5 uses a log x-axis and the rise is roughly linear in log(size) (norm ≈ 2 → 5.5 over
10 → 10^3), not "proportional" to size.

(c) SI "S16 Text: Experiment on the origin of the concave-curve pattern" (pp. 60–63):
- Rising branch attributed to update frequency: "Organizations that appear more often will be updated more frequently".
- Synthetic walks (5 steps) on the real weighted co-occurrence network, starts placed proportional to real occurrence, reproduce the
  inverted U. Uniform starts give "far more uniform L2 norms", but the text notes a remaining falling trend among the largest
  institutions (that figure, panel b, x = real size).
- Model networks (same node count, unweighted, starts ∝ degree, size = degree): configuration model, Barabási–Albert (m = 3) and
  perfectly nested network give "remarkably similar concave shapes". The regular tree (m = 3, depth 8, n = 9,841, sizes
  resampled from the real distribution) "fails to yield such concave shapes". Conclusion: heterogeneous connectivity matters, and the
  concavity does not come solely from hierarchy distortion. All confirmed.
- Mislocated: "specificity is not the sole mechanism" is in the MAIN TEXT (p. 17–18: experiments "do not support 'specificity' as
  the sole mechanism of the observed concavity", alongside an R² = 0.17 correlation with expected connectedness), not in S16. It is
  phrased about "the observed concavity", not specifically "the falling branch" (S16 does introduce specificity as the candidate
  mechanism for the falling portion).

(d) SI label inconsistency CONFIRMED (checked against the page render, p. 102). Fig. S32 has two panels: (a) proportional starts,
(b) uniform starts on the real network. Fig. S33 has four panels: (a) configuration model, (b) regular tree, (c) BA, (d) perfectly
nested. But S16 text (p. 63) cites the model-network results as "Fig. S32a/b/c/d". So "Fig. S32a" and "Fig. S32b" each refer to two
different things in S16, and Fig. S33 is never cited there. The main text (p. 18) cites "Fig. S32 and S33" correctly.

---

## Claim 6 — Avena, Bet, Schroeder & Stegehuis (arXiv 2604.13681v1, 15 Apr 2026, math.PR)

**Verdict: PARTLY. The paper exists and the metadata are right, but the claim misstates what is proved. The return parameter p
alone does NOT break degree-proportionality; only the triangle/forward asymmetry (node2vec q ≠ 1) does, on graphs with
triangles. The paper proves no general theorem that the node measure "is not proportional to degree".**

Source: `downloads/verify_graph/6/avena.pdf` (and `abs.html`). Title: "node2vec or triangle-biased random walks: stationarity,
regularity & recurrence". Authors: Luca Avena, Gianmarco Bet (Univ. Firenze), Lars Schroeder, Clara Stegehuis (Univ. Twente). v1 only.

Parameterisation (Def. 2.1, Eq. 2.2): weights α (backtrack), β (move inside a local triangle), γ (other forward moves).
In node2vec terms α = 1/p, β = 1, γ = 1/q, so β ≠ γ ⟺ q ≠ 1. What is actually proved or shown:
- Thm 3.1 (ergodic theorem): conditions for irreducibility/aperiodicity of the wedge-lifted chain; a unique invariant π̂ on
  directed wedges satisfying (3.1); node limit law π(v) = Σ_{w∈IN(v)} π̂(w) (3.2). No closed form in general.
- Thm 3.6: G satisfies a "weighted Eulerianity" condition (3.5) iff G is regular. Then π̂(w) = λ(w)/Z and π(v) = Σ_{w∈IN(v)} λ(w)/Z
  (3.6), with wedge-directed detailed balance. Their text (p. 8) says this "looks quite different from the degree-proportional"
  law of SRW/NBRW/α-backtracking. On a d-regular graph this gives π(v) ∝ dα + (d²−d)γ + 2t_v(β−γ), where t_v is the triangle
  count at v (my algebra from their counts on p. 8). It is non-uniform, hence not ∝ degree, only when β ≠ γ AND t_v varies;
  vertex-transitive regular graphs stay uniform.
- Example 4.1 (p. 10): the α-backtracking walk (β = γ, any α ≥ 0, so any p with q = 1) is bistochastic on directed edges, and
  π(v) = d_v/2|E|, exactly degree-proportional.
- Example 4.2 (p. 10–11): on a triangle with a pendant edge, and any graph containing it as an induced subgraph, the
  directed-edge law is uniform iff β = γ. Strictly this shows non-uniform EDGE measure; it does not prove the node marginal is
  non-degree-proportional (true generically, but not stated as a theorem).
- Exact numerical check (`verify_graph/check_node2vec_stationary.py`, seed 3, G(40, 0.15), output
  `check_node2vec_stationary.out`): max |π(v)/(d_v/2E) − 1| = 1e-14 for (p, q) = (4, 1) and (0.25, 1), but 0.23–0.26 for q ∈ {4, 0.25}.
- Relevance (beyond the claim): the project's open-work item "node2vec p (return parameter) should dial norms" cannot work
  through the stationary node measure, which is p-invariant. Any p effect would have to come through the co-occurrence/PMI
  structure, not the marginal.

---

## Claim 7 — arXiv 2604.00911 (v1, 1 Apr 2026, cs.LG)

**Verdict: CONFIRMED (exists; compares Event2Vec with a DeepWalk baseline; reports norm–degree anticorrelation on
protein-interaction random walks). DeepWalk's anticorrelation is the stronger of the two.**

Source: `downloads/verify_graph/7/p.pdf` (7 pp.), `abs.html`. Title: "Event Embedding of Protein Networks: Compositional Learning of
Biological Function". Single author: Antonin Sulc (Lawrence Berkeley National Lab).
- Setup (Sec. 2): STRING v12.0 human interactome (16,201 proteins, 89,234 edges with score ≥ 700). 10 random walks per protein,
  length 15 (~160K sequences). Event2Vec: 64-d additive recurrence h_t = h_{t−1} + e_{s_t} plus a reconstruction penalty.
  DeepWalk baseline: gensim Word2Vec skip-gram on the same walks, 64-d, window 5, 100 epochs. Negative-sampling settings, seeds and
  repeat runs are not reported.
- Result (Sec. 3.3 "Network Hierarchy: Shared and Distinct Properties", paragraph "Norm–degree anticorrelation", Fig. 3, Table 1; p. 4–5): x = log(network degree), y = embedding norm.
  "High-degree proteins receive smaller embedding norms under both methods". DeepWalk r = −0.801, Event2Vec r = −0.627; the type
  of correlation coefficient is not stated. Also: hubs sit 3.6× (Event2Vec) and 2.7× (DeepWalk) closer to the centroid than random
  proteins.
- Mechanism offered: "primarily a skip-gram frequency effect". Proteins seen more often are "updated more frequently during
  training, shrinking their norms". This is asserted, not tested, and it runs opposite to Murray et al.'s S16 argument
  (frequent updates stretch norms). Worth flagging if both are cited.

---
