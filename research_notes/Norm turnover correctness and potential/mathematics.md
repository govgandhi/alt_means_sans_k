# Independent mathematical audit: norm turnover manuscript

Audited `paper/current/main.tex`, 981 lines, at commit `76ccb5b5302428e1eda897e225bfae4edfbb248e`; SHA-256 `33f572ee0f0ee52d4f5be7bfd8b1e463db089a67926d3472ecaa5d233e13b3a7`. This report concerns mathematical correctness and the reach of the deductions, not independent replication of the reported training experiments. Sources are the exact manuscript, source code where implementation affects mathematical assumptions, and the attached reproducible audit. Numerical counterexamples below are synthetic constructions, never study observations.

`main.tex` is self-contained and does not include `supp.tex` or `note.tex`. The former is an empty template; the latter is a strategy note containing superseded claims and proposed work, not additional proofs supporting the submitted argument. In particular, its old assertion that PMI leaves two additive negative log-propensity offsets is corrected in `main.tex`. [Current manuscript](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:441), [empty supplement](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/supp.tex:46), [strategy note](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/note.tex:26).

Reproducible verification:

```bash
python3 'research_notes/Norm turnover correctness and potential/math_verify.py' \
  --manuscript paper/current/main.tex \
  --output 'research_notes/Norm turnover correctness and potential/math_verification.json'
```

All assertions passed with Python 3.12.12, NumPy 2.4.1, and SymPy 1.14.0. The script pins dependencies in PEP 723 metadata, records source hash, versions, seed, and tolerance, and can also run through `uv run --script`. Exact symbolic checks prove the displayed scalar identities; exact rational matrices and deterministic floating-point examples verify selected instances of matrix assertions. General proofs, domain conditions, and limitations are given below; numerical examples do not establish universal theorems. The bundled `verify-math/verify.py` independently verified the logistic derivative as well. [Verification script](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verify.py), [machine-readable results](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

## 1. Which mathematical statements are correct, and under what assumptions?

### Takeaway

The central linear-algebra and random-walk calculations are mostly correct. They establish useful exact statements about a low-rank population proxy and about unconstrained SGNS scores. They do not, by themselves, derive the norm-degree curve of finite-dimensional SGNS trained on a realized sparse graph.

### Cited Findings

The following ledger covers every substantive mathematical component of `main.tex`. “Verified” means a proof was checked, not that the empirical approximation is established.

| Component | Verdict and required domain | Verified reasoning / consequence |
|---|---|---|
| DCSBM degree and volume, lines 102–135 | **Verified.** Positive node propensities, nonempty blocks, positive block degree factors. | Multiplication gives `delta_i=theta_i*kappa_a` and `vol=s^T B s`. The proxy has rank `rank(B)≤K`; calling it rank K before assuming full-rank B is imprecise. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:102) |
| Removing the proxy diagonal, lines 138–148 | **Verified with its stated fixed normalization.** | `D^(-1/2) diag(Omega) D^(-1/2)` is diagonal with entries `theta_i B_aa/kappa_a`. The same number is the degree difference divided by the *proxy* degree. It is not automatically the relative difference divided by the loopless degree or the perturbation after renormalizing by loopless degrees. See boundary below. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:138) |
| Multiplicative-factor lemma, lines 154–196 | **Row factorization verified; norm/direction conclusion needs nonzero community vectors.** | With minimal rank h factors, `col(U)=col(M)⊂col(diag(r)Z)`, hence `U=diag(r)ZC`; same for V. Thus all nonzero rows in a block are positive multiples. A zero row makes normalization and cosine undefined. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:154) |
| Normalized adjacency factorization, lines 206–233 | **Verified exactly.** | `Q^TQ=I`, and direct multiplication gives `S=QHQ^T`. Checked with rational inputs in the audit script. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:206) |
| Spectral theorem, lines 235–268 | **Verified for rank(B)=K and all K nonzero eigenvectors.** | If `H=VΛV^T`, then `U=QV` is orthonormal and `u_i=sqrt(theta_i/s_a)v_a`. Because V is square orthogonal, `||v_a||=1`; different block rows have cosine zero. This includes negative eigenvalues of H; no PSD assumption is needed for the eigenspace statement. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:235) |
| Truncated spectral directions, line 269 | **Verified conditional on nonzero projected block rows.** | Selecting eigenvectors preserves the multiplier `sqrt(theta_i)`, but a block's projected row can vanish. Directions then do not exist. Distinct blocks may also coincide after projection. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:268) |
| Degree recovery, lines 271–278 | **Verified within block.** | `delta_i=(s_a*kappa_a)||u_i||²`; across blocks a calibration factor is required. This is expected proxy degree, not automatically the realized sample degree. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:271) |
| Eigenvalue-weighted coordinates, lines 280–305 | **Verified.** For the displayed B-based cosine, H must be PSD and participating rows nonzero. | `XX^T=Q|H|Q^T`. In the PSD case `XX^T=S`, and normalization cancels theta, s, and kappa to yield `B_ab/sqrt(B_aa B_bb)`. Full-rank PSD H gives positive diagonal entries. For indefinite H, `|H|` replaces H, as the text states. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:280) |
| One-step and block transition, lines 310–329 | **Verified.** | `T_ij=theta_j B_ab/kappa_a`; summing over destination block yields `W_ab=B_ab s_b/kappa_a`, and every row of W sums to one. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:310) |
| Endpoint formula at every positive lag, lines 331–348 | **Verified by induction.** | Conditional on destination block b, the endpoint distribution is `theta_j/s_b`, independent of source node. The intermediate-node sum uses `sum_{ell∈c}theta_ell=s_c`. The formula excludes lag zero, where it generally fails. Rational matrices were checked through lag five. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:331) |
| Window and stationary distribution, lines 350–366 | **Verified.** | Nonnegative weights summing to one produce a stochastic F. `pi=delta/vol` is stationary even if the graph is reducible; uniqueness or convergence to pi requires extra irreducibility/aperiodicity conditions. Stationary start is an explicit assumption of the pair law. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:350) |
| Raw stationary-pair theorem, lines 368–418 | **Verified.** | `J_ij=theta_i theta_j kappa_a F_ab/(vol s_b)`. Reversibility makes J and G symmetric. Every minimal exact factor has row multiplier theta. All J rows are nonzero since its row sums are positive pi. Its rank can be less than K; block directions need not be distinct. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:368) |
| Pairwise SGNS optimum, lines 444–522 | **Verified for positive positive/negative weights.** | `l'=(a-b exp x)/(1+exp x)`, `l''=-(a+b)exp x/(1+exp x)^2<0`; unique finite optimum `log(a/b)`. Substitution gives the printed ordered DCSBM score. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:444) |
| Cancellation at alpha=1 and NetMF normalization, lines 524–546 | **Verified for a finite all-pairs score target.** | At alpha=1, the score is block-constant. `vol*window(T)*D^(-1)` already divides by destination stationary frequency. Subtracting both stationary marginals again would be double normalization. The current draft has corrected that earlier error. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:524) |
| Ordered alpha≠1 score and rank, lines 548–575 | **Verified with full positive support. Stronger implication available.** | `X*=ZH^(alpha)Z^T+(1-alpha)1(log theta)^T`, and `1=Z1_K`, so `col(X*)⊂col(Z)` and rank≤K. Consequently *minimal center factors are block-constant for every alpha*, not just alpha=1. Context factors generally retain propensity dependence when alpha≠1. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:548) |
| Shared symmetric optimum, lines 577–585 | **Verified for a free symmetric score matrix.** | Combining ordered contributions for i,j and j,i gives positive weight `2J_ij` and negative weight `k(pi_i q_j+pi_j q_i)`. Diagonal pairs also give the stated ratio after cancelling the factor two. This does not remove a tied-factor PSD constraint. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:577) |
| DCSBM expansion of symmetric optimum, lines 587–601 | **Incorrect as printed.** | A plus sign is missing between the two denominator terms inside the log. This is not a change absorbable into a block constant for varying within-block propensities. Corrected formula below. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:587) |
| Zero-support remark, lines 603–606 | **Correct but not propagated into the corollaries.** | If `F_ab=0` and negative mass is positive, `l(x)=b log sigma(-x)` has supremum at x→−∞; there is no finite maximizer. An extended-real array does not have a usual finite matrix rank or exact finite factorization. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:603) |
| Gauge freedom, lines 615–624 | **Verified.** | `UR (VR^(-T))^T=UV^T` for invertible R. Individual cross-block angles and absolute norms are not identified. Within-block norm ratios of nonzero exact rays *are* invariant under the same R. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:615) |
| Balanced factors, lines 626–641 | **Verified.** | The compact SVD gives balanced factors. Any balanced factorization satisfies `(UU^T)^2=MM^T`, hence `UU^T=(MM^T)^(1/2)`. Thus row norms and inner products are unique; minimal factors differ only by an orthogonal map. Full proof below. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:626) |
| Finite-sample radius/direction lemma, lines 649–706 | **Verified conditional statement.** | Reverse triangle inequality gives the norm bound; add/subtract `x/||y||` to get direction error≤`2||x−y||/||y||`; a two-term inner-product bound gives the cosine inequality. `epsilon_i<rho_i` guarantees a nonzero estimated row. This does not establish any rowwise estimation rate. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:649) |
| Nearest-direction recovery, lines 708–715 | **Verified for known separated block prototypes.** | Error<Δ/2 ensures nearest-prototype classification. Community recovery additionally requires different communities to have distinct directions; otherwise no geometric assignment can distinguish them. The smaller-rho sensitivity is valid holding the absolute error fixed, but actual errors can also depend on propensity. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:708) |
| Congruence/generalized eigenproblem, lines 724–742 | **Verified.** | For `Rhat=D^(-1/2)ΓΦΓ^T D^(-1/2)` and orthonormal Γ, `U=D^(1/2)Γ` satisfies `D Rhat U=UΦ`, equivalently `Rhat U=D^(-1)UΦ`. This is a generalized symmetric eigenproblem. It does not assert ordinary eigenvectors of Rhat are Γ; the earlier issue is correctly repaired here. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:724) |
| Graph context KL, lines 756–767 | **Verified for a simple unweighted undirected graph, d_i>0, and one-step contexts with marginal pi.** | On neighbors, `T_ij=1/d_i`; inserting `pi_j=d_j/vol` gives `log(vol/d_i)−(1/d_i)sum_neighbors log d_j`. Weighted graphs, multiedges, isolates, nonstationary centers, longer windows, and retained-token adjacency require changed formulas. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:756) |
| Uncorrelated-configuration approximation, lines 768–769 | **Plausible conditional approximation, not a general theorem here.** | If the neighbor degree law is the size-biased degree law independent of d_i, the conditional expectation of the neighbor-log average is constant. Real finite/simplified configuration graphs can have correlations and substantial fluctuations. No concentration estimate is supplied. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:768) |
| Retention probability and exposure, lines 771–789 | **Incorrect domain / omitted clipping; high-frequency asymptote correct.** | Correct retention is `min(1,sqrt(t/p)+t/p)`, active only for `p/t>(3+sqrt5)/2`. On that branch exposure `sqrt(tp)+t` has log elasticity `sqrt(tp)/(2(sqrt(tp)+t))→1/2`. It increases toward 1/2 within the active branch. Retained tokens are not generally realized positive-pair updates. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:771) |
| Two-force derivative, lines 791–804 | **Correct chain rule for an assumed differentiable two-input response F.** | Signs and crossing conditions are additional assumptions. The paper does not derive F from SGNS, prove it is sufficient, establish the partial derivatives' signs, or infer a unique crossing. See explicit counterexample below. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:791) |
| Context mixing, lines 825–836 | **Correct at the intended probability level.** | With fixed center share c and `q=cT`, `cT_lambda=q`, and convexity gives `KL(T_i^lambda||q)≤(1−lambda)KL(T_i||q)`. Monotonicity follows by expressing any larger-lambda mixture as another contraction. Integer allocation is a separate approximation, and changing c changes q. [Source](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:825) |

### Inferences

**Why the balanced-factor claim is sound.** Let `M=UV^T` and `U^TU=V^TV`. Then

\[
(UU^\top)^2=U(U^\top U)U^\top=U(V^\top V)U^\top=MM^\top.
\]

Because `UU^T` is PSD, uniqueness of the PSD matrix square root implies

\[
UU^\top=(MM^\top)^{1/2},\qquad
VV^\top=(M^\top M)^{1/2}.
\]

Hence balancing identifies row norms and all within-factor inner products for a fixed score M. It does not identify a unique coordinate system. The QR/SVD routine in `balanced_left_norm` implements the same left Gram geometry without explicitly materializing the full score matrix; I checked its algebra. [Manuscript statement](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:628), [implementation](/Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_exact_center_exposure.py:193), [verification](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

**Within-block ratios survive arbitrary minimal gauges.** If `u_i=r_i c_a` and `u_j=r_j c_a`, then `||u_iR||/||u_jR||=r_i/r_j` for nonzero `c_aR`. Thus the radial exponent is stronger than an arbitrary absolute-norm statement. Cross-block norm comparisons require the community calibration; cross-block angles depend on gauge. This is a useful precise formulation of what the ray theorem actually establishes. [Lemma and discussion](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:154).

**A stronger center-side statement follows for all negative exponents.** The manuscript's rank factorization already gives `U=ZC` for every minimal exact factor of the finite ordered score target, regardless of alpha. In fact a conditional extension covers rank-restricted population optima: for fixed context factor V, the objective for center i is

\[
 c_i\left[\sum_j T_{a j}\log\sigma(u_i^\top v_j)
 +k\sum_jq_j\log\sigma(-u_i^\top v_j)\right].
\]

If V has full column rank, q_j>0, and a finite optimum exists, its Hessian is

\[
-c_i\sum_j(T_{a j}+kq_j)\sigma(u_i^\top v_j)\sigma(-u_i^\top v_j)v_jv_j^\top\prec0.
\]

All centers in block a therefore have the same unique maximizing u, since their objectives differ only by positive scale c_i. If V is rank-deficient, this applies to the identifiable projection; arbitrary null components must be excluded or balanced. Thus a finite-dimensional population optimum can still have block-constant center factors even when it cannot realize every unconstrained score. This is an audit-derived deduction, not a theorem presently proved in the manuscript and not a verified novelty claim. [Ordered score premise](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:548), [pairwise objective](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:460).

### Gaps

No proof or rate connects a sampled adjacency, its normalized walk operator, empirical finite-count co-occurrences, and an optimizer's factors to these exact proxy factors. The stability lemma starts *after* the missing rowwise bound has been assumed. No proof justifies exchanging expectation with degree normalization, walk powers, logarithms, low-rank approximation, or optimization. These are gaps in the inference to finite training, not errors in the conditional population theorems. [Finite-sample section](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:643), [discussion](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:939).

## 2. What needs correction, and what do the counterexamples rule out?

### Takeaway

Two equations need direct correction. More consequentially, three model distinctions must be made explicit: free symmetric scores versus tied PSD factors; finite positive score matrices versus zero support; and an expected-graph proxy versus a realized sparse graph. The latter distinction prevents the population cancellation result from proving that observed norm-degree dependence originates solely in incomplete optimization.

### Cited Findings

#### A. Missing plus sign in the symmetric DCSBM score — confirmed algebraic error, high confidence

Starting from the correctly printed symmetric optimum and substituting the DCSBM expressions gives

\[
\frac{2J_{ij}}{k(\pi_iq_j+\pi_jq_i)}
=
\frac{2G_{ab}\operatorname{vol}(\Omega)Z_\alpha/k}
{\theta_j^{\alpha-1}\kappa_a\kappa_b^\alpha
+\theta_i^{\alpha-1}\kappa_b\kappa_a^\alpha}.
\]

Therefore

\[
x_{ij}^{\rm sym}=C_{ab}
-\log\!\left(
\theta_j^{\alpha-1}\kappa_a\kappa_b^\alpha
+\theta_i^{\alpha-1}\kappa_b\kappa_a^\alpha
\right),
\quad C_{ab}=\log\frac{2G_{ab}\operatorname{vol}(\Omega)Z_\alpha}{k}.
\]

The displayed manuscript instead multiplies the two terms. With `alpha=3/4`, `kappa_a=kappa_b=theta_j=1`, changing `theta_i` from 1 to 2 changes the ratio of the correct denominator to the printed product from 2 to 2.189207115. Thus a block constant cannot repair the error. The conclusion that both propensities enter nonseparably is supported by the corrected sum, not the printed product. [Incorrect formula](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:587), [symbolic and numerical check](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

#### B. Retention domain and elasticity — confirmed equation/domain error, high confidence

The probability must be

\[
r_t(p)=\min\{1,\sqrt{t/p}+t/p\}.
\]

Writing `u=p/t`, the unclipped branch is below one exactly when `sqrt(u)+1<u`, equivalently

\[
p>\frac{3+\sqrt5}{2}t\simeq2.618034t.
\]

For example, `p=2t` satisfies the manuscript's `p>t` condition but its stated probability is `1/sqrt2+1/2>1`. Correct exposure is proportional to p below the cutoff and `sqrt(tp)+t` above. On the active branch,

\[
\frac{d\log m}{d\log p}
=\frac{\sqrt{tp}}{2(\sqrt{tp}+t)}.
\]

It jumps from one to `(sqrt5−1)/4≈0.309017` at the cutoff, then *increases* toward 1/2. The statement about a sublinear square-root high-frequency asymptote is correct. The equations do not establish a progressively weakening elasticity at larger p within the active region. [Retention passage](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:771), [symbolic check and values](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

#### C. A symmetric score is not automatically a tied Euclidean embedding — important qualification, high confidence

The sentence introducing the symmetric score mentions tying factors or combining orientations. Its formula is the optimum when the entries of a *free symmetric score matrix* are optimized independently. Tied vectors require `X=UU^T`, which is PSD and has nonnegative diagonal entries. The later gauge section correctly acknowledges this PSD requirement; thus the manuscript contains the qualification elsewhere, but the symmetric derivation should explicitly carry it. Merely including both directed orientations in an untied U,V objective does not impose a symmetric score matrix. [Symmetric-score passage](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:577), [later correct PSD qualification](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:626).

A decisive synthetic example uses one block, q=pi, and k=5. Independence gives

\[
X^*=-\log(5)\,\mathbf1\mathbf1^\top.
\]

It is a perfectly finite symmetric unconstrained optimum, with negative diagonal and a negative nonzero eigenvalue, so no real tied embedding can realize it. Indeed the tied global optimum is U=0: letting `f(x)=log sigma(x)+k log sigma(-x)`, Jensen yields

\[
\sum_{ij}\pi_i\pi_j f(u_i^\top u_j)
\leq f\!\left(\left\|\sum_i\pi_i u_i\right\|^2\right)
\leq f(0),
\]

because f is concave and decreasing on `[0,infinity)` when k>1. This proof applies to the all-pairs objective including its diagonal, exactly as defined in the manuscript. [Pairwise objective](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:460), [counterexample output](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

Repair: say “unconstrained symmetric score,” distinguish it from tied optimization, and only transfer the optimum to tied vectors when PSD and rank feasibility are verified.

#### D. Zero-support scores cannot be assigned ordinary rank and factors — confirmed missing hypothesis, high confidence

Take K=2, one node per block, theta=(1,1), and

\[
B=W=\begin{pmatrix}0&1\\1&0\end{pmatrix},\qquad a_1=1.
\]

Every initial setup assumption holds, B has rank two, and block degree factors are positive. But `F_11=F_22=0`. At alpha=1 the optimal diagonal scores tend to −infinity and off-diagonal scores equal `log(2/k)`. There is no finite X* matrix whose rank or exact factorization the two corollaries can discuss. This also matters for ordinary one-step contexts on a loopless finite graph: diagonal and nonedge positive-pair weights are zero. The manuscript recognizes the limiting score in a remark, but earlier factorization statements need `F_ab>0 for all a,b`, or an explicitly defined regularization. [Corollaries](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:524), [zero-support remark](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:603), [counterexample](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

Smoothing may repair support but changes the target; arbitrary entrywise smoothing need not preserve the DCSBM cancellation. A smoothing kernel should be specified and rederived.

#### E. The ray lemma needs nonzero rows; “community in direction” does not guarantee distinguishable communities — confirmed boundary, high confidence

For `Z=I`, `r=t=(1,1)`, `H=diag(1,0)`, a minimal factorization has `U=V=(1,0)^T`. The second row's norm is zero, so the lemma's normalized direction and cosine are undefined. State the direction/cosine claims only for nonzero community vectors. [Lemma](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:154), [counterexample](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

Separately, using the full-rank bipartite B above but window weights `a_1=a_2=1/2` gives

\[
F=\tfrac12(W+W^2)=\tfrac12\mathbf1\mathbf1^\top,
\]

which has rank one. Raw pairs retain the theta multiplier, but both communities have the same factor direction. The manuscript already notes the need for noncollinear community vectors; the abstract and “community in direction” wording should be read as dependence on labels, not guaranteed label recovery. [Existing qualification](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:198), [raw-pair theorem](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:368).

#### F. The expected-graph proxy is not the realized graph — major logical gap, high confidence

For K=1, every propensity choice gives

\[
T_{ij}=\theta_j/s=\pi_j,\quad
D_{\rm KL}(T_i\|\pi)=0,\quad
x^*_{ij}=-\log k\quad(\alpha=1).
\]

Thus the proxy has no node-specific contextual information at all. The manuscript then studies sparse realized configuration graphs whose rows have highly restricted and node-specific neighbor supports. Its positive KL and degree trend do not require incomplete training: they are already properties of the fixed realized graph. The relevant nonlinear operations do not commute with averaging. [Population endpoint formula](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:331), [transition to finite mechanism](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:752), [graph KL](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:756).

A fully explicit synthetic example uses `n=4`, `K=1`, all `theta_i=1`, and `B=1/2`. The specified loopless Bernoulli realization forming a four-node path has probability `1/64`. The proxy has uniform transition rows and zero KL. The realized graph has degrees `[1,2,2,1]`, volume six, and

\[
K=(\log3,\log(3/\sqrt2),\log(3/\sqrt2),\log3).
\]

The actual one-step alpha=1 SGNS score is

\[
x^*_{ij}=\log\frac{6}{k d_i d_j}\quad\text{on edges},
\qquad x^*_{ij}\to-\infty\quad\text{off edges}.
\]

Degree now enters the optimum itself. This is not an assertion that a finite optimizer realizes infinite scores; it proves the population cancellation does not apply unchanged to the sampled graph. [Derivation premise](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:460), [synthetic output](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

For a finite-optimum illustration, the audit additionally introduces an explicitly different, regularized conditional law

\[
\widetilde T=0.9T+0.1\mathbf1\pi^\top.
\]

**This teleportation regularization was created for the audit and is not the manuscript's experimental distribution.** It makes every positive weight nonzero, yielding the exact finite global score `log[Ttilde_ij/(5 pi_j)]`. Its exact balanced center norms are approximately `[2.336298,2.149218,2.149218,2.336298]`. They vary with degree despite evaluating the global full-rank optimum, not any partially trained embedding. The unsmoothed counterexample establishes the operator distinction; the smoothed construction establishes that finite-score regularization need not remove a structural norm-degree relation. [Verification output](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

The draft cautiously says norms “can” depend on exposure at lines 752–754, which is correct. Its discussion statement that “finite stochastic optimization reintroduces” the norm-frequency relation after population cancellation is stronger than the theorem establishes. Finite graph structure, finite corpus estimation, rank constraints, regularization, and finite optimization must be separated. The strategy note's “must come from optimization, not the objective” is particularly unsupported and should be marked obsolete. [Discussion](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:939), [obsolete stronger claim](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/note.tex:136).

#### G. KL supports a hypothesis, not a derived law for the norms actually reported — boundary, high confidence

The manuscript correctly attributes its cited information-geometric relation to a **centered, transformed** norm in the introduction. The later inference that it “therefore predicts” a decreasing structural contribution to raw center norms requires additional conditions relating that transformed geometry to the raw or SVD-balanced geometry. No such bridge is derived. [Careful initial wording](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:78), [later inference](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:768), [reported raw/balanced observables](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:838).

A useful boundary is the one-block independence example: `K_i=0` for every row, but when `k>1`, `X*=-log(k)11^T` has balanced row norm `sqrt(log k)>0`. At k=5 this is 1.268636241. The shared negative score intercept accounts for it. This is **not** a refutation of a centered/whitened norm-KL relation and does not accuse the paper of asserting a raw-norm equality that it never states. It demonstrates why the coordinate transformation and intercept removal matter. Balanced norms obey `||u_i||²=[(XX^T)^(1/2)]_ii`, which is a property of the full score geometry, not an identity determined by a node's scalar KL. [Balanced factors](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:633), [counterexample](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

#### G2. Identical exposure and KL can coexist with different exact balanced norms — constructive numerical boundary

A stronger audit-created example uses the connected 12-node cubic graph specified by the edge list in `math_verify.py` (the Frucht graph supplied by NetworkX 3.6.1, with its edges embedded directly so the reproduction has no NetworkX dependency). Every node has degree three. Let center and negative shares both equal `1/12`, use `k=5`, and explicitly regularize the transition by

\[
\widetilde T=0.9A/3+0.1\mathbf1\mathbf1^\top/12.
\]

Again, this is a counterexample constructed for the audit, not the manuscript's experimental distribution. Each row has exactly three entries `37/120` and nine entries `1/120`, so all nodes have exactly the same exposure and exactly the same

\[
K_i=\frac{37}{40}\log\frac{37}{10}+\frac{3}{40}\log\frac1{10}
\simeq1.0375139762.
\]

Every pair has positive support. The exact unconstrained optimum is the symmetric matrix

\[
X^*=\log(1/50)\,\mathbf1\mathbf1^\top+\log(37)A.
\]

Balanced row norms depend on the diagonal of `|X*|=(X*X*^T)^(1/2)`, and numerical evaluation gives a range from **2.6978862613 to 2.7881831117**, a spread of **0.0902968504**, despite identical exposure, degree, and KL. Two independent decompositions (SVD and symmetric eigendecomposition) agree on norms to `2.23e-15`; score reconstruction error is `3.56e-14`, and eigenproblem residual is `1.43e-14`, against audit tolerance `1e-10`. The script verifies regularity, connectedness, identical KL, and these residuals. [Explicit graph and executable verification](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verify.py), [full numerical output](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

The equal-KL and score formulas are exact; the unequal norm values are deterministic floating-point calculations, not an interval-certified symbolic proof. The separation is vastly larger than the reconstruction residuals. This demonstrates a concrete missing global spectral dependence in any universal **exact** map from exposure and scalar KL to balanced norm. It does not refute the manuscript's expressly approximate predictor within its calibrated domain. [Approximate response ansatz](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:791), [acknowledged lack of universal response](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:935).

#### H. The chain rule does not predict an inverted-U or its movement — limitation, high confidence

Assuming a differentiable two-input response is already a modeling choice. The identity

\[
\frac{dF}{d\log d}=F_{\log m}\frac{d\log m}{d\log d}+F_K\frac{dK}{d\log d}
\]

does not establish any sign of either partial derivative, the sufficiency of the two inputs, or a unique positive-to-negative crossing. Extra dependence on the context geometry, negative sampler, dimension, initialization, or training state would add terms. It is a sensible framework for designing interventions, but it is not a derived quantitative mechanism. [Response ansatz](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:791), [abstract necessity wording](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:57).

Even granting positive partial derivatives and `K=C−log d`, the correct retention law need not produce a single inverted-U. For the synthetic response

\[
F(\log m,K)=\log m+0.4K,
\]

with frequency proportional to degree, the derivative is 0.6 below the clipping threshold, approximately −0.090983 just above it, then becomes positive for `p/t>16`. It produces a local maximum followed by a local minimum and renewed increase. `F=log m+0.1K` gives a strictly increasing curve throughout this same exposure law. The observed inverted-U remains an empirical finding if implemented controls establish it; it is not forced by sublinearity plus decreasing KL. [Exact synthetic counterexample](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json), [overbroad sufficiency wording](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:848).

#### I. The intended mixing theorem is correct, but the exposure intervention changes more than exposure — confirmed design distinction, high confidence

For a fixed center share c, the mixing law preserves `q=cT` exactly in probability. If `lambda_2>lambda_1`, then `T_i^(lambda_2)` is itself a convex mixture of `T_i^(lambda_1)` and q, so KL contracts monotonically. These are valid theorems. [Definition](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:825).

Across exposure conditions, however, c changes and therefore q and `KL(T_i||q)` change too. The unconstrained ordered target is `log[T_ij/(k q_j)]`, so the target itself changes when q changes. The intervention is not a change of event count against an otherwise identical objective. On the synthetic four-node path, uniform c produces q=`[1/8,3/8,3/8,1/8]`; stationary c produces q=`[1/6,1/3,1/3,1/6]`. The same conditional rows have different KLs and different optimum scores under these conditions. [Implementation](/Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:199), [counterexample](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

Furthermore, the implementation allocates each conditional row to integer pair counts, then reconstructs its realized context marginal. The exact probability-level identity does not imply that the resulting integer marginals agree across lambda. That approximation is explicitly measured by `maximum_marginal_error` in the source. The parallel empirical audit reports much larger total-variation discrepancies and support loss than a maximum-entry statistic suggests; use its detailed report and executable checks for the size of that problem. The mathematical judgment here is that the identity is correct, whereas implementation must verify the actual finite table satisfies the control it is meant to realize. [Allocation and recomputed marginal](/Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:210).

#### J. Minor assumptions and terminology to tighten — high confidence, lower scientific priority

- Replace “rank-K population proxy” with “rank-at-most-K” until rank(B)=K is assumed. [Setup](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:108).
- Define the denominator of the relative degree difference: with `e_i=Omega_ii/delta_i`, the difference divided by proxy degree is e_i, while division by the loopless degree gives `e_i/(1−e_i)`. The fixed-D normalized operator bound is not a bound for an operator renormalized with loopless degrees. [Diagonal remark](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:142).
- Make the diagonal-negligibility condition precise and invariant to the arbitrary block scaling of theta and B. A sufficient condition is `max_i theta_i/s_(g_i)→0`, because `theta_i B_aa/kappa_a≤theta_i/s_a` when B_aa>0. If “block degree masses grow” means only kappa grows, bounded theta alone is insufficient: take one singleton block, all theta=1/n, and `B=n² I`; all kappa grow, probabilities remain≤1, but the singleton's loop contribution is its entire degree. This is a boundary of the asymptotic remark, not a flaw in the finite diagonal formula. [Remark](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:148).
- State simple/unweighted/nonisolated assumptions beside the graph-KL identity. In a star, leaf and hub KLs are both log 2 despite different degrees, so decreasing specificity is not a property of all undirected graphs. [KL passage](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:756).
- The same label F denotes the block transition-window matrix and later a finite-training response function. Distinct symbols would prevent confusion when discussing the mathematical bridge. [Window F](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:350), [response F](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:791).

### Inferences

The current draft has a valid exact population analysis followed by a plausible experimental mechanism, but the proof does not presently connect those halves tightly enough to call the turnover a theoretical prediction. Repairing the missing plus and retention clipping is necessary but will not resolve that larger scientific gap. The most consequential corrections are to the stated scope of inference and to the controls, not to most of the linear algebra. [Population/experiment transition](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:749), [discussion claim](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:959).

### Gaps

This audit does not determine the causal size of finite graph structure, finite counts, dimension, gauge, or incomplete optimization in the actual saved runs. Counterexamples establish that these alternatives cannot be eliminated by the population cancellation theorem alone. Their importance in the project's setting requires repaired, separately controlled experiments and a new evaluation. No unrun experiment is reported here as evidence.

## 3. Which mathematically grounded threads are worth developing?

### Takeaway

The most promising theoretical direction is to explain the difference between the expected-graph operator and sparse realized context distributions, then quantify how optimization changes that geometry over time. The existing exact ray/cancellation results provide a useful foundation and a strong conceptual organizing principle, but the response-function chain rule is currently a research program rather than a solved mechanism.

### Cited Findings

1. **Preserve the operator-specific distinction.** The precise sequence is: normalized eigenspace has within-block square-root propensity scaling; raw pair factors have linear scaling; ordered normalized log-scores remove center-side node propensity for all alpha, while alpha=1 removes it from both factors at a minimal exact population optimum. Gauge affects absolute norms and cross-block angles, but cannot change within-block radial ratios. This is correct and worth explaining clearly. Its publication novelty requires the separate literature audit. [Spectral theorem](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:235), [raw pairs](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:368), [ordered score](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:548).

2. **Treat population-to-realization geometry as a primary research question.** The manuscript already derives the right two endpoints: the proxy cancellation and the actual-graph one-step KL formula. What is missing is a sparse-graph calculation connecting them. For a configuration model, derive the conditional expectation and variance of `K_i` given d_i, state the degree-correlation regime, and distinguish annealed transition probabilities from conditional contexts on a fixed sampled graph. Then test degree, size, sparsity, and window dependence. The audit's path example shows why this direction is substantive rather than a cosmetic qualification. [KL identity](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:756), [synthetic nonimplication](/Users/fjb5wj/Documents/alt_means_sans_k/research_notes/Norm%20turnover%20correctness%20and%20potential/math_verification.json).

3. **Give the exposure mechanism an explicit dynamical equation.** For fixed conditional rows T and fixed negative law q, exact expected gradient ascent obeys

   \[
   \dot u_i=c_i\left[\sum_jT_{ij}\sigma(-u_i^\top v_j)v_j
   -k\sum_jq_j\sigma(u_i^\top v_j)v_j\right].
   \]

   The center share multiplies a vector field, but the sign of `d||u_i||²/dt=2u_i^T dot u_i` is not automatically positive; it depends on evolving contexts. The context vectors are coupled through all center shares. This equation directly identifies assumptions needed to turn “exposure makes norms rise” into a theorem, and motivates training-time measurements under a fixed objective. It follows from the manuscript's SGNS objective, not from a new empirical observation. [Objective](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:460), [finite-training interpretation](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:752).

4. **Separate a scalar predictor from a mechanistic law.** A model that maps two covariates to norms may be useful, but neither KL nor exposure alone specifies the full score Gram matrix or optimizer state. Before escalating predictive success into causal explanation, test fixed-q interventions and simple baselines, quantify residual dependence on degree/context geometry, and predeclare new unseen targets. The manuscript appropriately records the failed quadratic model and the exploratory model choice; preserve that transparency. [Failed scalar fit](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:872), [prospective model](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:919).

5. **Use gauge as a measurement discipline.** Raw center norm, balanced norm, and a centered/whitened information-geometric norm answer different questions. Compare them with the same fitted score matrix, explicit intercept removal, and fixed negative law. A changing raw norm at nearly unchanged scores would diagnose factorization dynamics; a changing balanced norm diagnoses changing score geometry. This follows from the balanced Gram identity and can make the finite-training study much more informative. [Gauge section](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:612), [centered-score helper](/Users/fjb5wj/Documents/alt_means_sans_k/scripts/simulate_turnover_surface.py:262).

6. **Treat general node2vec as a separate extension.** The current p=q=1 restriction is correct. The exact endpoint factorization on node states does not automatically extend to a second-order walk on directed edges. That extension may be worthwhile, but should not be used as evidence that the current ordinary-walk claims are incomplete or incorrect. [Explicit scope](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:96).

### Inferences

A focused next paper could be organized around a falsifiable question: **When and why does a sparse realized graph retain degree-related geometry after the degree-free population score has been derived, and how much of the final norm is structural versus transient optimization?** This would connect the currently separate mathematical and experimental halves. The most valuable decisive experiment would hold T and q fixed, vary exposure allocation and training time independently, and compare raw, balanced, and suitably transformed norms against a converged reference. Controls should use verified realized pair tables, not only intended probabilities. These are proposals justified by the mathematical gaps; they are not claims of novelty or successful results. [Current intervention](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:815), [current limitations](/Users/fjb5wj/Documents/alt_means_sans_k/paper/current/main.tex:950).

### Gaps

This mathematical audit cannot certify novelty against the literature, empirical reproducibility, or PRE acceptance. It establishes which statements survive scrutiny, where stronger assumptions are needed, and why several promising directions remain open *in this manuscript*. The novelty researcher should compare the all-alpha ordered-center result, the population/realized distinction, and the gauge-conditioned norm account to existing SGNS, DCSBM, random-walk, and information-geometric results before claiming them as new.
