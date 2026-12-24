# Round 3 referee report: paper/rescope/main.tex skeleton (2026-12-18)

**Verdict: needs changes (not a restructure).** Confidence: moderate. The formalism section is in good PRE form. The norm half, which is supposed to be the new result, so far has no exact statement past the BA special case, and its tested claims (C8, C10, C13) are the ones at risk. Basis: main.tex, LEDGER.md, the skill, PR #74 and prior_art.md, all read this session. The cited papers themselves were not opened by me.

## Ranked issues

1. **Rotation is left unfixed, so delta is undefined as a vector (l.30, l.76).** Balanced factors fix R only up to an orthogonal Q in O(d). Norms and cosines are invariant, but delta = u_trained - u* in Eq. (1) is not. Fix: either define delta only through invariants (norm gap, cosine gap), or state Procrustes alignment and its residual. As written, "computed by difference after the factorization freedom is fixed" is false.

2. **Non-circularity rests on C9, which is asserted as fact (l.31), and R-C9 does not test convergence.** "The trained vector converges to u*" is a conditional result written as an established one. R-C9 (the gap shrinks from epoch 5 to epoch 20) is consistent with convergence to a different limit (a saddle, the ±6 cutoff, the min_alpha floor). Also, Gensim decays the learning rate over the total epoch count, so epochs 5, 10 and 20 are three different schedules, not one trajectory. State this. Fix: write l.31 as a test. Add to R-C9 a pre-set extrapolated gap (for example a fit in 1/epochs whose intercept is within the R-acc tolerance). **If C9 fails:** u* stays an exact reference but stops being the limit of training. Then delta measures the distance to the optimum, not unfinished training, and the "training adds" framing in the title goes. The paper becomes "exact optimum vs trained, gap stated." Write that fallback sentence now (rule 3 of the ledger), so the frame is not chosen after the result.

3. **The uniqueness of u* is not a boundary condition (l.74, R-acc).** Weighted logistic PCA (Landgraf–Bellay, per the notes) is non-convex. Five starts agreeing on degree-bin medians to 0.5% shows reproducibility, not a global minimum, and per-node norms can differ while the medians agree. Fix: accept on the per-node balanced norm (max or 99th percentile) and state where non-uniqueness can occur (d at or above the rank of the target, J = 0 entries, disconnected support).

4. **C5 is true only at full rank, and the norm story depends on where it breaks (l.70).** At rank d the loss weights J_ij + N_ij scale with node i's frequency. So frequency comes back into u* through the weighting, which is exactly the channel a norm–frequency curve would use. Fix: state C5 as an O∞ result, then write one equation showing the weight of row i, ∝ Σ_ℓ J_iℓ. This is the exact statement the norm section lacks, and it turns a caveat into the mechanism (skill principle 5).

5. **Scope (PR #74): the norm section gives no exact result besides BA (l.109–120).** C7 is a descriptive classification. C8 already failed on BlogCatalog. Fix: lead Sec. Norm with issue 4 (weighting), then the BA zero, then C7/C8 as tests of that equation. If C8 fails, report it as a stated gap.

6. **Angle and norm are presented as separate sections, so they read as a dichotomy (title, Secs. III–IV).** Eq. (balanced) gets both from one M. Fix: one section, "Geometry of u*", with the angle subsection presented as the review limit (block-constant rows) and the norm subsection as the departure from it (row weighting, heterogeneous contexts). Keep the title.

7. **Silent protocol switch (l.94, Fig. 2(a)).** The angle results use stationary starts, while ledger rule 4 sets uniform starts as the default. State the deviation in the text, or rerun with uniform starts and carry the O(1/L) term from l.89.

8. **Panels.**
   - Fig. 1(a) (organizations, hep-th words) has no u*. It motivates but no claim is tested on it, so cut it or move it to the supplement.
   - C11 appears twice, in Fig. 1(c) and Fig. 4(c). Keep 4(c).
   - Fig. 4(a) pools graphs "by shape class", but R-C9 counts graphs. Pooling hides failures, so show it per graph.
   - Fig. 5 (C13) looks like a goose chase. The pilot failed its margin, the power is unknown, and neither outcome changes Eq. (1). Either compute the power before running (shortfall-bin endpoint fraction) or demote it to one sentence.
   - C12 has no panel and its number is unverified (l.87, "79%"). Remove the number until the file exists.
   - C1, C2 and C5 need no panels.

9. **Novelty (from the notes, not opened by me).**
   - Levy–Goldberg, Qiu 2018 and Davison Lemma S9 are handled correctly as limits (l.67–69).
   - These are missing from the text: Arora 2016 (‖v‖² ∝ log p at the model optimum), Oyama 2023 (norm ≈ KL at the optimum; training blamed for the rare-word departure, App. G), Hashimoto 2016 Thm 8 (corpus optimum, consistency), Fan 2026 (data vs optimization variance for SGNS scores), Zhang–Tang 2021 (population vs sample node2vec on DCSBMs), Karkada 2025 (a computed solution vs trained word2vec, quadratic loss).
   - Oyama and Arora pre-empt "norm tracks context information at the optimum", so C8 can only claim the exact finite-setting version. Oyama, Murray and Zhang–Lu–Shai pre-empt "training causes the low-degree departure", so C10 must be the quantitative per-graph result.
   - l.22, "nobody has computed the optimum there", needs to be narrowed, given Karkada and Zhang–Tang.

10. **Style.** No em or en dashes in the prose. "Barab\'asi--Albert" and the equation ranges are correct uses. There is no promissory scaffolding apart from the roadmap (l.32–35), which the skill allows. TODO comments on l.31, l.87 and l.88 sit next to assertive prose, so the prose must not ship ahead of its files.

## Rewrites

**l.21–22 (the priority claim is too strong):**
> In the limit of infinite walks, unrestricted dimension and unigram negative sampling, the optimum of the training objective is known in closed form [Levy, Qiu]. It fixes the scores \(u_i^\top v_j\) but not the lengths. Trained vectors have finite walks, \(d\approx100\) and Gensim's sampling rules. Approximate solutions exist at finite rank [Karkada, Zhang–Tang], but the exact optimum of the loss Gensim minimizes has not, to our knowledge, been computed and compared with trained vectors.

**l.29–31:**
> where \(u^\star\) minimizes the expected loss at rank \(d\) and at the run's settings, and \(\delta\) is the remainder. Neither term is fitted. \(u^\star\) is computed without training, and \(\delta\) enters only through quantities invariant under the factorization freedom of Sec.~\ref{sec:gauge}, namely norms and cosines. Whether training with fresh walks drives \(\delta\) to zero is tested in Sec.~\ref{sec:training}.

**l.70 (C5 with its boundary):**
> The center's own frequency cancels from Eq.~\eqref{eq:fullrank}. At rank \(d\) it returns through the weights: row \(i\) of the loss carries total weight \(\sum_\ell (J_{i\ell}+N_{i\ell})\propto\sum_\ell J_{i\ell}\), so frequent nodes are fitted more closely than rare ones.

**l.74:**
> At rank \(d\) the expected loss is a weighted logistic PCA [Landgraf] and is not convex. We minimize it from five random starts. We accept the result as \(u^\star\) when the balanced norms of every node agree across starts within \(0.5\%\), and we list the graphs where they do not.

**l.109–110:**
> On the expected Barab\'asi-Albert graph, \(A_{ij}=k_ik_j/2E\), each walk step lands on a node with probability proportional to its degree. Every row of Eq.~\eqref{eq:fullrank} is then the same vector, and the optimal norms are all equal (exactly for degree-proportional starts, up to \(O(1/L)\) for uniform ones). Any dependence of trained norms on degree on this graph therefore comes from \(\delta\). Figure~1 shows that it is there and that it changes with the settings.
