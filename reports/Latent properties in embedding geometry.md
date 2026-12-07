---
title: "Where latent properties live in embedding geometry"
subtitle: "A lineage review of norms, angles, degree and frequency in network and word embeddings"
date: "2026-11-14"
mainfont: "STIXGeneral"
monofont: "Menlo"
---

**Prepared for:** the alt_means_sans_k norm–degree program (Gov Gandhi).
**Searches run:** 2026-11-14.
**Review type:** structured narrative review. It traces four lineages forward from named seed papers by citation chaining, with keyword sweeps, and then runs an independent verification pass on every load-bearing claim. It is not a PRISMA systematic review and it is not registered.
**Supporting material:** `research_notes/Latent properties in embedding geometry/`:

- `01`–`04_*.md`: one file per lineage, each with its search log, about 185 paper cards, and its own gaps.
- `verification/`: three checker reports, the scripts behind three numerical checks, the lineage III forward-citation screen, and the reference check.
- `figures/make_genealogy.py`: the script for Fig. 1.

# Summary

**The question.** Suppose a network or corpus has a known latent property: node degree, word frequency, community, topic, or hierarchy. Where does that property end up in a learned embedding? It could sit in vector length, in direction, in a subspace, or nowhere. What decides which? And how much of this is settled?

**What the four literatures agree on.**

1. **The null model decides the placement, not the property.** This holds in every lineage reviewed:
   - The null is the normalization in spectral embeddings, the negative-sampling distribution in skip-gram, the base measure in word-vector theory, and the per-node effects in latent-space and hyperbolic models.
   - Whatever the null already accounts for is absent from the geometry. Whatever it leaves out is absorbed by a per-node scalar. In an inner-product embedding with no separate bias, that scalar is the vector's length.
   - Directions carry what remains after the scalar is removed, which is mostly community or similarity.
   - Each lineage states its own case of this principle. None connects it to the others; the connection is this review's synthesis, not a published result.
2. **At the population level or the optimum, placement is largely solved, and every law found is monotone.**
   - Spectral embeddings of the degree-corrected SBM (DCSBM) put nodes on community rays, with length a power of the degree parameter set by the normalization exponent.
   - Skip-gram with negatives drawn in proportion to degree (exponent 1) has a degree-free optimum on the DCSBM. This is proved (Zhang & Tang 2024; Davison, Morgan & Ward 2024).
   - Word-vector norms at the skip-gram optimum track context information gain: squared norm ≈ 2·KL after whitening (Oyama et al. 2023).
   - Hyperbolic radii carry degree, but only by construction.
3. **The inverted-U is a property of trained, short-budget embeddings, not of any optimum.**
   - Every report of a rise-then-fall comes from short training with the rare tail kept.
   - On the same Wikipedia data, Oyama et al. (2023, App. G) find an inverted-U at 10 epochs and a monotone decreasing curve at 100 epochs. They attribute the rising branch to insufficient optimization.
   - Zhang, Lu & Shai (2018) show the norm–degree ordering of DeepWalk, LINE and node2vec reverses during training.
   - Murray et al. (2023) give the exposure-versus-context-diversity account. Kojaku and Ahn, your collaborators, are among its authors.
   - No paper predicts where the peak sits.
4. **Every norm claim needs a gauge, and most of the literature works in one it does not state.**
   - Untied two-factor embeddings leave norms and cosines unidentified (Carrington et al. 2019).
   - Distance-only hyperbolic losses leave the origin unidentified (Tifrea et al. 2019).
   - Indefinite generalized RDPGs (GRDPGs) are identified only up to transforms that change Euclidean angles (Rubin-Delanchy et al. 2022).
   - Gensim, the standard implementation, starts with centre and context factors unbalanced.
5. **Verification found real errors in published work.**
   - Davison, Morgan & Ward's (2024) α ≠ 1 appendix uses a tied-model negative-sampling kernel in their untied loss. A simulation of their own sampling scheme confirms the mismatch, while their α = 1 theorems stand.
   - Kojaku et al. (2024) write $D^{+1/2}$ in Eq. 9 where Eq. 7 implies $D^{-1/2}$. This does not affect their detectability result, but it flips the predicted norm–degree slope.

**Verdict.** Your worry is justified for one specific program: explaining the shape of the norm–degree curve across training settings.

- The curve mostly reads out how far training sits from its optimum (rising side) plus the objective's information signal (falling side).
- The literature already holds the qualitative account, and nothing predicts the peak.
- Cataloguing setting-dependence therefore adds complexity without adding theory.

The broader question, what a norm or an angle means, is not meaningless. At the optimum it has exact answers relative to the null, and networks are where those answers can be tested without the estimation confounds that limit text. Section 9 lays out four options. Each has a theory prediction attached, in line with your three statement types.

# 1. The question and its scope

**The four lineages.** You chose two broad lineages, which this review splits into four:

| | Lineage | Seed papers (verified to exist and match their description) |
|--|----------------|----------------------------------------------|
| I | Statistical latent-space and spectral network geometry | Hoff, Raftery & Handcock 2002; Young & Scheinerman 2007; Karrer & Newman 2011; Rohe, Chatterjee & Yu 2011; Qin & Rohe 2013; Jin 2015; Athreya et al. 2018; Rubin-Delanchy et al. 2022 |
| II | Hidden metric spaces and hyperbolic geometry | Serrano, Krioukov & Boguñá 2008; Krioukov et al. 2010; Boguñá, Papadopoulos & Krioukov 2010; Papadopoulos et al. 2012; Nickel & Kiela 2017; Boguñá et al. 2021 |
| III | Skip-gram as factorization, on graphs | Mikolov et al. 2013; Levy & Goldberg 2014; DeepWalk, LINE and node2vec; Qiu et al. 2018; Hashimoto et al. 2016; Kojaku et al. 2021; Davison & Austern 2023; Davison, Morgan & Ward 2024 |
| IV | Static word-vector norms and directions | Schakel & Wilson 2015; Wilson & Schakel 2015; Arora et al. 2016; Mimno & Thompson 2017; Mu & Viswanath 2018; Oyama et al. 2023; Murray et al. 2023 |

**Excluded by choice.** Two areas are out of scope: optimization-dynamics theory (implicit bias, balancedness, solvable word2vec dynamics) and transformer/LLM representation geometry. They appear only where an in-scope paper depends on them. One consequence matters for Section 9: this review cannot say how far a theory of the rising branch has progressed beyond what in-scope papers cite (chiefly Karkada et al. 2025).

**Terms.**

- *Norm or radius*: vector length, or the hyperbolic radial coordinate.
- *Direction or angle*: the unit vector, or the cosine between vectors.
- *Gauge*: the convention that fixes the split of a product $WC^\top$ into factors. Examples are balanced factors ($W^\top W = C^\top C$), tied factors ($W = C$), or eigenvectors with singular values placed on one side.
- *Null*: whatever the objective subtracts or divides out. This includes the normalization $D^{-b}AD^{-b}$, the negative distribution $\propto d^{\alpha}$, an exponential-family base measure, and per-node effects.
- *Population / sampled / trained*: these refer to, respectively, the expected graph (or the optimum of the expected loss), a realized graph, and the output of SGD.
- *W / C*: centre (input) and context (output) factors.
- $\alpha$: the negative-sampling exponent.
- $b$: the spectral normalization exponent, to keep the two exponents apart.

# 2. Methods

**Sources.**

- **OpenAlex** was the main index: seed resolution, forward citations (`filter=cites:`, sorted by citation count, plus a separate post-2021 pass), and keyword sweeps.
- **OpenCitations with Crossref** replaced it for the physics seeds once the shared OpenAlex budget ran out.
- **The arXiv API** served keyword sweeps and full texts.
- **Crossref** was used to check DOIs and venues.
- **Web search** was used to find legal full-text copies.
- **Semantic Scholar** returned HTTP 429 throughout and was not used.

All raw API responses are saved in the session scratchpad and summarized in each lineage's search log.

**Procedure for each lineage.**

1. Resolve the seeds.
2. Mine their reference lists (backward chaining).
3. Pull the works citing them (forward chaining), screen titles and abstracts with a regular expression plus manual reading, and follow about two generations from relevant hits.
4. Run keyword sweeps for work that does not cite the seeds.
5. Read the full text of every paper cited for a theorem or a key result, recording theorem, equation and figure numbers.

Each paper card records the claim type: **T** (theorem with stated assumptions), **E** (measurement) or **C** (conjecture or heuristic). It also records read depth: full, targeted, or abstract-only.

**Inclusion.** A paper is included if it makes a claim about where a latent property of nodes or tokens sits in embedding geometry, or if it supplies a result such claims depend on, such as factorization targets or identifiability. Papers that report only task performance are excluded. GNN and LLM geometry appear only as boundary notes.

**Search yield.** Counts are approximate; duplicates across lineages were not removed.

| Lineage | Records seen | Abstracts read | Full or targeted texts | Paper cards |
|---|---|---|---|---|
| I | 1,297 citing works pulled; 185 keyword-flagged; 100 Hoff-2002 citers screened by hand; 29 keyword sweeps | not logged | 41 | 55 |
| II | ~4,150 (1,402 via OpenCitations, 2,748 via OpenAlex) | ~80 | ~30 | ~46 |
| III | 955 forward-citation records (see note); keyword sweeps on arXiv and the web | not logged | 33 (12 full, 21 targeted; 4 cards abstract-only) | 37 |
| IV | ~940 titles | ~70 | 33 | 47 |

*Note on lineage III:* the agent's own forward-citation pass was lost to a network outage. I re-ran it as a coordinator screen of the works citing NetMF (758), residual2vec (10), Davison–Morgan–Ward (5) and Zhang–Tang (34), plus node2vec and DeepWalk citers filtered for "norm" (58 and 46) and node2vec citers filtered for "degree bias" (44). That screen added four items: Liu et al. 2026 (Physica A, title only), Sulc 2026, Lin, Sussman & Ishwar 2023, and Kloepfer et al. 2021.

**Verification.** Three checker agents re-read the primary sources for 25 claims that the synthesis or verdict depends on, and ran one targeted search for word-norm follow-ups. They worked from the papers, not from the lineage notes, and read figures from rendered pages. Three claims got numerical checks:

- a simulation of Davison–Morgan–Ward's negative-sampling scheme on a two-block DCSBM;
- a direct check of Kojaku et al.'s Eqs. 7 and 9;
- an exact stationary-measure check for node2vec.

Outcomes:

- **16 confirmed**, most with precision fixes.
- **9 only partly right**, usually a wrong version, a mislocated sentence, or an overstated scope.
- **None wholly wrong.** One half-claim was unsupported and is dropped: that Hoff et al. (2002) place hubs at the centre; that pattern is from Krivitsky et al. (2009).

Every correction is applied in the text. A script checked all 83 DOIs and arXiv ids (48 and 35) in the reference list against Crossref and the arXiv API, and all resolve. The reports are in `verification/`.

**Limits of the search.** These are listed in full in Section 10. The main one: norm–degree results often sit in figures and supplements that abstract screens miss. So a "not found" here is weaker evidence than a "found".

![**Citation genealogy of the four lineages.** Bold boxes are seeds. Grey arrows mean "builds on" within a lineage. Dashed blue arrows are citation links between lineages. Red lines are contradictions or forks noted in the literature. Dotted grey lines are conceptual links drawn by this review, not by the papers. Generated by `research_notes/Latent properties in embedding geometry/figures/make_genealogy.py`.](<../research_notes/Latent properties in embedding geometry/figures/genealogy.png>)

# 3. Lineage I — statistical latent-space and spectral geometry

**Latent-space models.** These models gave degree a geometric home from the start. Hoff, Raftery & Handcock (2002) introduced two models. In the *projection model* (Sec. 2.2), each actor's latent vector is a unit "characteristics" vector scaled by an activity level. Length is therefore the propensity to send ties, and direction is the characteristics. In the directed model the receiver's length is divided out. Two lines followed:

- **Separate node effects.** Hoff (2005) and later additive–multiplicative models give degree its own scalar sender and receiver effects.
- **What happens without them.** Krivitsky et al. (2009) showed, in a simulated clustered network, that without sociality effects degree is absorbed into *position*: hubs sit at a cluster's centre with low-degree nodes in a ring around them, and adding the effects corrects this. This is shown by example, not proved.

Ma, Ma & Yuan (2020) closed the loop. With logit $P_{ij} = \alpha_i + \alpha_j + z_i^\top z_j$ and centred $Z$, a distance model becomes an inner-product model after re-defining $\tilde\alpha_i = \alpha_i - \tfrac12\|z_i\|^2$. How degree divides between the scalar effect and the norm is therefore a parameterization convention.

There is also an older fact these papers rely on without stating, the score equation of the β-model. For any logistic model with a free additive node effect, the likelihood's stationarity condition sets each node's expected degree equal to its observed degree (Chatterjee, Diaconis & Sly 2011). A free per-node scalar therefore absorbs degree exactly.

**Random dot product graphs (RDPG and GRDPG).** In an RDPG the expected degree is the projection of $x_i$ on the mean position, not its norm (Young & Scheinerman 2007). The DCSBM becomes $K$ rays from the origin, with $\|X_i\| \propto$ the degree parameter (Lyzinski et al. 2014; Athreya et al. 2018; Rubin-Delanchy et al. 2022, Sec. 2.1.3). Later work added:

- **Noisy directions for low-degree nodes:** angular error ≤ 2β/c_min (Lyzinski et al. 2014, Lemma 4.2).
- **A radial error term:** the Laplacian embedding's error expansion has a term driven by observed versus expected degree (Tang & Priebe 2018, Thm 3.1).
- **Two different structures:** adjacency embeddings recover core–periphery while Laplacian embeddings recover affinity (Priebe et al. 2019, "two truths").
- **Angles that depend on degree.** The GRDPG is identified only up to the indefinite orthogonal group $O(p,q)$, which preserves norm proportionality within a ray but not Euclidean distances or angles. Rubin-Delanchy et al. (2022, App. A.2) show by simulation that when $B$ is indefinite, the *Euclidean* angle between community rays depends on the degree distribution, while a hyperbolic angle does not.
- **A degree-free embedding.** The random-walk Laplacian embedding of a DCSBM concentrates on $K$ points (Modell & Rubin-Delanchy 2021, Cor. 4.3). Its error variance scales as $1/\text{degree}$ in the sparse regime.
- **A continuum (preprint).** Park & Hao (2026) study $D^{-b}AD^{-b}$ in an RDPG, so a DCSBM needs positive semidefinite $B$ (Cor. 1). They give population rows $\propto \theta^{1-b}$ times a community vector whose length also depends on $b$.
  - $b = 0$ is the adjacency, $b = \tfrac12$ the symmetric Laplacian, and $b = 1$ (that is, $D^{-1}AD^{-1}$) is degree-free.
  - Their main result concerns the noise: no single $b$ is uniformly best.

**DCSBM spectral clustering.** Qin & Rohe (2013, Lemma 3.3) derived the regularized-Laplacian geometry: rows in a block share a direction, squared length is $\theta_i^2/(\theta_i+\tau')$ normalized within the block, and blocks are orthogonal when $B \succ 0$. Other results in this line:

- Lei & Rinaldo (2015, Lemma 4.1) for the adjacency, and spherical k-median as the matching clustering method.
- Jin's SCORE (2015), which takes entrywise ratios of eigenvectors so that $\theta$ cancels.
- Ke & Wang (2024), who argue that $b = \tfrac12$ is the best choice under their criterion.

In the physics literature, hubs localize the leading adjacency eigenvector once hub degree exceeds roughly the squared mean degree (Martin, Zhang & Newman 2014). In sparse, heavy-tailed graphs the clean ray picture therefore breaks.

**Can low rank carry degree at all?** Seshadhri et al. (2020) proved that tied low-rank dot-product models cannot produce many triangles among low-degree nodes. Their proof turns on vector lengths. Chanpuriya et al. (2020) showed that untied two-factor models can (Thm 6).

**Where it stands.** Population results are mature. Every operator gives a *monotone* radial law along community rays, with the power of the degree parameter set by the normalization. Degree that is removed from location survives in the noise. Several things are unknown in this lineage:

- a theory of finite-sample *bias* in row norms (the CLTs give variance only);
- any non-monotone norm–degree curve (none found);
- the geometry of heavy-tailed sparse graphs (every theorem bounds $\max\theta/\min\theta$);
- any carry-over of the GRDPG angle result to skip-gram matrices, which are indefinite.

None of the eight seeds cites DeepWalk or node2vec; the bridge papers appear in Lineage III.

# 4. Lineage II — hidden metric spaces and hyperbolic geometry

**The S1 and H2 models.** In the S1 model (Serrano, Krioukov & Boguñá 2008), the expected degree κ is a hidden variable separate from the angular similarity coordinate. Krioukov et al. (2010) mapped S1 onto the hyperbolic plane H2 by a change of variables that sets the radius from κ, $r = R - (2/\zeta)\ln(\kappa/\kappa_0)$. **The radius carries degree by construction.** In random hyperbolic graphs the forward direction is a theorem: a node at radius $r$ has expected degree $\propto n e^{-r/2}$ (Gugelmann, Panagiotou & Peter 2012). Papadopoulos et al. (2012) gave the growth reading: radius is the log of birth time (popularity) and angle is similarity.

**Inference.** In every inference method, degree enters the radius through one of three routes:

- a degree-rank formula (HyperMap, LaBNE, coalescent embedding);
- the likelihood's degree-matching condition (Boguñá, Papadopoulos & Krioukov 2010);
- the radial map of κ (Mercator, García-Pérez et al. 2019; D-Mercator).

Angles are inferred, and they cluster by country in the Internet map and by community in many networks (Faqeeh, Osat & Radicchi 2018). But degree is removed from angular estimates *by design*: Mercator weights its Laplacian-eigenmap edges by κ, and degree-1 nodes are placed next to their neighbour. Validation on S1 and PSO graphs, where angle and degree are independent by construction, is therefore circular: it cannot detect leakage of degree into angle. **No method in this line learns that radius means degree.**

**Machine-learning hyperbolic embeddings.** Nickel & Kiela (2017, 2018) learned Poincaré and Lorentz embeddings and read norm as generality. The evidence is rank correlations only. One example: norm against organizational level in the Enron data gives ρ = 0.589, against 0.463 for degree. Dhingra et al. (2018) report ρ = 0.77 between norm and inverse frequency. Three critiques followed:

- **The origin is not intrinsic.** Distance-only losses are isometry-invariant, so the norm-based generality score "is not intrinsic" until an isometry is fixed after training (Tifrea et al. 2019, Sec. 7). Their fix runs per two-dimensional factor:
  - it re-centres on the midpoint between a "generic" and a "specific" word set;
  - in the unsupervised variant these sets are the 5,000 most and least frequent words, and in the weakly supervised one they come from WordNet;
  - generality is then read from a coordinate, not the norm.

  This is a published precedent for your gauge point. The gauge is fixed by a frequency or hierarchy proxy, so a frequency–radius correlation is partly built in.
- **Curvature may not be needed.** Norms saturate in high dimension (Moreira et al. 2024), and Euclidean models trained with the same losses reproduce the radial distributions (Byrman et al. 2026; abstract only).
- **Sign conventions flip.** Popularity is a *large* norm in inner-product geometries but a *small* radius in hyperbolic distance models (Kovács & Palla 2023), and no derived map connects the two.

**The only bridge to random-walk embeddings.** Zhang, Yang & Radicchi (2021b, "Systematic comparison of graph embedding methods in practical tasks", supplementary Fig. S7) correlate each node's distance from the embedding's geometric centre with its degree. They use 13 networks with 1,000 < N < 5,000 and node2vec at d = 128. They report an average |Spearman ρ| of 0.24 for node2vec, against 0.97 for HyperMap and 0.95 for Mercator. Three caveats apply:

- the centre is the centroid, not the origin;
- absolute values lose the sign;
- an inverted-U would also produce a small |ρ|.

Their companion paper (2021a, "Model-free hidden geometry of complex networks") ties distance from the centre to closeness centrality in classical MDS embeddings.

**Where it stands.** In this line, "radius ↔ degree, angle ↔ similarity" is a construction or an inference, never a learned result. Learned hyperbolic embeddings report only monotone rank correlations, with the gauge chosen after the fact. Nobody has compared skip-gram norms with inferred κ̂ (or directions with θ̂) node by node on the same graphs. The mechanism this lineage does offer is general: a free per-node parameter, fitted by matching degrees, absorbs degree. That is the same β-model condition as in Lineage I.

# 5. Lineage III — skip-gram as factorization, on graphs

**The SGNS objective constrains scores, not factors.**

- **The optimum.** Levy & Goldberg (2014) showed that, cell by cell, the SGNS optimum is shifted PMI, $w_i \cdot c_j = \log[P(i,j)/(P(i)P_n(j))] - \log k$. Landgraf & Bellay (2017) made the weighting explicit: SGNS is a weighted logistic PCA whose weights are exposure counts.
- **The graph target.** Qiu et al. (2018, NetMF) wrote this target in closed form for DeepWalk, LINE and node2vec at exponent α = 1. A footnote calling the α = 3/4 case "similar" is not derived.
- **Identifiability.** Carrington, Bharath & Preston (2019) proved that untied bilinear embeddings are identified only up to $GL(d)$, while cosine is invariant only under scaled orthogonal maps. Norms and cosines of $W$ are therefore not set by the objective.
- **Tied vs untied.** The choice is not cosmetic. Tied (positive semidefinite) models lose Fisher consistency and representational power (Davison & Austern 2023; Seshadhri et al. 2020 versus Chanpuriya et al. 2020).
- **Metric recovery.** In a random-walk-on-a-manifold model, Hashimoto, Alvarez-Melis & Jaakkola (2016, §5.1) argue that, without a bias term, the true embedding is an SGNS optimum if norms absorb log-frequency terms.
  - It is a sufficient "additional assumption", argued by analogy, not a necessary one. Softmax word2vec with a bias term needs no norm condition.
  - The condition is stated three inconsistent ways across the main text, Lemma 7 and its proof.

**Degree at the optimum.**

- **The null as baseline.** Kojaku et al. (2021, residual2vec) read negative sampling as subtracting a null model, $S_{ij} = \log P(j\mid i) - \log p_0(j)$. Negatives proportional to degree ($\gamma = 1$) remove the degree bias, while node2vec's 0.75 leaves a configuration-model residual.
- **Theorems at α = 1.** Zhang & Tang (TPAMI 46(2), 2024; DCSBM result in Supp. A.4 of arXiv v2) prove that the population DeepWalk/node2vec matrix at α = 1 is $M_0 = Z\Xi Z^\top$, which is block-constant because θ cancels. The assumptions are $\max\theta/\min\theta = O(1)$ and analysis by truncated SVD rather than SGD, with node embeddings taken as unscaled singular vectors. Davison, Morgan & Ward (2024, Thm 2(iii), Lemma S9) prove the same for loss minimizers in the DCSBM. They add per-node convergence of centre embeddings to community vectors under a balanced gauge (Thm 3).
- **Where degree goes at α ≠ 1 — a verified correction.** Davison, Morgan & Ward's Theorem S3 and Appendix F import a negative-sampling kernel from Davison & Austern (2023, Prop. 26). That kernel is symmetric in $(i,j)$ and was derived for *tied* embeddings. In their own untied, ordered loss (Eqs. 11–12), negatives attach to the centre vertex. The checker's simulation of their scheme (2-block DCSBM, $n = 600$, $2\times10^5$ walks) gives ordered counts $\propto \theta_i\theta_j^{\alpha}$ within 0.7% in every cell, not the symmetric form. With the ordered kernel the optimum is:
  - a block-constant term plus $(1-\alpha)\log\theta_j$ on the context side only;
  - of rank at most $\kappa + 1$;
  - with centre rows community-only for every α.

  The "complicating factor" for finite rank that their Appendix F describes belongs to the symmetrized problem. Their α = 1 theorems are unaffected. I found this ordered statement stated as a theorem nowhere; it is an elementary consequence of Levy–Goldberg with $P_n \propto d^{\alpha}$. Your draft's α ≠ 1 corollary is exactly this, and it is correct.
- **Norms under tied factorization.** Huang, Silva & Singh (2021, Obs. 2–3) derive, for tied, large-$d$ factorization, PMI norms $\|u\|^2 = \log(2m[M^\tau]_{uu}/\deg u)$, which is roughly degree-free under near-stationarity (a heuristic). Their autocovariance embeddings have $\|u\| \propto \deg u$.
  - Their Fig. 7 is qualitative, at $d = 128$, with no correlation coefficient reported. On the Airport network, PMI norms are *highest at the lowest degrees*.
  - This is the only explicit norm–degree derivation for a random-walk embedding found in this lineage.
- **Kojaku et al. (2024)** linearize node2vec into a degree-rescaled normalized-Laplacian form (Eq. 7, $D^{-1/2}\Gamma\varphi(\Lambda)\Gamma^\top D^{-1/2}$) and so obtain its detectability limit. Two points were verified against both the arXiv v2 and published versions:
  - **Sign slip.** Eq. 9 writes $U := D^{+1/2}\Gamma$, inconsistent with Eq. 7. It does not touch the detectability result. It does flip the predicted norm–degree slope: in the checker's numerical test, row-norm slope against log degree is −0.11 under $D^{-1/2}$ and +0.89 under $D^{+1/2}$.
  - **"Parallel" claim.** The Methods state that centre and context vectors are "parallel" because the matrix is symmetric. That holds only in a balanced gauge and only on the positive part of the spectrum; their own $\varphi$ is negative for some eigenvalues.

  Since Sadamori is an author, asking him directly is the quickest way to settle both points.
- **Terminology conflicts.** Kojaku et al. (2024) say "DeepWalk learns degree" while Zhang & Tang and Davison call DeepWalk degree-free. They mean different objectives under one name: hierarchical softmax or uniform contexts versus SGNS with unigram negatives.

**Trained embeddings.**

- **Norms grow under SGD.** Average norms grow every epoch, and early stopping is what keeps them small (Gao et al. 2018).
- **The ordering reverses during training.** Zhang, Lu & Shai (2018, CIKM; verified from the camera-ready figures) trained LINE, DeepWalk and node2vec on BlogCatalog.
  - **DeepWalk and node2vec.** High-degree nodes have larger norms at first and then plateau at about 10–12. The lowest-degree bin overtakes them after 2–4 iterations and ends near 25 (input vectors) or 38 (output vectors).
  - **LINE.** High-degree norms keep rising; the crossover comes only at about 20 iterations, and the final order is non-monotone.
  - **Classification.** F1 peaks after about 4–10 iterations depending on the method, but the drops (about 0.01) sit inside wide bands.
  - **Coverage.** Four degree bins of 25 nodes each, one dataset, no seeds. The constant learning rate is stated only for the F1 experiment.

  This is the closest prior observation of a training-time sign change.
- **Early gradient descent is spectral.** Small-initialization gradient descent on a softmax DeepWalk objective behaves like a spectral method on degree-homogeneous SBMs (Harker & Bhaskara 2024).
- **Murray et al. (2023, SI §S16; verified)** reproduce an inverted-U with word2vec on random walks over configuration-model, Barabási–Albert and nested networks, but not on a regular tree. Starting walkers uniformly gives "far more uniform" norms, though a falling tail remains. The SI text cites the model-network panels as Fig. S32a–d, but they are Fig. S33.
- **Applied reports.** Sulc (2026, verified) reports that DeepWalk on STRING random walks gives hubs smaller norms (r = −0.80 at 100 epochs; seeds not reported). He explains this as frequent updates *shrinking* norms, which runs opposite to Murray et al.'s argument that frequent updates *stretch* them. Neither account is tested. A 2026 Physica A paper titled "Uncovering and correcting the norm–degree correlation in graph representation learning for link prediction" (Liu, Zong, Chen & Ren) exists per Crossref, but its content could not be read.

**What the implementation does.** The node2vec reference code calls gensim skip-gram with defaults and saves the centre vectors. Gensim defaults are:

- learning rate 0.025, decayed linearly;
- 5 epochs, `sample = 1e-3`, `ns_exponent = 0.75`;
- centre vectors initialized uniform in $[-1/d, 1/d)$ and context vectors at zero.

Default runs therefore start far from the balanced gauge the theorems assume.

**Where it stands.** At the population level, degree placement is settled at α = 1 and computable at α ≠ 1. The gauge problem is understood. What is missing:

- any theorem about trained SGNS beyond the small-norm regime;
- any measurement of $W$ versus $C$ norms against degree in a stated gauge;
- any norm law for the optimum on a sampled sparse graph;
- any decomposition of degree dependence into radial and angular parts.

Separately, the checker found a point that bears directly on one of your open items. For node2vec, the return parameter $p$ alone leaves the stationary node measure proportional to degree; only $q \ne 1$ on graphs with triangles breaks it (Avena et al. 2026; exact numerical check). So "p should dial norms" cannot work through the stationary measure. It would have to act through the co-occurrence structure.

# 6. Lineage IV — static word-vector norms and directions

**The observation and its replications.**

- **The original.** Schakel & Wilson (2015) found that skip-gram vector length rises with term frequency and reverses "around a frequency of about 30". The peak is broad: bin means for tf 16–127 are nearly tied. Their setup: hep-th titles and abstracts, 20 iterations, window 10, `sample 1e-4`, `min-count 1`, one run.
- **Replications.**
  - Skip-gram on a huge Russian vocabulary at 3 epochs, where the turnover appears only at the very top (Arefyev et al. 2018).
  - sent2vec, which down-weights both rare and frequent tokens (Pagliardini et al. 2018).
  - Murray et al. (2023): organization vectors from SGNS on career trajectories (window 1, exponent 1, 5 epochs) rise roughly linearly in log size up to about 1,000 researchers for U.S. organizations, then fall. The peak varies by country (further right for China), and Egypt lacks the falling branch.
- **Not found.** No inverted-U was found for GloVe or CBOW on natural corpora.
- **Monotone results.**
  - Increasing curves appear for vectors fit to log joint probabilities (Arora et al. 2016) and for tiny, briefly trained sense embeddings (Zhou & Bollegala 2022).
  - Decreasing curves appear for SGNS at 100 epochs (Oyama et al. 2023), for vocabularies with the rare tail cut (Liu et al. 2020), and for frequent-word subsets of pretrained vectors.

**The controlled experiment.** Wilson & Schakel (2015; verified) used CBOW with no subsampling and 10 passes:

- Pseudowords sharing one context distribution but with geometric frequencies get longer roughly linearly in log frequency.
- A token inserted uniformly at random (context = unigram, KL = 0) keeps a roughly constant length of about 2.5, drifting from 2.0 to 3.3 across a 30-fold frequency range. The zero-information point is therefore not the origin.
- At fixed frequency, length falls roughly linearly, from about 25 to about 3, as the share of noise contexts goes from 0 to 1.
- Input and output vectors have "very different properties". The output vectors stay around 9–18 and *decrease* with frequency for "the" and for the noise token.

Nobody has replicated this design.

**Theories of what the norm encodes.**

- **Arora et al. (2016, RAND-WALK)** derive $\log p(w) = \|v_w\|^2/2d - \log Z$ (Eq. 2.4): squared norm increases with log frequency.
  - **The test.** They tested it only on their own SN vectors, which are fit to that equation, with a minimum count of 1,000 (Fig. 2, Pearson 0.75). The test is close to circular, and it removes the rare tail where SGNS norms rise.
  - **What Fig. 2 shows.** The curve is roughly flat for ln f ≈ 7–10 and then rises convexly; it is not linear.
- **Ethayarajh, Duvenaud & Hirst** derive the opposite sign, $\lambda\|y\|^2 = \log\rho - \log p(y) - \log k$, under exact factorization with $C = \lambda W$. The identity appears only in arXiv v9 (2026), not in the ACL 2019 paper.
- **Oyama, Yokoi & Shimodaira (2023; verified)** embed the SGNS optimum in an exponential family.
  - **The law.** A second-order expansion gives $2\,\mathrm{KL}(p(\cdot\mid w)\,\|\,p(\cdot)) \simeq \|\tilde u_w\|^2$, with $\tilde u = G^{1/2}(u - \bar u)$ (Eq. 14). Here $G$ is the covariance of the *context* vectors, a non-standard whitening (their footnote 3).
  - **The fit.** The raw $\|u\|^2$ is linear in KL, with $R^2 = 0.83$ on text8 at 100 epochs, fitted on the 1,820 words with $n_w > 10^3$.
- **Yokoi et al. (2024, Zipfian whitening; verified)** reconcile the two signs. Models with a *uniform* base measure (softmax, RAND-WALK) put frequency in the norm; models with a *Zipfian* base measure (SGNS) put information content there. Their Theorem 1 has several conditions:
  - tied factors and Zipfian centring;
  - the reversed KL, $\mathrm{KL}(p(\cdot)\,\|\,p(\cdot\mid t))$;
  - a word-specific metric $G(t)$;
  - negatives drawn from $p(w)$ rather than $p^{3/4}$.

  It therefore does not literally cover standard untied SGNS.
- **Assylbekov & Takhanov (2019)** keep frequency out of the norm entirely: context vectors are reflections of word vectors.

**Training length decides the shape.** Oyama et al. (2023, App. G; verified from the figures) train SGNS on a 2.4-billion-token Wikipedia dump, plotting 50,000 sampled words with $n_w \ge 10$:

- **100 epochs:** $\|u\|^2$ against $n_w$ decreases monotonically from $n_w \approx 10$ to $10^6$.
- **10 epochs:** an inverted-U peaking near $n_w \approx 50$–100.
- **Their reading:** the shape is a consequence of "insufficient optimization epochs", with an implicit-regularization explanation that is asserted with a citation but not tested.

The caveats: two epoch counts, one corpus, one seed, and a rising branch visible over only about one decade because words with $n_w < 10$ are excluded.

There is a second caveat on the falling branch. Empirical KL is inflated for rare words by finite-sample error (§6), so part of the converged falling branch encodes estimation noise rather than meaning.

**Directions.**

- **Frequency is decodable from directions.** Frequency can be linearly decoded from normalized vectors (Schnabel et al. 2015).
- **The cone.** SGNS centre vectors occupy a narrow cone, with context vectors anti-aligned to its mean. The effect is set by the number of negatives and holds across ten initializations (Mimno & Thompson 2017).
- **The common mean.** Trained spaces have a large common mean, and frequency shows up visually in the top principal components (Mu & Viswanath 2018).
- **Rare-word regions.** Rare and frequent words occupy different regions, with rare words staying near the origin (Gong et al. 2018, FRAGE).

Frequency therefore lives in direction as well as in norm, and how strongly depends on the model.

**Signal or nuisance.** One camp uses norms as a signal:

- word weight in word rotator's distance (Yokoi et al. 2020);
- keyword and proper-noun detection (Oyama et al. 2023);
- curriculum difficulty (Liu et al. 2020);
- sense frequency (Zhou & Bollegala 2022).

Another removes them as a nuisance: all-but-the-top (Mu & Viswanath 2018) and FRAGE (Gong et al. 2018).

Validation is weak in both camps. Only Oyama et al. compare norms with an independent corpus statistic under a frequency correction. Two misstatements were found:

- Liu et al. (2020) invert the controlled result of Wilson & Schakel.
- Amigó et al. (2025; verified) attribute a word-level "information content ∝ squared norm" law to Levy & Goldberg and to Arora et al. Neither paper states it. Levy & Goldberg never discuss norms, Arora's sign is the opposite, and the bridging step PMI(x,x) = I(x) is false in general.

**Where it stands.** At the optimum, the SGNS norm tracks context specificity (KL) and falls with frequency. The rising branch appears with short training and a retained rare tail. Nobody has:

- swept the curve over window, exponent, subsampling or minimum count (outside your own Fig. 1);
- run the decisive null, training on a shuffled corpus so that KL ≈ 0 for every word and only exposure varies;
- derived the rising branch.

A targeted search for 2024–2026 follow-ups of Oyama, Schakel & Wilson and Zipfian whitening turned up nothing that measures the curve across training settings. That covered 53 citing works, 13 OpenAlex queries and 16 arXiv queries. The nearest is Su, Ren & Veitch (2026, arXiv:2606.30625; not in the reference list because out of scope), on contrastive text encoders (outside scope). At convergence they find norms flat across 5–2,000 positives per concept, with the radius set by an optimization equilibrium.

# 7. Synthesis across lineages

## 7.1 The null decides placement

| Setting | What the null contains | Where degree or frequency ends up | Status |
|---|---|---|---|
| Logistic latent-space model with free node effects | per-node scalar | in the scalar, via expected degree = observed degree | T (β-model score equation; Chatterjee, Diaconis & Sly 2011) |
| Same model without node effects | nothing | in position: large norm (inner product) or cluster centrality (distance) | E (Krivitsky et al. 2009) |
| DCSBM spectral embedding, $D^{-b}AD^{-b}$ | degree to power $b$ | norm $\propto \theta^{1-b}$ on community rays; $b=1$ removes it | T, population (Qin & Rohe 2013; Lei & Rinaldo 2015; Modell & Rubin-Delanchy 2021; Park & Hao 2026, preprint) |
| H2/S1 inference | uniform over non-edges | in the radius, through degree matching or by construction | construction (Krioukov et al. 2010; Boguñá et al. 2010; García-Pérez et al. 2019) |
| SGNS, untied, negatives $\propto d^{\alpha}$, $\alpha = 1$ | unigram (degree) | nowhere: degree-free optimum on the expected DCSBM | T (Zhang & Tang 2024; Davison, Morgan & Ward 2024) |
| SGNS, untied, $\alpha \ne 1$ | part of degree | context factor only, $(1-\alpha)\log\theta_j$; centre rows community-only | elementary derivation, verified against DMW's sampling scheme; not stated as a theorem in any paper found |
| SGNS, tied, $\alpha \ne 1$ | part of degree | symmetric log-sum kernel in the single factor | T (Davison & Austern 2023) |
| Word SGNS at the optimum (Zipfian base measure) | unigram | squared norm ≈ 2·KL; decreasing in frequency | T, local approximation + E (Oyama et al. 2023; Yokoi et al. 2024) |
| Log-joint models (uniform base measure) | nothing | squared norm ∝ log frequency; increasing | T + E on its own vectors (Arora et al. 2016) |

Each lineage states its own row and none connects them: residual2vec for graphs, Zipfian whitening for words, Park & Hao for spectral embeddings, Ma, Ma & Yuan for latent-space models. Read together, they say a norm is meaningful only *relative to the null of the objective that produced it*. "The norm encodes degree" is not a property of degree; it is a property of what the null failed to remove.

## 7.2 Optimum versus trained embedding

Every population or optimum law found is monotone. Every inverted-U found comes from trained embeddings with short budgets and a retained rare tail. Five independent observations put the rising branch on the training side:

- the 10-versus-100-epoch comparison (Oyama et al. 2023);
- the reversal of the norm ordering across epochs (Zhang, Lu & Shai 2018);
- the uniform-walker control (Murray et al. 2023);
- the near-initialization norms of rare words (Turian et al. 2010; Gong et al. 2018);
- the frequency effect at fixed contexts after 10 passes (Wilson & Schakel 2015). Lineage IV infers this is an exposure effect, because the converged optimum would give rare members *larger* norms.

Your Step 0 Fig. 1(d) is the cleanest version of the same point. On the expected graph the exact optimum is flat, so any curve there is produced by training. No paper predicts the rising branch or the peak position from the training schedule.

## 7.3 A norm exists only in a gauge

Five papers fix or analyze the gauge, each differently:

- **GL(d) freedom** for untied factors (Carrington et al. 2019);
- **origin freedom** for distance losses (Tifrea et al. 2019);
- **$O(p,q)$ freedom** for indefinite GRDPGs (Rubin-Delanchy et al. 2022);
- **the bias–norm split** as a parameterization convention (Ma, Ma & Yuan 2020);
- **a balanced gauge** assumed by Davison, Morgan & Ward (2024), and unscaled singular vectors used by Zhang & Tang (2024).

Empirically, conclusions change with the convention:

- centring and whitening move Oyama's KL slope from 0.048 to about 1;
- $W$ and $C$ have different common directions (Mimno & Thompson 2017);
- released GloVe vectors are $W + \tilde W$.

No graph paper measures how far trained factors are from balance.

## 7.4 What leaks into directions

Known cases:

- Under indefinite $B$, the degree distribution changes Euclidean angles between community rays (Rubin-Delanchy et al. 2022, App. A.2; one simulation).
- Low-norm nodes have the noisiest directions (Lyzinski et al. 2014).
- Hubs capture eigenvectors in sparse graphs (Martin et al. 2014).
- In word vectors, frequency is linearly decodable from directions and the common direction is set by negative sampling (Schnabel et al. 2015; Mimno & Thompson 2017; Mu & Viswanath 2018).

For SGNS on graphs, degree leakage into directions has **not been measured**. The hyperbolic line removes it by design and so cannot test for it.

## 7.5 Errors and misstatements found

| Item | Finding | Status |
|---|---|---|
| Davison, Morgan & Ward 2024, Thm S3 and App. F | Tied-model symmetric negative kernel used for the untied, ordered loss at α ≠ 1 | Confirmed by derivation and simulation; α = 1 results unaffected |
| Kojaku et al. 2024, Eq. 9 | $D^{+1/2}\Gamma$ where Eq. 7 implies $D^{-1/2}\Gamma$; flips the norm–degree slope | Confirmed in both versions and numerically |
| Kojaku et al. 2024, Methods | Centre and context vectors "parallel" because the matrix is symmetric | Gauge-dependent; fails on negative-φ directions |
| Qiu et al. 2018, footnote | α = 3/4 case called "similar" | Not derived; the ordered computation differs (lineage notes) |
| Arora et al. 2016 vs Ethayarajh et al. | Opposite signs for the norm–log-frequency slope | Reconciled by base measure (Yokoi et al. 2024); Ethayarajh's equation exists only in arXiv v9 |
| Amigó et al. 2025 | Information-content ∝ squared-norm law attributed to Levy & Goldberg and Arora et al. | Confirmed misattribution |
| Liu et al. 2020 | Inverts Wilson & Schakel's controlled result | Lineage notes (not separately verified) |
| Murray et al. 2023, SI | Panels labelled both S32 and S33 | Confirmed |
| Hashimoto et al. 2016 | SGNS norm condition stated three inconsistent ways (main text, Lemma 7, its proof) | Confirmed |
| Sulc 2026 vs Murray et al. 2023 | Opposite untested mechanisms: frequent updates shrink norms vs stretch them | Both asserted; neither tested |
| Tifrea et al. 2019 | Gauge fixed after training from generic and specific word sets chosen by frequency or WordNet | A frequency–radius correlation is partly built into the readout |
| Huang, Silva & Singh 2021 | (Our notes had misread autocovariance as ‖u‖² ∝ degree; the paper says ‖u‖ ∝ degree) | Corrected here |
| "DeepWalk" | Hierarchical softmax in some papers, SGNS with unigram negatives in others | Terminology, not an error; produces apparent contradictions |

# 8. Gaps: what cannot currently be said

1. **A theory of trained norms.**
   - *Missing:* a law for the rising branch or peak position in untied SGNS with heterogeneous frequency.
   - *Why:* every theorem in scope is about minimizers or spectral surrogates. The dynamics results in scope remove the regime: Harker & Bhaskara stop at small norms, and Karkada et al. tie the factors and equalize frequencies by reweighting.
2. **A norm law at the optimum on sampled sparse graphs.**
   - *Missing:* every DCSBM theorem averages neighbourhoods away and bounds $\max\theta/\min\theta$.
   - *Why:* nobody has computed the norm–degree curve of the rank-$d$ optimum on a realized heavy-tailed graph, or tested the information-gain law there. At window 1, unsupported pairs have optimal score $-\infty$, so norms of the unconstrained optimum diverge. This is your own support result.
3. **Which factor carries degree under training.**
   - *Missing:* a gauge-stated measurement of $W$ versus $C$ norms against degree.
   - *Why:* only Zhang, Lu & Shai's four bins exist, and theory predicts context-only placement at α ≠ 1.
4. **Degree in directions for SGNS.**
   - *Missing:* any measurement for skip-gram on graphs.
   - *Why:* the GRDPG indefinite-angle effect has not been carried over to skip-gram's indefinite PMI matrices.
5. **Validation of "a norm means X".**
   - *Missing:* any independent check outside one paper.
   - *Why:* only Oyama et al. test norms against an independent statistic with a frequency correction. Elsewhere validation is by downstream gains, rank correlations, or (in hyperbolic inference) data that satisfy the assumption by construction.
6. **Hyperparameter dependence.**
   - *Missing:* the norm–frequency or norm–degree curve has never been swept over window, exponent, subsampling or minimum count, beyond Mimno & Thompson's direction sweeps and your own Fig. 1.
   - *Why:* the field treats the curve as a curiosity or a nuisance, not a quantity to predict.
7. **Translating between geometries.**
   - *Missing:* a derived map from an SGNS factor norm to a hyperbolic radius.
   - *Why:* the signs are opposite, and claims of the form "SGNS norms behave like hyperbolic radii" have no foundation.
8. **node2vec p and q.**
   - *Missing:* the geometry for $q \ne 1$, where the stationary measure departs from degree on graphs with triangles.
   - *Why:* nobody has computed it, and $p$ alone cannot act through the marginal.
9. **The shuffled-corpus null.**
   - *Missing:* the experiment that would isolate exposure, training with KL ≈ 0 for every token, has never been run on norms.
   - *Why:* on graphs the expected-graph walk is this null exactly, which your Fig. 1(d) already uses.

# 9. Verdict on the norm–degree program

## 9.1 Where the program's claims stand against the literature

| Program claim | Closest prior work | Judgment |
|---|---|---|
| Population radial–angular factorizations (spectral, pair probabilities) under the DCSBM | Qin & Rohe 2013; Lei & Rinaldo 2015; Tang & Priebe 2018; Park & Hao 2026 | Established; background |
| SGNS optimum degree-free at α = 1 | Zhang & Tang 2024; Davison, Morgan & Ward 2024; residual2vec 2021 | Established; must be cited as prior, not claimed |
| α ≠ 1: centre rows community-only, degree in the context factor | Not stated in any paper found; Davison, Morgan & Ward's App. F gives a different (symmetrized) answer | Correct and apparently new; small exact result |
| Gauge discipline (balanced factors) | Carrington et al. 2019; Tifrea et al. 2019; Rubin-Delanchy et al. 2022 | Established method; not a contribution |
| Two forces: exposure (rising) vs context specificity (falling) | Murray et al. 2023 SI; Oyama et al. 2023 App. G; Zhang, Lu & Shai 2018; Wilson & Schakel 2015 | Prior art qualitatively. The preregistered prediction is a real quantitative increment, but what it predicts is a property of the training budget |
| Step 0 Fig. 1(d): flat optimum on the expected graph, setting-dependent trained curves | Oyama's untested "insufficient optimization" conjecture | Turns a conjecture into a clean control; a stated gap, not a discovery |

## 9.2 Is tracking the curve meaningless?

**For the program as currently set up, largely yes.**

- The rising side reads out under-training. The peak's position is set by the epoch budget, the learning-rate schedule and the rare-tail cut. That is what Fig. 1(b)–(d) show when they vary settings.
- The falling side at convergence is the objective's information signal, partly inflated by finite-sample KL error.
- The qualitative two-force account is already published, including by your collaborators' own group.
- The quantitative piece no one has supplied is a theory of the peak. That would be a statement about SGD on an untied, frequency-heterogeneous bilinear model, not about network structure.
- Adding settings, graphs and predictors to the curve therefore adds complexity without bringing theory closer.

**The underlying question is not meaningless.** At the optimum, a norm has an exact meaning relative to the objective's null (Section 7.1). Networks are the one setting where that meaning can be checked with no estimation error in the ground truth. The null is known, the context distribution and its KL are computable exactly, and finite-sample effects can be switched off by training on the expected loss. That is the sandbox your introduction argues for, aimed at the optimum rather than at the training trajectory.

## 9.3 Options that keep a theory prediction attached

Each option names its statement types under your rule: exact result, tested prediction, or stated gap.

**A. Test the information-gain law where KL is exact.**

- *Prediction.* At convergence, the whitened, balanced centre norm satisfies $\|\tilde u_i\|^2 \approx 2\,\mathrm{KL}_i$, with $\mathrm{KL}_i$ computed from the graph and the walk. At window 1 it has the closed form $\log 2m - \log d_i - \langle \log d_j\rangle_{j\sim i}$; for window $T$, use the $T$-step mixture.
- *What it implies.*
  - On the expected graph $\mathrm{KL}_i = 0$, so the predicted norms are flat. This is your Fig. 1(d) dotted line.
  - On sampled graphs the norm is predicted to fall with degree, wherever the mean log-degree of a node's neighbours does not rise with its own degree (for example, under neutral mixing). Degree–degree correlations enter through $\langle \log d_j\rangle_{j\sim i}$, so the prediction is node-level, not a single curve in degree.
  - With finite walks, the KL inflation of low-degree nodes (Oyama's §6 problem) is computable exactly instead of estimated.
- *Statement types.* Exact (KL and its finite-sample inflation), tested prediction (the law against converged training), stated gap (default-budget curves).
- *Risks.*
  - Oyama's derivation is a local second-order expansion that assumes an exact optimum, and Yokoi's theorem assumes tied factors. Untied factors and rank $d < n$ may break it.
  - Window 1 needs the rank-constrained optimum, or a window with full support.
  - If the law fails, that is a stated gap and still reportable.
- *Prior-art boundary.* Derived and tested for text only. No graph test was found; lineage III's check for a sampled-graph norm law came back "not found".

**B. State where degree goes as an exact result.**

- *Content.* For untied, ordered SGNS on the expected DCSBM, centre rows are community-only for every α, and degree enters only the context factor, as $(1-\alpha)\log\theta_j$. This corrects Davison, Morgan & Ward's Appendix F.
- *Tested prediction.* Measure $W$ and $C$ norms against degree separately, at convergence and at default budgets.
- *Size.* Small and clean; more likely a section than a paper. It combines naturally with A.

**C. Measure angle purity: does degree leak into directions?**

- *Exact baseline.* From B, centre directions at the optimum are community-only.
- *Tested prediction.* Measure the leakage at the sampled-graph optimum and in trained embeddings. Rubin-Delanchy et al.'s indefinite-angle effect is a candidate mechanism, since skip-gram PMI matrices are indefinite.
- *Why it's attractive.* It is unmeasured for skip-gram, cheap, and matches your open item 3.

**D. Explain the rising branch and the peak.**

- *Content.* The only route that explains the curve itself. It needs a dynamics theory for untied, frequency-heterogeneous SGD. The nearest in-scope work (Karkada et al. 2025) removes the heterogeneity by construction, and this review did not map the dynamics literature, by your choice of scope.
- *What it answers.* A question about learning. That fits "Understanding AI", but it says little about what network information an embedding holds.

**My recommendation.** Treat A + B + C as one paper about what a norm and an angle mean at the optimum, tested where the ground truth is exact. Keep Fig. 1 as the motivating stated gap, not the thing to explain. Choose D only if you deliberately want a paper about training dynamics. Before committing to it, a short review of that literature (implicit bias, balancedness, solvable word2vec dynamics) would show how far it has progressed.

## 9.4 Items to raise with collaborators

- **Kojaku et al. 2024.** The Eq. 9 sign and the "parallel vectors" sentence: Sadamori can confirm or correct both quickly.
- **Murray et al. 2023.** This paper, including Kojaku and Ahn, already states the exposure-versus-diversity mechanism. The new draft must position itself against it explicitly.
- **Davison, Morgan & Ward 2024.** If the paper uses the α ≠ 1 correction, state it carefully, with the sampling derivation and simulation, and consider contacting the authors.
- **Open item 4.** The "p dials norms" idea cannot act through the stationary measure, which is p-invariant (Avena et al. 2026).

# 10. Limitations of this review

- **Search coverage.** OpenAlex's free tier is shared per IP and ran out during the searches. Two lineage I sweeps failed, and lineage III's own forward-citation pass was replaced by a coordinator screen. Semantic Scholar was unavailable throughout.
- **"Not found" is weak evidence.** Absence claims are bounded by the queries listed in each lineage's notes. Norm–degree results often appear only in figures and supplements, which abstract screens miss.
- **Who read the papers.** AI agents did the screening and reading, without dual screening. The verification pass covers 25 load-bearing claims, not every one of the roughly 185 paper cards. Items marked abstract-only in the notes rest on abstracts alone: Byrman et al. 2026, Wang et al. 2021, and Liu et al. 2026 (title only).
- **Scope.** Optimization-dynamics theory and LLM representation geometry were excluded by choice. The review cannot say whether the rising branch has been explained in those literatures.
- **Version dependence.** Theorem, appendix and figure numbers follow the arXiv versions that were read. Journal versions may number them differently. Ethayarajh et al.'s equation exists only in arXiv v9.

# References

Amigó E, Ghajari A, Benito-Santos A, de la Fuente Rodríguez D (2025). On the correspondence between the squared norm and information content in text embeddings. *Findings of EMNLP 2025*. https://doi.org/10.18653/v1/2025.findings-emnlp.734

Arefyev N, Ermolaev P, Panchenko A (2018). How much does a word weigh? Weighting word embeddings for word sense induction. *Dialogue 2018*. arXiv:1805.09209

Arora S, Li Y, Liang Y, Ma T, Risteski A (2016). A latent variable model approach to PMI-based word embeddings. *TACL* 4:385–399. https://doi.org/10.1162/tacl_a_00106

Assylbekov Z, Takhanov R (2019). Context vectors are reflections of word vectors in half the dimensions. *JAIR* 66. https://doi.org/10.1613/jair.1.11368

Athreya A, Fishkind DE, Tang M, Priebe CE, Park Y, Vogelstein JT, et al. (2018). Statistical inference on random dot product graphs: a survey. *JMLR* 18(226):1–92. arXiv:1709.05454

Avena L, Bet G, Schroeder L, Stegehuis C (2026). node2vec or triangle-biased random walks: stationarity, regularity & recurrence. arXiv:2604.13681 (preprint)

Boguñá M, Papadopoulos F, Krioukov D (2010). Sustaining the Internet with hyperbolic mapping. *Nat. Commun.* 1:62. https://doi.org/10.1038/ncomms1063

Boguñá M, Bonamassa I, De Domenico M, Havlin S, Krioukov D, Serrano MÁ (2021). Network geometry. *Nat. Rev. Phys.* 3:114–135. https://doi.org/10.1038/s42254-020-00264-4

Carrington R, Bharath K, Preston S (2019). Invariance and identifiability issues for word embeddings. *NeurIPS 2019*. arXiv:1911.02656

Chanpuriya S, Musco C, Sotiropoulos K, Tsourakakis C (2020). Node embeddings and exact low-rank representations of complex networks. *NeurIPS 2020*. arXiv:2006.05592

Chatterjee S, Diaconis P, Sly A (2011). Random graphs with a given degree sequence. *Ann. Appl. Probab.* 21(4):1400–1435. https://doi.org/10.1214/10-AAP728

Davison A (2022). Asymptotics of ℓ2 regularized network embeddings. *NeurIPS 2022*. arXiv:2201.01689

Davison A, Austern M (2023). Asymptotics of network embeddings learned via subsampling. *JMLR* 24(138):1–120. arXiv:2107.02363

Davison A, Morgan SC, Ward OG (2024). Community detection guarantees using embeddings learned by node2vec. *NeurIPS 2024*. arXiv:2310.17712

Dhingra B, Shallue CJ, Norouzi M, Dai AM, Dahl GE (2018). Embedding text in hyperbolic spaces. *TextGraphs-12*. arXiv:1806.04313

Ethayarajh K, Duvenaud D, Hirst G (2019). Towards understanding linear word analogies. *ACL 2019*. https://doi.org/10.18653/v1/P19-1315 (norm identity in arXiv:1810.04882v9 only)

Faqeeh A, Osat S, Radicchi F (2018). Characterizing the analogy between hyperbolic embedding and community structure of complex networks. *Phys. Rev. Lett.* 121:098301. https://doi.org/10.1103/PhysRevLett.121.098301

Gao Y, Zhang C, Peng J, Parameswaran A (2018). The importance of norm regularization in linear graph embedding: theoretical analysis and empirical demonstration. arXiv:1802.03560

García-Pérez G, Allard A, Serrano MÁ, Boguñá M (2019). Mercator: uncovering faithful hyperbolic embeddings of complex networks. *New J. Phys.* 21:123033. https://doi.org/10.1088/1367-2630/ab57d2

Gong C, He D, Tan X, Qin T, Wang L, Liu T-Y (2018). FRAGE: frequency-agnostic word representation. *NeurIPS 2018*. arXiv:1809.06858

Grover A, Leskovec J (2016). node2vec: scalable feature learning for networks. *KDD 2016*. https://doi.org/10.1145/2939672.2939754

Gugelmann L, Panagiotou K, Peter U (2012). Random hyperbolic graphs: degree sequence and clustering. *ICALP 2012*. https://doi.org/10.1007/978-3-642-31585-5_51

Harker A, Bhaskara A (2024). Convergence guarantees for the DeepWalk embedding on block models. *ICML 2024*. arXiv:2410.20248

Hashimoto TB, Alvarez-Melis D, Jaakkola TS (2016). Word embeddings as metric recovery in semantic spaces. *TACL* 4:273–286. https://doi.org/10.1162/tacl_a_00098

Hoff PD (2005). Bilinear mixed-effects models for dyadic data. *JASA* 100:286–295. https://doi.org/10.1198/016214504000001015

Hoff PD, Raftery AE, Handcock MS (2002). Latent space approaches to social network analysis. *JASA* 97:1090–1098. https://doi.org/10.1198/016214502388618906

Huang Z, Silva A, Singh A (2021). A broader picture of random-walk based graph embedding. *KDD 2021*. https://doi.org/10.1145/3447548.3467300

Jin J (2015). Fast community detection by SCORE. *Ann. Stat.* 43(1):57–89. https://doi.org/10.1214/14-AOS1265

Karkada D, Simon JB, Bahri Y, DeWeese MR (2025). Closed-form training dynamics reveal learned features and linear structure in word2vec-like models. *NeurIPS 2025*. arXiv:2502.09863

Karrer B, Newman MEJ (2011). Stochastic blockmodels and community structure in networks. *Phys. Rev. E* 83:016107. https://doi.org/10.1103/PhysRevE.83.016107

Ke ZT, Wang J (2024). Optimal network membership estimation under severe degree heterogeneity. *JASA*. https://doi.org/10.1080/01621459.2024.2388903

Kloepfer DA, Avilés-Rivero AI, Heydecker D (2021). Delving into deep walkers: a convergence analysis of random-walk-based vertex embeddings. arXiv:2107.10014

Kojaku S, Yoon J, Constantino I, Ahn Y-Y (2021). Residual2Vec: debiasing graph embedding with random graphs. *NeurIPS 2021*. arXiv:2110.07654

Kojaku S, Radicchi F, Ahn Y-Y, Fortunato S (2024). Network community detection via neural embeddings. *Nat. Commun.* 15:9446. https://doi.org/10.1038/s41467-024-52355-w

Kovács B, Palla G (2023). Model-independent embedding of directed networks into Euclidean and hyperbolic spaces. *Commun. Phys.* 6:28. https://doi.org/10.1038/s42005-023-01143-x

Krioukov D, Papadopoulos F, Kitsak M, Vahdat A, Boguñá M (2010). Hyperbolic geometry of complex networks. *Phys. Rev. E* 82:036106. https://doi.org/10.1103/PhysRevE.82.036106

Krivitsky PN, Handcock MS, Raftery AE, Hoff PD (2009). Representing degree distributions, clustering, and homophily in social networks with latent cluster random effects models. *Social Networks* 31:204–213. https://doi.org/10.1016/j.socnet.2009.04.001

Landgraf AJ, Bellay J (2017). word2vec skip-gram with negative sampling is a weighted logistic PCA. arXiv:1705.09755

Lei J, Rinaldo A (2015). Consistency of spectral clustering in stochastic block models. *Ann. Stat.* 43(1):215–237. https://doi.org/10.1214/14-AOS1274

Levy O, Goldberg Y (2014). Neural word embedding as implicit matrix factorization. *NeurIPS 2014*.

Lin C, Sussman DL, Ishwar P (2023). Ergodic limits, relaxations, and geometric properties of random walk node embeddings. *IEEE Trans. Netw. Sci. Eng.* https://doi.org/10.1109/TNSE.2022.3208520

Liu H, Zong X, Chen J, Ren X-L (2026). Uncovering and correcting the norm-degree correlation in graph representation learning for link prediction. *Physica A* 131888. https://doi.org/10.1016/j.physa.2026.131888 (title only; content not read)

Liu X, Lai H, Wong DF, Chao LS (2020). Norm-based curriculum learning for neural machine translation. *ACL 2020*. https://doi.org/10.18653/v1/2020.acl-main.41

Liu Y, Zhang H, Gao X, Guo L, Tao Z, He T (2025). Norm augmented graph autoencoders for link prediction. *ICASSP 2025*. arXiv:2502.05868 (boundary: GNN autoencoders)

Lyzinski V, Sussman DL, Tang M, Athreya A, Priebe CE (2014). Perfect clustering for stochastic blockmodel graphs via adjacency spectral embedding. *Electron. J. Stat.* 8:2905–2922. arXiv:1310.0532

Ma Z, Ma Z, Yuan H (2020). Universal latent space model fitting for large networks with edge covariates. *JMLR* 21(4):1–67. arXiv:1705.02372

Martin T, Zhang X, Newman MEJ (2014). Localization and centrality in networks. *Phys. Rev. E* 90:052808. https://doi.org/10.1103/PhysRevE.90.052808

Mikolov T, Sutskever I, Chen K, Corrado G, Dean J (2013). Distributed representations of words and phrases and their compositionality. *NeurIPS 2013*. arXiv:1310.4546

Mimno D, Thompson L (2017). The strange geometry of skip-gram with negative sampling. *EMNLP 2017*. https://doi.org/10.18653/v1/D17-1308

Modell A, Rubin-Delanchy P (2021). Spectral clustering under degree heterogeneity: a case for the random walk Laplacian. arXiv:2105.00987

Moreira G, Marques M, Costeira JP, Hauptmann A (2024). Hyperbolic vs Euclidean embeddings in few-shot learning: two sides of the same coin. arXiv:2309.10013

Mu J, Viswanath P (2018). All-but-the-top: simple and effective postprocessing for word representations. *ICLR 2018*. arXiv:1702.01417

Murray D, Yoon J, Kojaku S, Costas R, Jung W-S, Milojević S, Ahn Y-Y (2023). Unsupervised embedding of trajectories captures the latent structure of scientific migration. *PNAS* 120(52):e2305414120. https://doi.org/10.1073/pnas.2305414120

Nickel M, Kiela D (2017). Poincaré embeddings for learning hierarchical representations. *NeurIPS 2017*. arXiv:1705.08039

Nickel M, Kiela D (2018). Learning continuous hierarchies in the Lorentz model of hyperbolic geometry. *ICML 2018*. arXiv:1806.03417

Oyama M, Yokoi S, Shimodaira H (2023). Norm of word embedding encodes information gain. *EMNLP 2023*. https://doi.org/10.18653/v1/2023.emnlp-main.131

Pagliardini M, Gupta P, Jaggi M (2018). Unsupervised learning of sentence embeddings using compositional n-gram features. *NAACL 2018*. https://doi.org/10.18653/v1/N18-1049

Papadopoulos F, Kitsak M, Serrano MÁ, Boguñá M, Krioukov D (2012). Popularity versus similarity in growing networks. *Nature* 489:537–540. https://doi.org/10.1038/nature11459

Park J, Hao N (2026). Spectral embeddings of degree-α Laplacians in random dot product graphs. arXiv:2608.10845 (preprint)

Perozzi B, Al-Rfou R, Skiena S (2014). DeepWalk: online learning of social representations. *KDD 2014*. https://doi.org/10.1145/2623330.2623732

Priebe CE, Park Y, Vogelstein JT, et al. (2019). On a two-truths phenomenon in spectral graph clustering. *PNAS* 116(13):5995–6000. https://doi.org/10.1073/pnas.1814462116

Qin T, Rohe K (2013). Regularized spectral clustering under the degree-corrected stochastic blockmodel. *NeurIPS 2013*. arXiv:1309.4111

Qiu J, Dong Y, Ma H, Li J, Wang K, Tang J (2018). Network embedding as matrix factorization: unifying DeepWalk, LINE, PTE, and node2vec. *WSDM 2018*. https://doi.org/10.1145/3159652.3159706

Rohe K, Chatterjee S, Yu B (2011). Spectral clustering and the high-dimensional stochastic blockmodel. *Ann. Stat.* 39(4):1878–1915. https://doi.org/10.1214/11-AOS887

Rubin-Delanchy P, Cape J, Tang M, Priebe CE (2022). A statistical interpretation of spectral embedding: the generalised random dot product graph. *JRSSB* 84(4):1446–1473. https://doi.org/10.1111/rssb.12509

Schakel AMJ, Wilson BJ (2015). Measuring word significance using distributed representations of words. arXiv:1508.02297

Schnabel T, Labutov I, Mimno D, Joachims T (2015). Evaluation methods for unsupervised word embeddings. *EMNLP 2015*. https://doi.org/10.18653/v1/D15-1036

Serrano MÁ, Krioukov D, Boguñá M (2008). Self-similarity of complex networks and hidden metric spaces. *Phys. Rev. Lett.* 100:078701. https://doi.org/10.1103/PhysRevLett.100.078701

Seshadhri C, Sharma A, Stolman A, Goel A (2020). The impossibility of low-rank representations for triangle-rich complex networks. *PNAS* 117(11):5631–5637. https://doi.org/10.1073/pnas.1911030117

Sulc A (2026). Event embedding of protein networks: compositional learning of biological function. arXiv:2604.00911

Tang J, Qu M, Wang M, Zhang M, Yan J, Mei Q (2015). LINE: large-scale information network embedding. *WWW 2015*. https://doi.org/10.1145/2736277.2741093

Tang M, Priebe CE (2018). Limit theorems for eigenvectors of the normalized Laplacian for random graphs. *Ann. Stat.* 46(5):2360–2415. https://doi.org/10.1214/17-AOS1623

Tifrea A, Bécigneul G, Ganea O-E (2019). Poincaré GloVe: hyperbolic word embeddings. *ICLR 2019*. arXiv:1810.06546

Turian J, Ratinov L, Bengio Y (2010). Word representations: a simple and general method for semi-supervised learning. *ACL 2010*, pp. 384–394 (ACL Anthology P10-1040).

Wilson BJ, Schakel AMJ (2015). Controlled experiments for word embeddings. arXiv:1510.02675

Yokoi S, Takahashi R, Akama R, Suzuki J, Inui K (2020). Word rotator's distance. *EMNLP 2020*. https://doi.org/10.18653/v1/2020.emnlp-main.236

Yokoi S, Bao H, Kurita H, Shimodaira H (2024). Zipfian whitening. *NeurIPS 2024*. arXiv:2411.00680

Young SJ, Scheinerman ER (2007). Random dot product graph models for social networks. *WAW 2007*, LNCS 4863. https://doi.org/10.1007/978-3-540-77004-6_11

Zhang Y, Tang M (2024). A theoretical analysis of DeepWalk and node2vec for exact recovery of community structures in stochastic blockmodels. *IEEE TPAMI* 46(2):1065–1078. https://doi.org/10.1109/TPAMI.2023.3327631 (DCSBM result in Supp. A.4 of arXiv:2101.07354v2)

Zhang Y-J, Yang K-C, Radicchi F (2021a). Model-free hidden geometry of complex networks. *Phys. Rev. E* 103:012305. arXiv:2011.08103

Zhang Y-J, Yang K-C, Radicchi F (2021b). Systematic comparison of graph embedding methods in practical tasks. *Phys. Rev. E* 104:044315. https://doi.org/10.1103/PhysRevE.104.044315

Zhang Y, Lu Z, Shai O (2018). Improve network embeddings with regularization. *CIKM 2018*, pp. 1643–1646. https://doi.org/10.1145/3269206.3269320

Zhou Y, Bollegala D (2022). On the curious case of ℓ2 norm of sense embeddings. *Findings of EMNLP 2022*. https://doi.org/10.18653/v1/2022.findings-emnlp.190
