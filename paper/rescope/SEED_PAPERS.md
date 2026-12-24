# Seed papers: where network information ends up in embedding vectors (2026-12-23)

Question: where does degree, community and the like go in an embedding: the norm (radius) or the direction?
Each entry gives what the paper says on that question and the **basis** for it. "abstract" means
checked from the abstract or search snippets on 2026-12-23, not from the full text. "memory file"
means read 2026-11-29 (see `~/.claude/.../memory/prior-art-norm-frequency.md`). Nothing here has
been read in full this session. `[bib]` marks entries already in `paper/current/references.bib`.

## A. Spectral embeddings: degree → radius, community → direction (exact, model-based)
The cleanest prior statements of the split. They are the baseline that our SGNS results must be compared against.

1. **Qin & Rohe 2013**, regularized spectral clustering under the DCSBM `[bib qin2013regularized]`.
   Rows are normalized to remove degree, with community left in the angle. Basis: in the bib, and named in CLAUDE.md as prior art; not reread.
2. **Lei & Rinaldo 2015**, Ann. Stat. 43:215, arXiv 1312.2050. For the DCSBM, spherical k-median on
   row-normalized eigenvectors (Thm 4.2): degree is in the row length, community in the direction. Basis: abstract.
3. **Jin 2015**, SCORE `[bib jin2015fast]`. Entrywise ratios of eigenvectors cancel the degree parameter. Basis: from memory.
4. **Rubin-Delanchy, Cape, Tang, Priebe 2022**, JRSSB 84:1446, arXiv 1709.05506 (GRDPG). Spectral embedding
   estimates latent positions consistently; under the SBM the positions take K distinct values. Basis: abstract.
   (CLAUDE.md cites "GRDPG 2022" as prior art for angle = community.)
5. **Sanna Passino, Heard, Rubin-Delanchy 2022**, Technometrics 64:346, arXiv 2011.04558. They cluster in
   *spherical coordinates* of the adjacency spectral embedding under the DCSBM, i.e. they drop the radius and keep the angles. Basis: abstract.
6. **Modell & Rubin-Delanchy 2021**, arXiv 2105.00987. The random-walk Laplacian embedding is
   "completely corrected for degree": DCSBM nodes concentrate at K points, with no spherical projection needed. High-degree nodes
   are embedded more accurately. Basis: abstract. The venue is unconfirmed (one aggregator lists TPAMI). **Closest to our question:**
   whether degree lands in the norm depends on the matrix that is factorized. That is a gauge and normalization statement.

## B. Random-walk / SGNS embeddings of block models (theory)
7. **Qiu et al. 2018**, NetMF `[bib qiu2018network]`, and **Levy & Goldberg 2014** `[bib levy2014neural]`. These give the matrix being factorized.
8. **Zhang & Tang 2024**, IEEE TPAMI, arXiv 2101.07354. Exact community recovery from DeepWalk/node2vec
   embeddings plus k-means on the SBM, via the matrix-factorization view. Sparser graphs need larger windows. Basis: abstract.
9. **Davison, Morgan, Austern 2024** (node2vec community guarantees, DCSBM, weak consistency; arXiv 2310.17712)
   `[bib davison2024community]`, and **Davison & Austern 2023** asymptotics `[bib davison2023asymptotics]`. Basis: snippet for the DCSBM claim.
10. **Barot, Bhamidi, Dhara 2021**, arXiv 2111.05267. node2vec with non-backtracking walks recovers communities in sparser
    SBMs. Whether it covers the DCSBM is unconfirmed. Basis: abstract.
11. **Harker & Bhaskara 2024** `[bib harker2024convergence]`: DeepWalk on 2-block SBMs. Basis: cited in Zhang–Tang's snippet.
12. **Kojaku et al. 2021**, residual2vec `[bib kojaku2021residual2vec]`: degree bias in walk embeddings (the paper's prior-art boundary).
    **Kojaku et al. 2024** `[bib kojaku2024network]`: community detection via neural embeddings.

## C. Network geometry: radius = popularity (degree), angle = similarity (by construction)
The network-science vocabulary for our split, and it fits the PRE audience.
13. **Papadopoulos, Kitsak, Serrano, Boguñá, Krioukov 2012**, Nature 489:537, arXiv 1106.0286 (PSO). The radial coordinate is
    popularity and the angular coordinate is similarity. Basis: abstract.
14. **Krioukov et al. 2010** `[bib krioukov2010hyperbolic]`.
15. **García-Pérez, Allard, Serrano, Boguñá 2019**, NJP, arXiv 1904.10814 (Mercator). It infers hidden degrees (radius) and angles.
    r ≈ R − 2 ln κ is stated in a secondary source, not checked. **Jankowski et al. 2023**, Nat. Commun. (D-Mercator). Jankowski is
    one of the collection's editors. Basis: abstract and snippet.
16. **Nickel & Kiela 2017**, NeurIPS, arXiv 1705.08039 (Poincaré). Points move toward the boundary as tree depth grows; norm as hierarchy
    level is shown in figures, not stated as a claim. Basis: snippet.

## D. Word / LLM embeddings: where frequency goes
17. **Schakel & Wilson 2015**, **Oyama et al. 2023**, **Murray et al. 2023**, **Schnabel et al. 2015** `[bib]`: norm vs frequency. Basis: memory file.
18. **Mimno & Thompson 2017**, EMNLP, D17-1308. SGNS word vectors sit in a narrow cone opposite the context vectors; the effect depends on
    the ratio of negative to positive examples. Basis: abstract. Relevant to the constant direction (the −log k shift in RESCOPE_PLAN).
19. **Mu & Viswanath 2018**, ICLR, arXiv 1702.01417 (all-but-the-top). The top principal directions track unigram frequency, so
    frequency sits in shared *directions*, not only in the norm. Basis: abstract and snippet.
20. **Gong et al. 2018**, NeurIPS, arXiv 1809.06858 (FRAGE). Rare and frequent words occupy different subregions; an adversarial
    discriminator can tell them apart. Basis: abstract.
21. **Arora et al. 2016** `[bib arora2016latent]`: the norm grows with log frequency in their generative model. Basis: from memory, not checked.
22. **Hashimoto, Alvarez-Melis, Jaakkola 2016**, TACL 4:273, arXiv 1509.05808. Embeddings as metric recovery from random walks; the
    preprint covers graphs. Basis: abstract. RESCOPE_PLAN cites it for the decomposition idea.
23. **Allen & Hospedales 2019**, ICML, arXiv 1901.09813. PMI-factorization account of linear analogies. Basis: abstract.
24. **Kobayashi et al. 2023**, ACL Findings, arXiv 2305.18294. In BERT/GPT-2, frequency is carried by the prediction-head *bias*,
    not the vectors. Basis: abstract. Relevant to the AI framing of the collection: frequency can be held by an extra parameter.
25. **Park, Choe, Veitch 2024**, ICML, arXiv 2311.03658 (linear representation hypothesis). Concepts are directions, but only under a
    chosen ("causal") inner product. Basis: abstract. This parallels our "norms are defined only in a gauge".

## E. Limits of low-dimensional dot-product embeddings
26. **Seshadhri et al. 2020**, PNAS (low-rank dot-product embeddings cannot have both sparsity and high clustering) versus
    **Chanpuriya et al. 2020**, NeurIPS (two-vector logistic models give exact low-rank factorizations). Basis: abstract. Relevant to our
    rank-d rung and to center versus context vectors.

## Not found
- No paper found that derives *where degree ends up* (norm vs direction) for SGNS/DeepWalk vectors specifically. One extended
  search turned up none. That is not proof that none exists.
- "Fan 2026" is `fan2026statistical` in `extra.bib` (arXiv 2610.05058); not read.

## Suggested reading order
6 → 5 → 2 (the spectral split, stated exactly) → 8, 9 (does it carry over to SGNS?) → 13, 15 (network-geometry language)
→ 18, 19, 24, 25 (the AI side: frequency in norm, directions, bias, or inner product).

## Read in full on 2026-12-23 and drafted into `main.tex`
Modell & Rubin-Delanchy (6), Sanna Passino et al. (5), Mimno & Thompson (18), Mu & Viswanath (19), and Papadopoulos et al. (13),
the last only the coordinate definitions. For Zhang & Tang (8), only the DCSBM passages were read: Remark 4 extends recovery to the DCSBM
for "sufficiently homogeneous" θ_i, which is left as a TODO in the draft. Lei & Rinaldo (2) was cited through the abstract and through
Sanna Passino's description of it.
