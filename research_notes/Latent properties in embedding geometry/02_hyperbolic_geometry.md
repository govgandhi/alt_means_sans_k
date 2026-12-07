# Lineage 02 — Network geometry from statistical physics: hidden metric spaces, hyperbolic embeddings (and the ML hyperbolic line)

Prepared 2026-11-14 (UTC dates in the log). Owner of this lineage: researcher 2 of 4.
Core question asked of every paper: **where does a latent node property (degree / popularity / expected degree κ; similarity / community / angle; hierarchy) end up in the embedding geometry (radius/norm, angle/direction, or nowhere), and is that placement imposed by construction (generative model, coordinate definition, regulariser, gauge choice) or does it emerge from inference/learning?**

Conventions used below.
- **Read depth**: FULL = full text read for the cited statement (section/equation numbers given); PARTIAL = relevant sections located by keyword-in-context reading of the full text, rest skimmed; ABSTRACT-ONLY = only abstract/metadata seen; SECONDARY = statement taken from another paper that I read, not from the paper itself.
- **Claim type**: CONSTRUCTION (true by definition of a model/coordinate map/regulariser), THEOREM (proved), DERIVATION (analytic but approximate/heuristic), EMPIRICAL, CONJECTURE/HEURISTIC.
- All quotations are < 15 words. Everything else is paraphrase.

---

## A. Search log (Methods)

### A.1 Tools and an important access problem
- **OpenAlex** (`api.openalex.org`) was the planned primary forward-citation tool. On 2026-11-14 at ~23:10 UTC the shared, key-less daily budget for this network IP was exhausted (HTTP 429, "Insufficient budget … resets at midnight UTC"; shared with three parallel researchers). Singleton look-ups (`/works/{id}` and `/works/doi:{doi}`) kept working; list/filter queries did not until the reset. I did **not** create an OpenAlex API key (that would be creating an access key, which needs the user's explicit permission). Consequences: (i) forward citations of the DOI-bearing physics seeds were pulled from **OpenCitations Index v2** (`api.opencitations.net/index/v2/citations/doi:…`) with titles from **Crossref** (`api.crossref.org/works?filter=doi:…`); (ii) OpenAlex list queries were run after the midnight-UTC reset (log in A.3); (iii) OpenAlex abstracts were fetched by singleton look-up.
- **arXiv API** (`export.arxiv.org/api/query`) for id verification and keyword sweeps; arXiv PDFs for full text.
- **Web search** (Claude WebSearch, US index) for targeted questions; WebFetch for a few landing pages.
- Semantic Scholar was not used (known HTTP 429 at the time).
- All downloads: one directory per item under `/private/tmp/claude-502/-Users-fjb5wj--claude-spares-spare-kfiD7W/48f38424-b2f2-4926-b6b7-e83dc3ae4bf2/scratchpad/litreview/downloads/hyperbolic/<n>/` (index file `index.txt` in that folder); text extracted with `pdftotext`; parsing scripts in `.../scratchpad/litreview/scripts_hyp/` run with `python3 -I`.

### A.2 Seed resolution (2026-11-14)
| Seed | DOI | arXiv | OpenAlex | Verified as described? |
|---|---|---|---|---|
| Serrano, Krioukov, Boguñá, "Self-similarity of complex networks and hidden metric spaces", PRL 100, 078701 (2008) | 10.1103/PhysRevLett.100.078701 | 0710.2092 | W2148604310 | Yes |
| Krioukov, Papadopoulos, Kitsak, Vahdat, Boguñá, "Hyperbolic geometry of complex networks", PRE 82, 036106 (2010) | 10.1103/PhysRevE.82.036106 | 1006.5169 | W1971215074 | Yes |
| Papadopoulos, Kitsak, Serrano, Boguñá, Krioukov, "Popularity versus similarity in growing networks", Nature 489, 537 (2012) | 10.1038/nature11459 | 1106.0286 | W2167597870 | Yes |
| Boguñá, Papadopoulos, Krioukov, "Sustaining the Internet with hyperbolic mapping", Nat. Commun. 1, 62 (2010) | 10.1038/ncomms1063 | 1009.0267 | W1980940295 | Yes |
| Nickel & Kiela, "Poincaré embeddings for learning hierarchical representations", NeurIPS 30 (2017), pp. 6338–6347 | (none; arXiv DOI 10.48550/arXiv.1705.08039) | 1705.08039 | W2618798060 | Yes (page range from the Lorentz paper's reference list) |
| Boguñá, Bonamassa, De Domenico, Havlin, Krioukov, Serrano, "Network geometry", Nat. Rev. Phys. 3, 114–135 (2021) | 10.1038/s42254-020-00264-4 | 2001.03241 | W3000175145 | Yes |

**Misdescriptions in the brief** (flagged, not fatal):
1. "Almagro et al. 2022 Nat. Phys." — the paper *Detecting the ultra low dimensionality of real networks* is **Nat. Commun. 13, 6096 (2022)**, DOI 10.1038/s41467-022-33685-z (arXiv:2110.14507; metadata spells the first author "Almagro-Blanco").
2. "renormalization/geometric branching growth (García-Pérez 2018 Nat. Phys.)" — García-Pérez, Boguñá & Serrano, Nat. Phys. 14, 583 (2018) (10.1038/s41567-018-0072-5) is *geometric renormalization*; *geometric branching growth* is a separate paper, Zheng, García-Pérez, Boguñá & Serrano, PNAS 118, e2018994118 (2021), 10.1073/pnas.2018994118 (not read).
3. Metadata conflicts found while resolving candidates: the Physica Scripta comparison paper (10.1088/1402-4896/ae0ebe) is listed by OpenAlex with authors Zhou, Dong, Zhao, Chen, Ioannou, but by the Cyprus Univ. of Technology group page as Zhou, Dong, Papadopoulos; the BIGUE paper's first author is "Simon Lizotte" in OpenAlex and "Ariane Lizotte" on arXiv. I cite both as "Zhou et al." and "Lizotte et al." and mark the author lists UNVERIFIED.

### A.3 Query log
Forward citations (OpenCitations Index v2 + Crossref titles), 2026-11-14 ~23:15 UTC:
| Seed | OC citing records | with DOI | titles resolved |
|---|---|---|---|
| S1 2008 | 277 | 251 | 248 |
| Krioukov 2010 | 891 | 796 | 796 (some "?") |
| PSO 2012 | 551 | 500 | 500 |
| Boguñá 2010 | 367 | 343 | 343 |
| Network geometry 2021 | 220 | 190 | 190 |
Union: 1,402 unique DOIs. Title keyword screen (regex `embed|mapping|map |inferen|radial|angular|popularit|node2vec|deepwalk|random walk|skip-gram|euclidean|latent|coordinat|hierarch|community|communities|representation|learning|poincar|norm|hyperbolic|geometr`) → 660 hits; a second title screen for the core question (radius/angle/degree/embedding/Euclidean/node2vec, excluding quantum/lattice/routing/percolation/epidemic) → ~260 titles read by me; **38 screened in** for abstract or full-text reading. OpenCitations under-covers arXiv-only works, so the Poincaré-embeddings seed was covered by OpenAlex after the reset (below).

OpenAlex forward and keyword queries: see A.3b.

arXiv API sweeps (2026-11-14 ~23:25 UTC; raw totals): `abs:hyperbolic AND abs:embedding AND abs:norm AND abs:degree` (3, all off-topic maths); `abs:hyperbolic AND abs:"popularity bias"` (1: Yusupov et al. 2025, arXiv:2508.11978, not read); `abs:hyperbolic AND abs:"distance to the origin" AND abs:node` (1: Sulyok, Balogh, Palla 2026, arXiv:2602.16417, not read); `abs:"hyperbolic" AND abs:"node2vec" AND abs:"radial"` (0); `abs:"skip-gram" AND abs:"hyperbolic" AND abs:"random walk"` (1: Tag2Vec, off-core); `abs:"Poincare" AND abs:"norm" AND abs:"frequency"` (0). Title look-ups for ~30 specific papers (ids in the cards).

Web searches (2026-11-14): (1) "node2vec embedding norm correlates with hyperbolic radial coordinate degree comparison Mercator" (extended) → no direct study; pointed to Zhang–Yang–Radicchi 2021 and Osat et al. 2023. (2) "hyperbolic recommender embeddings popular items near origin norm popularity long-tail HRCF" → HRCF, a fashion-recsys preprint (arXiv:2409.02599, reported norm–purchases correlation −0.360 per snippet; NOT read, UNVERIFIED). (3) "Poincaré embeddings norm not monotonic in node degree…" (extended) → nothing direct. (4) "Jankowski hyperbolic geometry embeddings large language models…" → nothing by Jankowski; found Jankowski–Kitsak–Celińska-Kopczyńska 2026 later via a different hit. (5) "Comparison of hyperbolic embedding methods for Autonomous Systems…" → Zhou et al. 2025 + ICLR 2026 comparison. (6) "Hyperbolic vs Euclidean embeddings in few-shot learning…" → Moreira et al. 2024. (7) "hyperbolic embeddings norm reflects word frequency rather than hierarchy confound…" (extended) → Dhingra 2018, Tifrea 2019, Saxena et al. 2022 (arXiv:2205.01907; ρ = 0.747 inverse frequency vs norm per snippet, NOT read), He et al. 2024 (arXiv:2401.11374, NOT read). (8) "Li Wu Evans Social centralization and semantic collapse…" → arXiv:2001.09493 (read, PARTIAL).

Backward search: reference lists of S1 2008, Krioukov 2010, Poincaré 2017, Lorentz 2018, the 2021 review were read for foundations (hidden-variable formalism, fitness models, Kleinberg/Sarkar tree embeddings, Chamberlain et al. 2017).

### A.3b OpenAlex log (post-reset, 2026-11-15 ~01:35 UTC)
Key-less OpenAlex refuses cursor paging (HTTP 401 "API key required for cursor paging"), so I used `page=1..2`, `per-page=200`, sorted by `cited_by_count:desc` for unsearched pulls (relevance order for `search=` pulls). Raw counts (count = OpenAlex total; fetched = rows screened):

| tag | filter | search | count | fetched |
|---|---|---|---|---|
| PE_top | cites:W2618798060 (Poincaré 2017, arXiv record) | — | 776 | 400 |
| PE_recent | same, publication_year>2021 | — | 296 | 200 |
| PE_degree / PE_norm / PE_freq / PE_popul / PE_n2v / PE_skip | same | degree / norm / frequency / popularity / node2vec / skip-gram | 263 / 258 / 162 / 78 / 82 / 100 | 200 / 200 / 162 / 78 / 82 / 100 |
| K10_n2v / K10_eucl / K10_word / K10_norm | cites:W1971215074 (Krioukov 2010) | node2vec / Euclidean embedding / word embedding / norm | 57 / 508 / 187 / 221 | 57 / 200 / 187 / 200 |
| K10_recent | cites:W1971215074, year>2021 | — | 520 | 400 |
| LOR_all | cites:W2804622816 (Lorentz 2018) | — | 239 | 200 |
| TIF_all | cites:W2895817984 (Poincaré GloVe) | — | 246 | 200 |
| DHI_all | cites:W2806803072 (Dhingra 2018) | — | 164 | 164 |
| MERC_all / DMERC_all | cites:W2940913597 / W4388856670 | — | 98 / 29 | 98 / 29 |
| FAQ_all | cites:W2888988444 (Faqeeh 2018) | — | 50 | 50 |
| ZMF_all / ZSC_all | cites:W3100486001 / W3173447344 (Zhang–Yang–Radicchi 2021a/b) | — | 5 / 27 | 5 / 27 |
| CHAM_all | cites:W2617943363 (Chamberlain 2017) | — | 71 | 71 |
| COAL_all | cites:W3099667794 (coalescent 2017) | — | 183 | 183 |
| S_q1 | — | hyperbolic embedding radial coordinate degree node2vec | 26 | 26 |
| S_q2 | — | Poincaré embedding norm node degree | 4,221 | 200 |
| S_q3 | — | hyperbolic word embeddings norm frequency | 3,911 | 200 |
| S_q4 | — | hyperbolic embedding popularity bias norm recommendation | 878 | 200 |
| S_q5 | — | angular coordinates degree bias hyperbolic network embedding | 1,544 | 200 |
| S_q6 | — | embedding norm hierarchy generality critique hyperbolic | 278 | 200 |
| S_q7 | — | Euclidean embedding distance from center degree network | 62,718 | 200 |
| S_q8 | — | latent space model degree heterogeneity sociality effects positions | 41,469 | 200 |

Screening: 2,748 unique works. Automated abstract screen (a radius/norm/origin term AND a degree/frequency/popularity/centrality term, OR a random-walk/skip-gram term with a hyperbolic term) → 44 hits; title screen of the 1,566 citing works (non-keyword pulls) for popularity/degree/radius/norm/frequency/centrality/origin/versus/node2vec/skip-gram/"not necessary"/"understanding"… → 55 titles. Read by me: all 99; **screened in: 9 new** (HypLoRA 2025; Byrman et al. 2026; Wang et al. 2021 "Hyperbolic geometry is not necessary"; Zhang et al. KDD 2025 dimensional collapse; Sulyok–Balogh–Palla 2026; Iwamoto et al. 2021 Polar Embedding; Wu–Li–Evans 2018; Snomed2Vec 2019 (title only, not pursued); Hyperbolic multiplex embedding with random walks 2019 (title only, not pursued)). Abstract-level screens rarely surface norm–degree statements because such analyses are usually in figures/appendices; this is a known blind spot of this method (see E).

Totals across all sources: ~4,150 unique records seen; ~360 titles read; ~80 abstracts read; **about 45 card entries** in section C (C1–C27, M1–M19; several entries bundle closely related papers); full or partial text read for ~30 of them.

---
## B. Genealogy (seed → descendants; year; what it added). ⑂ = fork, ✗ = contradiction/qualification, ⚠ = later paper misstates an earlier one

```
FOUNDATIONS (backward search)
  Hidden-variable / fitness random graphs: Caldarelli et al. 2002 PRL 89, 258702; Boguñá & Pastor-Satorras 2003 PRE 68, 036112
      → each node carries a scalar "fitness"/expected degree κ that sets its degree; no geometry yet.
  Serrano, Boguñá & Díaz-Guilera 2005 PRL 94, 038701 → distance scale d_c ∝ (κκ')^{1/D} (the S1 coupling).  [not read]
  Kleinberg 2007 (greedy routing in H2); Sarkar 2011 (low-distortion tree embeddings in H2) → tree depth ↔ radius by construction. [not read; via Sala 2018]

PHYSICS LINE (degree placed by construction; angle inferred)
S1  Serrano–Krioukov–Boguñá 2008 PRL ─ S1 model: κ (=expected degree) is a SEPARATE hidden variable; θ uniform, independent of κ.
 └─ Krioukov et al. 2010 PRE ─ H2 model; k̄(r) ∝ e^{-ζr/2}; S1≡H2 by the change of variables κ = κ0 e^{ζ(R−r)/2}:
     │                         RADIUS := log-degree (definition). Heuristic: hierarchies → hyperbolicity (Sec. III).
     ├─ Boguñá–Papadopoulos–Krioukov 2010 NatCommun ─ first ML map (Internet): MLE stationarity ⇒ κ*_l = k_l − γ/β,
     │      angle by MLE; angles cluster by country (EMPIRICAL). Radius "a function of the AS degree".
     ├─ Gugelmann–Panagiotou–Peter 2012 ICALP ─ THEOREMS for random hyperbolic graphs: degree of a vertex at radius r ∝ n e^{-r/2};
     │      power-law exponent 2α+1. (math sub-lineage: Fountoulakis, Bode, Müller, Kiwi, Friedrich … not carded)
     ├─ Papadopoulos et al. 2012 Nature ─ PSO growth: radius := ln(birth time); popularity × similarity ⇒ effective PA.
     │   │  Inference: radius from observed degree, angle by MCMC-MLE.
     │   ├─ HyperMap 2015 ToN / HyperMap-CN 2015 PRE ─ "replay" growth: nodes sorted by degree, r_i = (2/ζ) ln i (CONSTRUCTION)
     │   │     └─ Kleineberg et al. 2016 NatPhys ─ per-layer HyperMap; radial (≈degree) and angular correlations across layers.
     │   ├─ Zuev et al. 2015 SciRep (GPA) ⑂ ─ non-uniform angular density ⇒ soft communities (by construction).
     │   │     └─ Muscoloni & Cannistraci 2018 NJP (nPSO) ─ communities as angular mixtures (by construction).
     │   ├─ Alanis-Lobato et al. 2016 SciRep (LaBNE) ⑂ "ML for angle" ─ Laplacian eigenmaps → angle; radius from degree rank.
     │   ├─ Muscoloni et al. 2017 NatCommun (coalescent) ─ Euclidean manifold learning shows "angular coalescence" (EMPIRICAL);
     │   │     degree-based RA pre-weighting; radius from degree rank. → Kovács & Palla 2021 (optimised), 2023 (Euclid→hyperbolic).
     │   ├─ Faqeeh–Osat–Radicchi 2018 PRL ─ angle ≈ community (EMPIRICAL); states radius needs no learning (= degree).
     │   └─ Kovács & Palla 2021 SciRep ─ PSO/E-PSO graphs contain strong communities never designed in (EMPIRICAL on models).
     ├─ García-Pérez–Boguñá–Serrano 2018 NatPhys ─ geometric renormalisation; supernode κ' = (Σκ^β)^{1/β}; self-similarity.
     │     └─ ✗ Aliakbarisani–Boguñá–Serrano 2025 PRL ─ "clustering does not always imply latent geometry" (qualifies
     │          Krioukov 2016 PRL "Clustering implies geometry"): self-similarity also required.
     ├─ García-Pérez et al. 2019 NJP (Mercator) ─ LE with κ-dependent weights for angle, κ fitted so E[k_i]=k_i (radius),
     │   │                                       then MLE. States ML methods "only" give angles.
     │   ├─ Almagro et al. 2022 NatCommun ─ S^D model; dimension from chordless cycles; κ still = expected degree.
     │   ├─ Jankowski et al. 2023 NatCommun (D-Mercator) ─ same split in D dims. → Jankowski et al. 2024 (features), 2025/26 (bipartite)
     │   ├─ Papaefthymiou et al. 2024 PRL ─ time series of (r_i(t), θ_i(t)); anti-persistent trajectories.
     │   └─ Lizotte–Young–Allard 2025 CommunPhys (BIGUE) ─ Bayesian posterior; community structure ⇒ multimodal angles.
     ├─ Zhang–Yang–Radicchi 2021a PRE ⑂ "model-free" ─ classical MDS: distance-from-centre ↔ closeness (bound, App. C);
     │      contrasts with hyperbolic radius "by definition" a function of degree.
     │   └─ Zhang–Yang–Radicchi 2021b PRE (+SM) ─ node-level |Spearman|: HyperMap/Mercator/HyperLink radius vs degree 0.95–1.00;
     │          node2vec distance-from-centroid vs degree 0.24 ("no obvious relation").   ← only node-level node2vec↔radius datum found
     │       └─ Osat et al. 2023 PRR (embedding-aided dismantling, Mercator vs node2vec, task level only)
     └─ Boguñá et al. 2021 NatRevPhys (review) ─ max-entropy (Fermi-Dirac) ensembles; κ = expected degree; κ ↦ y = κ²;
            mentions ML hyperbolic work, no SGNS/node2vec.

ML LINE (radius LEARNED from a distance/ranking loss — but see ✗ on identifiability)
  Chamberlain–Clough–Deisenroth 2017 (hyperbolic DeepWalk; inner product in tangent space at origin) — no radius analysis.
      ⚠ Li–Wu–Evans 2020 Poetics attribute to it a betweenness-vs-degree radius finding that is not in its arXiv text.
  Nickel & Kiela 2017 NeurIPS ─ Poincaré embeddings; claim "hierarchy through norm"; Fermi-Dirac link model borrowed from H2;
   │                           qualitative only (2D mammals figure); is-a score uses norms by hand.
   ├─ Nickel & Kiela 2018 ICML (Lorentz) ─ generality := norm, justified by "general concepts are similar to more concepts";
   │      Enron: ρ(norm, rank) 0.589 vs degree 0.463 / eigenvector 0.555 (single run).
   ├─ Ganea et al. 2018 ICML (entailment cones) ─ THEOREM: optimal cone aperture shrinks with norm (generality near origin by design).
   ├─ Sala et al. 2018 ICML ─ combinatorial (Sarkar) construction: depth ↔ radius by construction; degree costs angular precision.
   ├─ Dhingra et al. 2018 (TextGraphs) ─ co-occurrence graph: ρ(1/frequency, norm) = 0.77 (monotone summary).
   ├─ Leimeister & Wilson 2018 ─ hyperbolic skip-gram (tied layers) — no norm–frequency analysis.
   ├─ ✗ Tifrea–Bécigneul–Ganea 2019 ICLR (Poincaré GloVe) ─ distance-only losses are isometry-invariant ⇒ the norm is not
   │      intrinsic; they FIX the origin post hoc using frequency (top-5k frequent = "generic"). Gauge argument.
   ├─ Chami et al. 2019 (HGCN) ─ depth visually preserved (Fig. 3).  → HGCF 2021, HRCF 2022 (origin-aware regulariser
   │      pushes embeddings outward: radius imposed by REGULARISER).
   ├─ Klimovskaia et al. 2020 (Poincaré maps) ─ radius ↔ closeness (0.73 per Zhang 2021b SM).
   ├─ Khrulkov et al. 2020 CVPR ─ distance to origin read as uncertainty (generic/ambiguous near origin).
   ├─ ✗ Moreira et al. 2024 WACV ─ high-dim hyperbolic embeddings saturate at the boundary; norm carries no information;
   │      fixed-radius Euclidean matches.
   ├─ ✗ Byrman et al. 2026 (arXiv) ─ hyperbolic VLMs: exp map ≈ identity; Euclidean models under the same losses recover
   │      the same radial (generality) distributions ⇒ radius ordering comes from the loss, not curvature. [abstract-only]
   └─ Assylbekov & Jangeldin 2020 ─ SGNS ↔ squashed-SPMI random graph ↔ "complex network" ↔ hyperbolic (by analogy only);
          ⚠ overstates Krioukov 2010 as "any complex network has hyperbolic geometry".

CROSS-LINKS
  Zhou et al. 2025 PhysScr ─ Poincaré/Lorentz vs D-Mercator on AS Internet: ML embeddings agree with each other (esp. high-degree
     nodes) but D-Mercator's distance structure differs. [abstract-only]
  Celińska-Kopczyńska & Kopczyński ICLR 2026; Jankowski–Kitsak–Celińska-Kopczyńska 2026 arXiv ─ cross-community benchmarks. [abstract-only]
  Kovács & Palla 2023 CommunPhys ─ Euclidean inner-product embeddings put popularity in LARGE norm; hyperbolic distance models in SMALL radius.
```

---
## C. Paper cards

### C.1 Physics line: hidden metric spaces, S1/H2, PSO, inference

**C1. Serrano, Krioukov & Boguñá (2008).** Self-similarity of complex networks and hidden metric spaces. PRL 100, 078701. DOI 10.1103/PhysRevLett.100.078701; arXiv:0710.2092; OpenAlex W2148604310.
- Model: hidden-variable graph on a homogeneous D-dim metric space; each node has a position and a second hidden variable κ. Eq. (1): characteristic distance d_c(κ,κ') ∝ (κκ')^{1/D}, chosen so that the mean degree of nodes with hidden variable κ equals κ. S1 version: θ uniform on the circle, independent of κ; Eq. (3) connection probability r = [1 + d(θ,θ')/(μκκ')]^{-α}.
- Claim type: CONSTRUCTION (+ derivation of self-similarity under degree thresholding, Eqs. 5–6).
- Geometric statement: degree is carried by κ, a non-geometric coordinate; similarity is the position on S1. There is no radius yet; the two latent properties are put in *separate* variables by design, and independence of θ and κ is assumed.
- Evidence: analytic + comparison to real networks (renormalisation). Read depth: FULL (model sections).
- Critique: independence of κ and θ is an assumption, not a finding; every later inference method inherits it as a prior.

**C2. Krioukov, Papadopoulos, Kitsak, Vahdat & Boguñá (2010).** Hyperbolic geometry of complex networks. PRE 82, 036106. DOI 10.1103/PhysRevE.82.036106; arXiv:1006.5169; W1971215074.
- Model: H2 model — nodes in a hyperbolic disk of radius R with quasi-uniform radial density (α), connected by distance (step or Fermi–Dirac).
- Results: Sec. IV, Eq. (27): mean degree at radius r, k̄(r) ∝ e^{ζ(R−r)/2} ~ e^{−ζr/2} (DERIVATION, approximate, α/ζ > 1/2); Eq. (29): γ = 2α/ζ + 1. Sec. V, Eq. (37): S1 ≡ H2 under the change of variables κ = κ0 e^{ζ(R−r)/2}, i.e. r = R − (2/ζ) ln(κ/κ0); Eqs. (38)–(40) check that the connection probabilities agree. Sec. III: "high-level observations" that approximately tree-like taxonomies of node attributes imply negative curvature (Fig. 2: disks in R² ↔ points in H³, disk radius ↔ height).
- Claim type: CONSTRUCTION (H2), DERIVATION (degree vs radius; equivalence), HEURISTIC (Sec. III hierarchy argument).
- Geometric statement: **radius = log expected degree by definition of the coordinate map**; angle = similarity. The "hierarchy" reading of radius rests on the heuristic of Sec. III, not on a derivation.
- Read depth: FULL for Secs. III–V.
- Critique: the S1↔H2 equivalence shows hyperbolic geometry is a *re-coordinatisation* of a degree-heterogeneous S1 model; it does not show that any learning process would place degree in the radius.

**C3. Boguñá, Papadopoulos & Krioukov (2010).** Sustaining the Internet with hyperbolic mapping. Nat. Commun. 1, 62. DOI 10.1038/ncomms1063; arXiv:1009.0267; W1980940295.
- Method: maximum-likelihood fit of the S1 model to the AS Internet, then map to H2 by Eq. (B5) r = R − 2 ln(κ/κ0).
- Key derivation (App. B): log-likelihood Eq. (B13); stationarity in κ_l, Eq. (B14), gives (expected degree of l) = (observed degree of l) − γ/β, i.e. Eq. (B15) κ*_l = k_l − γ/β (B16 adds a floor). Angles then maximise the partial likelihood (B17) by Metropolis–Hastings-type kernels.
- Empirical: ASs of the same country concentrate in narrow angular ranges (Fig. 5; US/EU/UK exceptions); greedy routing success 97%. The text says the radial coordinate is "a function of the AS degree".
- Claim type: DERIVATION (MLE condition) + EMPIRICAL.
- Geometric statement: radius ← degree via a **degree-matching moment condition of the likelihood** (κ is a free per-node propensity, and the sufficient statistic for it is the node's degree); angle ← geography/community (emergent from the likelihood fit).
- Read depth: FULL (main text, App. B).
- Critique: this is the cleanest statement of *why* radius equals degree in this lineage: any model with a free multiplicative node propensity has a degree-matching MLE for it. It is a property of the model family, not of hyperbolic geometry.

**C4. Papadopoulos, Kitsak, Serrano, Boguñá & Krioukov (2012).** Popularity versus similarity in growing networks. Nature 489, 537. DOI 10.1038/nature11459; arXiv:1106.0286; W2167597870.
- Model (PSO): node t is born at a uniform random angle and connects to the m existing nodes minimising s·θ_st; with r_t = ln t this means connecting to the m hyperbolically closest nodes (x_st ≈ ln(s t θ_st/2)). Popularity fading r_s(t) = β r_s + (1 − β) r_t gives γ = 1 + 1/β; effective linear preferential attachment emerges (Fig. 2a).
- Inference (Methods Summary): radii obtained by substituting observed degrees into k_i ∼ e^{r_t − r_i}; angles by MCMC maximum likelihood with Fermi–Dirac p(x) = 1/[1 + e^{(x−R)/T}].
- Claim type: CONSTRUCTION (radius = birth time), DERIVATION (γ), EMPIRICAL (link-probability fits for Internet, E. coli metabolism, PGP).
- Geometric statement: radius ↔ seniority/popularity (by construction); angle ↔ similarity. In real-data maps radius is *set from degree*, angle is fitted.
- Read depth: FULL (main text, Methods summary; SI sections located by search).
- Critique: "popularity" here is operationally degree; seniority is never measured independently in the real-network fits (the SI sorts metabolites by degree as a proxy for age).

**C5. Gugelmann, Panagiotou & Peter (2012).** Random hyperbolic graphs: degree sequence and clustering. ICALP 2012, LNCS 7392. DOI 10.1007/978-3-642-31585-5_51; arXiv:1205.1470.
- THEOREMS: Thm 2.2 (degree distribution, power law with exponent 2α+1), Thm 2.1 (clustering Θ(1) w.h.p.), Thm 2.4 (max degree n^{1/(2α)+o(1)}); Lemma 3.2, Eq. (3.10): the measure of the disk B_r(R) ∩ B_0(R) is (2α e^{−r/2})/(π(α − 1/2))·(1 ± o(1)), i.e. expected degree of a vertex at radius r ∝ n e^{−r/2}.
- Geometric statement: in the generative RHG, radius *determines* expected degree, rigorously. Read depth: PARTIAL (theorem statements, Lemmas 3.1–3.3).
- Critique: forward direction only (model → degree); says nothing about inference or learning.

**C6. Papadopoulos, Psomas & Krioukov (2015) HyperMap** (IEEE/ACM Trans. Netw., 2015 per OpenAlex; DOI 10.1109/TNET.2013.2294052; NOT READ) and **Papadopoulos, Aldecoa & Krioukov (2015) HyperMap-CN**, PRE 92, 022807; DOI 10.1103/PhysRevE.92.022807; arXiv:1502.05578.
- Method (HyperMap-CN Fig. 1, steps 1–5): sort nodes by decreasing degree; node i is "born" with r_i = (2/ζ) ln i, existing radii fade; angle of each new node maximises a local likelihood (Eq. 5), CN variant uses common neighbours.
- Claim type: CONSTRUCTION for radius (degree rank), inference for angle. Read depth: PARTIAL.
- Critique: radius is a deterministic function of degree rank; ties broken arbitrarily.

**C7. Zuev, Boguñá, Bianconi & Krioukov (2015).** Emergence of soft communities from geometric preferential attachment. Sci. Rep. 5, 9421. DOI 10.1038/srep09421; arXiv:1501.06835; W2010964883.
- Model (GPA): new nodes choose their angle preferentially where existing nodes are dense (attractiveness = number of nodes within hyperbolic disk D_φ(r_t)); initial attractiveness Λ tunes angular heterogeneity; r_t = 2 ln t by construction.
- Claim type: CONSTRUCTION. Statement: communities live in the angular density; radius = age. Read depth: PARTIAL.
- Critique: whether hubs preferentially sit in dense angular regions (degree–angle coupling) is not analysed.

**C8. Alanis-Lobato, Mier & Andrade-Navarro (2016) LaBNE.** Efficient embedding of complex networks to hyperbolic space via their Laplacian. Sci. Rep. 6, 30108. DOI 10.1038/srep30108; W2500138264.
- Method (Table 1): 2 non-trivial generalised Laplacian eigenvectors → θ = arctan(y2/y1); sort nodes by degree; r(i) = 2β ln i + 2(1 − β) ln N.
- Claim type: CONSTRUCTION (radius) + spectral inference (angle). Read depth: PARTIAL.
- Statement: Euclidean spectral embedding supplies only the angle; its radius is discarded and replaced by the degree formula.

**C9. Muscoloni, Thomas, Ciucci, Bianconi & Cannistraci (2017).** Machine learning meets complex networks via coalescent embedding in the hyperbolic space. Nat. Commun. 8, 1615. DOI 10.1038/s41467-017-01825-5; W3099667794.
- Method (Fig. 2): pre-weight edges with degree-aware rules (RA1 = (d_i + d_j + d_i d_j)/(1 + CN_ij); RA2 with external degrees; EBC); Euclidean nonlinear dimension reduction (ISOMAP, ncISO, LE, MCE, ncMCE); angular adjustment (circular or equidistant); radius from degree rank r_i = (2/ζ)(β ln i + (1 − β) ln N) (Eq. 4).
- EMPIRICAL finding: "angular coalescence" — Euclidean manifold learning on PSO graphs arranges nodes in a circular/linear pattern ordered like the true angles; centring puts the origin near the disk centre.
- Claim type: EMPIRICAL (coalescence) + CONSTRUCTION (radius). Read depth: PARTIAL.
- Critique: the RA weights use degree explicitly to separate hubs — i.e. the method *corrects* for degree leaking into the Euclidean layout rather than measuring it. The Euclidean radius that the dimension reduction produces is never compared with degree.

**C10. Kleineberg, Boguñá, Serrano & Papadopoulos (2016).** Hidden geometric correlations in real multiplex networks. Nat. Phys. 12, 1076. DOI 10.1038/nphys3812; arXiv:1601.04071; W2293165031.
- Method: each layer mapped independently with HyperMap; "radial popularity coordinate … depends on its observed degree" (Sec. on real multiplexes). EMPIRICAL: radial and angular coordinates correlated across layers; angular correlations → multiplex soft communities.
- Read depth: PARTIAL. Critique: radial correlations are inter-layer degree correlations re-expressed.

**C11. Faqeeh, Osat & Radicchi (2018).** Characterizing the analogy between hyperbolic embedding and community structure of complex networks. PRL 121, 098301. DOI 10.1103/PhysRevLett.121.098301; arXiv:1808.09862; W2888988444.
- EMPIRICAL: networks used for hyperbolic embedding are highly modular; nodes in the same community have coherent angles (order parameter ξ_g e^{iφ_g}, Eq. 1). They state the radius "doesn't require to be truly learned" because it is fixed by degree, so the comparison reduces to angle vs community label; the DC-SBM is the analogue ((k_i, σ_i) ↔ (r_i, θ_i)).
- Read depth: FULL (main text). Critique: direct, author-acknowledged statement that the radial half of the split is a construction.

**C12. García-Pérez, Boguñá & Serrano (2018).** Multiscale unfolding of real networks by geometric renormalization. Nat. Phys. 14, 583. DOI 10.1038/s41567-018-0072-5; arXiv:1706.00394; W2620912207.
- Method/derivation: coarse-grain consecutive angular blocks into supernodes; Eq. (3) κ_i^{(l+1)} = (Σ_j (κ_j^{(l)})^β)^{1/β}; App. A, Eq. (A3) r_i = R_{H²} − 2 ln(κ_i/κ0). S1 model is renormalisable (App. C, analytic); real networks are self-similar under the flow (EMPIRICAL).
- Read depth: PARTIAL. Statement: radius (degree) transforms by a fixed rule under coarse-graining; angular order is preserved by construction.

**C13. García-Pérez, Allard, Serrano & Boguñá (2019) Mercator.** New J. Phys. (2019). DOI 10.1088/1367-2630/ab57d2; arXiv:1904.10814; W2940913597.
- Method (Sec. III A, steps 1–13; App. A): (2) adjust κ_i so that each node's expected S1 degree equals its observed degree (initial guess κ_i = k_i); (4)–(6) Laplacian Eigenmaps with **model-corrected weights** ω_ij = a_ij e^{−d_ij²/t}, d_ij = 2 sin(⟨Δθ_ij⟩/2) where ⟨Δθ_ij⟩ is the expected angular separation of connected nodes *given κ_i, κ_j*; (8) gaps from the model; refined mode = MLE over angles (Eq. 14); final re-adjustment of κ so k̄(κ_i) = k_i (Eq. A20). Radius: Eq. (2) r_i = R̂ − 2 ln(κ_i/κ0).
- Statement in the introduction: ML methods only infer angular coordinates; radii must come from a geometric model.
- Claim type: METHOD; radius = CONSTRUCTION (degree matching); angle = inference with explicit degree correction. Read depth: FULL (methods).
- Critique: the degree correction in the LE weights is an explicit admission that raw spectral angles are degree-biased; its size is not quantified.

**C14. Almagro (Almagro-Blanco in metadata), Boguñá & Serrano (2022).** Detecting the ultra low dimensionality of real networks. **Nat. Commun.** 13, 6096 (brief said Nat. Phys.). DOI 10.1038/s41467-022-33685-z; arXiv:2110.14507.
- Model: S^D; Eq. (1) p_ij = 1/(1 + χ_ij^β), χ_ij = RΔθ_ij/(μκ_iκ_j)^{1/D}; κ = expected degree. Dimension estimated from densities of chordless cycles (EMPIRICAL + simulations). Read depth: PARTIAL.

**C15. Jankowski, Allard, Boguñá & Serrano (2023) D-Mercator.** Nat. Commun. (2023). DOI 10.1038/s41467-023-43337-5; arXiv:2304.06580; W4388856670.
- Same pipeline in D dims: hidden degrees by degree matching; model-corrected LE with weights from ⟨Δθ_ij⟩ given κ_i, κ_j (Eq. 5); MLE; κ readjusted. Mapping to H^{D+1} by a radial map of κ (Methods IV A). Read depth: PARTIAL.
- Related (PARTIAL): Jankowski, Hozhabrierdi, Boguñá & Serrano 2024, npj Complexity, DOI 10.1038/s44260-024-00013-z, arXiv:2401.09368 (FiD-Mercator: node features as initial angles; hidden degree "proportional to its observed degree"). Jankowski, Aliakbarisani, Serrano & Boguñá 2025/26, Commun. Phys., DOI 10.1038/s42005-025-02464-9, arXiv:2503.04316 (bipartite; ABSTRACT-ONLY).

**C16. Kovács & Palla (2021).** The inherent community structure of hyperbolic networks. Sci. Rep. DOI 10.1038/s41598-021-93921-2; W3120465290. ABSTRACT-ONLY.
- EMPIRICAL on models: PSO and E-PSO graphs (uniform angles) contain high-modularity communities found consistently by Louvain/Infomap/label propagation — "not an intention at the design".
- Relevance: angular *clustering* arises even from uniform angular sampling (finite-N fluctuations + geometry); community ≈ angle is partly an emergent property of the generator.

**C17. Muscoloni & Cannistraci (2018) nPSO.** NJP 20, 052002. DOI 10.1088/1367-2630/aac06f. ABSTRACT-ONLY. Communities imposed via a Gaussian-mixture angular density (CONSTRUCTION).

**C18. Boguñá, Bonamassa, De Domenico, Havlin, Krioukov & Serrano (2021).** Network geometry. Nat. Rev. Phys. 3, 114. DOI 10.1038/s42254-020-00264-4; arXiv:2001.03241; W3000175145.
- Review. Eqs. (6)–(9): latent-space models as maximum-entropy grand-canonical ensembles with Fermi–Dirac edge probabilities; energy ε_ij = ln(x_ij/(κ_iκ_j)) mixes popularity and similarity; κ_i is the expected degree. Eq. (10): κ ↦ y = κ² places nodes in the upper half-plane (H²). Mapping methods: model-based MLE, data-driven ML (coalescent), hybrids.
- Read depth: PARTIAL (models + mapping + ML paragraphs). No mention of node2vec/DeepWalk/word2vec/skip-gram (0 hits in full text).
- Critique: as the lineage's own synthesis, it places degree in κ (Lagrange-multiplier-like node parameter) and never claims that radius = degree is learned.

**C19. Aliakbarisani, Boguñá & Serrano (2025).** Clustering does not always imply latent geometry. PRL. DOI 10.1103/ycwq-92ms; arXiv:2503.05369. ABSTRACT-ONLY.
- THEOREM + EMPIRICAL: scale-free ensembles in constant-curvature manifolds are self-similar under degree thresholding; clustering *and* self-similarity are both needed to imply geometricity; correlated links can give clustering without latent geometry.
- Relevance: qualifies Krioukov 2016 (PRL 116, 208302, "Clustering implies geometry in networks"; not read). Undercuts analogical arguments of the type "graph is clustered and scale-free, hence hyperbolic" (see M15).

**C20. Lizotte, Young & Allard (2025) BIGUE.** Symmetry-driven embedding of networks in hyperbolic space. Commun. Phys. DOI 10.1038/s42005-025-02122-0; arXiv:2406.10711. PARTIAL. (First-name of first author differs between OpenAlex and arXiv — UNVERIFIED.)
- Bayesian MCMC over (θ, κ, β) of the S1 likelihood (Eq. 1); credible intervals; community structure identified as a source of posterior multimodality; cluster-based moves.
- Relevance: angular coordinates are identified only up to near-symmetries of the community structure; κ and θ are inferred jointly but κ remains tied to degree through the likelihood.

**C21. Papaefthymiou, Iordanou & Papadopoulos (2024).** Fundamental dynamics of popularity-similarity trajectories in real networks. PRL 132, 257401. DOI 10.1103/PhysRevLett.132.257401; arXiv:2309.01675. PARTIAL.
- Snapshots embedded independently with Mercator (+ Procrustes); r_i(t), θ_i(t) trajectories have Hurst exponents H ≪ 0.5 (EMPIRICAL). Since Mercator sets r_i from degree, the radial trajectory is essentially a log-degree trajectory.

**C22. Zhang, Yang & Radicchi (2021a).** Model-free hidden geometry of complex networks. PRE 103, 012305 (journal ref from arXiv; DOI not independently resolved); arXiv:2011.08103; W3100486001.
- Method: classical MDS of shortest-path distances. EMPIRICAL (Fig. 2): distance from the geometric centre is strongly (negatively) correlated with closeness centrality in all nine networks (absolute correlations reported). App. C, Eq. (C2): for a perfect embedding ‖x_i − x_j‖ = a D_ij, the triangle inequality gives C_i ≥ a/(r_i + ⟨r⟩) (a BOUND, stated tight numerically). The paper contrasts this with hyperbolic embedding, "where the radial coordinate … is by definition a decreasing function" of degree.
- Read depth: PARTIAL (results + App. C). Relevance: in a distance-preserving Euclidean embedding, distance-from-centroid is a closeness-type centrality, not degree — an emergent radial meaning that differs from the hyperbolic construction.

**C23. Zhang, Yang & Radicchi (2021b).** Systematic comparison of graph embedding methods in practical tasks. PRE 104, 044315. DOI 10.1103/PhysRevE.104.044315; arXiv:2106.10198; W3173447344; Supplemental Material (filiradi/Mypapers/SM_systematic.pdf), Fig. S7.
- EMPIRICAL, node level: average absolute Spearman correlation (13 real networks, 1000 < N < 5000) between distance from the embedding's geometric centre and centralities. Degree: HyperMap 0.97, Mercator 0.95, HyperLink 1.00; Isomap 0.64, Hydra 0.60, Poincaré maps 0.50, LE 0.43, HOPE 0.45, **node2vec 0.24**. Closeness: node2vec 0.53, Isomap 1.00, Hydra 0.89. Eigenvector: node2vec 0.51. SM text: no obvious relation for node2vec. Main text: angular coordinates encode communities for all embeddings (polar coordinates about the geometric centre); node2vec visualised at d = 128 via PCA.
- Read depth: PARTIAL (main text sec. II, SM Fig. S7 page — figure read from rendered page).
- Critique (important for the user): (i) distance from the **centroid**, not the norm from the origin — SGNS embeddings have a large common mean vector, so the two differ; (ii) **absolute** Spearman averaged over networks hides sign and shape — an inverted-U norm–degree curve would yield a low |ρ|, so 0.24 is consistent with, not evidence for, norm turnover; (iii) single hyperparameter setting tuned for task performance; no seeds/repeats reported in the SM figure. This is the **only node-level node2vec-vs-hyperbolic-radius datum I found**.

**C24. Osat, Papadopoulos, Teixeira & Radicchi (2023).** Embedding-aided network dismantling. PRR 5, 013076. DOI 10.1103/PhysRevResearch.5.013076; arXiv:2208.01087. PARTIAL. Mercator (hyperbolic) and node2vec (Euclidean, k-means bipartitions) used for dismantling; comparison at task level only, no coordinate comparison.

**C25. Kovács & Palla (2023).** Model-independent embedding of directed networks into Euclidean and hyperbolic spaces. Commun. Phys. 6, 28. DOI 10.1038/s42005-023-01143-x; W4318977541. PARTIAL.
- Conceptual statement (Results): in inner-product Euclidean embeddings (HOPE, TREXPEN), a high connection probability comes from **large** radial coordinates and/or small angles; in hyperbolic distance models it comes from **small** radii. They drop the first SVD component (which describes the point cloud relative to the origin) or shift the mean, then convert Euclidean layouts to hyperbolic ones. (Exact radial conversion formula not verified — PDF text garbled.)
- Relevance: the sign convention of "popularity in the radius" flips between inner-product and distance geometries — directly relevant to reading an SGNS norm.

**C26. Zhou et al. (2025).** Comparison of hyperbolic embedding methods for Autonomous Systems networks: machine learning versus network science. Physica Scripta. DOI 10.1088/1402-4896/ae0ebe; W4414763773. ABSTRACT-ONLY; author list UNVERIFIED (see A.2).
- EMPIRICAL: Poincaré and Lorentz embeddings agree strongly with each other, especially for high-degree nodes; D-Mercator's distance structure differs markedly.

**C27. Cross-community benchmarks (ABSTRACT-ONLY).** Celińska-Kopczyńska & Kopczyński, "Bridging ML and algorithms: comparison of hyperbolic embeddings", ICLR 2026 (proceedings.iclr.cc; no DOI seen) — Bläsius et al.'s embedder ~100× faster than Poincaré/Lorentz at similar quality. Jankowski, Kitsak & Celińska-Kopczyńska, "Hyperbolic graph embedders for link prediction and topology reconstruction", arXiv:2608.07029 (2026) — 13 embedders, performance tracks paradigm more than field. Sulyok, Balogh & Palla, "Network geometry of the Drosophila brain", arXiv:2602.16417 (2026) — 2D hyperbolic vs node2vec quality scores vs dimension. None of the abstracts mentions radius-vs-degree comparisons.

### C.2 Machine-learning hyperbolic line (radius learned from a loss)

**M1. Nickel & Kiela (2017).** Poincaré embeddings for learning hierarchical representations. NeurIPS 30, pp. 6338–6347. arXiv:1705.08039; W2618798060.
- Method: embeddings in the open unit ball with Poincaré distance Eq. (1); Riemannian SGD with retraction (Sec. 3.1); initialisation U(−0.001, 0.001) near the origin plus a low-learning-rate "burn-in" to fix the angular layout first (Sec. 3.2). Losses: softmax over negatives for WordNet transitive closure (Sec. 4.1); Fermi–Dirac edge probability Eq. (7) for networks, explicitly borrowed from the H2 model; is-a score Eq. (8) = −(1 + α(‖v‖ − ‖u‖)) d(u,v), α = 10³.
- Claim: embeddings "capture the hierarchy … through their norm" and similarity through distance (Sec. 3). Evidence: reconstruction/link-prediction MAP (Tables 1–2), HyperLex Spearman ρ = 0.512 (Table 3), a 2D visualisation of the mammals subtree (Fig. 2). **No quantitative norm-vs-depth or norm-vs-degree analysis.**
- Claim type: EMPIRICAL (qualitative for the norm claim). Read depth: FULL.
- Critique: (i) in a transitive closure, a node's degree = #ancestors + #descendants, so generality and degree are nearly the same variable — the norm–hierarchy claim cannot distinguish them; (ii) the norm is used by a hand-built score (Eq. 8), not produced by the loss as a readout; (iii) see M8: the loss is isometry-invariant, so the origin is fixed only by initialisation/optimisation.

**M2. Nickel & Kiela (2018).** Learning continuous hierarchies in the Lorentz model of hyperbolic geometry. ICML 2018. arXiv:1806.03417; W2804622816.
- Method: ranking loss Eq. (12) on similarity orderings; Riemannian optimisation on the hyperboloid. Explicit argument (Sec. 3): assumption 2, "general concepts are similar to more concepts", plus Eq. (1) ⇒ points close to many others sit near the centre ⇒ generality := ‖u_i‖.
- EMPIRICAL: Table 2 reports Spearman ρ between norm and depth-normalised rank for WordNet nouns/verbs, EuroVoc, ACM, MeSH. Enron (Fig. 2c): ρ(org. level, hyperbolic norm) = 0.589 vs degree 0.463, closeness 0.536, eigenvector 0.555, betweenness 0.319 (read from rendered figure; single run, no error bars).
- Claim type: HEURISTIC (why the norm should mean generality) + EMPIRICAL. Read depth: FULL (method, Sec. 4.1–4.2).
- Critique: the authors' own rationale is a degree-like argument (being close to many concepts). On Enron the norm beats degree by 0.13 in ρ and eigenvector centrality by 0.03 — the norm behaves like a smoothed centrality. No norm-vs-degree correlation is reported.

**M3. Ganea, Bécigneul & Hofmann (2018).** Hyperbolic entailment cones for learning hierarchical embeddings. ICML 2018. arXiv:1804.01882; W2796314760.
- THEOREM 3: under transitivity, h(r) = r sin ψ̃(r)/(1 − r²) is non-increasing; cones cannot be defined in a small ball around the origin. Closed form Eq. (26): aperture ψ(x) = arcsin(K(1 − ‖x‖²)/‖x‖) — **cones narrow as the norm grows**. Eq. (37) baseline uses the Nickel–Kiela norm heuristic.
- Statement: generality ↔ small norm (wide cone) is built into the geometry of the score (CONSTRUCTION, proved optimal under stated axioms). Read depth: PARTIAL.

**M4. Sala, De Sa, Gu & Ré (2018).** Representation tradeoffs for hyperbolic embeddings. ICML 2018. arXiv:1804.03329; W2797520557.
- CONSTRUCTION + THEOREMS: Sarkar-style combinatorial tree embedding with arbitrarily low distortion (MAP 0.989 on WordNet in 2 dims); bits of precision needed scale linearly with the longest path; dimension scales logarithmically with the maximum degree; h-MDS with recovery/perturbation results.
- Statement: in the constructive embedding, **depth ↔ radius**, while a node's *degree* is paid for in angular resolution (children must share the angle around a node). Read depth: PARTIAL.
- Critique: shows that in exact tree embeddings degree and radius are *not* the same thing — radius tracks depth; a high-degree leaf-adjacent node is not near the origin. This is a counterpoint to the physics construction where radius ≡ degree.

**M5. Chamberlain, Clough & Deisenroth (2017).** Neural embeddings of graphs in hyperbolic space. MLG workshop @ KDD 2017. arXiv:1705.10359; W2617943363.
- Method: DeepWalk-style skip-gram over random walks with similarity ⟨x,y⟩ = 4 artanh(r_x) artanh(r_y) cos(θ_x − θ_y) (Eqs. 1–2), i.e. a Euclidean inner product in the tangent space at the origin with hyperbolic radius r_h = 2 artanh r_e.
- EMPIRICAL: better vertex classification than DeepWalk; karate-club 2D figure (Fig. 4) shows factions separable. **No radius–degree analysis** (full-text keyword scan; "betweenness" occurs 0 times). Read depth: FULL.
- ⚠ Li, Wu & Evans (2020, M16) cite this paper for a finding that high-betweenness actors are central and high-degree low-betweenness nodes peripheral; I could not find this in arXiv v1. Treat as an unsupported attribution unless another version shows it.
- Relevance: this is the closest object to "hyperbolic node2vec"; because the score is a tangent-space inner product, its norm is the SGNS norm under a monotone reparameterisation.

**M6. Dhingra, Shallue, Norouzi, Dai & Dahl (2018).** Embedding text in hyperbolic spaces. TextGraphs-12 @ NAACL-HLT 2018 (ACL Anthology W18-1708). arXiv:1806.04313; W2806803072.
- Method: direction/norm re-parameterisation (sigmoid on norm); Poincaré embedding of a word co-occurrence graph (Sec. 3.2); hyperbolic Skip-Thoughts for sentences.
- EMPIRICAL: Spearman ρ(1/f, norm) = 0.77 for words (Sec. 4; Table 3 examples: "bulldogs" > "dog" in norm); ρ(norm, parse-tree height) = 0.671 for Penn Treebank constituents. Lexical entailment improves at the cost of word similarity; downstream sentence tasks not consistently better.
- Claim type: EMPIRICAL (+ an explicit hypothesis that co-occurrence frequency indicates specificity). Read depth: PARTIAL.
- Critique: monotone summary statistic only — no binned curve, so a non-monotone tail (rarest words) would be invisible; frequency and specificity are confounded by design.

**M7. Leimeister & Wilson (2018).** Skip-gram word embeddings in hyperbolic space. arXiv:1809.01498 (preprint). PARTIAL.
- Hyperbolic SGNS on the hyperboloid, geodesic updates, **tied input/output layers** (App. A.2), shift parameter θ = 3, 10 negatives. Evaluation: similarity/analogy only. No norm–frequency analysis found (keyword scan for frequen/norm/origin/radius).
- Relevance: a direct hyperbolic analogue of the user's object (SGNS), in the tied gauge; the radius–frequency relation was simply not examined.

**M8. Tifrea, Bécigneul & Ganea (2019).** Poincaré GloVe: hyperbolic word embeddings. ICLR 2019. arXiv:1810.06546; W2895817984.
- Method: GloVe with −h(d(w_i, w̃_j)) + b_i + b̃_j ≈ log X_ij (Eq. 3); remark that Euclidean GloVe can absorb squared norms into biases.
- Key critique: when the loss depends only on distances, training is invariant to hyperbolic isometries (translations move the origin), so Nickel–Kiela's norm-based is-a score is "not intrinsic". They fix an isometry post hoc: centre/rotate using a generic set G = 5k most frequent words and a specific set S = 5k least frequent of the top-50k, excluding the rarest words "which might have received less signal during training"; or WordNet top/bottom levels.
- Claim type: THEORETICAL OBSERVATION (exact: isometry invariance) + METHOD. Read depth: PARTIAL.
- Critique/relevance: this is the hyperbolic version of the user's gauge point — **the norm of a distance-trained embedding is defined only after a gauge (origin) is chosen**, and here the gauge is chosen *using frequency*, so "frequent ⇒ central" is partly imposed. The aside about the rarest words is an unquantified admission of an exposure effect.

**M9. Chami, Ying, Ré & Leskovec (2019).** Hyperbolic graph convolutional neural networks (HGCN). arXiv:1910.12933 (NeurIPS 2019; venue not re-verified from a primary record); W2970757764. PARTIAL.
- EMPIRICAL (qualitative): Fig. 3 — GCN layers "hardly capture hierarchy" (depth by colour) on DISEASE, HGCN preserves it. No norm–degree quantification found.

**M10. Klimovskaia, López-Paz, Bottou & Nickel (2020).** Poincaré maps for analyzing complex hierarchies in single-cell data. Nat. Commun. DOI 10.1038/s41467-020-16822-4; W3035622618. ABSTRACT-ONLY + SECONDARY: per Zhang et al. 2021b SM Fig. S7, Poincaré-map distance from centre vs closeness |ρ| = 0.73, vs degree 0.50.

**M11. Khrulkov, Mirvakhabova, Ustinova, Oseledets & Lempitsky (2020).** Hyperbolic image embeddings. CVPR 2020. DOI 10.1109/CVPR42600.2020.00645; arXiv:1904.02239. PARTIAL.
- Interpretation: generic/ambiguous images sit near the origin; distance to origin used as an uncertainty estimate (Sec. 1/3). EMPIRICAL. Relevance: a *third* reading of radius (uncertainty) alongside popularity and generality.

**M12. Sun et al. (2021) HGCF**, WWW 2021, DOI 10.1145/3442381.3450101 (ABSTRACT-ONLY: "study the properties of the learned hyperbolic embeddings"); **Yang, Zhou, Liu, Lian et al. (2022) HRCF**, WWW 2022, arXiv:2204.08176 (PARTIAL).
- HRCF adds "root alignment and origin-aware penalty" pushing embeddings away from the origin; head/tail split by item degree (App. B.3): gains larger for tail items, which the regulariser pushes outward. Claim type: REGULARISER-IMPOSED radius. No norm–degree curve reported.

**M13. Moreira, Marques, Costeira & Hauptmann (2024).** Hyperbolic vs Euclidean embeddings in few-shot learning: two sides of the same coin. WACV 2024. arXiv:2309.10013. PARTIAL.
- EMPIRICAL + simple volume argument: in high-dimensional Poincaré balls, top-performing embeddings saturate near the effective boundary, so all norms are ≈ equal; a fixed-radius Euclidean encoder matches or beats hyperbolic prototypical networks.
- Relevance: when norms saturate, the radius carries no hierarchy/degree information; any norm signal depends on dimension and optimisation regime.

**M14. Byrman, Das, Verdenius & Mettes (2026).** How hyperbolic are hyperbolic vision-language models? arXiv:2611.13384; W7225786337. ABSTRACT-ONLY.
- EMPIRICAL: in MERU, HyCoCLIP, ARGENT, PHyCLIP the exponential map ≈ identity; Euclidean VLMs trained with the same hierarchy losses "recover the same radial distributions". Relevance: radius-as-generality is produced by the *loss*, not by curvature.

**M15. Assylbekov & Jangeldin (2020).** Squashed shifted PMI matrix: bridging word embeddings and hyperbolic spaces. Springer LNCS chapter, DOI 10.1007/978-3-030-64984-5_26 (venue name not verified); arXiv:2002.12005. PARTIAL.
- Argument: SGNS without the sigmoid ≈ factorising σ(PMI − log k); treating it as a random-graph probability matrix gives a clustered, heavy-tailed graph; by Krioukov 2010 such graphs are "dual" to hyperbolic spaces. No coordinates inferred; no norm–radius comparison.
- ⚠ Overstates Krioukov 2010 (Sec. 4: claims Krioukov showed any complex network has an effective hyperbolic geometry; Krioukov's Sec. V shows this *given* an S1-type metric model). Also undercut by C19.

**M16. Li, Wu & Evans (2020).** Social centralization and semantic collapse: hyperbolic embeddings of networks and text. Poetics. DOI 10.1016/j.poetic.2019.101428; arXiv:2001.09493; predecessor Wu, Li & Evans 2018, arXiv:1807.10216. PARTIAL.
- Uses radius as "position in the hierarchy" and angle as diversity (Methods); ⚠ attributes to Chamberlain et al. 2017 a betweenness/degree radial finding not present in that paper's arXiv text (see M5).

**M17. Iwamoto, Kohita & Wachi (2021).** Polar embedding. CoNLL 2021. DOI 10.18653/v1/2021.conll-1.37. ABSTRACT-ONLY. Euclidean polar coordinates with radius (generality) and angles (similarity) optimised separately; radius may be computed from word frequency — CONSTRUCTION.

**M18. Yang et al. (2025) HypLoRA.** Hyperbolic fine-tuning for large language models. NeurIPS 2025 (W4403322410; arXiv:2410.04010). ABSTRACT-ONLY. EMPIRICAL claim about *Euclidean* LLM token embeddings: high-frequency tokens near the origin, low-frequency tokens farther out. Monotone claim at abstract level; shape and gauge (centring) unknown. Cross-lineage pointer.

**M19. Not read, logged for completeness.** Saxena, Chaudhary & Meng 2022 (arXiv:2205.01907; ρ ≈ 0.747 inverse frequency vs norm, per a search snippet — UNVERIFIED); He et al. 2024 "Language models as hierarchy encoders" (arXiv:2401.11374); Wang et al. 2021 "Hyperbolic geometry is not necessary" (Findings EMNLP, DOI 10.18653/v1/2021.findings-emnlp.42; ABSTRACT-ONLY: Euclidean RotL/Rot2L match RotH); Zhang et al. KDD 2025 "hyperbolic dimensional collapse" (DOI 10.1145/3690624.3709249; ABSTRACT-ONLY); Keller-Ressel & Nargang 2020 hydra (J. Complex Netw. 8, cnaa002, DOI 10.1093/comnet/cnaa002; SECONDARY: radius ↔ closeness 0.89 per Zhang 2021b); Bläsius et al. 2018 (DOI 10.1109/TNET.2018.2810186; ABSTRACT-ONLY); Smith, Asta & Calder 2019 Stat. Sci. (DOI 10.1214/19-STS702; ABSTRACT-ONLY; statistics latent-space geometry review — pointer to the latent-position lineage).

---
## D. Current understanding

### D.1 Established (with the conditions under which it holds)
1. **In the statistical-physics lineage, "radius ↔ degree/popularity" is a construction, never a learned result.** It enters in one of three ways: (a) a change of variables, r = R − (2/ζ) ln(κ/κ0) (Krioukov 2010 Eq. 37; Boguñá 2010 Eq. B5; Mercator Eq. 2; renormalisation Eq. A3); (b) a degree-rank formula, r_i = (2/ζ)(β ln i + (1−β) ln N) with nodes sorted by degree (PSO inference, HyperMap(-CN), LaBNE Table 1, coalescent Eq. 4); (c) the likelihood's stationarity condition for a free per-node propensity, E[k_i] = k_i (− γ/β with the prior) (Boguñá 2010 Eqs. B14–B16; Mercator step 2 and Eq. A20; D-Mercator). The authors themselves say so: Faqeeh et al. 2018 (radius "doesn't require to be truly learned"); Zhang et al. 2021a ("by definition"); Mercator's introduction (ML only gives angles). Numerically, distance from centre vs degree has |ρ| = 0.95–1.00 for HyperMap/Mercator/HyperLink (Zhang et al. 2021b SM Fig. S7).
2. **Forward direction is a theorem in the generative model:** in random hyperbolic graphs a vertex at radius r has expected degree ∝ n e^{−r/2} (Gugelmann et al. 2012, Lemma 3.2; Krioukov 2010 Eq. 27 approximately). Conditions: quasi-uniform radial density with α > 1/2 (α/ζ > 1/2).
3. **Angle ↔ similarity/community is by construction in generators and emerges in inference.** Generators sample angles uniformly (S1, PSO) or from non-uniform densities that create communities (GPA, nPSO). Inferred angles cluster by country in the Internet map (Boguñá 2010 Fig. 5), by community in many real networks (Faqeeh 2018), and polar angles about the centroid encode communities for all eleven embedding methods compared by Zhang et al. 2021b, node2vec included (qualitative). Even uniform-angle PSO graphs contain strong communities (Kovács & Palla 2021). Community structure makes the angular posterior multimodal (BIGUE 2025).
4. **Degree contaminates raw angular inference, and the lineage corrects for it by design.** Mercator/D-Mercator weight Laplacian-eigenmap edges by the expected angular separation given κ_i κ_j; coalescent embedding pre-weights edges with degree-based RA rules; degree-1 nodes are inserted next to their neighbour (Mercator step 7). So, under these methods, "angle is degree-free" is enforced, not discovered.
5. **Learned hyperbolic embeddings show monotone associations between radius and frequency/centrality/depth**, conditional on how the origin is fixed: ρ(1/frequency, norm) = 0.77 on a co-occurrence graph (Dhingra 2018); ρ(norm, Enron org level) = 0.589, comparable to degree 0.463 and eigenvector 0.555 (Nickel & Kiela 2018 Fig. 2c); Poincaré-map radius vs closeness 0.73 (secondary, Zhang 2021b). These are emergent from optimisation, but only summary rank correlations are reported.
6. **Exact facts about norms in distance-based losses:** distance-only objectives are isometry-invariant, so the norm is not identified until an origin is fixed (Tifrea et al. 2019); in Poincaré GloVe the origin is then fixed *using* word frequency. In Euclidean classical MDS with exact distances, distance from the centroid bounds closeness centrality (Zhang 2021a Eq. C2). In inner-product Euclidean embeddings a high link probability comes from large norms, the opposite sign convention to hyperbolic distance models (Kovács & Palla 2023).
7. **A derivation of mine, not found in this form in the papers read (flag for checking):** if one fits the H2 Fermi–Dirac link model, p_ij = 1/(1 + e^{(β/2)(x_ij − R)}), with the usual approximation x_ij ≈ r_i + r_j + 2 ln sin(Δθ_ij/2), then ∂ ln L/∂r_i = −(β/2) Σ_j (a_ij − p_ij). The radial stationarity condition is therefore exactly Σ_j p_ij = k_i. Any objective in which a node's radius enters the score additively, like a node bias, and in which negatives are all non-edges (no degree-weighted null), forces the radius to absorb degree at the optimum. This is the H2 analogue of Boguñá 2010 Eq. B14. It holds for Nickel & Kiela's network loss (Eq. 7) only to the extent that their Poincaré distance is in the large-radius regime, and their negative sampling is not degree-weighted. It suggests that *where degree goes is decided by the null/negative distribution of the objective*, which is consistent with the user's SGNS result (unigram negatives cancel θ). This is a hypothesis linking the lineages, not a literature finding.

### D.2 Contested
1. **What a learned hyperbolic radius encodes** — hierarchy/generality (Nickel & Kiela 2017/2018; Ganea 2018; Dhingra 2018), centrality/degree/frequency (Lorentz's own rationale; Enron comparison; Dhingra's frequency correlation), or uncertainty (Khrulkov 2020). No paper separates these. In transitive closures degree ≈ generality; in text, frequency ≈ generality by hypothesis; in Poincaré GloVe the gauge is fixed by frequency.
2. **Whether curvature is needed for a meaningful radius at all.** Moreira et al. 2024 (norms saturate in high dimension; fixed-radius Euclidean matches), Byrman et al. 2026 (Euclidean VLMs under the same losses recover the same radial distributions; abstract-only) and Wang et al. 2021 (Euclidean KG models match hyperbolic ones; abstract-only) argue the radial ordering comes from the loss, not from hyperbolic geometry. This conflicts with the founding motivation of the ML line.
3. **Whether clustering plus heterogeneity implies hyperbolic latent geometry.** Krioukov 2016 (PRL 116, 208302; not read) argued yes. Aliakbarisani et al. 2025 (abstract-only) prove that self-similarity is also required. Arguments by analogy that SGNS matrices are "hyperbolic" (Assylbekov & Jangeldin 2020) rely on the stronger claim.
4. **Agreement across methods.** ML hyperbolic embeddings (Poincaré/Lorentz) agree with each other but not with D-Mercator on the AS Internet (Zhou et al. 2025, abstract-only). So "the" radius of a node is method-dependent.

### D.3 Unknown
1. Whether any learning objective without a free per-node propensity, and with a degree-aware null, puts degree in the radius. No theorem either way; my D.1.7 derivation covers only the uniform-null case.
2. The **shape** of the radius–degree (or norm–frequency) relation in learned hyperbolic embeddings: only rank correlations exist; no binned curves; the rarest items are excluded or unreported (Tifrea).
3. **Node-level correspondence between Euclidean SGNS/node2vec norms and inferred hyperbolic radii (κ̂).** The only datum is Zhang et al. 2021b: |ρ| = 0.24 for node2vec distance-from-centroid vs degree (absolute, averaged over 13 networks, one hyperparameter setting).
4. How much degree remains in inferred angles after the built-in corrections, and how much community structure leaks into radii. Not quantified.
5. Dynamics: how hyperbolic norms evolve with training exposure per node (initialisation near the origin + burn-in in Nickel & Kiela; saturation in Moreira). Unstudied.

---

## E. Gaps this lineage cannot currently answer (and why)
1. **A theory of the learned radius.** In the physics line the radius is defined, so there is nothing to derive. ML papers are empirical, and their distance-based losses leave the origin unidentified (Tifrea). Nobody has derived the optimum of a hyperbolic SGNS/Poincaré objective under an S1/DCSBM generator. *Why it matters for the user:* the lineage cannot supply a prior result that "radius = degree emerges from learning"; the only mechanism on offer is "a free node parameter fitted by degree matching".
2. **A node-level SGNS-vs-hyperbolic comparison with controls.** No study embeds the same graphs with node2vec/SGNS and Mercator, seeds both, and compares norm (in a stated gauge: origin, centroid, tied or untied factors) against κ̂, or compares directions against θ̂. Zhang 2021b used the centroid and |ρ| only. *Why:* the two communities benchmark on tasks (link prediction, routing) rather than coordinates (Zhang 2021b; Osat 2023; Sulyok 2026; Jankowski 2026 benchmark).
3. **Curves, not correlations.** Monotone summaries (ρ = 0.77; 0.589) cannot detect turnover; the rarest words are excluded (Tifrea) or not reported. *Why:* evaluation culture (MAP, ρ, HyperLex).
4. **Degree–angle independence is assumed, then enforced, then validated on data that satisfy it.** S1 samples θ independently of κ; Mercator's LE weights remove degree effects; accuracy is checked on synthetic S1/PSO graphs where independence holds by construction. Any test of degree leakage into angles from this lineage is therefore circular. *Why:* the inference methods are model-based by design.
5. **Frequency-controlled tests of norm-as-generality.** Absent in every ML paper read. *Why:* degree and generality coincide in transitive closures, and frequency is used to pick the gauge.
6. **Optimisation-time effects.** Nothing in this lineage separates an exposure (number of updates) effect from the objective's fixed point. Nickel & Kiela initialise at the origin and use a burn-in; Tifrea drops the rarest words for "less signal". Both are informal admissions that exposure shapes norms. *Why:* the physics line has no optimiser, and the ML line reports converged task metrics.
7. **Sign and gauge translation.** In inner-product geometries popularity sits in a large norm; in hyperbolic distance geometries it sits in a small radius (Kovács & Palla 2023). There is no derived map from an SGNS factorisation (tied or balanced gauge) to a hyperbolic radius, so statements like "SGNS norm behaves like a hyperbolic radius" have no foundation in this literature.

---

## F. Answers to the project-adjacent checks

**1. Construction vs inference vs learning for "radius ↔ popularity, angle ↔ similarity". Has any learning objective been shown to produce the split?**
- *Construction:* S1 (κ separate from θ, Eq. 1); H2 (κ = κ0 e^{ζ(R−r)/2}, Krioukov Eq. 37); PSO (r_t = ln t); GPA/nPSO (angular densities); S^D/D-Mercator (radial map of κ); HyperMap/LaBNE/coalescent (radius from degree rank); Mercator/Boguñá 2010 (degree-matching MLE for κ, then r from κ); Ganea 2018 cones (aperture shrinks with norm by Theorem 3/Eq. 26); Sala 2018 (depth ↔ radius in combinatorial tree embeddings); HRCF (radius pushed by a regulariser); Polar Embedding (radius from frequency).
- *Inferred:* angles in all model-based maps (MLE/MCMC/spectral, with degree corrections).
- *Learned (emergent from a loss):* **PARTIAL YES, empirical only.** Poincaré/Lorentz embeddings: ρ(norm, Enron level) = 0.589 (Nickel & Kiela 2018, Fig. 2c), norm vs depth-normalised rank in Table 2; Dhingra 2018: ρ(1/f, norm) = 0.77; Poincaré maps: radius vs closeness 0.73 (Zhang 2021b SM). Caveats: no theorem; the origin is fixed by initialisation or chosen post hoc using frequency (Tifrea 2019), so the split is partly a gauge choice. My D.1.7 derivation suggests that a hyperbolic Fermi–Dirac link loss with uniform negatives *must* push degree into the radius at the optimum, so this "emergence" may be the same degree-matching mechanism as the physics MLE. No Euclidean SGNS/node2vec objective has been shown to produce the split (Zhang 2021b: node2vec centroid distance vs degree |ρ| = 0.24).

**2. Node-by-node comparison of Euclidean random-walk/skip-gram embeddings with hyperbolic coordinates?**
- **PARTIAL.** Only Zhang, Yang & Radicchi 2021b (PRE 104, 044315; SM Fig. S7): node-level Spearman between distance from the geometric centre and centralities for node2vec, LE, HOPE, Isomap and several hyperbolic methods. Node2vec vs degree is 0.24 (|ρ| averaged), against 0.95–1.00 for the hyperbolic radii. There is no direct node2vec-norm vs Mercator-κ̂ (or vs θ̂) comparison.
- Angular agreement: coalescent embedding (2017) and Mercator (2019, Fig. 1: C-score and Pearson correlation of inferred vs true angles) show that Euclidean *spectral/ISOMAP* layouts recover PSO/S1 angles. This has not been shown for SGNS. Task-level-only comparisons: Osat et al. 2023 (dismantling), Sulyok et al. 2026 (quality vs dimension), Jankowski et al. 2026 and Celińska-Kopczyńska & Kopczyński 2026 (hyperbolic embedders only). Hyperbolic skip-gram papers (Chamberlain 2017; Leimeister & Wilson 2018) never compared radius with degree.
- Searched: OpenAlex `cites:W1971215074 search=node2vec` (57), `…search=Euclidean embedding` (508), `cites:W2618798060 search=node2vec` (82) / `skip-gram` (100); keyword sweep "hyperbolic embedding radial coordinate degree node2vec" (26); arXiv `abs:"hyperbolic" AND abs:"node2vec" AND abs:"radial"` (0); two web searches.

**3. Non-monotone (inverted-U) degree–radius/norm relation reported?**
- **NO-FOUND.** Searched: OpenAlex `cites:Poincaré search=degree/norm/frequency/popularity` (263/258/162/78), `cites:Lorentz` (239), `cites:Poincaré GloVe` (246), `cites:Dhingra` (164), keyword sweeps S_q2 and S_q3 (Poincaré norm degree; hyperbolic word embeddings norm frequency); arXiv `abs:"Poincare" AND abs:"norm" AND abs:"frequency"` (0); web search "Poincaré embeddings norm not monotonic in node degree" (extended) and "hyperbolic embeddings norm reflects word frequency rather than hierarchy". Every reported relation is a monotone rank correlation (Dhingra 0.77; Lorentz 0.589; HypLoRA's abstract-level "frequent tokens near origin" for Euclidean LLM embeddings). Indirect hints only, none tested: Tifrea et al. exclude the rarest words as under-trained; in exact tree embeddings radius follows depth, not degree (Sala 2018), so a non-monotone degree–radius relation is possible in principle for trees; Zhang 2021b's low |ρ| for node2vec is *compatible* with a non-monotone curve but does not show one.

**4. Degree leaking into angles (and community into radius)?**
- **PARTIAL.** Leakage of degree into raw angular estimates is acknowledged implicitly and *corrected by design*: Mercator/D-Mercator use κ-dependent LE weights (Mercator steps 4–6; D-Mercator Eq. 5); coalescent uses degree-based RA pre-weighting; degree-1 nodes are placed next to their neighbour. No paper I read quantifies the residual κ–θ dependence in inferred maps, and validation on S1/PSO graphs (independent by construction) cannot detect it (E.4). Bayesian inference (BIGUE) shows angular posteriors are multimodal because of community structure. Real data: Internet angles track countries, with large, spread-out exceptions (US, EU, UK), not analysed against degree (Boguñá 2010 Fig. 5). Community into radius: **NO-FOUND**. Radial correlations across multiplex layers (Kleineberg 2016) are degree correlations by construction.

**5. Arguments for why a learned norm should mean something, and critiques.**
- *Arguments:* Krioukov 2010 Sec. III (heuristic: approximately tree-like taxonomies imply negative curvature; disk radius ↔ height in H³). PSO 2012: radius = seniority, which produces effective preferential attachment. Nickel & Kiela 2017/2018: norm = generality because general concepts are close to many others (assumption 2). Ganea 2018: optimal entailment cones force generality to small norms (Theorem 3). Dhingra 2018: frequency of contexts indicates specificity. Khrulkov 2020: radius = uncertainty. Zhang 2021a: in Euclidean MDS, distance from centroid is bounded by closeness (Eq. C2).
- *Critiques:* the norm is **not intrinsic** under distance-only losses and must be gauge-fixed (Tifrea 2019; it is then fixed with frequency). Norms **saturate** in high dimension and carry no information (Moreira 2024). Euclidean models with the same losses **reproduce the radial distributions** (Byrman 2026, abstract-only; Wang 2021, abstract-only). In exact tree embeddings radius = depth, not degree (Sala 2018). In the physics line the radius is **not learned at all** (Faqeeh 2018; Zhang 2021a). The **transitive-closure confound** (degree ≈ number of descendants) is my observation, not found stated in any paper read. Later papers **over-read** the lineage: Assylbekov & Jangeldin 2020 (Krioukov 2010 overstated); Li–Wu–Evans 2020 (an unsupported attribution to Chamberlain 2017).
