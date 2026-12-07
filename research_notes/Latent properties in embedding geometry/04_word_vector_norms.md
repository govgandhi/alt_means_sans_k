# 04 — Geometry of static word (and token-sequence) embeddings: what norms and directions encode

Lineage owner: researcher 4 of 4. Review date: 2026-11-14. Scope: SGNS, CBOW, GloVe, fastText, and SGNS
applied to non-text sequences (trajectories, journals, molecules, items). Graph-SGNS theory (NetMF,
Davison, residual2vec) and transformer/LLM geometry are out of scope except for short boundary notes.

**Legend.** Claim type: **T** = theorem/derivation (assumptions listed), **E** = empirical observation,
**C** = conjecture/heuristic explanation. Read depth: **full** = whole paper read; **targeted** = the
sections/figures cited were read in full text (equation/figure numbers given); **abstract-only** = only
the abstract (or a search-engine/tool summary of it) was read. Factors: **W** = input/"word"/syn0,
**C** = output/"context"/syn1neg, **W+C** = sum or mean. "My inference" marks reasoning that is mine,
not a claim made by the cited paper.

---

## A. Search log

### A.1 Procedure (becomes the Methods section)

1. **Seed resolution** (2026-11-14): each seed resolved in OpenAlex with `GET /works?search=<title>`,
   checking the top hit's title/authors/year; DOI or arXiv id cross-checked against the PDF header.
2. **Full-text retrieval**: arXiv PDFs (`arxiv.org/pdf/<id>`) or ACL Anthology PDFs; each saved in its
   own new directory under `scratchpad/litreview/downloads/word_norms/<n>/` and converted with
   `pdftotext -layout`; figures inspected by rendering PDF pages where the claim depended on a figure
   (Oyama et al. pp. 7–9 and 19). Parsing scripts (`oa.py`, `abs.py`, `ax.py`, `get.sh`) live in a
   separate directory (`scratchpad/litreview/scripts_word_norms/`) and were run with `python3 -I`.
3. **Forward citation**: OpenAlex `filter=cites:<W-id>&sort=cited_by_count:desc` (all pages). For the
   heavily cited Arora and Mu & Viswanath, the citing set was additionally filtered with
   `title_and_abstract.search:<term>` for norm / frequency / length / magnitude / anisotropy /
   geometry / "common direction"; and a second pass `publication_year:>2021` for Arora.
4. **Backward**: reference lists of the seeds and of key descendants (Oyama §2.1 and App. G; WRD §5.1;
   Schnabel §6; Wilson–Schakel §2; Murray SI S15–S16; Zipfian Whitening §4.2; Amigó §2.1).
5. **Keyword sweeps** (OpenAlex, arXiv API, web search), every query string logged below.
6. **Screening**: titles first; abstracts for any title mentioning norm/length/magnitude/frequency/
   specificity/importance/generality in an embedding context; full text for anything described below
   as giving a theorem or key result.
7. **Rate limits**: Semantic Scholar not used (instructed: HTTP 429). OpenAlex *list* queries began
   returning HTTP 429 mid-session (response body: anonymous daily budget exhausted, `retryAfter` 1797 s);
   the one forward pass then outstanding (citers of Zipfian Whitening, W4415795565) **failed and was not
   completed**. I did not create an API key (it would require the user's e-mail). OpenAlex single-work
   lookups (`/works/doi:...`) kept working and were used to resolve IDs afterwards.

### A.2 Seed resolution and verification

| Seed (as given in brief) | Resolved record | OpenAlex | Cites (OA, 2026-11-14) | Is the brief's description accurate? |
|---|---|---|---|---|
| Schakel & Wilson 2015 | arXiv 1508.02297 (v1, 10 Aug 2015), "Measuring word significance using distributed representations of words" | W2247359815 | 111 | Yes. |
| Wilson & Schakel 2015 | arXiv 1510.02675 (v2, 14 Dec 2015), "Controlled experiments for word embeddings" | W1958336659 | 34 | Yes, with caveat: model is **CBOW only** (not SGNS); the abstract's "linear in frequency" is read off a log-frequency axis (Fig. 4) — i.e., roughly linear in **log** frequency. |
| Arora, Li, Liang, Ma, Risteski 2016 (RAND-WALK) | TACL 4:385–399, DOI 10.1162/tacl_a_00106; arXiv 1502.03520 (read v8, 19 Jun 2019) | W2518186251 | 383 | Yes: Thm 2.2, Eq. (2.4) gives log p(w) = ‖v_w‖²/(2d) − log Z ± ε. Caveat: tested only on the authors' own "SN" vectors, not on SGNS norms. |
| Mimno & Thompson 2017 | EMNLP 2017 pp. 2873–2878, DOI 10.18653/v1/D17-1308 | W2759848268 | 107 | Yes, but it is about **direction** (narrow cone, W vs C anti-alignment, dependence on #negatives), not about the norm–frequency curve. |
| Mu & Viswanath 2018 (all-but-the-top) | ICLR 2018; arXiv 1702.01417 | W2587690726 (arXiv) / W2964073004 (ICLR record) | 254 / 120 | Yes. Frequency-in-top-PCs claim is visual (Fig. 2). |
| Oyama, Yokoi, Shimodaira 2023 | EMNLP 2023 pp. 2108–2130 (OA), DOI 10.18653/v1/2023.emnlp-main.131; arXiv 2212.09663 (read v3, 2 Nov 2023) | W4389523928 | 25 | Yes; the brief omits the most turnover-relevant result: **App. G, Figs 10–11** (norm–frequency is monotone at 100 epochs, inverted-U at 10 epochs). |
| Murray et al. 2023 | PNAS 120(52) e2305414120, DOI 10.1073/pnas.2305414120; arXiv 2012.02785 (read v3, 17 Nov 2023) | W4390100460 | 42 | **Partly misdescribed.** SI S16 attributes the rising branch to update exposure (with a walker-initialisation test), but states its experiments do *not* support context specificity as the sole mechanism of the falling branch and emphasises degree heterogeneity ("heterogeneous connection"). The same overstatement appears in `research_notes/Norm turnover correctness and potential/novelty.md` item 8. |

### A.3 Forward-citation passes (OpenAlex, 2026-11-14)

| Query (OpenAlex `/works?…`) | Raw count | Fetched | Title-screened | Screened in (abstract/full) |
|---|---|---|---|---|
| `filter=cites:W2247359815` (Schakel) | 106 | 106 | 106 | 14 (WRD, Liu 2020, Murray, Oyama, Wilson, Christophe 2021, Probing-with-noise, Vogelsang 2026, Asahara 2019, Shen 2019, "Assessing word importance" 2023, Ethayarajh 2019, "Embedding normalization" CTR 2021, "Uncovering simultaneous breakthroughs" 2026) |
| `filter=cites:W1958336659` (Wilson) | 33 | 33 | 33 | 5 (Liu 2020, Valentini 2022/2023, "extreme simulated conditions" 2025 [not obtained], pluralization 2024 [excluded: linguistics use]) |
| `filter=cites:W4389523928` (Oyama) | 23 | 23 | 23 | 6 (Semantics at an Angle 2025, Kurita 2023, Revisiting anisotropy 2026, Token importance multi-vector 2025, NormXLogit-type boundary items). **Note:** Zipfian Whitening (which cites Oyama) is absent from this OA list → OA citation links incomplete. |
| `filter=cites:W4390100460` (Murray) | 39 | 39 | 39 | 5 (He 2024, SciConNav 2025, Semantic atlas 2026, Diversification 2026, Kojaku 2024 [graph lineage]) |
| `filter=cites:W2759848268` (Mimno) | 106 | 106 | 106 | 12 (Valentini 2023, Assylbekov 2019, Allen 2018/19, Zhou 2022 cosine, Wannasuphoprasit 2023, Ethayarajh 2019, Christophe-type, Sasaki-type whitening, etc.) |
| `filter=cites:W2518186251,title_and_abstract.search:{norm,frequency,length,magnitude,anisotropy,geometry}` (Arora) | 9 / 27 / 12 / 5 / 3 / 22 | all | 78 | 6 (WRD, Zhou–Bollegala 2022, Wannasuphoprasit 2023, Valentini 2023, Distance geometry 2023, Hyperbolic-back-to-word 2022) |
| `filter=cites:W2518186251,publication_year:>2021` (Arora) | 142 | 142 | 142 | 4 (Zhou–Bollegala 2022, "Convergence of partition function" 2022 [not obtained], Word embeddings as statistical estimators 2024 [not obtained], Valentini 2023) |
| `filter=cites:{W2587690726,W2964073004},title_and_abstract.search:{norm,frequency,"common direction",magnitude}` (Mu) | 5,20,1,5 / 1,8,0,0 | all | 40 | 5 (FRAGE, WRD, Zhou–Bollegala, Hierarchies-over-vector-space 2022, Kobayashi 2023 [boundary]) |
| `filter=cites:W4415795565` (Zipfian Whitening) | — | **failed (429)** | 0 | — |

### A.4 Keyword sweeps — OpenAlex (2026-11-14)

| Tag | Query string | Raw count | Screened | Hits used |
|---|---|---|---|---|
| kw1 | `filter=title_and_abstract.search:"word embedding" norm frequency` | 15 | 15 | Zipfian Whitening; Wannasuphoprasit 2023; Zhou–Bollegala 2022; Gatti–Günther 2026; RNN norm analysis 2022 (boundary) |
| kw2 | `… "vector length" "word frequency"` | 1 | 1 | Wilson–Schakel |
| kw3 | `… "norm" "word vectors" frequency` | 3 | 3 | none |
| kw4 | `… "embedding norm" "skip-gram"` | 0 | 0 | none |
| kw5 | `search=word vector norm word frequency skip-gram` | 3,669 | top 50 | Oyama; Valentini; Gittens (screened) |
| kw6 | `search=length of word vectors frequency word2vec` | 17,495 | top 50 | Schakel; Wilson |
| kw7 | `search=norm of word embedding information content` | 243,199 | top 50 | Oyama; **Amigó et al. 2025** |
| kw8 | `search=word embedding norm specificity` | 337,852 | top 50 | Oyama; Vilnis |
| kw9 | `search=embedding norm popularity item2vec` | 29 | 29 | none relevant |
| seed alt | `search=Oyama Yokoi Shimodaira norm word embedding` | 41 | 41 | Amigó 2025; Su–Ren–Veitch 2026; Yokoi 2024 (mean contextualised, boundary); Liu–Zhang–Wang 2020 (noise distributions) |

### A.5 Keyword sweeps — arXiv API (`export.arxiv.org/api/query`, 2026-11-14)

| Tag | `search_query` | Total | Relevant |
|---|---|---|---|
| ax1 | `abs:norm AND abs:"word embedding" AND abs:frequency` | 5 | Oyama; Zipfian Whitening; Zhou–Bollegala; Wannasuphoprasit |
| ax2 | `abs:"vector length" AND abs:word` | 4 | Wilson–Schakel |
| ax3 | `abs:norm AND abs:"skip-gram"` | 3 | Oyama; Zipfian Whitening |
| ax4 | `abs:norm AND abs:word2vec` | 8 | Event2Vec protein networks 2026 (DeepWalk norm–degree anticorrelation) |
| ax5 | `abs:"embedding norm" AND abs:specificity` | 3 | none |
| ax6 | `abs:Luhn AND abs:embedding` | 1 | none |
| ax7 | `abs:"information gain" AND abs:embedding AND abs:norm` | 3 | Oyama; Kurita 2023 |
| ax8 | `abs:norm AND abs:embedding AND abs:popularity` | 49 (40 screened) | NISER 2019; ShareChat 2023 (boundary); Semantics at an Angle 2025 |
| ax9 | `abs:"word vectors" AND abs:length AND abs:frequency` | 3 | Schakel; Wilson |
| ax10 | `abs:"norm" AND abs:"static word embeddings"` | 3 | Oyama |
| ax11 | `abs:norm AND abs:embedding AND abs:"word frequency"` | 4 | Oyama; Zipfian Whitening |

### A.6 Web searches (WebSearch tool, 2026-11-14) and outcome

1. `word2vec vector length norm word frequency inverted U "intermediate frequency"` (extended) — Wilson; Assylbekov; nothing new on inverted-U.
2. `"norm" word embeddings frequency GloVe fastText "vector length" analysis` — Valentini; Zhou–Bollegala; Kosar fastText slides (grey, not used); claim attributed to "Balodis & Deksne 2018" (fastText stop words near origin) — **UNVERIFIED** (source not found).
3. `Oyama Yokoi Shimodaira norm information gain follow-up 2024 2025 KL divergence word embedding norm` — no direct follow-up surfaced (Zipfian Whitening and Amigó 2025 found via OpenAlex instead).
4. `word2vec embedding norm rare words epochs subsampling "norm" frequency relationship training dynamics static word embeddings` (extended) — Arefyev 2018 figure; FRAGE; nothing on epoch sweeps.
5. `item2vec OR prod2vec OR song2vec embedding vector norm item popularity inverted U` — **no** norm–popularity curve for item2vec/prod2vec; ShareChat (batch-trained norms larger for high-impression items) and a 2026 SASRec paper (boundary, not SGNS).
6. `"word vector length" OR "embedding norm" polysemy concreteness word2vec norm predicts` — Probing-with-noise 2022 (GloVe norm carries syntactic/length info).
7. `"Neural embeddings of scientific mobility reveal the stratification of institutions in China" vector norm size` — located PDF; full text checked: **no norm analysis**.
8. `GloVe word vector norm versus word frequency plot bias terms absorb frequency` — no GloVe norm–frequency curve found.
9. `Balodis Deksne 2018 fastText stop words closer to origin vector norm Latvian` — paper not found → UNVERIFIED.
10. `LEAR specialising word vectors lexical entailment vector norm hypernym generality Vulić Mrkšić 2018` — LEAR (norm engineered to encode hierarchy).
11. `keyword extraction using word2vec vector norm "vector length" significance terms` — only Schakel–Wilson.
12. `"subsampling" OR "negative sampling exponent" effect on word2vec vector norms frequency rare words experiment` — **no** study measuring how subsampling or the noise exponent changes the norm–frequency curve.
13. `Vogelsang Heilbron "representational magnitude" word memorability embedding magnitude preprint` — bioRxiv 10.1101/2025.09.01.673067 (PDF download blocked; abstract-only).

WebFetch: `arxiv.org/html/2504.16318v4` (Semantics at an Angle — asked what norm evidence it reviews: only Oyama for static embeddings; no mention of a rise-then-fall curve); `sciendo.com/article/10.2478/jdis-2019-0010` → redirect → 404 (Shen 2019 full text not obtained); `cher.sustech.edu.cn/…56999.pdf` (He et al. 2024 full text, read for norm content).

### A.7 Backward citation (what the reference lists added)

- Wilson–Schakel §2 → **Vecchi, Baroni & Zamparelli 2011** (vector length vs semantic deviance; earliest length-as-signal precursor found).
- Schnabel §6 → **Turian, Ratinov & Bengio 2010** (rare-word embeddings stay near their small initialisation — the earliest statement of the exposure explanation).
- Oyama §2.1/App. G → Arefyev 2018; Pagliardini 2018; Khodak 2018; Kobayashi 2020; Herbelot & Ganesalingam 2013 (KL as semantic content); Arora et al. 2019 (implicit regularisation; conjectured mechanism).
- WRD §5.1 → Khodak 2018, Pagliardini 2018 (norm peaks at medium frequency).
- Zipfian Whitening §4.2 → explicit Arora-vs-SGNS sign contrast.
- Amigó §2.1 → misattribution to Levy & Goldberg 2014 (see card).

### A.8 Screening totals (approximate, duplicates not removed)

Titles screened ≈ 940 (forward ≈ 567; OA keyword ≈ 248; arXiv ≈ 77; seed searches ≈ 49). Abstracts read ≈ 70.
Full or targeted full-text reads: 33 PDFs (directories 01–39). Included as cards: 47 (30 full/targeted,
17 abstract-only, including boundary cards). Explicitly excluded after reading: Allen & Hospedales 2019
and Gittens et al. 2017 (no norm claim), He et al. 2024 (no norm analysis), Christophe et al. 2021
(monitors displacement, not norm).

---

## B. Genealogy

```
PRECURSORS
├─ Turian, Ratinov & Bengio 2010 (ACL P10-1040) — rare-word embeddings stay near small init (exposure idea, C&W/HLBL)
├─ Vecchi, Baroni & Zamparelli 2011 (W11-1301) — vector length of composed AN vectors lower for deviant phrases (SVD, count-based)
├─ Herbelot & Ganesalingam 2013 (P13-2078) — KL(p(·|w)||p(·)) as "semantic content"; ~80% hypernym ordering but ≤ frequency baseline
└─ Levy & Goldberg 2014 (NeurIPS) / Pennington et al. 2014 GloVe (D14-1162) — objective targets (w·c ≈ PMI−log k; GloVe uses W+W̃ and biases)

SEEDS AND DESCENDANTS
Schakel & Wilson 2015 [E] — SGNS norm vs tf rises then falls (hep-th); norm+tf as significance
├─ Wilson & Schakel 2015 [E, controlled] — CBOW: at fixed contexts, length ↑ with (log) freq; at fixed freq, length ↓ with noise; pure-noise word ≠ origin
│   ├─ Valentini et al. 2022/2023 [E] — frequency leaks into similarity even in shuffled corpora (direction, not norm)
│   └─ Liu et al. 2020 (norm-based curriculum, NMT) [E, use] — MISSTATES both Schakel papers (see card)
├─ Murray et al. 2023 (PNAS) [E + simulation] — same inverted-U for institution vectors (SGNS on trajectories)
│   ├─ SI: rising = exposure (walker-init control); falling = "not solely specificity"; heterogeneity matters
│   └─ He et al. 2024 (IPM) — cites Murray; NO norm analysis (checked)        [dead branch]
├─ Yokoi et al. 2020 WRD [E, use] — norm = word weight, direction = meaning (validated on STS)
│   └─ Oyama, Yokoi & Shimodaira 2023 [T (local, idealised) + E]
│       ├─ squared norm (whitened, centred) ≈ 2·KL(p(·|w)||p(·)); raw ‖u‖² linear in KL (R²=0.83)
│       ├─ App. G: inverted-U appears at 10 epochs, vanishes at 100 epochs  ← optimum vs optimisation split
│       ├─ Kurita et al. 2023 [T bound + E] — contrastive sentence encoders weight by info gain   [boundary]
│       ├─ Yokoi, Bao, Kurita & Shimodaira 2024 Zipfian Whitening [T] — uniform-prior (Arora/softmax) vs Zipfian-prior (SGNS) sign split
│       ├─ Amigó et al. 2025 [T sufficient conditions + E] — IC ∝ ‖w‖²; MISATTRIBUTES derivations (see card)
│       └─ Su, Ren & Veitch 2026 [T + E] — normalised contrastive: norm from optimisation equilibrium, flat in frequency   [boundary]
├─ Arefyev et al. 2018 [E] — skip-gram (Russian, 3 epochs): mostly rising, falls only at the top
├─ Pagliardini et al. 2018 sent2vec [E] — norm vs log f follows Luhn (mid-frequency peak)
└─ Asahara 2019; Klubička & Kelleher 2022; Vogelsang & Heilbron 2026; Gatti & Günther 2026 [E, norm as cognitive/linguistic signal]

Arora et al. 2016 RAND-WALK [T] — ‖v‖² ∝ log p(w) (monotone ↑); isotropy; partition-function concentration
├─ FORK (assumption attacked): Mu & Viswanath 2018 [E] — non-zero common mean, top PCs encode frequency → remove them
│   ├─ Gong et al. 2018 FRAGE [E + C] — rare/popular in different regions; rare stay near origin; adversarially remove
│   ├─ Khodak et al. 2018 à la carte [E] — learned transform shrinks frequent-word norms more than ABTT
│   └─ Yokoi et al. 2024 — centring/whitening must be frequency-weighted
├─ FORK (frequency not in norm): Assylbekov & Takhanov 2019 [T] — frequency in a separate factor; C = reflection of W (equal norms)
├─ CONTRADICTION (unremarked): Ethayarajh, Duvenaud & Hirst 2019 [T] — under exact SGNS + C=λW + p(w,w)=ρp(w): λ‖y‖² = log ρ − log p(y) − log k (‖·‖² ↓ in log p)
├─ Zhou & Bollegala 2022 [E] — sense embeddings: log f vs ‖s‖² r≈0.44 "confirms Arora" (tiny corpus, short training)
└─ RECONCILED (theory-level): Zipfian Whitening 2024 — base measure decides the sign

Mimno & Thompson 2017 [E] — SGNS W in a narrow cone, C anti-aligned; set by #negatives; GloVe direction frequency-structured
├─ Schnabel et al. 2015 (sibling, earlier) [E] — frequency linearly decodable from normalised directions
└─ Valentini et al. 2023 [E]

Variance/generality FORK (different carrier): Vilnis & McCallum 2015 [E] — Gaussian variance ↑ for general/polysemous words
Hierarchy-by-design FORK: Vulić & Mrkšić 2018 LEAR [method] — norm engineered to encode WordNet depth
Optimisation-theory BOUNDARY: Karkada et al. 2025 [T] — tied, symmetrically reweighted quartic word2vec; frequency heterogeneity removed by Setting 3.1
Non-text SGNS: Murray 2023; Shen et al. 2019 (node2vec journals: norm ~ diversity) [abstract-only]; Event2Vec-vs-DeepWalk 2026 (norm–degree anticorrelation) [abstract-only]
```

---

## C. Paper cards

Cards are grouped: C.1 precursors; C.2 seeds; C.3 norm/frequency observations and replications;
C.4 theory; C.5 norm-as-signal uses; C.6 norm/direction-as-nuisance; C.7 non-text SGNS; C.8 boundary.

### C.1 Precursors

**[P1] Turian, Ratinov & Bengio (2010).** Word representations: a simple and general method for semi-supervised learning. ACL 2010, Anthology P10-1040.
- Model/settings: C&W and HLBL neural LMs; C&W embeddings initialised uniformly in [−0.01, 0.01], learning rate ~1e-6–1e-7.
- Claim type: **C** (back-of-envelope).
- Geometric statement: rare-word embeddings (≈143 updates/epoch) remain concentrated near zero, i.e., near their initialisation (§7.x, footnote 2; and §7.4 discussion). W/C distinction not applicable.
- Assumptions: small init, tiny learning rate.
- Evidence: argument from update counts; no norm plot.
- Read depth: targeted (lines on initialisation and rare-word errors).
- Critique: the earliest "exposure" explanation of small rare-word norms; later cited by Schnabel et al. 2015 for "rare words might have shorter vectors". Not about SGNS.

**[P2] Vecchi, Baroni & Zamparelli (2011).** (Linear) maps of the impossible: capturing semantic anomalies in distributional space. Workshop on Distributional Semantics and Compositionality, Anthology W11-1301.
- Model: SVD of count matrices; composed adjective–noun vectors (add, mult, linear map).
- Claim type: **E**.
- Geometric statement: semantically deviant AN composites have shorter composed vectors than acceptable ones (length as one of three cues).
- Evidence: a few hundred human-labelled ANs. Read depth: targeted (cited by Wilson–Schakel §2; length sections grepped).
- Critique: composed vectors, count-based model; relevant only as the first "length = meaningfulness" observation.

**[P3] Herbelot & Ganesalingam (2013).** Measuring semantic content in distributional vectors. ACL 2013 (short), Anthology P13-2078.
- Model: count-based context vectors (2000 most frequent contexts).
- Claim type: **E**.
- Statement: KL(p(·|w)‖p(·)) as a measure of "semantic content"; ~80% precision on hyponym–hypernym ordering **but did not beat a plain frequency measure** (abstract).
- Read depth: targeted (abstract, §1, §5).
- Critique: the information-gain quantity Oyama later ties to SGNS norms; already shows the frequency confound that dogs every later test.

### C.2 Seeds

**[S1] Schakel & Wilson (2015).** Measuring word significance using distributed representations of words. arXiv 1508.02297.
- Model/settings: word2vec C tool, **skip-gram** with negative sampling (`-cbow 0 -size 100 -window 10 -negative 5 -hs 0 -sample 1e-4 -iter 20 -min-count 1`, footnote 8); hep-th titles+abstracts (≈29k papers, 3.2M tokens, 44k types, half hapaxes). Factor: **W** (syn0, the tool's output). One run; no seed reported.
- Claim type: **E** + **C** (averaging explanation).
- Geometric statement: in the v–tf scatter (Fig. 3, log tf axis), the band of lengths at given tf "shifts upwards" with tf and reverses "around a frequency of about 30" (§3.3); function words/punctuation have short vectors (Table 3), months with fixed context get longer with tf (Table 2, Fig. 2), "may" (polysemous) is short. Mean vector is non-zero (length 1.37; cosine histogram centred at 0.23, §3.1). Direction carries semantics; length + tf proposed as significance.
- Assumptions: none formal; heuristic that updates from diverse contexts point in different directions and average out.
- Evidence strength: single small domain corpus, one hyperparameter setting (authors' own §4 caveat), visual.
- Read depth: **full**.
- Critique: the original inverted-U. Its explanation for both branches is verbal; the rising branch is described as "small-frequency words tend to be used consistently", not as an optimisation effect. With `-iter 20` on 3.2M tokens and min-count 1, the low-frequency regime is exactly where Oyama App. G later shows under-training dominates (my inference).

**[S2] Wilson & Schakel (2015).** Controlled experiments for word embeddings. arXiv 1510.02675 (v2).
- Model/settings: word2vec **CBOW**, dim 100, 5 negatives, window 10, min-count 128, 10 passes, **no subsampling** (to expose frequency), SVN rev. 42; Wikipedia Oct-2013 subset (463k pages, 482M words, 81,117 types). Factors: **syn0 and syn1neg** both plotted (Figs 4, 7). Code: github.com/benjaminwilson/word2vec-norm-experiments.
- Claim type: **E** (controlled corpus interventions).
- Geometric statements:
  - Frequency experiment (§4): each chosen word replaced by pseudowords CAT_i with geometric frequencies (p=½, n=20) sharing one context distribution. Length (syn0) increases with frequency, "approximately linear" per word on a **log** frequency axis (Fig. 4, x from 10² to 10⁸); lines rarely cross. Direction drifts smoothly with frequency (Fig. 3).
  - VOID, a token inserted uniformly at random (context distribution = unigram, so KL = 0): length ≈ 2.5 **constant across frequency**, direction constant for well-sampled members (§4.3.2).
  - Noise experiment (§5): at fixed frequency, length decreases roughly linearly with the proportion of occurrences drawn from the unigram (noise) distribution (Fig. 7); the pure-noise member points ~perpendicular to the clean one.
  - The pure-noise point is not the origin (§6).
  - syn0 and syn1neg have "very different properties" (§6) — not further described.
- Assumptions: that pseudoword replacement isolates frequency (it also splits the original word's occurrences among family members; my note).
- Evidence strength: best-controlled study in the lineage, but one model (CBOW), one setting, one run, a handful of words (Tables 2–3), visual.
- Read depth: **full**.
- Critique: (i) "Linear in frequency" in the abstract means linear in log frequency on the plot; at least one later paper (Valentini 2023 intro) flattens this into a generic "frequency correlates with norm". (ii) In CBOW, syn0 is the **averaged-input** (context-role) factor, so it is not the same role as SGNS's W (my note). (iii) My inference: if the converged objective made ‖u‖² ≈ 2KL_empirical (Oyama), the low-frequency members of a pseudoword family would have *larger* norms (their empirical KL is inflated by sampling noise); Wilson–Schakel observe the opposite, so their frequency effect at 10 epochs is most plausibly an optimisation (exposure) effect, not a property of the optimum. The VOID result (no frequency effect at KL=0) is consistent with a multiplicative "exposure × signal" picture, but no one has tested that.

**[S3] Arora, Li, Liang, Ma & Risteski (2016).** A latent variable model approach to PMI-based word embeddings (RAND-WALK). TACL 4, DOI 10.1162/tacl_a_00106; arXiv 1502.03520 v8.
- Model: generative log-linear model p(w|c_t) ∝ exp⟨v_w, c_t⟩ with a slowly drifting discourse vector c_t uniform on the sphere; **one vector per word** (no W/C split). Word vectors v = s·v̂, v̂ spherical Gaussian, scalar s bounded (§2 "Model details").
- Claim type: **T** (Lemma 2.1 partition-function concentration; Theorem 2.2; Corollary 2.3 for window q).
- Geometric statement: Eq. (2.4) log p(w) = ‖v_w‖²/(2d) − log Z ± ε; Eq. (2.3) log p(w,w') = ‖v_w+v_w'‖²/(2d) − 2 log Z ± ε; (2.5) PMI = ⟨v_w,v_w'⟩/d ± O(ε). Squared norm is **linear and increasing in log frequency**; frequency is carried entirely by the norm, direction is isotropic.
- Assumptions: isotropic prior, slow random walk, window 2 (extended loosely), constant Z, ε small relative to norms (Remark 1 admits PMI error can be comparable to signal).
- Evidence: §5 Fig. 2: squared norm vs ln frequency, Pearson 0.75, on the authors' **SN** vectors (objective fits log X_ww' ≈ ‖v_w+v_w'‖² − C, AdaGrad lr 0.05, 100 iterations, Wikipedia 3B tokens, min count 1000, vocab 68,430, window 10). Partition-function concentration also checked for word2vec/GloVe (Fig. 1), but the norm–frequency law was **not** tested on SGNS/GloVe norms.
- Read depth: **targeted** (§1, §2 incl. model details and Thm 2.2, §2.1 proof sketch of Lemma 2.1, §3 SN objective, §5).
- Critique: the test is close to circular: SN is derived from (2.3), whose marginal is (2.4), and min count 1000 removes the rare tail where SGNS norms rise. My inference: within RAND-WALK, larger ‖v‖ also tilts p(·|w) more, so KL and frequency increase *together*; the model therefore cannot represent high-frequency/low-specificity words (stop words) and cannot produce a falling branch. Mu & Viswanath (2018 App. A) show its isotropy assumption fails for trained embeddings.

**[S4] Mimno & Thompson (2017).** The strange geometry of skip-gram with negative sampling. EMNLP 2017, DOI 10.18653/v1/D17-1308.
- Model/settings: SGNS and GloVe on text8; K=50, vocab ≈70k, window 5; sweeps of negatives S=1..15 (10 inits each), window 5–20, K up to 500. Factors: **W and C separately**.
- Claim type: **E**.
- Geometric statements: SGNS W vectors occupy a narrow cone with large positive inner product to the mean (Fig. 2), mostly a single orthant (Fig. 4); C vectors point away from the W mean (Fig. 5); the W–mean inner product grows with S (Fig. 6) and slightly with K (Fig. 8). Frequency category has little effect on SGNS inner products with the (frequency-balanced) mean except rare words; GloVe shows strong frequency structure (low-frequency words opposed to the mean; frequent words cohesive) (§3). Explanation: early training is dominated by negatives (S times more weight when σ≈0.5), pushing W and C apart.
- Evidence: real data, 10 inits per setting; norms not reported.
- Read depth: **full**.
- Critique: establishes that the dominant common direction is set by the negative-sampling objective (not semantics) and differs between W and C — directly relevant to which factor's norm one measures. Says GloVe returns the *mean* of W and W̃; Pennington et al. §4.2 say they use the *sum* (irrelevant for direction, a factor 2 for norms).

**[S5] Mu & Viswanath (2018).** All-but-the-top: simple and effective postprocessing for word representations. ICLR 2018; arXiv 1702.01417.
- Models: published word2vec (GoogleNews), GloVe (Common Crawl; released vectors are W+W̃), RAND-WALK, TSCCA; self-trained CBOW and skip-gram (Wikipedia). Factor: released "word" vectors.
- Claim type: **E** (+ a relaxed generative model in App. A).
- Geometric statements: common mean vector with norm ≈ 1/6–1/2 of the average word-vector norm (Table 1: e.g., word2vec 2.04 vs 0.69; GloVe 8.30 vs 3.15; SG 2.32 vs 1.25; CBOW 1.14 vs 0.29); after centring, variance concentrated in top D≈d/100 PCs; the top-2 PC coefficients "encode frequency" (Fig. 2, visual only). Removing mean + top D components improves similarity/analogy/STS (Tables 3–7) and makes Z(c) more constant (Fig. 3, Table 2).
- Read depth: **targeted** (§1–2, Table 1, Fig. 2 text, App. A summary).
- Critique: the frequency claim is a scatter plot without a statistic or frequency-controlled test; the method removes *directions*, which also changes norms (Khodak et al. Fig. 1 show ABTT mainly shrinks very frequent words' norms). No check that what is removed is *only* frequency (the top directions may also carry the KL signal Oyama links to norm — untested; my note).

**[S6] Oyama, Yokoi & Shimodaira (2023).** Norm of word embedding encodes information gain. EMNLP 2023, DOI 10.18653/v1/2023.emnlp-main.131; arXiv 2212.09663 v3.
- Model/settings (App. A, Table 5): own SGNS implementation of Mikolov's objective; text8 (N=17.0M, |V|=254k), d=300, **100 epochs**, window h=10, ν=5 negatives, q ∝ n^{3/4}, lr 0.025 linearly decayed to 1e-4, **min count 1**, u initialised U[−0.5,0.5]/d, v initialised 0. Also Wikipedia dump (N=2.4B, |V|=6.45M) at 100 and 10 epochs (App. G); pretrained fastText (5 epochs) and SGNS of Li et al. 2017 (2 epochs, 500-d) (App. H); four transformer LMs (§5, App. I, boundary). Factor: **W** (u_w); C (v) enters as sufficient statistics and in the metric G.
- Claim type: **T** (local information-geometric approximation) + **E**.
- Geometric statement (§3–4): assume the SGNS optimum p(w'|w) = ν q(w') e^{⟨u_w, v_w'⟩} (Eq. 4) holds exactly, embed it in the exponential family (Eq. 5), assume the unigram is itself representable as p(·|u₀) (Eq. 10); a second-order expansion (Eq. 9) gives 2KL(w) ≃ (u_w−u₀)ᵀG(u_w−u₀) (Eq. 11), with G = Cov_{p(·)}(v). Replacing u₀ by the frequency-weighted mean ū (App. K argument) and whitening ũ = G^{1/2}(u−ū) gives **2KL(w) ≃ ‖ũ_w‖²** (Eq. 14).
- Empirical: raw ‖u_w‖² is linear in KL(w) (text8: R²=0.831 fitted on 1,820 words with n_w>10³, slope 0.048, Fig. 1); Eq. 11 with u₀ from {the, of, and}: slope 0.909 (Fig. 2); Eq. 12/14: slope 1.384 (Fig. 3). Norm relates more strongly to KL than to entropy H(w) or self-information −log p(w) (App. B, Figs 7–8). Wikipedia 100 epochs: R²=0.665 (Fig. 10). Pretrained fastText R²=0.693, pretrained SGNS R²=0.473, both only for words with n ≥ 10⁴ (Fig. 12).
- **Turnover-relevant result (App. G, Figs 10–11; I inspected the rendered page):** Wikipedia, 100 epochs: ‖u_w‖² vs n_w is **monotone decreasing** from n_w≈10 (‖u‖²≈60–100) to n_w≈10⁶ (≈0–20). Same data, **10 epochs**: an **inverted-U** with peak near n_w≈10², and words with n_w<100 have reduced norms while their KL stays high. The authors call the low-frequency shape the one seen in Schakel & Wilson, Arefyev, Pagliardini and Khodak, and attribute it to "insufficient optimization epochs", conjecturing implicit regularisation (citing Arora, Cohen, Hu & Luo 2019).
- Frequency bias (§6): KL(w) itself is inflated for rare words by finite-sample error; estimated by 10 shuffled corpora or the lower-3-percentile of KL per log-frequency bin (Fig. 5); bias-corrected ΔKL and Δ‖u‖² (lower-3-percentile only; embeddings were not retrained on shuffled corpora) used in tasks.
- Tasks (§7): keyword extraction uses n_w·KL(w) (embeddings not used, documents too short); proper nouns vs verbs/adjectives ROC-AUC: n_w 0.519/0.543, raw ‖u‖² 0.656/0.626, **Δ‖u‖² 0.842/0.728** (Table 3); hypernym direction: n_w 50.00 avg, raw ‖u‖² 59.48, **Δ‖u‖² 68.84** (Table 4).
- Assumptions: perfect optimisation (stated in Limitations), local (second-order) closeness to u₀, u₀ ≈ ū, independent-coordinate random-vector heuristics in App. K.
- Evidence strength: strongest quantitative norm–property link in the lineage; one main corpus + one replication; single runs; no seeds or CIs; epoch effect shown at only two values on one corpus.
- Read depth: **full** (main text; App. A, B, G, H; App. K skimmed).
- Critique: (i) The theory is about the optimum; the paper itself shows real training (10 epochs, or pretrained 2–5-epoch vectors) departs from it at low frequency. (ii) At convergence rare words get the largest norms partly because their *empirical* KL is inflated by sampling noise (§6) — so the converged falling branch partly encodes estimation noise, not semantics. (iii) Raw ‖u‖² slope (0.048) is far from the theoretical 1 (whitening/centring matter; Fig. 2–3). (iv) This paper already contains, qualitatively, the "rising branch = optimisation, falling branch = objective" split that the user's project proposes; it does not give a quantitative law for where the peak sits.

**[S7] Murray, Yoon, Kojaku, Costas, Jung, Milojević, Yan & Ahn (2023).** Unsupervised embedding of trajectories captures the latent structure of scientific migration. PNAS 120 e2305414120, DOI 10.1073/pnas.2305414120; arXiv 2012.02785 v3. (Author list as on arXiv v3 header; verify for bibliography.)
- Model/settings (Methods): gensim SGNS on affiliation trajectories; d=300, **window w=1**, **noise exponent γ=1.0**, k=5, f_min=50, α=0.025, **5 epochs**; factor **W** ("in-vector"). 6,580 organisations.
- Claim type: **E** + simulation + **C**.
- Geometric statement (main text near Fig. 5): US organisation norm rises roughly with number of researchers up to ~1,000, then falls (prestigious research universities have smaller norms); "almost universal" across countries (Fig. 5b, S30), country-level variation (S15, Table S2). Correlation between vector size and "expected connectedness" R²=0.17.
- SI S16: synthetic 5-step random walks on the weighted co-occurrence network reproduce the inverted-U when walkers start ∝ size (Fig. S32a); uniform starting positions give "far more uniform" norms but a falling trend among large institutions remains (S32b) → rising branch attributed to update frequency. Model networks (configuration model, BA, perfectly nested) give concave shapes; a regular tree does not → falling branch linked to degree heterogeneity; specificity "not the sole mechanism"; hierarchy-distortion not supported.
- Read depth: **targeted** (main norm paragraphs, Methods hyperparameters, SI S15–S16, Fig. S29–S33 captions).
- Critique: the uniform-walker control changes the visit distribution only at step 0 (later steps still follow degree), so exposure is reduced, not equalised (my note). Single setting, no seeds reported. SI text refers to model-network panels as "Fig. S32a–d" while the caption numbering is S33 (internal inconsistency). The SI references for "[48]–[52]" do not resolve in the arXiv v3 text I read. The γ=1 setting matters for the graph-theory branch (other researcher).

### C.3 Norm–frequency observations and replications (static text)

**[R1] Arefyev, Ermolaev & Panchenko (2018).** How much does a word weigh? Weighting word embeddings for word sense induction. Dialogue 2018; arXiv 1805.09209.
- Settings: skip-gram, window 10, dim 200, **3 epochs**, min count 5, Russian Librusec (150 GB), 3M-word vocab. Factor: W.
- Claim: **E**. Fig. 1 (1,000 random words): strong positive frequency–norm correlation, failing "only for the most frequent words which are few" (§2.1.1). Unnormalised vectors worked better for WSI.
- Read depth: targeted. Critique: rising-dominant regime with turnover pushed to the top of the range; consistent with a short training budget on a huge vocabulary (my inference).

**[R2] Pagliardini, Gupta & Jaggi (2018).** Unsupervised learning of sentence embeddings using compositional n-gram features (sent2vec). NAACL 2018, DOI 10.18653/v1/N18-1049; arXiv 1703.02507.
- Model: sent2vec unigram model (CBOW-like over whole sentences, with subsampling), Toronto books.
- Claim: **E**. Fig. 1 (left): L2 norm vs log f down-weights both frequent and rare tokens, "roughly" following Luhn's mid-frequency hypothesis (final discussion).
- Read depth: targeted. Critique: replication of the inverted-U outside SGNS; qualitative.

**[R3] Liu, Lai, Wong & Chao (2020).** Norm-based curriculum learning for neural machine translation. ACL 2020, DOI 10.18653/v1/2020.acl-main.41; arXiv 2006.02014.
- Settings: fastText **default** settings on BPE-segmented (32K merges) WMT'14 En source side. Factor: W.
- Claim: **E** (+ use). Fig. 1: rare (by rank, top-20K) and "significant" words have higher norms (monotone falling over that range); sentence difficulty = sum of word norms; BLEU gains.
- Read depth: targeted (§3.1, §5).
- Critique — **misstatement**: §3.1 says Schakel & Wilson found norm increases as frequency decreases (omits the rising branch) and that in Wilson & Schakel "the vector of a context-insensitive word is assigned a higher norm" (the controlled result is the reverse: noise lowers length); §5 then states the correct direction ("insensitive to context … low norm"). BPE removes the rare tail, which is why only a falling branch appears (my inference).

**[R4] Zhou & Bollegala (2022).** On the curious case of ℓ2 norm of sense embeddings. Findings of EMNLP 2022, DOI 10.18653/v1/2022.findings-emnlp.190; arXiv 2210.14815.
- Settings (App. A.1): GloVe-sense (window 10, d=300, lr 0.05, 30 epochs) and SGNS-sense (gensim, min_count 1, d=300, other defaults — i.e., 5 epochs) trained on SemCor sense-tagged tokens. Factor: W.
- Claim: **T** (claimed transfer of Arora Eq. 2.4 to senses via an isomorphic sense random walk) + **E**: log f(s) vs ‖s‖², Pearson 0.437 (GloVe-sense), 0.440 (SGNS-sense) (Figs 4–5). ‖s‖ useful as a feature for MFS, WiC, WSD.
- Read depth: **full**.
- Critique: "confirms" Arora in a tiny-corpus, short-training regime where any exposure effect would also give a positive correlation; no frequency-matched or training-length control; transferring RAND-WALK (log-joint model) to SGNS ignores Zipfian Whitening's sign distinction. Also notes the relation fails for BERT-based sense embeddings (App. B).

**[R5] Amigó, Ghajari, Benito-Santos & de la Fuente Rodríguez (2025).** On the correspondence between the squared norm and information content in text embeddings. Findings of EMNLP 2025, DOI 10.18653/v1/2025.findings-emnlp.734.
- Settings: pretrained word2vec (GoogleNews) and GloVe 6B (300-d); 5,000 most frequent Brown-corpus words; IC = −log p(w) from Brown.
- Claim: **T** (two sufficient conditions: monotone norm–information relation; independent dimensions) + **E**: raw correlations "very low"; after binning words by IC interval and averaging, Pearson(IC, ‖w‖²) = 0.997 (word2vec), 0.989 (GloVe) (Table 2).
- Read depth: targeted (§1–2, §5.1–5.2, Table 2).
- Critique — **misattributions**: attributes IC ∝ ‖w‖² at word level to Levy & Goldberg 2014 (whose result is w·c = PMI − log k, a W–C product, not a norm); writes ⟨w_x, w_x⟩ = ‖w_x‖² ≃ PMI(x,x) = I(x), which requires tied W=C and p(x,x)=p(x); cites "Arora et al. (2019)" for the generative model, and implies RAND-WALK supports the correspondence, whereas Arora Eq. (2.4) makes ‖v‖² *increase* with log p, i.e., *decrease* with IC. Empirically, correlations of ~10 bin means are ecological and range-restricted to frequent words (the falling-branch region), with frequencies from a different corpus than training.

### C.4 Theory of what the norm should encode

**[T1] Ethayarajh, Duvenaud & Hirst (2019).** Towards understanding linear word analogies. ACL 2019, DOI 10.18653/v1/P19-1315; arXiv 1810.04882.
- Model: SGNS (and GloVe) assumed to factorise shifted PMI with no reconstruction error; Lemma 2 aligns context and word spaces, y_c = λy.
- Claim: **T**. Corollary 1 (§4.1) derivation contains λ‖y‖² = PMI(y,y) − log k with the assumption p(w,w) = ρ p(w), hence **λ‖y‖² = log ρ − log p(y) − log k**: squared norm *decreases* linearly in log frequency (λ>0, §4.3). Corollary 2: addition down-weights the more frequent word.
- Read depth: targeted (§3.3–4.3).
- Critique: the norm statement is an intermediate step, not a headline; it rests on two strong assumptions (exact factorisation with C=λW; self-co-occurrence ∝ frequency). Its sign is **opposite** to Arora's Eq. (2.4); I found no paper that notes the contradiction. It agrees in sign with Oyama's 100-epoch falling curve and with self-PMI being large for rare words.

**[T2] Assylbekov & Takhanov (2019).** Context vectors are reflections of word vectors in half the dimensions. JAIR 65, DOI 10.1613/jair.1.11368; arXiv 1902.09859.
- Claim: **T** (Theorem 1, under Assumptions 1–3: PMI matrix ≈ random symmetric Gaussian ensemble ⇒ c_i = reflection of w_i in ≈ half the coordinates). Word frequency enters via a separate factor p_i, "not mapped to vector lengths" (§1); hence ‖c_i‖ = ‖w_i‖ under the theorem.
- Read depth: targeted (abstract, §1–2).
- Critique: a deliberate fork from Arora's norm–frequency coupling; the equal-norm W/C prediction is at odds with Mimno's observation that C mirrors W with an opposite mean (both can hold in different coordinates; untested on norms; my note).

**[T3] Yokoi, Bao, Kurita & Shimodaira (2024).** Zipfian Whitening. NeurIPS 2024, DOI 10.52202/079017-3885; arXiv 2411.00680.
- Claim: **T** + **E**. Word-embedding models are classified by the base measure of an exponential family: "uniform prior" (softmax/RAND-WALK) vs "Zipfian prior" (SGNS, logit-adjusted losses). §4.2: under the uniform prior, long vectors ↔ frequent (uninformative) words (Arora Eq. 2.4); under the Zipfian prior, long vectors ↔ informative words. **Theorem 1** (refined Oyama Eq. 12): if w(t) ≡ c(t) (weight tying) and Σ p(t)w(t)=0 (Zipfian-centred), then ‖w(t)‖²_{G(t)} ≈ 2KL(p(·)‖p(·|t)), G(t)=Σ p(t'|t)c(t')c(t')ᵀ (App. F proof). Fig. 3: for the top-500 GloVe words, Zipfian whitening makes −log p(w) visible in the norm; uniform whitening does not.
- Read depth: targeted (§1, §4.1–4.2, Theorem 1 statement, Fig. 3 caption).
- Critique: the only paper found that **reconciles Arora's monotone-in-frequency prediction with SGNS's specificity-tracking norms** — they predict opposite signs because they factorise different targets (my paraphrase: log-joint vs PMI-type). Theorem 1 assumes tied factors (untrue for standard SGNS) and uses the reverse KL direction (equivalent to second order). Small transcription slips: the text says RAND-WALK norms are "proportional to word frequency", and Eq. (12) writes ‖w‖² ≈ 2d log p(w) − 2Z, whereas Arora's (2.4) gives ‖v‖² = 2d(log p(w) + log Z) (squared norm, log frequency). Neither branch of the turnover is addressed.

**[T4] Kurita, Kobayashi, Yokoi & Inui (2023).** Contrastive learning-based sentence encoders implicitly weight informative words. Findings of EMNLP 2023, DOI 10.18653/v1/2023.findings-emnlp.729; arXiv 2310.15921. **Boundary** (contextual encoders).
- Claim: **T** (Theorem 1: in a lower bound of the optimal contrastive objective, word-embedding norm reflects information gain) + **E** (Integrated Gradients/SHAP weights vs info gain and self-information).
- Read depth: abstract + theorem location. Critique: carries Oyama's KL reading into contrastive sentence encoders; bound-based, not an equality.

### C.5 Norm (or variance) used as a signal

**[U1] Vilnis & McCallum (2015).** Word representations via Gaussian embedding. ICLR 2015; arXiv 1412.6623.
- Model: Gaussian word embeddings (diagonal/spherical covariance) trained with expected-likelihood/KL energies; 50-d.
- Claim: **E**. Variance (determinant of covariance) larger for general/polysemous words and smaller for specific ones (Table 2, §6); "not merely an artifact" of frequency, argued from words whose frequency rank and variance rank differ most (qualitative). Entailment evaluation (Fig. 3).
- Read depth: targeted. Critique: a different carrier (variance, not norm) for the same latent property (generality ~ low specificity). No quantitative frequency control.

**[U2] Yokoi, Takahashi, Akama, Suzuki & Inui (2020).** Word rotator's distance. EMNLP 2020, DOI 10.18653/v1/2020.emnlp-main.236; arXiv 2004.15003.
- Models: pretrained GloVe, word2vec, fastText (and post-processed variants). Factor: released vectors.
- Claim: **E** + hypothesis: norm = importance weight in additive composition; angle = dissimilarity (§5.1). Evidence: STS performance of additive composition drops when norms are removed (§7.1, Table 2a); "vector converters" (ABTT, SIF, common-component removal) raise the norm's contribution (Table 2b); cosine best for word similarity (Table 3).
- Read depth: targeted (§5–7).
- Critique: validation is downstream-task performance, not a test that the norm equals a specified latent quantity. Cites Khodak et al. 2018 for "fine-tuned word vectors have larger norms for medium-frequency words"; Khodak's Fig. 1 actually plots the *ratio* of norms after the à-la-carte transform vs count — a loose citation (Pagliardini 2018 does support the mid-frequency profile).

**[U3] Khodak, Saunshi, Liang, Ma, Stewart & Arora (2018).** A la carte embedding. ACL 2018, DOI 10.18653/v1/P18-1002; arXiv 1805.05388.
- Claim: **E**. Fig. 1: ratio of embedding norms after transformation vs word count — ABTT affects mostly very frequent words; the learned à-la-carte linear map removes components also from less common words (§3).
- Read depth: targeted (Fig. 1 caption, §3.1). Critique: evidence that post-processing reshapes the norm–frequency curve; no raw curve.

**[U4] Vulić & Mrkšić (2018).** Specialising word vectors for lexical entailment (LEAR). NAACL 2018, DOI 10.18653/v1/N18-1103; arXiv 1710.06371.
- Claim: method — an asymmetric distance adjusts norms so they reflect WordNet hierarchy (supervised post-processing). Read depth: **abstract-only**. Critique: norm-as-hierarchy by design, not a property of SGNS training.

**[U5] Asahara (2019).** Surprisal through word embeddings (in Japanese). J. Natural Language Processing 26(3), DOI 10.5715/jnlp.26.635.
- Claim: **E** — norms of bunsetsu vectors composed from skip-gram embeddings contribute to modelling Japanese reading times. Read depth: **abstract-only**.

**[U6] Klubička & Kelleher (2022).** Probing with noise: unpicking the warp and weft of embeddings. BlackboxNLP 2022, DOI 10.18653/v1/2022.blackboxnlp-1.34; arXiv 2210.12206.
- Claim: **E** — noise-ablation probing finds GloVe stores syntactic and sentence-length information in the norm (BERT: contextual incongruity). Read depth: **abstract-only**.

**[U7] Vogelsang & Heilbron (2026).** Representational magnitude as a geometric signature of image and word memorability. J. Memory and Language, DOI 10.1016/j.jml.2026.104784; bioRxiv 10.1101/2025.09.01.673067.
- Claim: **E** — word-embedding magnitude predicts recognition memorability across three datasets, "independent of word frequency, valence, or length" (abstract). Embedding model not stated in abstract. Read depth: **abstract-only** (PDF download blocked).

**[U8] Gatti & Günther (2026).** Zero-shot pseudowords memorability via representational content analysis. Psychon. Bull. Rev., DOI 10.3758/s13423-026-02875-x.
- Claim: **E** — subword (fastText-type, inferred from "bags of character n-grams") embeddings map linearly to memorability; generalises to pseudowords. Norm specifically? Not stated in abstract. Read depth: **abstract-only**.

### C.6 Norm/direction treated as a nuisance

**[N1] Schnabel, Labutov, Mimno & Joachims (2015).** Evaluation methods for unsupervised word embeddings. EMNLP 2015, DOI 10.18653/v1/D15-1036 (OA W2252211741).
- Claim: **E** (§6). Logistic regression on **length-normalised** vectors predicts frequent vs rare (thresholds 100–50,000); GloVe and TSCCA ≈100% up to threshold 1000; C&W improves with threshold; classifier direction changes smoothly with threshold (Fig. 3). Nearest-neighbour rank follows a power law in frequency rank for C&W (Fig. 4). They normalised because "rare words might have shorter vectors" from fewer updates (citing Turian 2010).
- Read depth: targeted (§6). Critique: shows frequency is in the **direction**, not only the norm; GloVe and CBOW differ "vastly", so the effect is model-specific, not a property of language.

**[N2] Levy, Goldberg & Dagan (2015).** Improving distributional similarity with lessons learned from word embeddings. TACL 3, DOI 10.1162/tacl_a_00134.
- Claim: **E**. Treats W+C ("adds first-order similarity"), eigenvalue weighting, row L2 normalisation, subsampling and context-distribution smoothing as hyperparameters (§3); standard evaluation normalises rows, discarding norms.
- Read depth: targeted. Relevance: the field's default evaluation removes norm information; W vs W+C is an explicit choice.

**[N3] Gong, He, Tan, Qin, Wang & Liu (2018).** FRAGE: frequency-agnostic word representation. NeurIPS 2018; arXiv 1809.06858.
- Models: word2vec (GoogleNews) and Transformer (WMT14); popular = top 20%.
- Claim: **E** + **C**: rare and popular words lie in different subregions (SVD projection, Fig. 1c–d); >85–90% of rare words' neighbours are rare; explanation: popular words' embeddings move about twice as far during training as rare ones', so rare words stay near the origin (§3 "Explanation"). Adversarial discriminator removes frequency information.
- Read depth: targeted (§1–3). Critique: exposure explanation stated from an unreported "study"; addresses only the rising side; frequency-removal assumes frequency information is purely harmful.

**[N4] Valentini, Sosa, Fernandez Slezak & Altszyler (2023).** Investigating the frequency distortion of word embeddings and its impact on bias metrics. Findings of EMNLP 2023, DOI 10.18653/v1/2023.findings-emnlp.9; arXiv 2211.08203 (companion: Findings EMNLP 2022, DOI 10.18653/v1/2022.findings-emnlp.373).
- Claim: **E** — SGNS, GloVe, fastText give higher cosine similarity between high-frequency words; the pattern persists in **randomly shuffled corpora** and across hyperparameters → an artefact of training, not semantics.
- Read depth: targeted (abstract, §1–3). Critique: the shuffled-corpus design (KL ≈ 0 up to sampling noise) is exactly the null needed to isolate exposure effects on **norms**, but they measured cosines only. Intro flattens Wilson–Schakel/Arora into "frequency correlates with norm".

### C.7 SGNS on non-text sequences

- **Murray et al. 2023** — see [S7].
- **[X1] Shen, Chen, Yang & Wu (2019).** Node2vec representation for clustering journals and as a possible measure of diversity. J. Data and Information Science, DOI 10.2478/jdis-2019-0010. **E**: "the norm of the vector can be seen as an indicator of the diversity of journals" (abstract). Direction of the relation and node2vec settings not obtained (full text 404). Read depth: **abstract-only**.
- **[X2] Event Embedding of Protein Networks (2026).** arXiv 2604.00911. Event2Vec vs a DeepWalk/word2vec baseline on STRING random walks (64-d); reports a "norm–degree anticorrelation" shared by both (abstract). Read depth: **abstract-only**. Authors not recorded (abstract fetched without author list) — check before citing.
- **[X3] He, Huang, Tian, Xiang & Ma (2024).** Neural embeddings of scientific mobility reveal the stratification of institutions in China. IPM 61:103702, DOI 10.1016/j.ipm.2024.103702. Full text checked: **no** analysis of embedding norm vs size (L2 appears only inside a positional index). Not a replication.
- **Mol2vec (Jaeger, Fulle & Turk 2018, JCIM, DOI 10.1021/acs.jcim.7b00616)**: cites Schakel; Murray SI says a norm phenomenon "has also been observed in the field of chemistry". Whether Mol2vec makes a norm claim is **UNVERIFIED** (abstract silent; full text not read).
- **item2vec/prod2vec**: no norm–popularity curve found (A.6 query 5). Recommender boundary: NISER (arXiv 1909.04276) links GNN session-recommender popularity bias to embedding norms; ShareChat (arXiv 2312.15265) reports larger norms for high-impression items under batch training — both abstract-only, not SGNS.

### C.8 Boundary cards (static finding carried over, or adjacent theory)

- **[B1] Karkada, Simon, Bahri & DeWeese (2025).** Closed-form training dynamics reveal learned features and linear structure in word2vec-like models. NeurIPS 2025; arXiv 2502.09863 (v3). **T**: quartic expansion of a **tied** word2vec loss L(W,W) (Eq. 1–3); **Setting 3.1** requires symmetric reweightings Ψ⁺, Ψ⁻ with constant G_ij = Ψ⁺P_ij + Ψ⁻P_iP_j (example Ψ = (P_ij + P_iP_j)⁻¹), under which the loss is unweighted matrix factorisation (Theorem 1) and gradient flow from vanishing initialisation learns eigen-subspaces one at a time (Result 3); top subspaces are topic-level concepts. Read depth: targeted (§1, §3). Relevance: the solvable setting *equalises* per-pair weights, i.e., removes exactly the frequency heterogeneity that creates exposure-driven norm differences; the general case is acknowledged as open (§3, "main limitation"). Topic-in-subspace is the direction-side counterpart of this lineage.
- **[B2] Su, Ren & Veitch (2026).** Optimization dynamics imprint semantic specificity in contrastive embedding norms. arXiv 2606.30625 (v1, no venue). **T + E**: in scale-invariant contrastive losses with decoupled weight decay, equilibrium norm is set by a radial drift/variance balance (§3–4); norms are flat across 5–2000 positives per concept (Table 1, CV<2%). Read depth: targeted (§4.4, §5.1–5.2). Relevance: frequency-independence is objective/optimiser-specific — the opposite of unnormalised SGNS's exposure dependence.
- **[B3] Contextual/softmax models.** Wannasuphoprasit, Zhou & Bollegala 2023 (Findings ACL, DOI 10.18653/v1/2023.findings-acl.550; arXiv 2305.10610): BERT contextual-embedding norms correlate positively with log pretraining frequency; Zhou, Ethayarajh, Card & Jurafsky 2022 (ACL short, DOI 10.18653/v1/2022.acl-short.45; arXiv 2205.05092): cosine underestimates similarity of frequent words; Kobayashi et al. 2020 (arXiv 2004.10102): norms of transformed vectors are small for frequent/uninformative tokens; Gao et al. 2019 (arXiv 1907.12009): rare-token embeddings degenerate into a cone under tied softmax training. All **abstract-only**. The positive frequency–norm sign in BERT is what Zipfian Whitening's "uniform prior" class predicts.
- **[B4] Semantics at an Angle (2025).** arXiv 2504.16318 — review of cosine vs norms; for static embeddings it cites only Oyama; no mention of a rise-then-fall curve (WebFetch summary). Abstract + tool summary only.

---

## D. Current understanding

### D.1 Established (with conditions)

1. **Raw SGNS/CBOW/sent2vec norms vary strongly and non-randomly with frequency, and the commonly reported shape is a rise-then-fall** — in skip-gram on a small domain corpus at 20 epochs ([S1]), SGNS on Wikipedia at 10 epochs ([S6] Fig. 11), SGNS on affiliation trajectories at 5 epochs ([S7]), sent2vec ([R2]), and (with the turnover only at the very top) skip-gram at 3 epochs ([R1]). Conditions: under-converged or default-length training, vocabulary including a rare tail (min-count 1–50). All single runs; none with uncertainty.
2. **The falling branch (high-frequency words have short vectors) is the objective's signal of context specificity, at least for SGNS near its optimum.** Derived locally (Oyama Eq. 14; Zipfian Whitening Thm 1, tied) and observed: raw ‖u‖² linear in KL (R²≈0.67–0.83 on frequent words; [S6]); at fixed frequency, length falls as unigram noise is mixed into a word's contexts ([S2], CBOW); function words/stop words short ([S1], [S6] Fig. 6). Conditions: assumes near-exact optimum, local expansion, u₀≈ū; quantitative fit needs centring/whitening.
3. **The rising branch is at least partly an optimisation/exposure effect.** Direct evidence: the same corpus gives an inverted-U at 10 epochs and a monotone-decreasing curve at 100 epochs ([S6] App. G, Figs 10–11; one corpus, two budgets, single runs); reducing exposure heterogeneity by uniform walker starts flattens norms ([S7] S32b); near-init rare-word embeddings (Turian 2010; FRAGE §3). No paper derives it.
4. **The "zero-information" point is not the origin.** A pure-noise token has a non-zero, frequency-independent vector ([S2] VOID ≈2.5); trained spaces have a large common mean (Mu & Viswanath Table 1; Schakel mean length 1.37; Mimno cone); Oyama needs u₀≈ū or stop-word vectors to make Eq. 11 hold. So raw norms of frequent, low-KL words are floored by the offset, and any "norm" claim depends on centring.
5. **Frequency is also encoded in direction** (dominant common directions / subregions): linear decodability from normalised vectors ([N1]), top PCs ([S5], visual), rare/popular subregions ([N3]), frequency-structured mean direction in GloVe ([S4]), and persistence in shuffled corpora ([N4]). Conditions: strength is model-specific (GloVe ≫ CBOW in [N1]).
6. **The SGNS common direction and W/C anti-alignment are set by negative sampling** (number of negatives), robust across 10 initialisations ([S4]).
7. **Arora's monotone norm–log-frequency law holds for vectors trained on a log-joint (uniform-base-measure) objective, not for SGNS norms in general** — it was verified only on SN vectors ([S3]); SGNS norms at convergence fall with frequency ([S6] Fig. 10); the sign difference is explained by the base measure ([T3]).

### D.2 Contested

1. **What sets the peak position.** Reported peaks span tf≈30 ([S1]), n≈10² ([S6] 10 epochs), ~1,000 researchers ([S7]), near the top of the range ([R1]); none at 100 epochs ([S6]). Whether this is purely training budget, or also corpus size, window, negatives, subsampling, learning-rate schedule, min-count, or degree heterogeneity ([S7] model networks) — untested.
2. **Is the falling branch "specificity" or "heterogeneity/averaging"?** Oyama: KL; Schakel/Liu/WRD: averaging over diverse contexts (verbal); Murray: specificity "not the sole mechanism", heterogeneity crucial, hierarchy not. These are partly the same thing (KL is low for words with diverse contexts), but Murray's R²=0.17 vs Oyama's R²≈0.8 are on different systems and metrics.
3. **Positive norm–frequency correlations as support for Arora** ([R4], [R5]) vs Oyama/Zipfian Whitening's opposite sign. My reading: [R4] sits in an under-trained rising regime; [R5] uses binned means on frequent words with the opposite sign to what it attributes to Arora. Neither paper discusses the conflict.
4. **Arora (2.4) vs Ethayarajh Cor. 1 derivation**: opposite signs for the norm–log-frequency slope under different assumptions; not discussed anywhere I found. Zipfian Whitening's base-measure argument is the only reconciliation, and it is theory-level.
5. **Frequency information: harmful or useful?** Nuisance camp (ABTT, SIF-style removal, FRAGE, normalisation) improves similarity/downstream tasks; signal camp (WRD, Oyama, sense norms, curriculum, memorability) gains from keeping norms. Both report task gains; neither isolates *which* latent property the removed/kept component carries.
6. **Whether the converged falling branch is semantics or noise.** At 100 epochs rare words get the largest norms, but their empirical KL is inflated by sampling error ([S6] §6), so the "optimum" itself encodes finite-sample noise. Oyama's percentile correction for norms is heuristic (no retraining on shuffled corpora).

### D.3 Unknown

1. A derived (not fitted) law for the rising branch: norm as a function of update count, learning-rate schedule, initialisation scale, and negatives. Karkada et al.'s solvable setting removes frequency heterogeneity by construction.
2. Whether the norm–frequency curve under SGNS depends on subsampling threshold, noise exponent α (0.75 vs 1), window, dimension, or min-count — no sweep found.
3. W vs C vs W+C norm–frequency curves for SGNS on natural text (only CBOW syn0/syn1neg plotted, undiscussed, in [S2]).
4. Whether norm and direction carry *separable* latent properties at fixed frequency (e.g., does KL leak into the top PCs that ABTT removes?).
5. Whether shuffled-corpus training (KL≈0) produces a pure exposure curve for norms — the decisive null, not yet run on norms.
6. GloVe and fastText norm–frequency curves over the full frequency range (only frequent-word subsets: Oyama App. H n≥10⁴; Zipfian Whitening top-500; Amigó top-5000).

---

## E. Gaps (questions this lineage cannot currently answer, and why)

1. **Where is the peak, quantitatively?** No study varies training budget beyond two values on one corpus ([S6]); all are single runs; peak positions are eyeballed. *Why:* the literature treats the curve as a curiosity or a nuisance, not a quantity to predict.
2. **Optimum vs optimisation in general SGNS.** The only theory of what the norm should be (Oyama, Zipfian Whitening) assumes the optimum; the only solvable dynamics (Karkada) assumes tied factors and frequency-equalising reweighting. *Why:* untied, frequency-heterogeneous SGD with unigram^α negatives has no closed form yet.
3. **Is "frequency" ever a primary determinant of the converged norm?** Wilson–Schakel's direct frequency effect (fixed contexts) was measured at 10 epochs; nobody repeated it at convergence or with a shuffled-corpus null. *Why:* the controlled-corpus design was never adopted by later work (34 citations, none replicating it).
4. **Which factor?** No systematic W/C/W+C comparison of norm–property relations; theory variously assumes tied (Arora, Zipfian Whitening Thm 1, Karkada), C=λW (Ethayarajh), C = reflection of W (Assylbekov), or uses C only as a metric (Oyama). *Why:* most released embeddings expose only W (word2vec) or W+W̃ (GloVe).
5. **Hyperparameter dependence (window, α, subsampling, min-count, dimension).** Only Mimno's direction-level sweeps exist. *Why:* not searched for by anyone — documented NO-FOUND (A.6 queries 4, 12).
6. **Non-text sequences.** Only Murray tests mechanism; Shen 2019 and the 2026 protein-network paper report norm–degree relations without mechanism (abstract-level); item2vec nothing. *Why:* applied papers report norms as descriptive features.
7. **Validation of "norm means X".** Signal-camp papers validate by downstream gains; only Oyama compares against an independent corpus statistic with a frequency correction, and even that correction is heuristic. *Why:* the target quantities (specificity, importance) lack ground truth apart from KL, which is itself frequency-biased.

---

## F. Answers to the project-adjacent checks

**1. Is the inverted-U robustly replicated?** **PARTIAL.** Replicated qualitatively in SGNS (text: [S1] hep-th 20 epochs; [S6] Wikipedia 10 epochs; trajectories: [S7] 5 epochs, ~30 countries and synthetic walks), sent2vec ([R2]), and in a weaker form in skip-gram on Russian ([R1], turnover only at the top). Not found for GloVe or CBOW on natural corpora (CBOW only under controlled insertion, which shows no turnover within a fixed-context family, [S2]); fastText only on restricted ranges. **Monotone relations reported:** *increasing* for RAND-WALK/SN vectors (min count 1000, [S3]), sense embeddings on SemCor with short training ([R4]), BERT contextual embeddings ([B3], boundary); *decreasing* for SGNS at 100 epochs ([S6] Fig. 10), fastText on BPE vocabulary ([R3]), frequent-word subsets of pretrained word2vec/GloVe/fastText/SGNS ([R5], [S6] App. H), DeepWalk on PPI walks ([X2], abstract-only). Pattern (my synthesis): inverted-U when training is short and the rare tail is kept; decreasing when training is long or the rare tail is cut; increasing when the corpus is tiny or the objective fits log-joint probabilities. No study tests this across regimes.

**2. Explanations for the two branches; derived vs speculative; optimum vs optimisation separated?** Rising: exposure/updates from small init — speculative or simulated (Turian 2010; Schnabel; FRAGE; Murray S16), supported by a two-point epoch comparison and an implicit-regularisation conjecture ([S6] App. G); Arora's generative law gives a *model-level* (not optimisation) rising relation ([S3], derived). Falling: averaging over diverse contexts (verbal: [S1], Liu, WRD); KL/information gain (derived locally at the optimum: [S6] Eq. 14, [T3] Thm 1); −log p under strong assumptions ([T1]); degree heterogeneity (simulated: [S7]). **Separation of optimum from optimisation: YES, but only qualitatively and once** — Oyama App. G (10 vs 100 epochs, one corpus). No paper varies learning-rate decay, subsampling, or the sampling frequency of updates and measures the curve (**NO-FOUND**; queries A.6-4, A.6-12, ax3, ax4). Murray's walker-initialisation test varies exposure but not training length.

**3. When frequency is controlled, what does the norm track?** **YES (two designs).** Wilson–Schakel: at fixed frequency, length falls ~linearly with the share of unigram noise in the contexts (CBOW, [S2] Fig. 7); at KL=0 (VOID) frequency has no effect. Oyama: frequency-bin-corrected squared norm separates proper nouns from verbs/function words (AUC 0.842 vs 0.519 for frequency) and orders hypernym pairs (68.84% vs 50% for frequency), and raw ‖u‖² is linear in KL more than in entropy or self-information ([S6] App. B). Primary quantity: the evidence favours **context specificity measured as KL(p(·|w)‖p(·))** at the optimum; "significance" (Schakel) and "importance" (WRD) are interpretations of the same thing. Caveat: the KL itself carries a frequency-dependent estimation bias, and no study partials out frequency and KL jointly across training budgets.

**4. Arora's monotone prediction vs turnover — reconciled or tested head-to-head?** **PARTIAL.** Reconciled at the level of theory by Zipfian Whitening §4.2 (uniform vs Zipfian base measure give opposite signs). Tested on the same SGNS vectors only indirectly: Oyama App. B shows norms relate more strongly to KL than to self-information, and Oyama Fig. 10 (100 epochs) shows ‖u‖² *decreasing* in frequency, the opposite sign to Arora's (2.4) for SGNS (my reading of the figure). Mu & Viswanath show Arora's isotropy assumption fails. Contradicting "confirmations" ([R4], [R5]) do not address the sign issue; [R5] misattributes the direction. No paper explains the turnover with Arora's model.

**5. Signal or nuisance — and does either camp validate the meaning?** **Both camps exist; validation is weak in both.** Signal: Schakel–Wilson (significance), Vecchi (deviance), Arefyev (WSI), Pagliardini (Luhn weighting), WRD (importance), Liu (curriculum difficulty), Zhou–Bollegala (sense frequency), Oyama (proper nouns, hypernyms), Klubička (syntactic info), Asahara (reading times), Vogelsang & Heilbron (memorability), LEAR (hierarchy by design), Shen (journal diversity), Murray (prestige). Nuisance: Mu & Viswanath (ABTT), FRAGE, Levy et al. (row normalisation default), Valentini (frequency artefacts in bias metrics), cosine-discounting work ([B3]). Validation: Oyama is the only one that compares norms with an independent corpus statistic under a frequency correction; Wilson–Schakel validate by intervention; the rest validate by downstream gains or visual scatter. On the nuisance side, Mu & Viswanath's "top PCs = frequency" is visual; FRAGE's mechanism is asserted. Neither camp checks that the component it keeps/removes is the hypothesised property across training regimes.

**6. Which factor, and do conclusions change?** **PARTIAL.** W only: Schakel ([S1]), Oyama ([S6], C used as metric), Murray ([S7]), Arefyev, Zhou–Bollegala, Liu (fastText). W and C separately: Wilson–Schakel (CBOW syn0/syn1neg — "very different properties", undescribed), Mimno (C anti-aligned with W mean). Tied/single vector: Arora (SN), Zipfian Whitening Thm 1, Karkada. Aligned by assumption: Ethayarajh (C=λW), Assylbekov (C = reflection, equal norms). W+W̃: released GloVe (Pennington §4.2; Mimno calls it the mean). Normalisation conventions change conclusions: centring/whitening changes whether norm tracks information (Zipfian Whitening Fig. 3; Oyama Figs 1–3 slopes 0.048 → 0.909/1.384); ABTT and à-la-carte reshape the norm–frequency curve (Khodak Fig. 1); the common mean is 1/6–1/2 of the average norm (Mu Table 1). Also: in CBOW the "word vector" syn0 is the averaged-input (context-role) factor, so CBOW and SG "word vectors" are not the same role. **No systematic W/C/W+C comparison of the norm–frequency curve for SGNS was found (NO-FOUND).**

---

### Files and provenance

- Downloads (untrusted data): `/private/tmp/claude-502/-Users-fjb5wj--claude-spares-spare-kfiD7W/48f38424-b2f2-4926-b6b7-e83dc3ae4bf2/scratchpad/litreview/downloads/word_norms/` (01–39 PDFs + text; `oa_*` raw OpenAlex JSON; `arxiv_api/` raw Atom XML; `abs/` single-work JSON).
- Scripts: `/private/tmp/claude-502/-Users-fjb5wj--claude-spares-spare-kfiD7W/48f38424-b2f2-4926-b6b7-e83dc3ae4bf2/scratchpad/litreview/scripts_word_norms/` (`oa.py`, `abs.py`, `ax.py`, `get.sh`).
- Items marked UNVERIFIED: Balodis & Deksne 2018 fastText claim; Mol2vec norm claim; Murray SI refs [48]–[52]; Shen 2019 direction of norm–diversity relation; authors of arXiv 2604.00911.
