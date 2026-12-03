# Verification of word-embedding-norm claims (adversarial fact-check)

Date: 2026-11-14. Sources downloaded to
`/private/tmp/claude-502/-Users-fjb5wj--claude-spares-spare-kfiD7W/48f38424-b2f2-4926-b6b7-e83dc3ae4bf2/scratchpad/litreview/downloads/verify_word/<n>/`
(text extracted with pdftotext; figures inspected by rendering pages with PyMuPDF and viewing them).

---

## Claim 1 — Oyama, Yokoi & Shimodaira (2023), arXiv 2212.09663v3 (EMNLP 2023)

Source: arXiv PDF v3 (stamped "2 Nov 2023"), 23 pp.

**(a) Training setting — CONFIRMED (one addition).** Appendix A + Table 5 (p. 13): text8
(N = 17.0×10^6 tokens, |V| = 254×10^3, "all the tokens" → min count 1), d = 300, 100 epochs,
window h = 10, ν = 5 negatives, lr 0.025 initial "decreased linearly to the minimum value of
1.0×10^-4", q(w) ∝ n_w^{3/4}, u_w ~ U[−0.5,0.5]/d, v_w initialised to zero. No subsampling
is mentioned anywhere in the paper (grep for "subsampl" returns nothing) — the paper is silent,
so "no subsampling" should not be asserted either way.

**(b) Main result — CONFIRMED with precision caveats.** Eq. (14), §4.1: 2KL(w) ≃ ‖ũ_w‖², where
ũ_w := G^{1/2} û_w (Eq. 13), û_w = u_w − ū (frequency-weighted centring), and G is the covariance
of the *context* vectors v under p(·). Footnote 3 says this is not the usual whitening
(Cov(u)^{-1/2}); they call it "whitening" for convenience. So "whitened" here means
"multiplied by the square root of the context-vector covariance", not decorrelated word vectors.
Raw-norm result: Fig. 1 (p. 2) and §4.2 "Details of Fig. 1": KL(w) on the y-axis vs ‖u_w‖² on the
x-axis, fit y = 0.048x + 0.098, R² = 0.831. Caveat: the regression was fitted only to the
1,820 words with n_w > 10^3 (App. A); the scatter shows ~47×10^3 words with n_w ≥ 10 and extreme
0.5% per axis truncated. R² = 0.831 is therefore a high-frequency-subset number, not an
all-vocabulary number. Fig. 3 (Eq. 12/14 check) has slope 1.384; Fig. 2 (Eq. 11, u0 from
{the, of, and}) slope 0.909.

**(c) Appendix G, Figs. 10–11 — CONFIRMED (figures inspected), with scope caveats.**
App. G (pp. 18–19): Wikipedia dump (N = 24.0×10^8 tokens, |V| = 645×10^4), "same setting" as
App. A; plots use 50,000 words randomly sampled from the 1,114,207 words with n_w ≥ 10.
- Fig. 10 = 100 epochs. Left: KL vs ‖u‖², y = 0.047x + 0.225, R² = 0.665 (lower than text8's
  0.831). Right: ‖u_w‖² vs n_w (log x-axis from ~10^1 to ~10^6.5) is monotone decreasing —
  highest (~50–110) at n_w ≈ 10, falling to ~10 at n_w ≈ 10^5–10^6.
- Fig. 11 = 10 epochs. Left: linear KL relation "not reproduced" (fit y = 0.055x + 0.100,
  R² = 0.686, but a large cloud of rare words with KL 3–8 sits far above the line at ‖u‖² ≈ 15–30).
  Right: inverted-U; ‖u‖² rises from ~20–30 at n_w = 10 to a maximum at roughly n_w ≈ 50–100
  (text: norm "reduces for low-frequency words with n_w < 100"), then falls.
- Attribution (p. 19, text after Fig. 13): plots of the same shape are "found in the literature"
  (cites Schakel & Wilson 2015; Arefyev et al. 2018; Pagliardini et al. 2018; Khodak et al. 2018).
  The shape "is considered a consequence of insufficient optimization epochs"; parameter norms
  "tend to be smaller due to the implicit regularization (Arora et al., 2019)" [deep matrix
  factorisation], so trained parameters do not satisfy the ideal SGNS model (4), particularly for
  low-frequency words. The Limitations section repeats: training "is not perfect when the number
  of epochs is insufficient, as illustrated in Appendix G."
- Differences from the claim to be careful about: (i) the rising branch is visible over only
  about one decade (n_w = 10 to ~100) because words with n_w < 10 are excluded from the plot;
  "monotone decreasing" at 100 epochs likewise holds only for n_w ≥ 10. (ii) "Conjecturing" is a
  fair gloss — the implicit-regularisation explanation is asserted with a citation, not tested;
  no LR, subsampling, or ν sweep is run. (iii) The comparison is two epoch counts (10 vs 100) on
  one corpus, one seed; not a sweep.

**(d) §6 frequency bias — CONFIRMED.** §6 (p. 7): KL is larger for rare words; "a part" of this is
real, but "a large part ..., particularly for low-frequency words, comes from the error caused by
the finite size N". §6.1: 'shuffle' = mean KL over 10 randomly shuffled corpora; 'lower 3
percentile' = lower 3-percentile of KL in log-spaced frequency bins (200 bins from 1 to max n_w,
merged to ≥50 words each); 'round' = quantization error (App. C), said to be already included in
the sampling error. §6.2 Eq. (17): ΔKL(w) := KL(w) − KL̄(w). For norms (§7.2) only the 'lower 3
percentile' correction is used (re-training on shuffled corpora "prohibitive").

**Verdict on claim 1: CONFIRMED overall; PARTLY on (b) wording (non-standard "whitening" with the
context covariance; R² from n_w > 10^3 subset only).**

---

## Claim 2 — Yokoi, Bao, Kurita & Shimodaira (2024), "Zipfian Whitening", arXiv 2411.00680v1 (NeurIPS 2024)

Source: arXiv v1 PDF (25 pp.; footer "38th Conference on Neural Information Processing Systems (NeurIPS 2024)").

**Classification by base measure — CONFIRMED.** §4.1 + Table 4 (p. 7): generative model
p(w|c) = π(w)exp(⟨w,c⟩)/Z(c); "Uniform prior" π ∝ 1 (Eq. 6; Arora et al. RAND-WALK, partition
function constant per Arora Lemma 2.1, Eq. 8; softmax cross-entropy, Eq. 14) vs "Zipfian prior"
π(w) = p(w), π(c) = p(c) (Eq. 7; derived from SGNS via the Levy–Goldberg formula, Eq. 19, with
Z ≡ k^{-1}; logit-adjusted softmax, Eq. 15). The §4.2 text extends the uniform family to masked
and causal LMs trained with softmax cross-entropy.

**Opposite norm predictions — CONFIRMED, stated as "information content".** Table 4 "Vector norm"
row: uniform, Eq. (12) ‖w‖²₂ ≈ 2d log p(w) − 2Z, "long vector ↔ frequent (uninformative) word";
Zipfian, Eq. (13) ‖w‖²_{G(w)} ≈ 2KL(p(·)‖p(·|w)), "long vector ↔ informative word". §4.2 (p. 8):
under Zipfian prior "words with larger information content have longer" vectors; under uniform prior
the reverse. Caveats for using this as "opposite signs of norm–frequency": (i) the Zipfian side is
a statement about a G(t)-weighted norm vs KL, not Euclidean norm vs frequency; the paper's own
empirical check (Fig. 3) is ‖w‖² vs −log p(w) for only the top-500 frequent GloVe words after
Zipfian whitening. (ii) The paper's Eq. (12) garbles Arora's Eq. 2.4 (Arora gives
‖v‖² = 2d log p(w) + 2d log Z; the Zipfian paper writes "− 2Z"), and its text says RAND-WALK norms
are "proportional to word frequency" when Arora's relation is in *log* frequency.

**Theorem 1 — CONFIRMED, with two precision points.** p. 8, Eq. (20); proof App. F (pp. 20–21).
Assumptions: embeddings follow the Zipfian prior model (7); weight tying w(t) ≡ c(t); centring
Σ_t p(t)w(t) = 0 ("centered w.r.t. Zipfian prior"). Result: ‖w(t)‖²_{G(t)} ≈ 2KL(p(·)‖p(·|t)) with
G(t) := Σ_{t'} p(t'|t) c(t')c(t')ᵀ. Points the claim omits: (i) the KL direction is
KL(marginal ‖ conditional) — the *reverse* of Oyama et al.'s KL(p(·|w)‖p(·)) (equal only to
second order); (ii) G(t) is a word-specific, uncentred conditional second moment, not Oyama's single
marginal covariance G. Also note for the user's α≠1 analysis: the SGNS→Zipfian identification uses
negatives drawn from p(w) (Eq. 21, "w'_i ∼ p(w)"; Levy–Goldberg with unigram noise), not the
p^{3/4} noise used in practice, and the weight-tying assumption does not hold for standard
(untied) word2vec, so Theorem 1 does not literally cover standard SGNS input vectors.

**Verdict on claim 2: CONFIRMED (add: reversed KL direction; word-dependent G(t); unigram-noise
and tying assumptions).**

---

## Claim 3 — Ethayarajh, Duvenaud & Hirst, "Towards understanding linear word analogies" (ACL 2019; arXiv 1810.04882)

Sources: (i) ACL Anthology P19-1315 (published version, pp. 3253–3262); (ii) arXiv 1810.04882v9,
dated 7 Sep 2026 (arXiv API confirms v9 updated 2026-09-07; comment "Accepted to ACL 2019").

**Verdict: PARTLY — the equation is real but is version-specific (not in the ACL 2019 paper), and
the Arora comparison is the reader's inference, not the paper's.**

- **arXiv v9, §4.1 "Formalizing Addition", proof of Corollary 1:** assumptions are the
  Self-Cooccurrence Assumption (§3.1: common ρ ∈ (0,1) with p(w,w) = ρ p(w) "for the words appearing
  in S") and the Word-Context Assumption (w_c = λQw with λ > 0, Q orthogonal, no −1 eigendirections;
  §3.3 shows this forces Q = I, so y_c = λy). Then λ‖y‖²₂ = ⟨y, y_c⟩ = PMI(y,y) − log k, and with
  PMI(y,y) = log ρ − log p(y), "λ‖y‖²₂ = log ρ − log p(y) − log k". This matches the claim exactly;
  since λ > 0 it does imply ‖y‖² decreasing in log p(y). It also uses Levy–Goldberg exact
  factorisation, which the paper notes assumes negatives from the empirical (unsmoothed) context
  unigram distribution (§3.1, after Def. 3).
- **ACL 2019 published version:** this identity does **not** appear. Corollary 1 is proved via a
  "null word" ∅ mapped to 0 (Eqs. 11–12, p. 3258), giving csPMI(x,z) = log p(y) + δ with
  δ = log k² + log p(∅); no expression for ‖y‖² in terms of p(y) is written. In the ACL version
  Lemma 2's proof (p. 3257) derives w_c = λw with only "∃ λ ∈ R" (positivity of λ is argued later,
  in Corollary 3), and ρ enters as "p(w,w) follows the Zipf distribution of p(w) scaled by ρ".
- v9's Acknowledgments say the revision "replaces the null-word derivation of Corollary 1" and
  revises Lemma 2, with empirical results unchanged. So a citation of "ACL 2019" for this equation
  is wrong; cite arXiv v9 (2026) explicitly.
- **"Opposite in sign to Arora Eq. 2.4":** neither version states this or discusses norm–frequency
  at all; Arora et al. (2016) are cited only in related work. The sign contrast is a correct
  inference from v9's identity (Arora: ‖v‖²/(2d) = log p(w) + log Z, increasing), but it must be
  presented as the reviewer's derivation, not as Ethayarajh et al.'s claim.
- Location: §4.1 only (not §4.2–4.3; §4.2 is Corollary 2 on addition down-weighting the frequent
  word, §4.3 is Corollary 3 on Euclidean distance).

---

## Claim 4 — Arora, Li, Liang, Ma & Risteski (2016), TACL 4 (arXiv 1502.03520)

Sources: TACL version (ACL Anthology Q16-1028, title "A Latent Variable Model Approach to
PMI-based Word Embeddings") and arXiv v8 (19 Jun 2019, retitled "RAND-WALK: ..."). Equation,
section and figure numbering agree between the two.

**Verdict: CONFIRMED, with one figure-reading caveat.**
- Theorem 2.2, Eq. (2.4): log p(w) = ‖v_w‖²₂/(2d) − log Z ± ε (stated for window q = 2; Corollary
  2.3 extends to small windows). Squared norm increasing in log frequency — correct.
- §5 "Experimental verification": English Wikipedia (March 2015), ~3 billion tokens, words appearing
  < 1000 times ignored (vocab 68,430), co-occurrence window 10 each side; "SN" (squared-norm)
  objective trained with AdaGrad, lr 0.05, 100 iterations. §5.1 "Squared norms v.s. word
  frequencies" + Fig. 2 (arXiv p. 13): Pearson 0.75 between ‖v‖² and ln(frequency), "for our
  vectors" only. GloVe/CBOW/skip-gram were trained "for comparison", but they appear only in the
  partition-function histograms (Fig. 1b–d) and the singular-value ratio check; no norm–frequency
  result is reported for them. So "only on SN vectors" is correct.
- Figure, as viewed: x-axis ln frequency ≈ 6.9–17.5 (min count 1000 → ln 1000 ≈ 6.9); ‖v‖² is
  nearly flat at ≈ 2–3 from ln f ≈ 7 to ≈ 10, then rises convexly to ≈ 9 at ln f ≈ 17.5. The
  paper calls this "linear"; the plotted shape is clearly not linear over the low-frequency half.
  The authors note the correlation "is stronger for high frequency words".

---

## Claim 5 — Wilson & Schakel (2015), "Controlled experiments for word embeddings", arXiv 1510.02675v2

Source: arXiv v2 (14 Dec 2015), 15 pp. Figures 4 (p. 9) and 7 (p. 13) rendered and inspected.

**Setting — CONFIRMED.** §3.1: word2vec **CBOW** (not skip-gram), hidden size 100, negative
sampling with 5 negatives, window 10, min frequency 128, "10 passes through the corpus";
"Sub-sampling was not used". Corpus: Wikipedia Oct 2013 dump, 463k pages, 482M words
(vocab 81,117). Single hyperparameter setting, word2vec SVN revision 42.

**(a) — CONFIRMED.** §4.1/§4.3.2, Fig. 4 left (syn0): each word replaced by pseudowords drawn
from a truncated geometric distribution (p = 1/2, n = 20), so family members share a context
distribution but halve in frequency. Length rises with frequency along every family; text:
"approximately linear for each word considered". On the log-x plot the lines are roughly straight
(e.g. `the`: ≈8 at 1.3×10² to ≈43.5 at 2×10⁷; `kong`: ≈30 to ≈42), so "roughly linear in log
frequency" is the right reading of the figure (the abstract's "linearly on ... word frequency" is
looser). Slopes differ by word; lines rarely cross.

**(b) — CONFIRMED (text), with a figure nuance.** §4.2: VOID interspersed uniformly at random at
relative frequency 0.005, so its co-occurrence distribution equals the unigram distribution; then
split into VOID_i. §4.3.2: lengths "approximately constant (about 2.5)". Only VOID_1–VOID_6 are
kept (VOID_7–13 excluded as under-trained, §4.3.1). In Fig. 4 left the six VOID points actually
drift up from ≈2.0 (freq ≈4×10⁴) to ≈3.3 (≈1.2×10⁶): small, and flat compared with real words,
but not strictly frequency-independent.

**(c) — CONFIRMED.** §5, Fig. 7 left (syn0): equal-frequency pseudowords with noise share
0, 1/6, ..., 1 (noise = extra occurrences interspersed uniformly at random, i.e. unigram contexts).
Length falls roughly linearly from ≈22–30 (no noise) to ≈3 (pure noise, near the VOID length).

**(d) — CONFIRMED.** §6 Discussion: Figs. 4 and 7 show syn0 vectors "have very different
properties" from syn1neg. Fig. 4 right: syn1neg lengths stay ≈9–18, rise only mildly with
frequency, and for `the` and VOID *decrease* with frequency at high frequency (VOID ≈7 → ≈3.7).
Fig. 7 right: syn1neg length falls only from ≈10–11 to ≈7–8.5, convexly.

**Verdict on claim 5: CONFIRMED.**

---

## Claim 6 — Schakel & Wilson (2015), "Measuring word significance using distributed representations of words", arXiv 1508.02297v1

Source: arXiv v1 (10 Aug 2015), 7 pp. Fig. 3 (p. 5) rendered at high zoom and inspected.

**Verdict: CONFIRMED.**
- §2: hep-th section of arXiv, ~29k papers (Jan 1992–Apr 2003, KDD Cup 2003 data), title and
  abstract only (~100 tokens each); lower-cased, LaTeX stripped.
- §3 + footnote 8 (exact command): `-cbow 0 -size 100 -window 10 -negative 5 -hs 0 -sample 1e-4
  -iter 20 -min-count 1` → skip-gram, negative sampling (5), no hierarchical softmax, 100 dims,
  window 10, subsampling 1e-4, 20 passes, min count 1. 3.2M tokens processed; vocab ≈44k, about
  half used once. (Learning rate not stated → word2vec default.)
- §3.3, Fig. 3: vector length v vs term frequency tf (log x, 1 to ~2.6×10^5) for the whole vocab,
  with bin means over [2^{k−1}, 2^k − 1]. Text: the interval "initially shifts upwards" and
  "Around a frequency of about 30, that trend reverses". In the figure, bin means rise from ≈1.75
  (tf = 1) to a maximum ≈4.15 in the [32, 63] bin (the [16, 31] and [64, 127] bins ≈4.05, nearly
  tied), then fall to ≈1.5 at tf ≈ 10^5; mean-vector length line at v = 1.37. So "≈30" is the
  authors' number; the bin-mean maximum is in the 32–63 bin, i.e. a broad peak at ~20–100.
- Interpretation given by the authors (§3.3): rising branch = consistently used rare words getting
  longer with frequency; falling branch = averaging over many contexts. They do not attribute it
  to training length.

---

## Claim 7 — Hashimoto, Alvarez-Melis & Jaakkola (2016), "Word embeddings as metric recovery in semantic spaces", TACL 4:273–286

Source: ACL Anthology Q16-1020 PDF. Pages 278 (§5.1) and 283 (App. B) rendered and read
(text extraction garbles the formulas).

**Verdict: PARTLY — the norm condition is real and is in §5.1, but "only if" overstates it; the
appendix point is correct (and the inconsistency is worse than claimed).**

- Model: §4.1 metric random walk P(X_t = j | X_{t−1} = i) = h(‖x_i − x_j‖²/σ) (Eq. 1); Lemma 1:
  −log C_ij(t_n) − a_i − b_j → ‖x_i − x_j‖² over large windows; §4.2 links to manifold learning
  (random walks on neighbourhood graphs).
- §5.1 (p. 278), per method:
  - GloVe: no norm condition (biases absorb it; x̂ = ĉ = x/σ, â = b̂ = 0 is a global minimum).
  - word2vec **softmax with bias**: global optimum x̂ = ĉ = x√2/σ, b̂ = 0 (Theorem 8). No norm
    condition.
  - word2vec **negative sampling**: "in the absence of a bias term" the true embedding is a global
    minimum "under the additional assumption" ‖x_i‖²(2/σ²) = log(Σ_j C_ij / √(Σ_ij C_ij)),
    argued by analogy with Levy & Goldberg's stationary-point analysis (no formal theorem given).
  - SVD (Levy–Goldberg PMI): recovery "if we additionally assume" (1/σ)‖x_i‖² = log(C_i/√(Σ_j C_j));
    "Centering the matrix M_ij before obtaining the SVD would relax the norm assumption".
  So the norms absorbing a log-frequency term is a **sufficient** "additional assumption" for SGNS
  without bias and for uncentred SVD. The paper does not say "only if", and it notes centring removes
  the need for it in SVD.
- Appendix B, **Lemma 7 (Consistency of SVD)** (p. 283): "Assume the norm of the latent embedding
  is proportional to the unigram frequency" ‖x_i‖/σ² = C_i/(Σ_j C_j)^{1/2}, i.e. no log and no
  square. In the proof, the condition is written C_i/√(Σ_j C_j) = ‖x_i‖²/σ² (square present, log still
  absent). Main text SVD: (1/σ)‖x_i‖² = log(...) (log and square, but 1/σ rather than 1/σ²). So the
  three statements of the same condition disagree with each other. Lemma 7 is about SVD only; the
  SGNS norm condition has no appendix counterpart (Theorem 8 covers softmax with bias, which needs
  no norm condition).

---

## Claim 8 — Amigó, Ghajari, Benito-Santos & de la Fuente Rodríguez (2025), Findings of EMNLP 2025, pp. 13631–13643

Source: ACL Anthology 2025.findings-emnlp.734 PDF (DOI resolves via OpenAlex to this title and these
authors). Also checked Levy & Goldberg (2014, NeurIPS proceedings PDF) and Arora et al. (claim 4
sources) for the attributed statement.

**Verdict: CONFIRMED on the attribution and the correlations; the "~10 bins" figure cannot be
verified because the paper does not report the bin count.**
- **Attribution.** Intro (p. 13631): "Levy and Goldberg (2014) analytically demonstrated this
  correspondence at the word level" in SGNS, where "this correspondence" is I(w) = −log P(w)
  ∝ ‖w‖². §2.1: "the analyses by Levy and Goldberg and Arora et al." show dot product ≈ PMI, which
  "directly implies" ‖w_x‖² ≃ PMI(x,x) = I(x). Their bibliography has Arora et al. 2016 (TACL 4)
  and a duplicate "Arora et al. 2019" (same title, no venue, presumably arXiv v8).
- **Does the source say this?** Levy & Goldberg (2014): no statement about word-vector norms at
  all. The only "norm" hits are "orthonormal" in the SVD discussion; their identity is word·*context*
  = PMI − log k. Arora et al.: Eq. 2.4 gives ‖v_w‖² = 2d(log p(w) + log Z), i.e. squared norm
  *decreasing* in I(w) = −log p(w), the opposite sign to I ∝ ‖w‖². The bridging step
  "PMI(x,x) = I(x)" is also false in general: PMI(x,x) = log p(x|x) + I(x), so it holds only if
  p(x|x) = 1. (Under Arora's Eqs. 2.3–2.4 one gets PMI(w,w) = ‖v‖²/d, which *rises* with
  frequency.) So the claim that the attributed correspondence is not in those papers stands.
- **Correlations.** §5.2 + Table 2 (p. 13637): IC = −log P(w) for the 5,000 most frequent Brown
  words. The "initial correlations obtained were very low" (values not reported). They then
  "applied a smoothing procedure": words grouped into unit-width IC intervals ("from 4 to 5, from 5
  to 6, etc."), and Pearson computed "over these aggregated points" (bin means). Table 2 "IC vs
  Norm2": Word2Vec 0.997, GloVe 0.989 (also bert-base CLS 0.985, ModernBERT-base Fmax 0.985, LLaMA
  3.1 8B FJoint 0.971). Neither the number of bins nor the log base is given. Unit-width bins over the
  top-5k Brown words would give on the order of 10 points, but "~10" is an estimate, not a reported
  number → CANNOT-VERIFY the exact count.
- Note that a correlation on bin means after the raw word-level correlation was "very low" is
  itself the key fact for the review. It should be reported as such.

---

## Claim 9 — 2024–2026 follow-ups measuring the word-embedding norm–frequency curve across training length / LR schedule / subsampling / negative-sampling exponent

**Verdict: NO-FOUND.** I found no 2024–2026 paper that measures the static word-embedding
norm–frequency curve at several training lengths, LR schedules, subsampling thresholds, or
negative-sampling exponents. As far as I could find, Oyama et al.'s App. G (10 vs 100 epochs, one
corpus) is still the only training-length comparison.

Searches run (2026-11-14):
- OpenAlex citing works (from 2024-01-01) of Oyama et al. (W4389523928), Schakel & Wilson
  (W2247359815), Wilson & Schakel (W1958336659), Zipfian Whitening (W4415795565): 53 works in total,
  screened by title and abstract. None runs such a sweep. Note that OpenAlex lists only 25 citations
  for Oyama et al., so coverage may be incomplete.
- OpenAlex keyword search (from 2024): "word embedding norm word frequency training epochs";
  "word vector length frequency word2vec subsampling"; "embedding norm frequency negative sampling
  exponent"; "skip-gram norm frequency learning rate schedule"; "word2vec vector norm frequency
  training dynamics"; "norm of word embeddings rare words insufficient training implicit
  regularization"; "embedding norm frequency inverted U training epochs"; "skip-gram negative
  sampling distribution exponent 0.75 effect on embedding norms"; "subsampling threshold word2vec
  vector norm frequency".
- OpenAlex full-text filter (from 2024): "embedding norm" "word frequency" epochs (0 hits);
  "vector length" "word frequency" word2vec (39, all off-topic applications); "squared norm" "word
  frequency" SGNS (0); "norm" "information gain" "word embedding" epochs (67, nothing matching).
- arXiv API (submitted 2024-01-01 to 2026-11-15): abs:"word embedding" AND norm AND frequency;
  abs:"vector length" AND abs:"word frequency"; abs:"skip-gram" AND norm AND frequency;
  abs:"embedding norm" AND frequency; abs:word2vec AND norm AND (epochs OR "learning rate" OR
  subsampling); ti:norm AND ti:embedding(s); abs:"token frequency" AND norm AND embedding;
  abs:"word frequency" AND norm AND embeddings; abs:"information gain" AND norm AND embedding;
  abs:"rare words" AND norm AND embeddings; abs:"negative sampling" AND norm AND frequency;
  abs:SGNS AND norm; abs:word2vec AND norm; abs:"implicit regularization" AND "word embedding(s)";
  abs:"negative sampling" AND unigram AND exponent; abs:"static word embeddings" AND norm.
  Semantic Scholar was not used.

Adjacent but **not** matching (for context only):
- Su, Ren & Veitch (2026), "Optimization Dynamics Imprint Semantic Specificity in Contrastive
  Embedding Norms", arXiv 2606.30625v1 (read). Contrastive text encoders (DistilBERT fine-tuned with
  SGDW), not static word embeddings. They derive an equilibrium norm law from optimization dynamics
  (stochastic "heating" vs weight decay), sweep weight decay λ, and report norms "essentially flat"
  (CV < 2%) across ρ = 5–2000 positives per concept at convergence (§5.2, Table 1). No sweep over
  training length, LR schedule, subsampling, or noise exponent.
- Fan (2026), "A Statistical Inference Framework for PMI Estimation and SGNS Word Embeddings",
  arXiv 2610.05058 (abstract only). SGNS on Brown (d = 100) departs systematically from PMI − log k;
  about PMI estimation variance, not norms.
- Yao, Hang & Xu (2026), "Context Staircase", arXiv 2608.30315 (abstract only). LM token-embedding
  dynamics under small initialisation; not a norm–frequency study.

---

## Summary of verdicts

| # | Paper | Verdict | Main correction |
|---|---|---|---|
| 1 | Oyama et al. 2023 | CONFIRMED (b: PARTLY on wording) | "Whitening" = G^{1/2} with *context* covariance; R² = 0.831 fit only on n_w > 10³; App. G rise visible only for n_w = 10–100; implicit regularisation asserted, not tested |
| 2 | Yokoi et al. 2024 | CONFIRMED | Thm 1 KL is KL(p(·)‖p(·\|t)) (reversed vs Oyama), G(t) word-specific; SGNS link assumes unigram (not ^{3/4}) noise and tying |
| 3 | Ethayarajh et al. | PARTLY | Equation only in arXiv **v9 (Sep 2026)**, §4.1; ACL 2019 version uses the null-word proof and has no norm identity; the Arora contrast is the reader's inference |
| 4 | Arora et al. 2016 | CONFIRMED | Fig. 2 is visibly convex/flat at low frequency, not linear |
| 5 | Wilson & Schakel 2015 | CONFIRMED | VOID length drifts ≈2.0→3.3 in the figure ("about 2.5" in text) |
| 6 | Schakel & Wilson 2015 | CONFIRMED | Bin-mean peak is in the 32–63 bin (text "about 30") |
| 7 | Hashimoto et al. 2016 | PARTLY | Norm condition is a *sufficient* "additional assumption" (SGNS without bias; uncentred SVD), not "only if"; Lemma 7 (SVD) lacks log and square; its proof has the square; main text uses 1/σ |
| 8 | Amigó et al. 2025 | CONFIRMED (bin count CANNOT-VERIFY) | Raw correlations "very low" (unreported); bin count and log base not given |
| 9 | follow-ups | NO-FOUND | Su–Ren–Veitch 2026 is adjacent (contrastive, λ sweep), not a match |
