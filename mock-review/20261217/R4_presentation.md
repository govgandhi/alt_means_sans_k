# Reviewer 4: figures, tables, internal consistency, build

**Manuscript:** "Using networks to explain why embedding norms rise and fall with frequency" (PRE), worktree sha 85cb58c.
**Scope:** figures, captions, numbers across text, captions and plots, symbols, LaTeX/BibTeX logs, main–supplement cross-references. I did not assess missing sections or prose.
**Check scripts** (all in `<scratch>/round/r4/`):
- `fontsizes.py`: text size at print, from PyMuPDF spans scaled by the included width over the natural width.
- `cvd.py`: Machado deutan/protan simulation, grayscale, palette ΔE.
- `auc_check.py`: Fig. 3 numbers.
- `ratio_check.py`: Fig. 2(c) numbers.
- `se_check.py`: Fig. 1 error bars against marker size.
- Renders: `F_*.png`, `F_*_{deutan,protan,gray}.png`, `main-N.png`, `supp-N.png`.

## Summary

The three main figures are new and much better than the ones #52 describes. They use one consistent style, an Okabe-Ito palette, embedded Arial at about 1:1 print scale, panel letters that match the captions, and captions that define nearly every encoding. Most numbers in the text match the result JSONs: the 0.69/0.83/0.73/0.65 shortfalls, 0.27%/0.34% start spreads, 134%→12%, 1.304/1.259/1.275, 0.0045 and 0.011 AUC gaps, and 0.975–0.998 Spearman.

Several problems remain:
- **Fig. S1 is stale.** It shows a previous Fig. 1: raw lengths, the published PNAS vectors, "PNAS settings", different bins, three series missing, and a different "hollow" rule. Its caption is false, and nothing cites it.
- **One headline claim has no figure.** "On real networks the optimum falls with degree" (abstract, Intro) is plotted only for BlogCatalog. The other five networks appear only as trained/optimal ratios.
- **"Within 4%" is wrong for Bitcoin OTC** (4.3%). The "no shortfall" end of the range also rests on AS Internet, whose optimum fails the acceptance rule, and the text doesn't say so.
- **Colours and markers mean different things across panels of Figs. 1 and 2.** This breaks the project's own style rule. Vermilion means "organizations", "Murray et al. settings" and "AS Internet" in different panels.
- **Text is below 6 pt** in every figure (main 3.5–5.7 pt; Fig. S1 2.9 pt).
- **The error bars are hidden by the markers** in 94 of 95 bins of the five-seed series in Fig. 1. They are also the wrong uncertainty: seed s.e. of a bin mean, not within-bin spread. Fig. 3 has no uncertainty at all, and its bar format can't show the systematic +0.003–0.011 AUC advantage of the optimum.
- **The two documents are tied together by hard-coded numbers.** The supplement hard-codes "Fig. 1", "Fig. 2(b)" and "Eq. (3)". Supplemental figures are cited out of order (S3, then S2, S1 never). The token-deletion derivation appears in both App. A2 and Supp. S2.

The build is clean: no undefined references or citations, no overfull boxes, all fonts embedded. There is one float-stuck warning.

## Strengths

1. Shared `style.py`: one palette and one size set; colour is mostly backed up by marker shape; page and column widths are correct (Fig. 1/2 natural 504 bp ≈ 17.8 cm, Fig. 3 244.8 bp ≈ 8.6 cm).
2. The captions are specific about bins, statistics and acceptance rules. The solver non-convergence for Cora and AS Internet is shown in the figure, not hidden.
3. Fig. 1(c) and Fig. 2(a) share a vertical range, so the effect of fresh walks can be compared directly. The Fig. 1(c) inset shows optima that differ by 0.045.
4. The text numbers I could check against JSONs all reproduce, except where noted below.

## Weaknesses, ranked

1. Fig. S1 is a stale figure whose caption is false; it isn't cited and isn't built into `paper/current/figures` (R4-01).
2. "The optimum falls with degree on real networks" is shown for one network only (R4-02).
3. "Within 4%" is false for Bitcoin OTC, and AS Internet's unaccepted optimum is used without a caveat (R4-03).
4. Colours and markers are reused across panels for different things (R4-04).
5. Text under 6 pt in all six figures (R4-05).
6. The error bars are uninformative, Fig. 3 has no uncertainty, and Fig. 3 can't show the effect the text describes (R4-07, R4-08).
7. Hollow markers carry two meanings and are too small to read (R4-06).
8. Main–supplement cross-references are fragile and out of order, and one derivation is duplicated (R4-11).

## Detailed comments

**1. Fig. S1 is the previous Fig. 1, and its caption is false** (supp.tex:21–31; supp.pdf p. 2; `figures/bin_support.pdf`).
- What the figure shows:
  - The y-axes are "raw length ÷ mean". Fig. 1(a,b) plots balanced norm ÷ mean.
  - The panels are titled "PNAS settings" and "PNAS published vectors", with x = "organization size (mean yearly authors)". Fig. 1(a) uses walk-trained organizations at Gensim defaults with x = node strength (`fig1.py:97`; `murray()` is dead code).
  - It has hep-th and BA panels at settings Fig. 1 doesn't show, and no wiki-Vote, ca-AstroPh or Cora.
  - Its bins split quarter-decades into one bin per integer value (`bin_support.py:9–14`). Fig. 1 uses plain quarter-decade bins (`style.py:49–51`). Compare BlogCatalog at low degree: S1 has points at 1, 2, 3, 4…, Fig. 1(b) has points at 1, 2.4, 4.5.
  - Hollow means fewer than 10 nodes here, but fewer than 30 in Fig. 1.
- Caption claims that are therefore false: "Every node behind each bin of Fig. 1", "the published PNAS vectors of Fig. 1(a)", "Vertical axes as in Fig. 1".
- `bin_support.py` writes `results/step0/bin_support.pdf`, which is byte-identical to the paper copy (copied by hand), and its docstring still says "y is what Fig. 1 plots: raw length / mean".
- Nothing in main.tex or supp.tex cites Fig. S1.
- Text size at print (0.8\textwidth in preprint, scale 0.817) is 2.86–5.31 pt.
- The 10 panels have no panel letters.
- **Fix:** regenerate S1 from the `fig1.py` series and bins (balanced norms, six data sets, hollow < 30) and cite it where Fig. 1 claims a falling branch. Otherwise delete it.

**2. "The optimum falls with degree on real networks" has no figure beyond BlogCatalog** (abstract main.tex:23; Intro :98; Sec. III C :289).
- Fig. 2(b) and S2 show the optimum for BlogCatalog only.
- Fig. 2(c) shows trained/optimal ratios for six networks. A ratio can't show the optimum's own shape.
- **Fix:** add the optimal norm ÷ mean against degree for all six networks, either as a fourth panel of Fig. 2 or as a supplemental figure. The data already exist (`linkpred_pilot/*/defaults/opt_s0.npz`). Otherwise, restrict the claim to BlogCatalog.

**3. Fig. 2(c) numbers** (caption :272, text :300; `ratio_check.py`).
- Bitcoin OTC reaches 1.0433 (degree ≈2.4), so "within 4% … throughout/at every degree" is wrong. AS Internet's largest deviation is 3.9%.
- AS Internet's solver starts differ by 0.64% (caption :278, legend). The text at :299 caveats Cora ("whose optimum is not yet accepted") but not AS Internet, which is half of the evidence for "nothing" at :301.
- Both "no shortfall" networks rest on one training seed with no uncertainty shown.
- The caption says the other three networks "match the optimum at high degree". In fact wiki-Vote exceeds it by 4.4% (degree ≈13), ca-AstroPh is 3.2% below in its top bin, and BlogCatalog is 3.0% above. That is the same ±4.5% tolerance used to call AS and Bitcoin "no shortfall".
- **Fix:** state one numerical tolerance, use "within 5%", and add the AS Internet caveat to the text.

**4. Colour and marker meanings collide within a figure** (Fig. 1 p. 3; Fig. 2 p. 5; `style.py:2` says "Colour encodes one thing per figure").
- Fig. 1:
  - (a): #D55E00 = organizations, #009E73 = hep-th, square = wiki-Vote, triangle = ca-AstroPh.
  - (b,c): #D55E00 = Murray et al. settings, #009E73 = Schakel & Wilson, square = Murray, triangle = S&W.
  - The figure-level settings legend sits above all three panels, including (a).
  - A reader will take the vermilion organization curve in (a) to be at "Murray et al." settings, since Murray et al. is the source of that data, which is exactly the wrong reading.
- Fig. 2: #D55E00 = Murray in (a) but AS Internet in (c); #009E73 = S&W in (a) but Bitcoin OTC in (c); #0072B2 = Gensim defaults in (a), BlogCatalog in (c), and the epoch ramp in (b).
- **Fix:** use one palette for settings and a separate one for data sets/networks (e.g. greys plus distinct shapes, or a disjoint hue set). Put the settings legend inside (b).

**5. Text under 6 pt at print** (`fontsizes.py`). The main figures are included at 510 TeX pt = 508 bp against a natural width of 504 bp, so these sizes are what will print at PRE's 17.8 cm. The range is 3.5–5.7 pt in the main figures and 2.9 pt in Fig. S1. Per-figure sizes are in the audit table; the main offenders are below.
- **Fig. 1:** the inset y ticks are 5.04 pt, the inset x-tick exponents 3.53 pt, and the main log-tick exponents 4.59 pt.
- **Fig. 2:** the panel (c) legend is 5.65 pt (`fig2.py:124` sets `fontsize=5.6`), and the exponents are 4.59 pt.
- **Fig. 3:** the "†" on the x-axis is 4.56 pt and falls back to DejaVu Sans.
- **Supplement:** the supplemental figures are drawn at 7 in and shrunk (S2 to 0.925, S3 to 0.930, S1 to 0.817).
- This is new evidence on #52. The minimum went from 2.4 to 3.5 pt, but it is still below threshold.
- **Fix:**
  - Set the legend to at least 6.5 pt.
  - Make the inset ticks at least 6 pt, or drop the inset x-axis.
  - Format log ticks as 1, 10, 100 (`FuncFormatter`) instead of mathtext 10ⁿ.
  - Draw the supplemental figures at their included width.

**6. Hollow markers have two meanings and are too small to read** (Fig. 2 caption :278–279; `style.py:63–72`).
- In Fig. 2(c), hollow means "optimum not accepted" (Cora, AS Internet). It also means "< 30 nodes" for BlogCatalog's last bin, ca-AstroPh's last bin, AS bins 9–10 and Bitcoin bins 8–9. The caption defines hollow only "in (a) and (b)".
- The legend draws Cora and AS Internet with filled markers, while the plot shows them hollow.
- Markers are 2.8 pt with a 0.7-pt edge, leaving a hole of about 1.4 pt (0.5 mm). The plus (Bitcoin), X (organizations) and star (hep-th) shapes have almost no interior, so their hollow versions can't be told apart.
- Fig. S1 uses hollow for < 10 nodes, against < 30 in Fig. 1.
- **Fix:**
  - Use dashes alone for "not accepted".
  - Use 3.5–4 pt markers with interiors (o, s, ^, D, v, p).
  - Make the legend match the plot.

**7. Error bars show the wrong quantity** (Fig. 1 caption :79; Fig. 2 :273–275; `se_check.py`).
- Seed-to-seed s.e. of bin means is smaller than the marker half-height in 94 of the 95 bins of Fig. 1's five-seed series. Most are 0.0006–0.009 against a half-height of 0.012–0.022. The one exception is the hollow Murray bin in (c) (s.e. 0.027).
- So the plot shows no uncertainty. The quantity that decides whether the high-degree falling branches are real (within-bin spread or bootstrap over nodes, in bins of 10–30 nodes) isn't shown anywhere now that S1 is stale.
- Single-seed series have no uncertainty: three in Fig. 1(a) and five of six in Fig. 2(c). The caption says "s.e. over five seeds (one seed for …)" when it should say there are no bars.
- **Fix:** shade bootstrap intervals over nodes, state where seed s.e. is invisible, and run five seeds for the Fig. 2(c) networks.

**8. Fig. 3 can't show what the text says about it** (:309–312, :326–328; `auc_check.py`).
- Optimum minus trained, model score:
  - wiki-Vote +0.0035/+0.0035/+0.0041 and BlogCatalog +0.0042/+0.0045/+0.0030 across the three splits.
  - ca-AstroPh +0.0004–0.0005; Cora −0.0004 to +0.0001.
- With cosine, BlogCatalog is +0.0104–0.0107.
- Seed s.d. is at most 0.0011, so the optimum's advantage is consistent in sign and 3–10 s.d. on three of four graphs. It isn't "almost equally well" by any statistical reading.
- At the plotted scale (0.5 AUC over about 120 pt), 0.004 is about 1 pt and invisible.
- The text's parenthetical (:327) omits Cora.
- Split-to-split s.d. (up to 0.0016 for model score, 0.0033 for PA) isn't reported.
- The axis starts at 0.5 and hides Cora's PA value of 0.485.
- **Fix:**
  - Add a paired-difference panel (Δ AUC per split, ±seed s.d.).
  - Report Cora's number.
  - Start the axis at 0.45 or mark Cora's PA bar.
  - Describe the difference as small but systematic.

**9. Fig. 2's headline contradicts panel (a)** (caption :272; text :261).
- The headline is "two parts of the remainder: an excess from reusing one corpus, and a shortfall … from unfinished training."
- Panel (a) is the fresh-corpus case and still shows a 5–12% excess (defaults 6.0–10.9%, S&W 4.6–11.6%; `fig1c_fresh.json`). The text says this excess is "not explained".
- Panel (c) uses a reused corpus, so its ratios above 1 at high degree mix both parts.
- On a 1.25–3.0 axis the residual excess sits in the bottom 10% and can't be read.
- **Fix:** retitle the figure. Add a trained/optimal ratio inset to (a), or plot (a) as a ratio.

**10. "Up to 134%" comes from a thin bin** (:260). The maximum is Fig. 1(c) Murray's last bin (2.943; < 30 nodes in some seed, drawn hollow). It is the only bin whose s.e. (0.027) exceeds the marker. The largest excess from a bin with at least 30 nodes is 67% (2.10 / 1.259). **Fix:** quote 67% or flag the thin bin.

**11. Main–supplement cross-references are fragile and out of order.**
- The main text cites S3 (:74, :188), then S2 (:276), and never S1. The numbering should follow first citation.
- The supplement hard-codes "Fig. 1", "Fig. 2(b)", "Fig. 1(a) and (b)" and "Eq. (3) of the main text" (supp.tex:23, 29, 40, 47, 77). They are correct today but will silently break on any renumbering. **Fix:** use `xr-hyper`/`\externaldocument`.
- There is no "See Supplemental Material at [URL] for …" reference note, which APS requires.
- Supp. S2 (supp.tex:52–80) duplicates App. A2 (Eqs. A3–A4 ≡ S1–S2) and adds a detail the main text lacks (the 10⁻¹⁴n cutoff). **Fix:** keep it in one place.
- The Supp. S1 heading "Additional material" has no text.
- File and label names are swapped: `\label{fig:optimum-training}` is `fig2_real_networks.pdf`, while `fig2_optimum_training.pdf` is Fig. S2. Rename both to avoid edits landing in the wrong figure.
- The supplement compiles on its own with no undefined references (supp.log clean apart from the benign nameref warning).

**12. Regeneration** (new evidence on #52, same severity).
- These inputs are untracked (`.gitignore:17 *.npz`) and absent from a fresh checkout:
  - Fig. 1(a) wiki-Vote/ca-AstroPh/Cora and Fig. S3(a): `results/linkpred_pilot/*/normal_s0.npz`.
  - Fig. 2(b) and S2: `results/overnight/blog/fig2_seeds.npz`.
  - Fig. 2(c): `results/sampled_target/blog/defaults/{setup,normal_s*,opt_s*}.npz` and `results/linkpred_pilot/*/defaults/opt_s*.npz`.
- Only Fig. 1(b,c) and Fig. 2(a) (from `results/step0/runs*`) and Fig. 3 (from `auc.json`) can be rebuilt from git.
- **Fix:** commit binned summaries or archive the arrays, and add Makefile figure targets.

**13. "Tokens" used for nodes** (:79): "at least ten tokens in every seed … fewer than 30 tokens". Elsewhere a token is a corpus occurrence (:155, :241, :405), and Fig. 2's caption says "nodes". `fig1.py:13,43` has the same error.

**14. Symbols overloaded in figures and captions.**
- "x_ij = −log k" in the Fig. 1 caption (:77) never defines k as the number of negatives. Readers looking at a "node degree" axis will read k as degree, since k_i is degree at :227 and :242 has k and k_j in one line.
- m is the BA parameter in Fig. 1 and the kept-token count in App. A2.
- "starts" means walk starts and solver starts: the Fig. 2(c) legend says "starts differ 0.56%".
- C is the total count (:401) and also a constant (:242), next to the corpus 𝒞.
- P is the transition matrix and also an SVD factor (:472).
- t is the subsampling parameter and also a step index.
- **Fix:** define k = 5 negatives in the Fig. 1 caption, write "solver starts" in the legend, and rename the clashes.

**15. Fig. S2 contradicts :289** ("optimal norm falls with degree at every window").
- At windows 7 and 10 the optimum rises from the first to the second bin (≈3.36→3.38 and 3.15→3.17; zoom crops `zoom_S2c.png`, `zoom_S2d.png`).
- The 20-epoch curve exceeds the optimum there (r_max 1.013 and 1.010; `fig2_numbers.json`).
- **Fix:** say "above degree ≈3".

**16. Fig. S3 caption overclaims** (supp.tex:47–48).
- "Give the same curves": after mean normalization the Murray last bin is 1.30 against 1.10, and S&W's is 0.60 against 0.51, i.e. 15% shifts.
- "Up to 24% smaller" can't be read from a figure that divides each series by its own mean.
- The main text (:188) is accurate. **Fix:** plot the bin ratio raw/balanced, or reword the caption.

**17. Figure citations for things the figure doesn't show.**
- :250 "scores lie between −2.3 and −0.8 in Fig. 1(c)": Fig. 1(c) plots norms, not scores.
- :287 "Reusing one corpus would add an excess … (Fig. 2(a))": Fig. 2(a) is the fresh-corpus run. The excess shows only against Fig. 1(c).

**18. Optima identified by colour alone** (Fig. 1(c) and inset; Fig. 2(a)).
- Three dotted lines lie within 0.045 of each other, next to the dashed Qiu line.
- In grayscale the three setting hues differ by 13–19 grey levels (`cvd.py`), so the inset can't be decoded.
- The legend swatch for "exact optimum" is grey rather than per setting.
- Fig. 2(a)'s legend omits the dashed Qiu line that its caption mentions.
- **Fix:** label each inset line with its value (1.304, 1.259, 1.275) and add Qiu to the legend of 2(a).

**19. Colour-vision deficiency in the crowded panels.**
- Under deuteranopia, Fig. 2(c) ca-AstroPh (#CC79A7) and Bitcoin OTC (#009E73) both turn grey (ΔE76 18.6), and wiki-Vote and AS Internet both turn olive (18.3).
- Fig. 1(a) has the same pairs (organizations/wiki-Vote, hep-th/ca-AstroPh).
- In Fig. 2(c) five series cross inside a 0.96–1.05 band, and in Fig. 1(a) four overlap at frequency < 300. Marker shape at 2.8 pt is the only cue left.
- `style.py:6` promises "a direct label" for every network, but none is drawn.
- **Fix:** label lines at their ends, enlarge markers, or split (c) into shortfall and no-shortfall facets.

**20. Fig. 2(b) and S2:** the 3-pt black optimum line is drawn over the trained markers and hides them where they converge (degree 2–5). **Fix:** draw it underneath and thinner, or as open black markers.

**21. Statistics mixed across panels:** bin means in Fig. 1 and 2(a); bin medians in 2(b), 2(c) and S2. Harmonise or state why.

**22. Ambiguities in the Fig. 1 caption.**
- "wiki-Vote, ca-AstroPh, and Cora … reuse one corpus for all epochs" (:80) implies the other series don't, but all of them reuse a corpus (:260).
- BlogCatalog in Fig. 1(a,b) uses 10n degree-proportional starts, while Fig. 2(c)'s BlogCatalog uses 10 uniform starts per node (`sampled_target/blog.py:4`). Readers will assume they are the same run. Say so.
- The caption runs to about 22 printed lines, mostly settings. Move these to a settings table (#54) and keep the caption to encodings.

**23. No network summary table.**
- Only BlogCatalog has n and E (:73).
- For wiki-Vote, ca-AstroPh, Cora, AS Internet and Bitcoin OTC there are no sizes, no statement of whether they are directed, weighted or signed, and no symmetrization rule.
- AS Internet and Bitcoin OTC aren't named in the data-availability statement (:372).
- **Fix:** add a Table I (n, E, ⟨k⟩, k_max, directed or weighted, source, held-out fraction).

**24. Build and bibliography.** Clean: no undefined references or citations, no overfull boxes, every font embedded (`pdffonts`), and the supplement compiles on its own. Things to fix:
- main.log:482 "A float is stuck (cannot be placed)" at input line 324 (near Fig. 3, `[tp]`). Add `floatfix` or move the environment.
- main.log:486 underfull \hbox (badness 3635) in App. B (:464–467).
- main.blg: "can't use both volume and number fields in zhiyuli2016learning".
- Reference casing: [3] "Deepwalk", [5] "deepwalk, line, pte, and node2vec", [22] lowercase EMNLP venue.
- [1] reads "arXiv preprint arXiv:1709.05584", which repeats arXiv.
- 16 of the 36 references have no DOI. Most are conference or arXiv entries, which is acceptable. Three should have one: the journal article dehghan2022evaluating (J. Complex Netw. 10, cnac030), qiu2018network (WSDM, ACM) and schnabel2015evaluation (ACL Anthology).

**25. Smaller points in Fig. 3.**
- The legend says "Gensim", while the text says "trained vectors" and the captions say "Gensim defaults".
- The graph order (wiki-Vote, ca-AstroPh, BlogCatalog, Cora) differs from the text (:319) and from Fig. 2(c).

## Per-figure audit

| Figure | Min font at print (pt) | Under deuteranopia/protanopia? | Grayscale? | Error bars | Labels and symbols | Claim where cited supported? |
|---|---|---|---|---|---|---|
| Fig. 1 (p. 3) | 3.5 (inset exponents); 5.0 inset ticks; 4.6 tick exponents; legends 6.35 | Mostly, but organizations/wiki-Vote and hep-th/ca-AstroPh are near-identical; only 2.8-pt markers separate them | No for the three dotted optima and inset (colour only) | s.e. over 5 seeds, hidden in 94/95 bins; none for 3 single-seed series | (a)–(c) match; "tokens" misused; k undefined in caption; colours and markers mean different things in (a) and (b,c) | (a), (b), (c) yes. :250 (scores) not shown. 134% comes from a hollow bin |
| Fig. 2 (p. 5) | 4.6 (exponents); (c) legend 5.65 | (c) No: ca-AstroPh and Bitcoin both grey, wiki-Vote and AS both olive | (b) yes; (a) optima no | (a,b) s.e., invisible; (c) none (5/6 one seed) | Hollow has two meanings in (c); legend shows filled for hollow series; (a) legend lacks Qiu; "starts" ambiguous | (b) yes for BlogCatalog. "Within 4%" false (Bitcoin 4.3%). "Optimum falls on real networks" not shown beyond BlogCatalog. Headline vs (a) residual excess |
| Fig. 3 (p. 6) | 4.6 (†); legend 6.3 | Yes | Yes (fill and hatch) | None. Seed s.d. ≤ 0.0011 stated; split s.d. not | Defined; axis truncated at 0.5 hides Cora PA | Partly. A systematic +0.003–0.011 AUC for the optimum is invisible; Cora omitted in text |
| Fig. S1 (supp p. 2) | 2.9 (all text 2.9–5.3) | n/a | n/a | 95% bootstrap over nodes (the right idea) | No panel letters; y = raw length; "PNAS" naming | **No: stale, a different Fig. 1, never cited** |
| Fig. S2 (supp p. 3) | 4.2 (exponents); legend and ticks 5.8–6.0 | Yes (sequential blues) | Yes | s.e., invisible | (a)–(d) match | Mostly. Contradicts "falls at every window" at w7 and w10 |
| Fig. S3 (supp p. 3) | 4.2 (exponents); 5.9 | As Fig. 1 | As Fig. 1 | As Fig. 1 | (a,b) match | Rank claim yes. "Same curves" and "24% smaller" not visible |

## Questions for the authors

1. Is the 134% in :260 meant to come from the hollow Murray bin? What is it for bins with at least 30 nodes?
2. Why plot seed s.e. of bin means, which is invisible, instead of within-bin bootstrap intervals over nodes?
3. Do you regard Fig. 3's consistent optimum advantage (3–10 seed s.d. on three graphs) as negligible? If so, against what scale?
4. Are AS Internet and Bitcoin OTC from the benchmark of Ref. [29]? How are direction, weights and signs handled?
5. What does Fig. 2(c) look like with fresh walks? That would separate the two "parts" the caption names.
6. Is Fig. S1 meant to stay? If so, will it be rebuilt from `fig1.py`'s series and bins?

## Recommendation

**Major revision** (presentation and consistency only). **Confidence: 4/5.** The new main figures are close to submission quality in layout. The blockers are a stale supplemental figure with a false caption, a headline claim without a figure, and one incorrect bound.

## ACTION ITEMS

| ID | Severity | Location | Problem | Proposed fix | Type | Effort |
|---|---|---|---|---|---|---|
| R4-01 | blocker | supp.tex:21–31; figures/bin_support.pdf; scripts/step0/bin_support.py | Fig. S1 is a previous Fig. 1: raw lengths, PNAS vectors and settings, different bins, missing series, hollow < 10. The caption is false, nothing cites it, text is 2.9–5.3 pt, and it is copied by hand | Rebuild from fig1.py series and bins (balanced, six data sets, hollow < 30), write directly to paper/current/figures, add panel letters, cite it, or delete it | PR | M |
| R4-02 | blocker | main.tex:23, :98, :289; Fig. 2 | "Optimum falls with degree on real networks" is plotted only for BlogCatalog | Add optimum ÷ mean against degree for all six networks (new Fig. 2 panel or supplement), or restrict the claim | ISSUE | S |
| R4-03 | major | Fig. 2 caption :272; text :299–301 | Bitcoin OTC deviates up to 4.3% ("within 4%" is false). AS Internet's optimum is unaccepted (0.64%) but uncaveated in the text. "Match" is undefined. Single seed | Use "within 5%" and one stated tolerance; add the AS caveat at :300; note single seed | PR | XS |
| R4-04 | major | Figs. 1, 2; scripts/paper_figs/style.py | One colour or marker means a data set in one panel and a setting in another (vermilion = organizations, Murray, AS; green = hep-th, S&W, Bitcoin; square and triangle reused). The settings legend sits above (a) | Separate palettes and markers for settings and for data sets; put the settings legend inside (b) | PR | S |
| R4-05 | major | All figures (fontsizes.py) | Text under 6 pt: Fig. 1 3.5/5.0/4.6; Fig. 2 legend 5.65; Fig. 3 † 4.6; S2 5.8; S3 5.9; S1 2.9 (new evidence on #52) | Legends ≥ 6.5 pt, inset ticks ≥ 6 pt, plain 1/10/100 log ticks, supplemental figures drawn at their included width | PR | S |
| R4-06 | major | Fig. 2(c); style.py:63–72; Fig. S1 | Hollow means both "unaccepted optimum" and "< 30 nodes"; legend filled while plot is hollow; 2.8-pt markers leave a 1.4-pt hole; P, X and * markers have no interior | One meaning per encoding (dashes only for unaccepted), markers 3.5–4 pt with interiors, legend matches plot, caption covers (c) | PR | S |
| R4-07 | major | Fig. 1 :79; Fig. 2 :273–279 | Seed s.e. hidden in 94/95 bins; within-bin uncertainty never shown; single-seed series have none | Shade bootstrap intervals over nodes; say where bars are invisible; 5 seeds for the Fig. 2(c) networks | ISSUE | M |
| R4-08 | major | Fig. 3; text :326–328 | Optimum beats trained by 0.003–0.0045 (model) and 0.010 (cosine), 3–10 seed s.d., invisible in bars; Cora omitted; split s.d. unreported; axis hides Cora PA | Paired Δ AUC panel per split with s.d.; report Cora; start the axis at 0.45 or mark Cora PA; call the difference small but systematic | PR | S |
| R4-09 | major | Fig. 2 caption :272; panel (a) | Headline "two parts" is contradicted by the 5–12% residual excess under fresh walks; (c) mixes both parts; the residual is unreadable on a 1.25–3.0 axis | Retitle; add a trained/optimal ratio inset or panel for (a) | PR | S |
| R4-10 | major | main.tex:260 | 134% comes from a hollow (< 30-node) bin with the only visible s.e.; the largest from bins with ≥ 30 nodes is 67% | Quote 67% or flag the bin | PR | XS |
| R4-11 | major | main.tex:74, :188, :276; supp.tex:23, 29, 40, 47, 52–80, 77 | Supplemental figures cited in order S3, S2, never S1; hard-coded cross-document references; no APS SM reference note; S2 section duplicates App. A2; empty S1 heading; label and file names swapped | Renumber by first citation; use xr-hyper; add an "See Supplemental Material at [URL]" bibliography note; single-source the derivation; rename files and labels | PR | S |
| R4-12 | major | .gitignore:17; Figs. 1(a), 2(b,c), S2, S3 | Figure inputs (.npz) untracked and absent from a clean checkout; S1 copied by hand (new evidence on #52) | Commit binned summaries or archive the arrays; add Makefile figure targets | ISSUE (append to #52) | M |
| R4-13 | minor | main.tex:79; fig1.py:13, 43 | "Tokens" used for nodes in the bin rules | Replace with "nodes" | PR | XS |
| R4-14 | minor | main.tex:75, 77, 227, 242, 401, 472; Fig. 2(c) legend | k (negatives vs degree), m, C, P, t and "starts" each have two meanings | Define k = 5 negatives in the Fig. 1 caption; legend "solver starts"; rename the clashes | PR | XS |
| R4-15 | minor | main.tex:289; Fig. S2(c,d) | Optimum rises over the first two bins at w7 and w10; trained exceeds the optimum there | "Falls with degree above degree ≈3" | PR | XS |
| R4-16 | minor | supp.tex:47–48 | "Same curves" overclaims (15% shifts); "24% smaller" can't be read from mean-normalized curves | Plot the raw/balanced bin ratio or reword | PR | XS |
| R4-17 | minor | main.tex:250, :287 | Figures cited for content they don't show (scores; reuse excess) | Cite the source or a table; point :287 at Fig. 1(c) vs 2(a) | PR | XS |
| R4-18 | minor | Fig. 1(c) inset; Fig. 2(a) | Optima identified by colour only (fails in grayscale); grey legend swatch; 2(a) legend lacks Qiu | Label inset lines with their values; per-setting swatches; add Qiu to 2(a) | PR | XS |
| R4-19 | minor | Fig. 2(c), Fig. 1(a) | Deutan collisions (ca-AstroPh/Bitcoin, wiki-Vote/AS, organizations/wiki-Vote) in overlapping bands; promised direct labels missing | Label line ends; larger markers; facet (c) | PR | S |
| R4-20 | minor | Fig. 2(b), Fig. S2 | Thick optimum line drawn over the trained markers | Draw it underneath and thinner, or as open markers | PR | XS |
| R4-21 | minor | Figs. 1, 2, S2 | Bin means in some panels, medians in others | Harmonise or justify in the caption | PR | XS |
| R4-22 | minor | main.tex:72–84, :277 | Caption implies only three series reuse a corpus; BlogCatalog walk starts differ between Fig. 1 and Fig. 2(c); "s.e. (one seed)"; 22-line caption full of settings | Reword; state the start rules; "no error bars" for single seeds; move settings to a table (#54) | PR | XS |
| R4-23 | minor | main.tex:73, :277, :372 | No network table; five networks lack size, direction and weight information; AS and Bitcoin not named in data availability | Add Table I (n, E, ⟨k⟩, k_max, directed or weighted, source, holdout) | PR | S |
| R4-24 | minor | main.log:482, 486; main.blg; references.bib | Float stuck (input l.324); underfull box App. B; zhiyuli2016learning has both volume and number; casing in [3], [5], [22]; "arXiv preprint arXiv:" in [1]; missing DOIs for dehghan2022evaluating, qiu2018network and schnabel2015evaluation | Add floatfix or move Fig. 3; brace-protect casing; drop number; add DOIs | PR | XS |
| R4-25 | minor | Fig. 3 | Legend "Gensim" vs "trained" and "Gensim defaults"; graph order differs from text and Fig. 2(c) | Harmonise the label and the order | PR | XS |
