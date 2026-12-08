---
name: paper-prose
description: House style for writing or editing prose in this project's PRE paper (abstract, introduction, methods, results, captions, discussion, supplement, rebuttals). Rules reverse-engineered from YY Ahn's draft in paper/archive/20261207_norm-turnover/main.tex. Use whenever drafting, revising, or tightening any paper text, figure caption, or theorem statement.
---

# Paper prose: the YY/PRE register

Reference text: `paper/archive/20261207_norm-turnover/main.tex` (YY Ahn's sections; the intro's first two paragraphs are Sadamori's).
When unsure, find the closest passage there and imitate it.
These rules sit on top of the project AGENTS.md (three statement types) and the global LaTeX rules (`~`, dashes, quotes).

The draft's register comes from one habit: **each sentence makes one checkable claim, at its exact scope, and the next sentence says what that claim does not cover.**

## 1. Sentences

- One sentence per source line. Mean length about 16 words; split anything over 30.
- One claim per sentence. If a sentence has "and" joining two findings, make it two sentences.
- Do not over-split. A parallel list of conditions or settings stays in one sentence ("provided the walks are infinitely long, negative samples are drawn in proportion to degree, and the dimension is large enough"). Runs of sentences under 8 words read as choppy; the draft has almost none.
- Declarative only. No questions, exclamations, contractions, or "Let's".
- Subject first, then a strong verb: "Context mixing removes the decreasing branch." Not "It can be seen that the decreasing branch is removed by context mixing."
- "We" for what the authors did (past tense: "We trained", "We generated"). Present tense for theorems, figures, and what results show ("The score is block-constant", "Figure 2 compares").
- Small counts in words ("five graphs", "twenty epochs"); measured values and parameters as numbers with their precision ("\(0.881\)", "\(144{,}000\)").
- Banned: very, clearly, obviously, remarkably, interestingly, importantly, crucial, powerful, novel, significant (unless statistical), black box, plays a role, in order to, etc., e.g. lists ending in "and so on".
- No announcing sentences ("This prompts us to ask", "Let's understand why"). State the question or the result directly.

## 2. Paragraphs

Default shape, used throughout the draft:

1. **Claim**: the paragraph's point, in the first sentence.
2. **Evidence**: the equation, number, or citation that supports it, with its conditions.
3. **Boundary**: what it does not show, or the condition it needs.

Example (draft, lines 710–714): claim (gradient flow conserves imbalance) → evidence (raw and balanced norms differ by 0.55–1.15%) → boundary ("This empirical agreement does not establish convergence or structurally determined norms.").

Paragraphs run 3–7 sentences. Transitions are logical, not decorative: "Therefore", "Thus", "Consequently", "In contrast", or none. Avoid "Furthermore", "Moreover" as openers unless adding a parallel result.

## 3. Calibrating claims

Hedge through **scope**, not through modal verbs. The draft uses "may/might/could" once in 400 lines.

- State conditions inside the claim: "within each community", "for \(F_{ab}>0\) on all block pairs", "under the original learning-rate schedule", "at window one".
- After a result, add the boundary sentence. It must name the specific limit of *this* result (which setting, which graph, which readout); never paste a stock phrase where it does not fit, and skip it when the claim is exact and fully scoped already. Forms from the draft:
  - "This is a statement about what the fixed objective permits, not which solution training selects."
  - "X supports robustness without proving uniqueness."
  - "Neither A nor B establishes convergence."
  - "X is consistent with Y; it does not establish Z."
  - "X need not Y."
- Label provenance: "declared before the held-out runs", "added after inspecting this failure", "We treat this second fit as exploratory because its form was chosen after the global model failed." "post hoc".
- Report failures as findings, with the numbers: "It failed at the strongest subsampling threshold: the observed curve peaked near degree \(7.73\), whereas the model predicted a monotone increase through the highest bin."
- Never claim more than the experiment tested. If a mechanism is not identified, say "does not identify the mechanism".
- Every statement is one of the three types in AGENTS.md: exact result, tested prediction (rule written before the run), or stated gap.

## 4. Numbers and figures

- Give endpoints, not only summaries: "decreases from \(3.507\) in the lowest degree bin to \(2.297\) in the highest, with Spearman correlation \(-0.758\)."
- Name what every error bar measures and what it does not: "standard errors over those pooled nodes and do not measure variation between seeds."
- Counts with denominators: "eight of nine peaks", "Seven of ten window-five fits".
- Every number traces to a script or results file; do not round differently from the source.

**Captions.** First sentence: a noun-phrase title or the finding ("Exposure and context interventions."). Then one declarative sentence per panel, "(a) ... (b) ...", each stating what the panel shows. Then what points, bands, and error bars are. Last: one limitation sentence ("This comparison demonstrates schedule dependence at a fixed epoch count, not convergence or matched optimization progress.").

## 5. Terms

- Define each term once, by an equation or a "Define"/"Let"/"Write" sentence, then never vary it. Canonical terms here: degree propensity \(\theta_i\), expected degree, realized graph, population proxy, stationary distribution, exposure, context specificity (context KL), negative-sampling exponent \(\alpha\), balanced norm, raw norm, factorization gauge, inverted-U.
- Spell out acronyms at first use in the abstract and again in the body: degree-corrected stochastic block model (DCSBM), skip-gram with negative sampling (SGNS), Kullback--Leibler (KL).
- Use network-science and statistical-physics vocabulary over ML vocabulary: node, degree, configuration model, expected graph, stationary, population, ensemble. Say "word" only for text corpora.
- Every norm claim names its gauge (raw or balanced).
- Name objects specifically: "the normalized-adjacency eigenspace", not "spectral methods"; "Gensim word2vec, window 1", not "the model".

## 6. Mathematics

- Inline math with `\( \)`, display with `equation` and a `\label` on every numbered equation.
- Introduce symbols with "Let", "Write", "Define", "Denote"; one symbol per sentence where possible.
- Refer as "Equation~\eqref{}" (spelled out, including mid-sentence), "Fig.~\ref{}", "Table~\ref{}", "Theorem~\ref{}", "Corollaries~\ref{} and~\ref{}", "Supplemental Material, Sec.~\ref{sm-...}".
- Theorem titles state the result as a sentence or phrase: "Degree controls radius in the population eigenspace", "Degree cancellation at \(\alpha=1\)". Section titles are short noun phrases: "Factorization gauge", "Raw random-walk pairs".
- Proofs: one step per line, each starting with what licenses it ("Differentiation gives", "Minimality gives", "Substituting ... yields").
- After a theorem, one short paragraph on what it does not assume or claim ("The lemma does not require \(M\) to be positive semidefinite or its factorization to be unique.").

## 7. Citations and prior work

- Cite the exact location when using a specific result: `\citet[Lemma~S9]{davison2024community}`, "[Eqs.~(16)--(17)]", "(Theorems~2 and~3)".
- `\citet` when authors are the grammatical subject ("\citet{qiu2018network} identify the matrix targets for ..."); `\citep`/`\cite` otherwise.
- Describe prior work by what it proves, in its own scope, then one sentence on what is new here: "This cancellation is explicit in~\citet[Lemma~S9]{davison2024community}; here it follows for the finite population-walk proxy with ordered SGNS."
- Gap sentences name what prior results leave undetermined, without disparaging: "These results alone do not determine the norms returned by finite stochastic optimization."
- Every non-obvious factual claim has a citation, a derivation, or a pointer to a result in the paper. If none exists, cut the claim or mark it `% TODO: source`.

## 8. Section templates

**Abstract** (about 200--250 words, no citations, no undefined symbols beyond the essential): object and why its meaning is ambiguous → what is compared → exact results → experimental results with headline numbers → the honest limit → what the results distinguish.

**Introduction**: what the object is and how it is used → what has been observed (cited) → how it has been interpreted (cited) → why that remains open (one gap sentence) → existing theory, grouped ("Two theoretical traditions address parts of the problem.") → what they leave undetermined → "We ..." paragraphs that state the results concretely (exponents, conditions) → scope ("Our formulas apply to DeepWalk; equivalently, node2vec with \(p=q=1\)").

**Results**: setup paragraph (what was generated, sizes, seeds, what is held fixed) → result paragraphs with endpoints and correlations → boundary sentence per result.

**Discussion**: results sorted by status (exact, demonstrated, not established) → relation to prior accounts → a dedicated limits paragraph opening "The numerical evidence has clear limits." listing each limit as one sentence → specific next tests.

**Conclusion**: 4--6 sentences; the first is the thesis in one line ("Random-walk embeddings do not have a single norm-degree law.").

## 9. Revision examples (working-draft sentence → house style)

- "DeepWalk, LINE and other skip-gram based network embeddings are very useful but they were treated as heuristics and ``black boxes''."
  → "DeepWalk and LINE were introduced as heuristics; \citet{qiu2018network} showed that both implicitly factorize closed-form matrices of the graph."
- "Such interpretations remain speculative and are not grounded in theory nor is the norm-frequency relationship checked for artifactuality."
  → "None of these readings is derived from the objective. None tests whether training alone produces the curve."
- "Let's understand why that's the case."
  → delete; open the paragraph with the claim it was introducing.
- "Therefore, the norm--frequency curves produced by works aren't a feature of data alone"
  → "The norm--frequency curve is therefore not a property of the data alone."
- "Unlike spectral methods, reducing SGNS' full rank optimum to rank-d matrix factorization product is an NP hard problem."
  → unsourced; cite the hardness result for weighted low-rank approximation or cut.
- "This shows that training alone can produce the whole curve."
  → check scope: Fig. 1(d) shows it on the expected graph only. "On the expected graph, training alone produces the entire curve."

## 10. Before handing back text

- [ ] One sentence per line; none over 30 words without reason.
- [ ] Every paragraph opens with its claim; every result has its boundary sentence.
- [ ] No banned words, questions, contractions, or announcing sentences.
- [ ] Every number traces to a file; every error bar says what it measures.
- [ ] Every term matches its first definition; every norm names its gauge.
- [ ] Every non-obvious claim is cited (with location), derived, or flagged.
- [ ] Global LaTeX rules: `~` before `\cite`/`\ref`, `--` for ranges, `---` unspaced, ``` `` '' ``` quotes.
- [ ] Leave the author's `% PLAN` and `% TODO` comments in place; edit prose only.
