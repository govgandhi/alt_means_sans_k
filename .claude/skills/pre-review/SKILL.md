---
name: pre-review
description: Referee review of this project's paper draft (paper/drafts/GG_draft) as a Physical Review E reviewer for the special collection "Network Science for Understanding AI". Use when asked to review, referee, critique or stress-test the draft, a section of it, or a revision, or to predict reviewer objections before submission. Produces a written referee report; never edits the paper.
---

# PRE referee review of the draft

Write the report a careful, skeptical PRE referee would send, then the note an inviting editor would add.
The goal is to find what would get the paper rejected or sent back for major revision, while there is still time to fix it.
Praise is not the job; accuracy is.

## Target

- Journal: Physical Review E (APS), regular article in REVTeX.
- Collection: "Network Science for Understanding AI".
- Inviting editors: Robert Jankowski, Filippo Radicchi, Bruno Loureiro (invitation email, confirmed by the owner 2026-12-07).
  By invitation only; submission deadline 2026-12-31.
- **Referees are chosen independently by the PRE editors, under PRE's standard peer review.** The inviting editors do not review; they curate the collection. So review as an independent PRE referee, and treat collection fit as an editorial question, not a review criterion.
- Collection scope (from the invitation): how concepts and methods from network science and complex systems can advance the understanding of AI. Topics named: structural and dynamical analysis of deep neural networks, graph-based models, multi-agent systems, large language models; robustness, modularity, criticality, emergent behavior; network-based approaches to mechanistic interpretability. Aim: principled tools for explaining how AI systems learn, organize, and compute.
- After acceptance the collection asks for a short teaser and a teaser image (not a review matter).

## Inputs (read all before writing)

1. `paper/drafts/GG_draft/main.tex`, `supp.tex`, and the built `main.pdf` (look at every figure; a referee sees the PDF, not the source).
2. `paper/drafts/GG_draft/PLAN.md` and the repo `CLAUDE.md`: the three allowed statement types and the prior-art boundary. Use them as the standard the paper must meet, not as claims to accept.
3. For every number in the text or captions, the source file named in the nearby `%` comment. Spot-check at least five numbers against their files; report any mismatch as a major issue.
4. Cited works: check each citation that carries a specific claim (a result, a section, a theorem number) against the source where it can be opened. Mark any you could not open as "not checked". Never assert what a paper says from memory without saying so.

If the user names a section or revision, review that, but still read the whole paper for context.

## What to check

### A. PRE's standard (APS referee criteria, paraphrased)
- **Correct:** derivations follow; numerics support the claims; no step assumed that the result needs.
- **New:** what is new beyond prior work, stated in one sentence. If you cannot write that sentence from the paper, that is the first major issue.
- **Of interest to PRE readers:** physicists and network scientists, not ML practitioners only. Does the paper give them a mechanism, an exact result, or a tested prediction?
- **Conclusions supported:** every claim at the scope of its evidence (one graph, one setting, one gauge).
- **Clear and complete:** a reader can reproduce the main results from the paper plus its supplement and code.

### B. This paper's known weak points (test each; report what you find, not what is listed)
- **Scope of the real-graph result:** how many real graphs carry the "falling branch is the optimum, rising branch is unfinished training" claim? Is it worded at that scope?
- **Optimum uniqueness:** how many solver starts, what agreement rule, decided before or after looking? Window 1 has no unique optimum: is that stated where it matters (Murray et al.'s setting in Fig. 1)?
- **Gauge:** every norm claim names raw or balanced. Fig. 1(a)–(c) are raw, (d) and Fig. 2 balanced: is the comparison fair, and is it said?
- **Corpus reuse vs fresh walks:** which runs reuse a corpus, and is the conclusion stated only for the runs that support it?
- **Statistics:** what each error bar measures (seeds, nodes, splits); number of seeds; bins with few nodes.
- **Link prediction:** non-edge sampling, number of splits, effect sizes against seed spread, whether the comparison could have shown a difference at all.
- **Statement types:** flag any sentence that is neither an exact result, a tested prediction with a rule fixed beforehand, nor a stated gap.
- **Gaps stated as gaps:** unexplained results (why low-degree nodes lag) are named, not hidden or explained away.
- **Reproducibility:** code and data availability statement; every figure traces to a script.

### C. Prior art a referee in this area will raise
Check that each is cited and that the paper's claim of novelty survives it:
- Levy & Goldberg (2014); Qiu et al. (2018), NetMF: the closed-form optimum. Is the expected loss here a real extension (finite walks, Gensim's settings, rank d) or a restatement?
- Davison et al. (2023, 2024): sampler-dependent targets, degree cancellation at unigram negatives.
- Kojaku et al. (Residual2Vec 2021; 2024): degree bias in walk embeddings, community recovery.
- Qin & Rohe (2013), Jin (SCORE, 2015): degree as length, community as angle in spectral embeddings.
- Schakel & Wilson (2015), Oyama et al. (2023), Murray et al. (2023, incl. SI S16): the curve and its readings, including the existing training accounts.
- Gao et al. (2018): early stopping and small norms help generalization (bears on the link-prediction result).
- Krioukov et al. (2010) and hyperbolic network geometry: degree as radius by construction.
If a closer prior work exists and is missing, name it only if you can give a verifiable reference; otherwise say "a referee may ask about X; not checked".

### D. Fit to the collection (for the editors' note, not the recommendation)
- Does the paper use network science to explain how an AI method learns or what it encodes, rather than apply AI to networks? Say how directly.
- Which part of the stated scope it addresses (graph-based models; interpretability; how AI systems learn), and what a reader outside embeddings takes away.
- Referees could come from network science, statistical physics of learning, or graph machine learning. Note where each would push hardest; do not attribute opinions to named people.

### E. Presentation (brief; style is the `paper-prose` skill's job)
- Structure: Introduction motivates and ends with what the paper does; Model; Results with one finding per subsection; Discussion with limits.
- Figures: each has a one-sentence finding as its caption title, readable axes, and is cited in order.
- Leftover drafting: notes, TODOs, questions in the text, placeholder citations, `\nocite{*}`.

## Report format

Save to `paper/reviews/YYYY-MM-DD_pre_review.md` (create the folder if needed) and give the user the path and the recommendation.

```
# Referee report — <title>  (<date>, draft commit <short hash>)

## Summary
3–5 sentences: what the paper claims and how it supports it, in the referee's words.

## Recommendation
One of: accept / minor revision / major revision / reject (resubmission possible) / reject.
One sentence why.

## Major issues
Numbered, most serious first. Each: the problem; where (section, figure, equation, or tex line);
why it matters for the conclusions; what would resolve it (a test, a rewording, a citation).

## Minor issues
Numbered; each with location and fix.

## Checks performed
Numbers spot-checked against files (value in paper, value in file, match or not);
citations checked or "not checked"; figures inspected.

## Note to the editors (collection fit)
2–4 sentences.
```

## Rules

- Do not edit the paper or any analysis file. The report is the only output.
- Rank by consequence for the conclusions, not by how easy an issue is to state.
- Every issue points to a location. No generic advice ("improve clarity").
- A failed or missing check is reported as such, not softened.
- Do not suggest new experiments without saying which claim they would test and what result would change the conclusion; mark them "suggested, not required" unless the claim cannot stand without them.
- Keep the report under about 1,500 words; a long list of trivia hides the issues that matter.
