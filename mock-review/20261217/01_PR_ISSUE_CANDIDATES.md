# PR and issue candidates, round 2026-12-17

Priorities: P0 desk-reject or veracity, P1 wrong as printed, P2 presentation, P3 later.
A scheduled round files at most three new issues and one PR; the rest stay here for the authors.

## Filed as

| Candidate | Filed as |
|---|---|
| Round folder | [#75](https://github.com/govgandhi/alt_means_sans_k/pull/75) |
| P-1 | not filed (one PR per scheduled round) |
| I-1 | [#76](https://github.com/govgandhi/alt_means_sans_k/issues/76) |
| I-2 | [#77](https://github.com/govgandhi/alt_means_sans_k/issues/77) |
| I-3 | [#78](https://github.com/govgandhi/alt_means_sans_k/issues/78) |
| C-1 (#54) | [comment](https://github.com/govgandhi/alt_means_sans_k/issues/54#issuecomment-7813989715) |
| C-2 (#53) | [comment](https://github.com/govgandhi/alt_means_sans_k/issues/53#issuecomment-7813990185) |
| C-3 (#52) | [comment](https://github.com/govgandhi/alt_means_sans_k/issues/52#issuecomment-7813990625) |

## PR candidates

### P-1 (P1; T-022, T-024): correct the Bitcoin OTC bound and the T1 source note

Source: R2-02, R3-03, R4-03, R5-02.
- [ ] `main.tex:272` and `:300`: "within 4%" → "within 5%" (Bitcoin OTC reaches 1.043 in `results/paper_figs/fig2_ratios.json`).
- [ ] `main.tex:202` source comment: say that R1 failed at its pre-registered point Pg (mean z² 1.39) and R2 failed, as `t1.json` records.

### P-2 (P1; T-024): caveat AS Internet's unaccepted optimum at `main.tex:300`, and stop counting Cora among the shortfall networks until its optimum is accepted

Source: R1-07, R2-14, R4-03.

### P-3 (P1; T-026): quote 67% (bins with at least 30 nodes) instead of 134% at `main.tex:260`, or flag the bin

Source: R4-10.

### P-4 (P1; T-008): add Zhang, Lu & Shai 2018 (doi:10.1145/3269206.3269320) and Levy, Goldberg & Dagan 2015 at `main.tex:47` and `:53`

Source: R1-01, R1-02, R5-10. Verify the other proposed citations (Landgraf & Bellay 2017; Fonarev et al. 2017; Turian et al. 2010) against their sources first.

### P-5 (P2; T-021): wording and attribution fixes

Source: R1-13 (Murray et al. at `:46`), R1-14 (Gao et al. are node embeddings, `:318`), R1-15, R1-16, R2-10 (`:220` non sequitur), R2-13 (causal wording).

### P-6 (P2; T-006, T-007): rebuild Fig. S1 from `fig1.py`'s series and bins or delete it; fonts ≥ 6.5 pt; separate palettes for data sets and settings

Source: R3-07, R4-01, R4-04, R4-05, R4-06, R4-11.

## Issue candidates

### I-1 (P0; T-022): two validation checks are reported as passing although their pre-written rules failed

Source: R2-02, R2-03, R3-03, R3-04, R3-05, R5-01, R5-02.
Decision: report T1 R1 and R2 and the overnight rules as written; say which read-out Appendix A validates, and either add an update-level check or define the target as the zero of the expected update; report the BlogCatalog loss checks.

### I-2 (P1; T-023): the link-prediction comparison uses set-aside runs and its own rule says the optimum does better

Source: R1-08, R2-05, R3-02, R3-06, R4-08.
Decision: drop the section, move it to the supplement with the rule's outcome, or rerun BlogCatalog at 25% with committed code and add a degree-stratified or per-node metric that can see the low-degree shortfall.

### I-3 (P1; T-024, T-025): Fig. 2(c) cannot separate corpus reuse from unfinished training, and the remainder mixes the two

Source: R1-04, R1-05, R1-07, R2-06, R2-12, R2-14, R4-02, R5-03, R5-06.
Analyses: fresh-walk, multi-seed runs on the six networks; the optimum against degree for all six; solve the realized corpus's loss to split expected optimum → corpus optimum → trained. Wait for PR #74's framing before rewriting the abstract.

### C-1 (comment on #54; T-007, T-015): figure inputs exist only on laptops and expired scratch

Source: R3-01, R3-09, R4-12.

### C-2 (comment on #53; T-008): new precedents for the current draft

Source: R1-01, R1-02, R5-10.

### C-3 (comment on #52; T-006, T-007): the new figures repeat the legibility problems, and Fig. S1 is stale

Source: R3-07, R4-01, R4-04, R4-05, R4-06, R4-07.

### Not filed this round

- T-027 balanced norms are not node-local (R2-08, R5-07): a score-row-norm robustness check on Figs. 1(c), 2(b), 2(c).
- T-028 "exact optimum" is a numerical minimizer, and the window-1 reason is wrong (R1-10, R5-04, R5-05): rename, ≥ 5 starts, per-node spread; state that zero-positive pairs leave the loss without a minimizer.
- T-010 Fig. 1's degree-proportional starts versus uniform starts for every optimum (R2-11, R3-10).
- R1-11, R1-12: a training-free map of unfixed negative weight across networks and windows; comparison with rank-d SVD and NetMF.
