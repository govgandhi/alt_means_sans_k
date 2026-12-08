# Within-degree check of the low-degree shortfall: protocol (frozen 2026-12-05, before any number below was computed)

Serves the stated gap in the GG_draft Results (why low-degree nodes approach the optimum slowly) and PLAN 4.1
(what the training part depends on). Two checks on existing data; no training. Scripts:
`scripts/sampled_target/within_degree_check.py`, `scripts/factorial/pair_range_check.py`.

## Framing

Degree, frequency and specificity are not alternatives. Degree sets a node's pair count (frequency) almost
exactly, and it also shifts its specificity; specificity further depends on the neighbours' degrees. So
degree is a common cause of the other two, and neither "frequency" nor "specificity" can be credited alone
from across-degree comparisons. The check asks a narrower question: **among nodes of the same degree, where
the pair count is nearly fixed, does the shortfall still vary with specificity?** Any of three answers is
possible, and none is treated as the expected one.

Known limit, stated now: within one degree, specificity is tied to the neighbours' degrees, which also set
how far trained the context vectors a node is fitted against are. A within-degree dependence on specificity
therefore shows a *neighbourhood* effect; it does not by itself show that specificity is the cause.

## Check 1: BlogCatalog, each degree separately

Data: overnight BlogCatalog runs, window 5 (Gensim defaults), fresh walks, 5 seeds
(`results/overnight/blog/defaults/reduced.npz`: per-node 5-seed median of trained/optimal balanced norm r at
the end of each run). Specificity KL_q and expected pairs per epoch M_i from
`results/sampled_target/blog/defaults/spec.npz` (exact counts from target.py; identical KL_q to reduced.npz).
Neighbour measure: mean log degree of a node's neighbours, from the graph.

- Shortfall s_i = 1 − r_i. Primary: 5 epochs. Reported, not scored: 10, 15, 20 epochs.
- Units: each degree d separately. A degree enters if it has ≥ 30 nodes and its median s at 5 epochs is
  ≥ 0.05 (there is a shortfall to explain). If a degree has < 30 nodes, it is merged with the next higher
  degree until ≥ 30 (not needed for d ≤ 40 on BlogCatalog).
- Frequency check (descriptive, first): coefficient of variation of M_i within each unit. If it exceeds 0.2
  in any unit, that unit is reported but flagged, since frequency is then not fixed.
- Statistic per unit: Spearman ρ(s, KL_q). Also reported: ρ(s, log M_i), ρ(s, neighbour mean log degree),
  ρ(KL_q, neighbour mean log degree), and the partial ρ(s, KL_q | log M_i).
- Outcome, over the scored units:
  - **No within-degree dependence**: |ρ(s, KL_q)| < 0.2 in ≥ 80% of units.
  - **Within-degree dependence**: |ρ(s, KL_q)| ≥ 0.3 with one sign in ≥ 80% of units.
  - **Unresolved**: anything else. Reported as such; no threshold is moved afterwards.

## Check 2: does F reach BlogCatalog's shortfall range?

Data: expected pairs per epoch M_i from `results/sampled_target/factorial/{F,C}/defaults/spec.npz` and from
BlogCatalog's `spec.npz` (same corpus rule: 10 walks of 80 tokens from every node, defaults).

- M*: the largest degree d on BlogCatalog whose median shortfall at 5 epochs is ≥ 0.05 (from Check 1);
  M* = median M_i at that degree.
- F is informative for a training experiment if each of F's two low-degree cells (small and large
  communities) has ≥ 100 nodes with M_i ≤ M*. Same count reported for C.
- If F fails, no F training is proposed until F is redesigned with lower degrees.

## Results (2026-12-05; check1.json, check2.json, check1.png in results/sampled_target/within_degree/)

**Check 1 — verdict under the frozen rule: "within-degree dependence", narrowly.** Degrees 1–11 scored
(median 5-epoch shortfall 0.34 at degree 1 to 0.05 at degree 11; degree 12 is below 0.05). In 9 of 11 degrees
ρ(shortfall, KL_q) ≤ −0.3 (share 0.82 against the 0.80 rule); degrees 8 and 10 give −0.29 and −0.27. The sign
is negative everywhere: at equal degree, more specific nodes are *less* short relative to their optimum.
Pair counts are fixed within a degree (CV 0.5–2.7%), yet ρ(shortfall, log M) is −0.41 to −0.60.
Partial ρ(shortfall, KL_q | log M) is −0.15 to −0.59. Within a degree, KL_q and the neighbours' mean log
degree have ρ = −0.95 to −0.98, so specificity and neighbourhood cannot be separated here (as stated above).
The dependence weakens with training (degree 1: −0.55 at 5 epochs, −0.18 at 20).

**Post hoc, not part of the rule.** The relative shortfall has the optimum in its denominator, and the optimum
itself rises with KL_q within a degree (ρ 0.75–0.84). On the absolute shortfall (optimal − trained norm),
ρ with KL_q is −0.08 to −0.38, and +0.17 at degree 1. Part of the frozen-rule result is therefore the ratio.
Conclusion carried forward: within a degree, the shortfall is not independent of the node's neighbourhood,
but the size of that dependence depends on the measure, and specificity is not separable from neighbour
degree on BlogCatalog.

**Check 2 — F is informative.** M* = 815 pairs per epoch (BlogCatalog degree 11). F's low-degree cells have
404 of 991 (small communities) and 1,203 of 2,930 (large communities) nodes at or below M*; high-degree cells
have none. C has 1,610 of 7,699.
