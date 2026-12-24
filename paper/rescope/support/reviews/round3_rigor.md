# Round 3 — methodological rigor of LEDGER.md (2026-12-18)

Sources read: paper/rescope/LEDGER.md, main.tex (placeholders), analysis/evidence_inventory.md (E1, E9, E10, E34–35, E39, E42), research/theory_check.md, repo_facts.md. Checked data/external directly.

## Repo facts that change the plan
- **No labelled real graphs exist besides BlogCatalog.** `dclp_benchmark/raw` = 90 bare edge lists (`net_*.txt`, `u v` per line); the zip holds nothing else. ~41 are Facebook100 schools, 7 p2p-Gnutella, 2 highschool. BlogCatalog `group` is 39 *overlapping* labels (PROVENANCE.md: "unused"). Under rule 2 the C4 labelled set is n=1 and k-means AMI on overlapping labels is ill posed. "≥80% of labelled graphs" is meaningless.
- The set is not 90 independent graphs: 41 Facebook100 + 7 Gnutella are near-replicates. "80% of graphs" is dominated by Facebook100.
- Window-1 "79%" has no result file (repo_facts 5); C11 SW arm shows fresh excess *larger* at high degree (−25%), unreported in C11's sentence.

## Per-claim table
| C | Pass establishes claim? / gap | Rule verdict | Fix | Essential? |
|---|---|---|---|---|
| C1 | Yes; brute force 2e-13 on a toy. Gap: check only at small n/one setting grid. | n/a (exact) | State settings grid checked. | Yes (foundation) |
| C2 | Yes as limits; only if conditions copied verbatim (α=1, degree negatives, L→∞). | n/a | Use theory_check safe wordings. | Yes (positions work) |
| C3 | Exact only w/ self-loops, stationary starts, no subsampling, plus −log(1−J/M) term; residual 0.25 at n=120. Gensim graphs have no self-loops (0.58). | TODO size not computed | Compute correction and self-loop term at n=10^4 *before* writing "up to". | Supporting; can be one paragraph |
| C4 | Fails as posed: no labelled real graphs. DCSBM arm is stationary-start while T elsewhere is uniform (protocol split). |AMI-diff<0.05 is equivalence without power: two bad AMIs agree. | DCSBM grid only (planted labels), report AMI(O_d), AMI(T) and floor AMI(degree-only); drop "real labelled". | Cut to review + DCSBM; angle part is prior art |
| C5 | Yes (algebra). | n/a | — | Yes |
| C6 | Yes, but exact only with degree starts; uniform starts give ∝1/L spread. Fig.1(c) uses uniform starts; data untracked. | n/a | State start law; track files; give spread at paper's n,L. | Yes (cleanest training-part evidence) |
| C7 | A "classification" is description, not a test — cannot fail. Halves-of-bins sign is unstable with few bins and ties. | Not a test | Relabel *exact computed result* (descriptive); report Spearman with bootstrap CI per half; class "undetermined" if CI spans 0. | Useful; not a tested claim |
| C8 | See circularity below. Prior BlogCatalog failed (E34–35); model graphs passed (E39, E42). | Rule loosened vs E34 (0.7→0.5, all groups→median): goalpost move after a fail. | Keep E34 thresholds or declare new rule explicitly as new and report E34 failure beside it. | Optional; interesting but not needed for thesis |
| C9 | Monotone gap decrease ≠ convergence to O_d; also can't separate training from fresh-walk noise floor. "Every bin" + 80% has unknown power. | Weak | Rule on gap/seed-SD; add noise floor (gap between two O_d starts, two T seeds at epoch ∞ proxy). | Yes (core) |
| C10 | No pass rule → not tested; "0.95" lacks noise reference. | Descriptive | Shortfall if T/O_d CI (seeds) < 1 in lowest resolved bin; report count. Call it a measured result. | Yes (core) |
| C11 | Supported on expected BA only (one graph). SW contradicts at high degree. | ">50% in every bin" fails already for SW top bins if applied. | Pre-state arms (A, B, SW); report SW failure; extend to ≥1 real graph or scope to BA. | Yes, scoped |
| C12 | Boundary fact; needs file. Owner said ignore window 1 (memory 11-24). | n/a | Cut or one sentence with file. | Cut |
| C13 | Existing pilot failed its margin rule on 4 graphs; 2-SD rule with 3 seeds has no power and no multiplicity control over 91. | Underpowered | Paired test across graphs (sign test on dot-minus-cosine Δ), α fixed; or cut. | Cut (goose chase) |

## Circularity
- **C8.** Specificity KL is computed from J (row of J normalised vs marginal); the O_d norm is a functional of log(J/N). Both are deterministic functions of the same matrix, so a high correlation is a property of the map J→U, not evidence about data. This is legitimate only as an *exact-result description* ("what the optimum's norm tracks"), not as a "tested" finding. The genuinely non-tautological test was E39: specificity order frozen from graph construction (community sizes) before solving. Recommend: C8 type = exact/descriptive; the test, if any, uses a specificity proxy not computed from J (planted community size, or KL from the graph's adjacency A at window 1 while norm uses window 10 — still related, state it).
- **C10/C9.** T/O_d is real (T is not computed from O_d). Fine.
- **C6** "optimal vectors equal" is a definition-level consequence; label exact, not finding.
- **R-acc**: O_d accepted by agreement across starts says nothing about global optimality; label "reproducible stationary point".

## Selection
- Graph-set rule is outcome-free (good), but graphs failing R-acc are not missing at random: likely large/high-heterogeneity graphs where low-degree bins matter most for C9/C10. Report results on the accepted set *and* a characterisation (n, heterogeneity) of rejected ones; state C9/C10 counts over all 91 with "not accepted" as its own category, not removed from denominators.
- "Resolved bin ≥20 nodes" silently drops the lowest-degree tail in small graphs (105 nodes) — exactly where the shortfall lives. Use log bins merged until ≥20 nodes, fixed algorithm, stated before run.
- Multiple comparison: 80%-of-graphs thresholds are ad hoc; replicates (Facebook100) inflate. Report per family (Facebook100, Gnutella, other) and give a binomial sign test.

## Protocol consistency
- Start law: DCSBM (C3/C4, E10) stationary; Fig.1(c), C6, C9–C11 uniform. Every result must state it (memory: no silent convention changes). C6 exact only under degree starts.
- Reused vs fresh: C9 uses fresh walks, C10 defaults (reused). C10 shortfall then mixes reuse excess (C11) with training lag. Run C10 in both arms.
- ±6: rule 6 restricts T vs O_d to scores inside ±6 — but O_d at small windows has scores beyond it; this filter is outcome-correlated (low-degree nodes). Report fraction excluded per graph.
- Read-out loss/gauge: balanced is non-local (theory 8); ratio T/O_d requires T put in the same gauge — state it.

## Top issues (ranked)
1. C4 has no data (no labelled real graphs); rescope to DCSBM.
2. C8 is a J-vs-J relation; type it as exact description or use a J-free predictor; R-C8 relaxes failed E34 thresholds.
3. C9/C10 rules lack a noise floor and the low-degree tail is cut by the ≥20-node bin rule.
4. Benchmark is replicate-heavy; "80% of graphs" needs per-family reporting.
5. C10 conflates reuse excess with training lag; run both arms.
6. C13, C12 are goose chases for the thesis; C7 is descriptive.

## Revised rules
- **R-C4′**: on the pre-fixed DCSBM grid, pass if AMI(T) ≥ AMI(O_d) − 0.05 in ≥ 90% of grid points AND AMI(O_d) > AMI(degree-only k-means) + 0.1 in those points.
- **R-C8′** (if kept as test): planted factorial graphs only; cell order of O_d norms equals order predicted from community size, frozen before solving; any inversion = fail. On real graphs report Spearman(norm, KL | degree) as description.
- **R-C9′**: per graph, bins = log bins merged to ≥20 nodes; floor σ = SD of bin median across 3 seeds. Pass for a graph if |gap(20)| < |gap(5)| − 2σ in every bin where |gap(5)| > 2σ. Claim passes if sign test across graph families p < 0.01 and no family has a majority failing.
- **R-C10′**: shortfall if upper 95% seed CI of T/O_d < 1 in lowest bin, reported for reused and fresh arms; counts per family.
- **R-C11′**: fixed arms A, B, SW; pass per arm if removal > 50% in every bin; report each arm's outcome (SW predicted to fail at top bins from existing file).
