# Rescope plan, smoothed (2026-12-18, v1 before external review)

Built from paper/current/main.tex. Audit behind every choice: paper/rescope/AUDIT.md.

## Goal (unchanged)
How network information gets into the angles and norms of random-walk SGNS embeddings.
Angles: review in one formulation. Norms: follow the norm–degree curve up a ladder from theory to Gensim, and at each rung report what changes and what can be said about why.

## Ground rules (from the audit)
- One readout everywhere: balanced norm of the rung's score matrix, ‖u_i‖² = [(MMᵀ)^{1/2}]_ii; cosines of balanced center vectors for angles. No vector differences. Raw norms in the supplement.
- Rungs 1–3 are deterministic functions of the graph and the settings (no sampling noise). Noise enters only at rung 4.
- "What changes" is measured as the change in the norm–degree curve between rungs (and between toggles inside rung 2). A mechanism is stated only where an exact formula supports it.
- Attribution at rung 4 only by intervention. What no intervention removes is stated as unexplained.
- Every failed check is reported as failed.

## The ladder

| Rung | Object | Where it exists | Exact statements available |
|---|---|---|---|
| 1. Full rank, idealized | x = log(J/N), infinite walks, stationary starts, fixed window, α = 1, no subsampling, exact sigmoid (Levy–Goldberg Eq. 6, Qiu Thm 2.3) | finite only if every pair co-occurs within the window: expected graphs; BlogCatalog at W ≥ 4 | center frequency cancels; block model: identical rows in a block (Davison S9); expected BA: flat, √log k |
| 2. Full rank, finite settings | same, with Gensim's exact counts; settings switched on one at a time in a fixed order: finite L + uniform starts → shrinking window → subsampling + min count → α = 0.75 → context exclusion → sigmoid read-out | same as rung 1 | block model: α adds a context-only term; context exclusion is the only term that separates rows in a block; uniform starts O(1/L); subsampling keeps the form |
| 3. Rank d | rank-100 minimizer of the rung-2 loss | all graphs where the solver is accepted (≥ 3 starts, every node's norm within 0.5%) | a node's own frequency never enters its optimal center vector, at any rank; block model: blocks stay single points |
| 4. Gensim | trained vectors, same settings, ≥ 3 seeds | all graphs | none; attribution by intervention: fresh walks at equal total walks (reuse), more epochs (unfinished optimization) |

Boundary conditions stated in Sec. II: full rank is finite only when every pair co-occurs within the window (measured: at W = 5, never-co-occurring pairs are 0% on BlogCatalog, 0.06% wiki-Vote, 0.83% Bitcoin OTC, 4.4% AS, 10.3% ca-AstroPh, 58.2% Cora); Gensim stops at |x| = 6; window 1 is outside the ladder (99.25% of BlogCatalog pairs never co-occur).

## Section-by-section (current paper → rescoped)

**Title.** Working: "Angle and norm in random-walk embeddings, from the exact optimum to the trained vectors." Final title after results.

**Abstract.** Rewritten last.

**I. Introduction** (current Sec. I, kept in substance). Directions and lengths are read as node properties (current paras 1–2, keep). Theory fixes the optimal scores in a limit; scores fix vectors only up to a change of basis, so lengths need a convention (new paragraph). We follow the norm from that limit to trained vectors in four rungs (replaces "optimum + remainder"). Current Fig. 1 stays as the opening figure (curves across data; settings move the peak; expected BA: flat optimum, trained curves).

**II. Formulation** (current Sec. II, reorganized).
- A. Loss and optimal scores (current II.A, Eq. 1–2).
- B. Rung 1: the idealized limit as a special case (current text on Qiu and Levy–Goldberg, moved up).
- C. Rung 2: exact finite counts (current Eqs. 3–4, App. A–B).
- D. Rung 3: rank d, the solver, acceptance, and the exact frequency statement (current II.B, extended).
- E. Norms and the balanced convention (current gauge paragraph).
- F. Boundary conditions (new: co-occurrence/diameter, ±6, window 1).

**III. Angles** (new section, short, review). Expected block models: community sets direction at rungs 1–3 (exact, with the context-exclusion caveat), and at rung 4 (E10: 17 of 20 communities, stationary starts, stated). Citations: Qin–Rohe, Jin, Davison S9, Zhang–Tang, Kojaku 2024.

**IV. Norms up the ladder** (replaces current Secs. III.A–C).
- A. Expected BA: flat at rungs 1–3 (exact); rung 4 curved (current Fig. 1(c)).
- B. BlogCatalog, all four rungs: rung-1 curve; rung-2 toggles one at a time; rung-3 curve (exists, falls with degree, windows 3–10); rung-4 curve.
- C. Six networks, rungs 3 and 4 (current Fig. 2(c)), with seeds; full rank only under the decision on the ±6 convention.
Figure plan: Fig. 2 = BlogCatalog ladder (four curves on one axis, plus a toggle strip for rung 2). Fig. 3 = six networks, rung 3 vs rung 4.

**V. What Gensim changes** (current Fig. 2(a)–(b) material).
- Reuse: expected BA, fresh walks at equal total walks against reused (exists without budget match).
- Unfinished optimization: BlogCatalog, epochs 5–20 with fresh walks (exists).
- Unexplained remainder stated: Schakel–Wilson high-degree excess; slow low-degree nodes.
Figure: Fig. 4.

**VI. Discussion** (current is a list of questions; rewritten): results by status (exact / measured / unexplained); relation to Arora, Oyama, Murray, Zhang–Lu–Shai; limits.

**Supplement/appendices.** Gensim read-out and counts; subsampling; balanced factors; link prediction with its pre-written rule outcome; raw norms; windows 3, 7, 10.

## What carries over unchanged
Fig. 1; Eqs. 1–4; App. A–B; BlogCatalog rung-3 optimum and epoch runs; six-network rung-3 optima (where accepted); fresh-walk BA runs.

## What is new or redone
- Full-rank rungs 1–2 on BlogCatalog and expected graphs (exact, no training; dense 10k × 10k).
- Rung-2 toggles.
- Diameter / co-occurrence table (done for six networks this session).
- ≥ 3 starts with per-node acceptance; ≥ 3 seeds for trained runs on six networks; budget-matched fresh arm.
- Corrections: T1 reported as failed; Bitcoin OTC "within 4%" corrected; Appendix A states which loss it validates.

## Decisions for the owner
1. Full rank on the five sparse networks: omit (exact, narrower) or use Gensim's ±6 convention (wider, labelled).
2. Keep Murray settings only as a boundary condition (window 1)?
