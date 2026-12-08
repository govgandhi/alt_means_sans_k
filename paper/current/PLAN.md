# Paper plan: the norm–frequency curve, separated into data and training

**Status: DRAFT rewrite, 2026-12-06, awaiting the owner's approval.** Replaces the plan of
2026-11-29 (revised 11-30), archived at `archive/plan/PLAN_2026-11-29.md`. Points marked
**[owner decides]** are open choices, not settled direction.

This is the reference for what the paper is working towards. Every experiment, derivation and
draft edit serves a numbered point below. If work does not serve one, park it. If the plan needs to
change, change this file first.

Statuses: **[have]** tested and usable as stated · **[exploratory]** seen without a rule, not a
paper statement · **[need]** not done · **[gap]** reported as unexplained · **[failed]** a written
rule failed (kept: a failed test is evidence). E-numbers point to `analysis/evidence_inventory.md`.

Paper rules (repo `CLAUDE.md`): only exact results, tested predictions (pass/fail rule written
before running) and stated gaps go in the paper. No run starts until the draft states the question
and the owner has approved the exact specification.

---

## 0. What changed since the 11-29 plan

1. **On BlogCatalog the remainder is mostly a shortfall, not an excess.** At Gensim defaults
   (fresh or reused walks) trained norms match the optimum above degree ~15 and fall short below
   it (0.66 of optimal at degree 1). The falling branch is the optimum; the rising branch is the
   part training has not reached (E14, E16). The 11-29 plan's "remainder lies above the optimum
   and is memorized noise" holds on the expected BA graph (E5, E6) and for reused corpora at
   Schakel & Wilson's settings (E17), not at defaults on BlogCatalog.
2. **The shortfall is too little optimization, not sampling noise.** Noise-free training ends
   further short (E20).
3. **Window 1 has no unique optimum** (E15), so Murray et al.'s setting is out of reach of the
   decomposition on sampled graphs. Fig. 2 starts at window 3.
4. **Predicting the training part (old Section 4) has stalled.** The per-node clock law failed
   across degree bins (overnight 12-04); linear-relaxation descriptions failed (E27). What
   survives is exact: node i's loss is M_i·f(u; p_i, V), so frequency sets speed and the context
   profile sets the target (E28), and each node's curvature grows roughly ∝ degree (E26).
5. **Model graphs at N = 5000, minimum degree 4, show no training part.** They reach the optimum by
   epoch 5. A graph only shows the shortfall if many nodes sit far below the mean degree.
6. **The optimum reads specificity** (KL of a node's contexts from the negative distribution):
   rank 0.89 on BlogCatalog (E34), and the order is frozen and confirmed on the factorial graph
   (E39). Prior art: Oyama et al. show norm² ≈ 2·KL in trained word vectors. Our addition is the
   exact optimum on graphs, plus what degree adds beyond specificity (E35, E36).
7. **Owner, 2026-12-06:** the paper's current question is why the optimum's norm–degree curve
   has its shape. Specificity-vs-shortfall at fixed degree was archived as off that question
   (`archive/f_specificity_test/`).
8. **Norms reaching the optimum does not mean vectors do.** After 30 epochs every norm is within
   0.03 of optimal, but 24–34% of the optimal norm points elsewhere (E32). This matters for any
   downstream use.
9. **The 12-02 link-prediction runs are set aside** (owner, 2026-12-06). The design did not first
   check that trained and optimal curves differ at the settings tested, mixed settings and
   non-edge types in one pass, and was never written up. Section 5.3 replaces it with a staged
   exploration. The runs stay in `results/sampled_target/linkpred/` and must not be cited.

---

## 1. The puzzle: embedding norms follow frequency, and we can't tell what that means

### 1.1 Why the norm matters
- Norms scale every dot-product score, so they shape link prediction, similarity search and any
  model that keeps vector length. They are also read as measures: word significance, information
  gain, organizational traits.
- If part of the curve is a training artifact, those readings credit the data with what training
  did, and downstream scores carry it.

### 1.2 Papers read the curve in different ways, and none can tell data from training
- Readings: significance, peak near tf ~ 30 (Schakel & Wilson); squared norm ≈ 2·KL (Oyama et
  al.); size and specialization of organizations (Murray et al.).
- Training accounts exist, each for one branch, qualitatively: rising branch from update counts
  (Murray et al. SI S16); rare words short at too few epochs (Oyama et al. App. G); rare words
  short from fewer updates, in passing (Schnabel et al.). "Training contributes" is not new.
- Shared limit: none knows the optimal norm of its data, so none can say how much of a curve is
  data and how much training. **[need: quote each claim from its source; ledger is the comment
  block under this point in `main.tex`]**

### 1.3 The curve is widespread, and on the same data its shape depends on settings
- Organization vectors, hep-th words, BlogCatalog nodes rise then fall; on the same data,
  settings move or remove the peak (Fig. 1a–c). **[have, E1]**

### 1.4 Training alone can draw the curve
- Expected BA graph: every node has the same optimal vector (1.304 / 1.259 / 1.275 at the three
  settings), yet trained norms vary with degree, differently per setting (Fig. 1d). **[have, exact
  + solid, E3, E4]** An existence result, not a claim about real data.

### 1.5 Networks let us separate the two parts
- On a graph the expected loss Gensim minimizes, and its rank-d optimum, can be computed exactly
  (Methods). The remainder is trained minus optimal.
- Questions (no headline yet; owner, 2026-12-06: the framing follows from what we find):
  - Q1. Which part of the curve is the data's (the optimum) and which is training's?
  - Q2. What drives the optimum's norm–degree curve? (owner 12-06: the driver is the concern,
    whatever it turns out to be; specificity is one candidate, not the target)
  - Q3. How does training depart from the optimum, and when does it catch up?
  - Q4. Does the difference matter for what people do with the vectors?

---

## 2. Methods (written; Sec. II of the draft)
- Expected loss from exact pair counts (finite walks, any window, any exponent, subsampling and
  minimum count via the token-deletion recursion, supp. S1); Gensim's sigmoid table and ±6 skip
  in an appendix. The formula reproduces Gensim's own loss counter to 1e-4. **[have, E12]**
- Rank-d optimum: Adam then L-BFGS, accepted when starts agree in degree-bin medians within 0.5%.
  **[have, E11]**
- Norms in the balanced split, which ranks nodes like Gensim's raw norms (rank 0.98–0.99). **[have,
  E45]** A gauge-free length is still open (E37, E40): every "length reads X" claim must survive
  it or name the gauge. **[need]**

---

## 3. Q1: which part is the data's and which is training's

### 3.1 Expected BA: the optimum is flat, all degree dependence is training
- The part of each trained vector along the optimal direction equals the optimum at every degree;
  the rest carries the degree dependence and lies above the optimum. **[have, E5; re-check the
  pass rule against the corrected optimum 1.304]**
- Most of that rest needs a reused corpus: fresh walks cut it to 0.15–0.25×. **[have, E6]** A
  low-degree part does not shrink with more data. **[gap, E7]**
- Open checks: training converges to the computed optimum (long or full-batch run); a theory-free
  split (what independent runs share equals the optimum); the rest raises loss on a fresh corpus.
  **[need, each a short run]**

### 3.2 Expected block models: community sets direction, degree cancels
- Optimal vectors identical within a community; degree enters only context vectors, at the
  predicted rate, when the exponent is not 1. **[have, exact, E9]**
- Training reproduces each community's norm and angles in 17 of 20 communities; three small
  sparse ones fail. **[have / gap, E10]**

### 3.3 BlogCatalog: the falling branch is the optimum, the rising branch is the shortfall
- Exact optimum at windows 3, 5, 7, 10 (Fig. 2); it falls monotonically with degree. **[have,
  exact, E11, E14]**
- Defaults, 5 epochs: trained norms match above degree ~15, fall short below (0.66 at degree 1).
  More epochs with fresh walks close the gap. **[have for 5 epochs, E16; epoch series exploratory,
  E30 → need as a test: standard grid 5/10/20/40 × 3 seeds]**
- Reused corpus at S&W settings overshoots at low degree (+30%); fresh walks within 0.08. **[have,
  E17]** S&W hubs end 0.08 below the optimum. **[gap, E18]**
- Window 1 has no unique optimum. **[have, exact, E15]** State it; Murray et al.'s setting is
  outside the decomposition on sampled graphs.

### 3.4 Replication beyond BlogCatalog
- A second real graph (PPI or Wikipedia), and a sampled model graph that does show a shortfall
  (many nodes far below mean degree; see §0 item 5). **[need; download approval needed for real data]**

---

## 4. Q2: what drives the optimum's norm–degree curve

The aim is the driver, whatever it is. The evidence so far concerns one candidate, specificity;
other candidates (rank limit, negative-sampling exponent, window, gauge) are tested on equal terms.

- Candidate, specificity: the optimum tracks it, BlogCatalog rank 0.89 overall, 0.67–0.92 within exact degree BlogCatalog rank 0.89 overall, 0.67–0.92 within exact degree
  groups. **[have as rule-first; P1 failed by one group, E34]** Prior art for the reading:
  Oyama et al.; we add the exact optimum and the graph quantities behind it.
- Specificity from the graph: at window 1, KL_i = log(2m/k_i) − ⟨log k_j⟩ over neighbours
  (exact). At window W, KL_i ≈ w1·[log(2m/k_i) − ⟨log k_j⟩] + const, w1 ≈ 2/(W+1); BlogCatalog rank
  0.99, slope 0.39 vs predicted 0.34. **[exploratory; need: derive the sparse-graph coefficient,
  then a frozen test]** So the falling branch comes from degree (log 2m/k) and from neighbours'
  degrees (same degree, different specificity).
- Degree beyond specificity: +0.41 at exponent 0.75, −0.08 at exponent 1, so the extra degree
  effect is mostly the negative-sampling exponent. **[provisional, E35, E36: exponent-1 optimum
  not yet accepted under the 0.5% rule]** Gauge-free check disagrees (E37). **[need: gauge
  decision]**
- Factorial graph F: at fixed degree, small-community nodes are longer, in the order frozen from
  specificity. **[have, E39]** Control C without communities: length vs specificity 0.96–0.97.
  **[have, E42]**
- Specificity → norm is fitted, not derived (sampled BA: norm² ≈ 3.9·KL + 0.8, R² 0.81, one graph).
  **[gap or need: owner decides whether a derivation is in scope]**

---

## 5. Q3 and Q4: what training does, and whether it matters

### 5.1 How training departs from the optimum (BlogCatalog defaults)
- Exact: node i's loss is M_i·f(u; p_i, V); with contexts fixed, frequency sets the speed and the
  context profile sets path and target. **[have, exact, E28]** Contexts settle after about
  epoch 0.5; from then on rare nodes' own centre vectors carry the lag. **[have, E25]**
- Each node's curvature grows roughly ∝ degree, so rare nodes sit in a nearly flat part of the
  loss. **[have, exact computation, E26]**
- Failed descriptions, kept: per-node clock across settings and within a run (E22, E23); clock
  law across degree bins (overnight 12-04); linear relaxation, weak modes, optimal contexts from
  the start, per-node closed form (E27). **[failed]**
- Why rare nodes approach slowly is unexplained beyond flat curvature. **[gap]** Post hoc lead
  (counting negative-sample hits as exposure collapses the rising part) needs a frozen test before
  it can be used. **[exploratory]**
- Vectors stay off the optimum after norms reach it: 24–34% of the optimal norm points elsewhere
  at epoch 30. **[exploratory, E32]**

### 5.2 Which published readings survive
- For each paper, whether the feature it reads (peak location, rising branch, falling branch)
  lies in the optimum or in the remainder on graphs trained at its settings. Murray et al. at
  window 1: only the trained side can be stated. Wording: "where the feature lives on networks",
  not in their data. **[need; quote each claim first]**

### 5.3 Downstream tasks: does trained vs optimal change what people get? (exploration, staged)
Goal: find out whether the optimal and trained vectors give different results on tasks that use
norms, before any claim. Each step ends in an owner check; no step starts before the previous one
is approved.
1. **Tasks.** Shortlist tasks whose result depends on norm as well as direction, with how norm
   enters each score and what the ground truth is. Survey: `analysis/downstream_tasks_survey.md`
   (T1–T7). Owner, 2026-12-06: standard network tasks only. Proposed order
   **[owner to confirm]**:
   1. Link prediction (held-out edges; dot vs cosine; uniform vs degree-matched negatives).
   2. Network reconstruction (rank all pairs of the training graph; precision@k).
   3. Community detection (k-means on raw vs normalized vectors, planted communities).
   4. Node classification (logistic regression, multi-label; BlogCatalog's 39 groups).
   5. Nearest-neighbour retrieval (top-k similar nodes, dot vs cosine).
2. **Graphs.** Choose graphs where the optimum can be computed and the ground truth for each task is
   known (degree, community, labels). Must include nodes far below the mean degree, or there is
   no training part to test (§0 item 5). **[need]**
3. **Settings, with a gate.** Fix the training settings (Gensim defaults first). Before any task,
   show the trained and optimal norm–degree curves side by side with raw counts on every chosen
   graph, with a pre-written threshold for "different". If they do not differ, there is nothing for
   a task to detect: stop, or change settings and record why. **[need]**
4. **Task design.** For each task, one setting and one comparison at a time, a pre-written pass/fail
   rule, seeds, and the stated risk that the optimum may do worse (stopping short can regularize;
   on a sampled graph the optimum also fits the absence of held-out edges). **[need]**
5. Run, plot, write up, including failures. **[need]**

---

## 6. Discussion
- A norm can be read through its optimal part, never through its remainder. Name the gauge.
- Scope: text and other corpora are an outlook; the separation needs an optimum that text does not
  provide.
- Limits: window 1; small sparse communities (E10); the low-degree leftover (E7); S&W hubs (E18);
  the unexplained lag; anything in 5.3 that failed.

---

## What is left out, and why
- **Predicting the whole trained curve from settings** (old 4.2–4.4): the clock law failed and no
  replacement passed a frozen test. Kept as a stated gap with the exact clock result (E28). Bring it
  back only through a new frozen rule. **[owner decides: drop, or keep as a later section]**
- **Step-size hub cap** (PR #62, window 1, small graphs): window 1 is outside the decomposition on
  sampled graphs; at window 5 a 20× smaller step leaves the curve in place (E47). Supplement at most.
- **Specificity vs shortfall at fixed degree**: archived 12-06 (`archive/f_specificity_test/`).
- **Hyperbolic graph** (`archive/s1_hyperbolic/`), uniform walk starts, the old manuscript's
  exposure-vs-specificity framing and prospective validation, reheating, the four-node
  counterexample, fitted per-node laws.
- **The 12-02 link-prediction runs** (see §0 item 9).

**Evidence sources:** `analysis/evidence_inventory.md` (master ledger),
`analysis/training_part_findings.md`, `analysis/blogcatalog_split_findings.md`,
`analysis/structure_noise_split.md`, `paper/current/main.tex` (Methods, Fig. 1–2).
