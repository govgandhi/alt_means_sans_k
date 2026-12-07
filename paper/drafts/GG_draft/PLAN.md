# Paper plan: the norm–frequency curve, separated into data and training

**Status:** agreed starting plan, 2026-11-29. This is the reference for what the paper is working
towards. It is a guide, not a list of accepted claims: each point goes through rigid scrutiny
when we take it up, one at a time, and no [have] tag is settled until then. Every experiment, derivation and draft edit should serve a numbered point below. If work
does not serve one, park it. If the plan needs to change, change this file first.

**Revised 2026-11-30:** the paper stays on networks, where the optimum can be computed. The text
prediction (old 4.5), the split-half text estimator and the corrected text relation (old 5.3)
are dropped; the payoff is downstream network tasks (5.2). Fig. 1(b) stays as evidence that the
curve is widespread. Text is an outlook in the Discussion.

Statuses: **[have]** tested and usable as stated · **[need]** not done ·
**[gap]** reported as unexplained.

Paper rules that apply throughout (repo `CLAUDE.md`): only exact results, tested predictions
(pass/fail rule written before running) and stated gaps go in the paper. No run starts until the
draft states the question and the owner has approved the exact specification.

---

## 1. The puzzle: embedding norms follow frequency, and we can't tell what that means

Order (revised 2026-11-30): stakes first, then what papers read into the curve and where their
accounts stop, then Fig. 1 as the test of those readings, then networks as the way out.

### 1.1 Why the norm matters for interpretability
- Norms scale every dot-product score, so they directly shape link prediction, similarity
  search and any model that keeps vector length.
- Norms are used as measures in their own right: word significance, organizational traits.
- If part of the curve is a training artifact, these readings attribute a property of the
  training procedure to the data, and downstream scores carry it.

### 1.2 Papers read the curve in different ways, and none can tell data from training
Organized by claim, not by paper (source ledger in the draft, under this point).
- Readings as information about the items: significance from consistent use, peak near
  tf ~ 30 (Schakel & Wilson); squared norm ≈ information gain, KL of a word's contexts (Oyama
  et al.); teaching vs research-intensive organizations, specificity or connectedness (Murray
  et al.).
- Training explanations already exist, but only for pieces: the rising branch from update
  counts (Murray et al., SI S16); a rare-word drop from too few epochs (Oyama et al., App. G);
  rare words short from fewer updates, in passing (Schnabel et al.). So "training contributes"
  is not new.
- Shared limit: each account covers one branch, is qualitative, and rests on one setting on
  data whose optimal norm is unknown. None says how much of a given curve is data and how much
  is training. **[need; quote each claim from its source first]**

### 1.3 The curve is widespread, and on the same data its shape depends on training
- In published organization vectors, hep-th word vectors and BlogCatalog node vectors, norm
  rises with frequency, then falls (Fig. 1a–c). **[have]** Panel (b) is evidence that the
  curve is widespread and that its shape depends on settings; hep-th is not analyzed further.
- On the same data, different training settings move the peak or remove it. **[have]**
- This directly tests readings that put meaning in the peak location (tf ~ 30; ~1000
  researchers). Varying settings to test a reading has not been done; prior sweeps are in
  passing (Oyama et al. epochs; Murray et al. SI Figs. S7–S8, not yet checked for norms).

### 1.4 The curve appears even where the optimum contains no degree information
- On the expected BA graph, every node has the same optimal norm, yet trained norms vary with
  degree, differently for each setting (Fig. 1d). **[have]**
- An existence result: training alone can make the whole curve. It does not show that the data
  contribute nothing on real data (PR #62: on BlogCatalog new walks barely change the curve at
  two of three settings). Say "cannot be read without separating its parts", not "disproves".

### 1.5 Networks let us separate the data's part from training's part
- In a network, degree and community are known and the training target can be computed
  exactly. Text offers neither.
- Question of the paper: which part of a norm–frequency curve comes from the data, which from
  training, and can we predict the training part?
- What the separation changes in practice: downstream network tasks, each with a prediction
  written before testing (5.2).

---

## 2. Explaining Fig. 1(d): trained vectors = the optimal vectors + a part added by training

Throughout, norms are measured after splitting each score equally between center and context
vectors. This loses no generality, since only the scores enter the loss. Two lines in Methods.

### 2.1 The optimum on the expected BA graph is exact and flat
- Every node has the same optimal center vector under all three settings, including Gensim's
  departures from the textbook objective. **[have, exact]**
- Our copy of Gensim's sampling rules is checked against Gensim's own tables. **[have, PR #64]**

### 2.2 Trained vectors contain the optimum exactly
- The component along the optimal direction equals the optimal norm at every degree (1.306–1.311
  vs 1.313, five seeds). **[have]** The optimum with Gensim's sigmoid read-out is 1.304
  (`results/step0/optimum_ba.json`, 2026-12-05); re-check the pass rule against it.

### 2.3 Everything else, the remainder, carries the whole degree dependence, and lies above the optimum
- Trained norms exceed the optimum at every degree. **[have]**

### 2.4 Competing explanations, each ruled out by a test
- **Training hasn't reached the optimum yet.** Ruled out: the optimal part is complete at every
  degree, within the first 2–10% of training. **[have; the timing is exploratory → need as a
  test]**
- **Training converges to a different optimum.** Ruled out by long or full-batch training that
  converges to the computed one. **[need]**
- **The split is circular, because it is defined using the theory.** Ruled out by a split that
  uses no theory: what independent runs share should equal the optimum. **[have on DCSBM →
  need on BA]**
- **The remainder carries real signal.** Ruled out if it lowers loss on the training corpus but
  raises it on a fresh corpus from the same graph. **[need]**

---

## 3. The same decomposition on graphs whose optimum has structure, then degree

### 3.1 Optimum with several directions but flat in degree: expected block-model graphs
- Optimal vectors are identical within each community, so community sets direction and degree
  cancels. **[have, exact]**
- Training reproduces each community's norm and the angles between communities; the remainder
  carries the degree dependence. **[have; 17 of 20 communities across five graphs; three small
  sparse ones fail → gap]**
- Where the theory says degree goes, it goes: only into context vectors, at the predicted rate,
  under default negative sampling. **[have]**

### 3.2 Optimum that depends on degree: sampled graphs
- **Bridge.** Sample a single graph from the same BA and block models. Expected and sampled
  graphs then differ only by sampling, which isolates what sampling adds to the optimal curve.
  **[need]**
  - Done fully before BlogCatalog: the only stage where the expected optimum, each sampled
    graph's optimum and the trained vectors are all available.
  - Separates three sources: what graph sampling adds to the optimum, memorized walk noise
    (new walks each epoch) and step size. A new graph each epoch is the graph-level version of
    the fresh-corpus test.
  - Order: BA and block-model samples at existing sizes, then a model fitted to BlogCatalog's
    degrees and communities, so the last step to the real graph is small.
  - Feasibility and uniqueness of the sampled-graph optimum are settled here, at small size.
- **BlogCatalog:** its optimal norm–degree curve, the curve the data alone give. **[need;
  central result]**
- The optimum here must be computed at the embedding's rank and shown to be unique: two starting
  points must agree. On sparse data some pairs never co-occur, and their optimal scores run to
  minus infinity. Our earlier attempt on a hyperbolic graph didn't converge. **[need]**

### 3.3 The decomposition holds on every graph, with the Section 2.4 tests repeated
- Here the optimum uses all directions, so the remainder is defined as trained minus optimal,
  not as "the unused directions". **[need]**

### 3.4 The remainder is the training corpus's sampling noise, memorized
- A fresh corpus each epoch removes most of it, in Gensim and in exact full-batch training, so
  it is a property of the loss on a reused finite corpus. **[have on BA → need on every graph
  above]**
  - On BlogCatalog, new walks leave the curve unchanged at the default and one-hop settings
    (0.36 → 0.35, 0.97 → 0.97) but halve it at the wide setting (0.68 → 0.38; PR #62, five
    seeds). So on real graphs this point may not hold as stated. Either most of the curve is in
    the optimum, or the training part comes from step size or graph-level noise. Decided by
    the bridge in 3.2.
- It is not shared between independent runs. **[have on DCSBM → need on every graph above]**
- A small low-degree part does not shrink with more data. **[gap]**

---

## 4. A theory that predicts the trained curve at the settings people actually use

Target: predicted trained curve = optimal curve (Section 3) + predicted training part
(settings). Each step below feeds the next.

### 4.1 Input: how much noise each node receives
- Predicted from corpus size and frequencies alone. **[have on expected BA; need on sampled
  graphs]**

### 4.2 How the memorized noise grows during training
- Frequent nodes receive the most noise and grow first: the rise. **[have]**
- After a predictable point, frequent nodes settle and rare nodes keep growing, so the peak
  moves toward rarer items. **[have: turn point from the degree distribution, dimension and
  window, within 12–19%, four settings]**
- Still to derive: the overall pace of growth and the hub peak height, which a whole-curve
  prediction needs. **[need]**

### 4.3 Correction for discrete learning steps
- Larger steps shorten hubs, through SGD's known hidden penalty. **[have at window 1 on small
  graphs → need at standard settings]**

### 4.4 The assembled prediction, tested in advance
- For held-out graphs and the three Fig. 1 settings, write predicted curves to disk before
  training, with a pass/fail rule.
- Include the cases where a dimension of 50 or 200 shifts the turn point (predictions already
  written). **[need]**
- This is the final test of the theory.

If 4.4 fails, report the general directions of change that pass and state the whole-curve
prediction as the gap.

---

## 5. Consequences

### 5.1 Which published explanations survive
- For each paper, which feature of the curve it explains, and whether that feature lies in the
  optimal part or the training part on networks trained at that paper's settings. Covers
  Schakel & Wilson, Murray et al., Oyama et al. and Kim–Kojaku–Ahn.
- For the text and organization curves this says where the same feature lives on networks, not
  where it lives in their data; word it that way.
- A feature that lives in the training part is not a property of the data, and an explanation
  built on it is not supported. **[need; quote each claim from its source first]**

### 5.2 Tasks that improve, each tested against a prediction written first (closing results)
- **Link prediction** (Sadamori's suggestion). The remainder fits training noise. So scores
  from the optimal part, or from settings the theory picks to shrink the remainder, should
  predict held-out edges better than standard training.
- **Reading a node property from its norm.** On graphs where the property is known, the
  corrected norm should recover it better than the raw norm.
- **Choosing training settings.** The theory names the settings that bring the trained curve
  closest to the optimal one at a given compute cost.
- Risk, stated up front: the optimal part may not do better. Stopping short of the optimum can
  regularize (Oyama et al., App. G, read their rare-word drop that way), and on a sampled graph
  the optimum also fits the absence of held-out edges. A failure is reported as a result.
  **[need]**

---

## 6. Discussion
- A norm can be read through its optimal part, never through its remainder.
- Scope: any model trained repeatedly on a finite corpus should show a memorized remainder.
  Word and token embeddings are an outlook, not a claim: separating the parts needs an optimum
  that text does not provide.
- Limits: the small sparse communities that fail, the low-degree leftover, and any part of the
  curve prediction that failed.

---

## Why the plan is shaped this way

1. **1.1 states the stakes, before the literature and the figure.** Without them (scores, norms used as measures), separating the two
   parts reads as bookkeeping.
2. **The balanced split is two lines, not a section.** It is needed for norms to be defined, but
   no result depends on it.
3. **No spectral embeddings.** They neither prepare the ground for SGNS nor make a point the
   paper uses. They come back only if a reviewer asks why norm isn't simply degree.
4. **Order.** Fig. 1(d) is explained first (Section 2), where everything can be computed and the
   competing explanations are cheapest to rule out. Section 3 then extends the same claim to
   structured optima and degree-dependent optima, so each step adds one complication.
5. **Section 2.4 names the four alternatives** the existing evidence doesn't yet rule out:
   shortfall, a different optimum, circularity, and real signal.
6. **On real graphs, "unused directions" fails.** The rank-limited optimum uses every dimension
   there, so the remainder is redefined as trained minus optimal (3.3).
7. **The fresh-corpus and reproducibility tests are 3.4.** They identify what the remainder is,
   on runs that already establish the split, and they are the premise of 4.1.
8. **Section 4 is one chain:** noise input, growth, step correction, assembled prediction.
   The two goals (separate the parts, predict the curve at real settings) depend on 4.4
   passing; the fallback is stated.
9. **No text analysis.** In text the optimum cannot be computed, so the separation would rest on
   an estimator with nothing to check it against. 4.4 on held-out graphs is the final evidence.
10. **Section 5 makes the payoff testable**: which published explanations hold up, and tasks with
    written predictions. Link prediction is the strongest, because "the remainder fits training
    noise" directly predicts worse held-out performance; it can also fail (5.2).
11. **Feasibility risk to settle before writing specifications:** the rank-limited optimum on
    sparse real data, which may not be unique.

**Deliberately left out** (unfinished or too specific for the general claim): the hyperbolic
graph, uniform walk starts, the old paper's exposure-versus-specificity explanation and its
intervention experiments, the old prospective-validation model, reheating and schedule forks,
the four-node counterexample, and fitted detail laws (the hub-fall threshold, per-node rules),
which go to the supplement or are stated as gaps.

**Evidence sources:** `analysis/findings_for_draft.md` (what each [have] rests on),
`analysis/ba_turnover_theory.md` (training theory status), `analysis/structure_noise_split.md`
(DCSBM split), PR #62 and YY's explainer (step size), `paper/current/main.tex` (exact optimum
derivations).
