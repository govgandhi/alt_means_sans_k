# Paper plan: the norm–frequency curve, separated into data and training

**Status:** agreed starting plan, 2026-11-29. This is the reference for what the paper is working
towards. Every experiment, derivation and draft edit should serve a numbered point below. If work
does not serve one, park it. If the plan needs to change, change this file first.

Statuses: **[have]** tested and usable as stated · **[need]** not done ·
**[gap]** reported as unexplained.

Paper rules that apply throughout (repo `CLAUDE.md`): only exact results, tested predictions
(pass/fail rule written before running) and stated gaps go in the paper. No run starts until the
draft states the question and the owner has approved the exact specification.

---

## 1. The puzzle: embedding norms follow frequency, and we can't tell what that means

### 1.1 The norm–frequency curve is widespread, and its shape depends on how the model was trained
- In published organization vectors, hep-th word vectors and BlogCatalog node vectors, norm
  rises with frequency, then falls (Fig. 1a–c). **[have]**
- On the same data, different training settings move the peak or remove it. **[have]**

### 1.2 Papers read the curve as information about the items
- Norm read as how informative or significant a word is (Schakel & Wilson; Oyama et al.).
- The organization curve read as a statement about organizations (Murray et al.).

### 1.3 Why misreading it matters
- Norms scale every dot-product score, so they directly shape link prediction, similarity
  search and any model that keeps vector length.
- Norms are used as measures in their own right: word significance, organizational traits.
- If part of the curve is a training artifact, these readings attribute a property of the
  training procedure to the data, and downstream scores carry it.

### 1.4 The curve appears even where the data contain no frequency information
- On the expected BA graph, every node has the same optimal norm, yet trained norms vary with
  degree, differently for each setting (Fig. 1d). **[have]**

### 1.5 Networks let us separate the data's part from training's part
- In a network, degree and community are known and the training target can be computed
  exactly. Text offers neither.
- Question of the paper: which part of a norm–frequency curve comes from the data, which from
  training, and can we predict the training part?

---

## 2. Explaining Fig. 1(d): trained vectors = the optimal vectors + a part added by training

Throughout, norms are measured after splitting each score equally between center and context
vectors. This loses no generality, since only the scores enter the loss. Two lines in Methods.

### 2.1 The optimum on the expected BA graph is exact and flat
- Every node has the same optimal center vector under all three settings, including Gensim's
  departures from the textbook objective. **[have, exact]**
- Our copy of Gensim's sampling rules is checked against Gensim's own tables. **[have, PR #64]**

### 2.2 Trained vectors contain the optimum exactly
- The component along the optimal direction equals the optimal norm at every degree (1.31 vs
  1.313, five seeds). **[have]**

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
- **BlogCatalog:** its optimal norm–degree curve, the curve the data alone give. **[need;
  central result]**
- **hep-th:** the same, if the computation is feasible at that vocabulary size. If not, say so
  and use the estimator from 4.5. **[need; feasibility first]**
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
- It is not shared between independent runs. **[have on DCSBM → need on every graph above]**
- A small low-degree part does not shrink with more data. **[gap]**

---

## 4. A theory that predicts the trained curve at the settings people actually use

Target: predicted trained curve = optimal curve (Section 3) + predicted training part
(settings). Each step below feeds the next.

### 4.1 Input: how much noise each node receives
- Predicted from corpus size and frequencies alone. **[have on expected BA; need on sampled
  graphs and text]**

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

### 4.5 The same prediction in text
- hep-th at the three settings and five seeds: predicted vs trained curves, including the
  shifts with training length and step size. **[need; one seed exists]**
- If the text optimum is out of reach (3.2), separate the two parts another way. Train on two
  disjoint halves of the corpus and keep what they agree on. Calibrate this on networks, where
  the answer is known. **[need]**

If 4.4 fails, report the general directions of change that pass and state the whole-curve
prediction as the gap.

---

## 5. Consequences

### 5.1 Which published explanations survive
- For each paper, which feature of the curve it explains, and whether that feature lies in the
  optimal part or the training part. Covers Schakel & Wilson, Murray et al., Oyama et al. and
  Kim–Kojaku–Ahn.
- A feature that lives in the training part is not a property of the data, and an explanation
  built on it is not supported. **[need; quote each claim from its source first]**

### 5.2 Tasks that improve, each tested against a prediction written first
- **Link prediction** (Sadamori's suggestion). The remainder fits training noise. So scores
  from the optimal part, or from settings the theory picks to shrink the remainder, should
  predict held-out edges better than standard training.
- **Reading a node property from its norm.** On graphs where the property is known, the
  corrected norm should recover it better than the raw norm.
- **Choosing training settings.** The theory names the settings that bring the trained curve
  closest to the optimal one at a given compute cost.

### 5.3 The corrected norm–frequency relation for word embeddings
- What norms in hep-th mean once the training part is removed.

---

## 6. Discussion
- A norm can be read through its optimal part, never through its remainder.
- Scope: any model trained repeatedly on a finite corpus should show a memorized remainder.
  Token embeddings in language models are an outlook, not a claim.
- Limits: the small sparse communities that fail, the low-degree leftover, and any part of the
  curve prediction that failed.

---

## Why the plan is shaped this way

1. **1.3 states the stakes.** Without them (scores, norms used as measures), separating the two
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
8. **Section 4 is one chain:** noise input, growth, step correction, assembled prediction,
   text. The three goals (separate the parts, predict the curve at real settings, predict it in
   text) depend on 4.4 passing; the fallback is stated.
9. **The text test is 4.5, not a consequence.** It is the final evidence for the theory.
10. **Section 5 makes the payoff testable**: which published explanations hold up, and tasks with
    written predictions. Link prediction is the strongest, because "the remainder fits training
    noise" directly predicts worse held-out performance.
11. **Feasibility risks to settle before writing specifications:** the rank-limited optimum on
    sparse real data, which may not be unique, and its size for hep-th.

**Deliberately left out** (unfinished or too specific for the general claim): the hyperbolic
graph, uniform walk starts, the old paper's exposure-versus-specificity explanation and its
intervention experiments, the old prospective-validation model, reheating and schedule forks,
the four-node counterexample, and fitted detail laws (the hub-fall threshold, per-node rules),
which go to the supplement or are stated as gaps.

**Evidence sources:** `analysis/findings_for_draft.md` (what each [have] rests on),
`analysis/ba_turnover_theory.md` (training theory status), `analysis/structure_noise_split.md`
(DCSBM split), PR #62 and YY's explainer (step size), `paper/current/main.tex` (exact optimum
derivations).
