# Round 4 referee (graph-ML skeptic), skeleton v3 of paper/rescope/main.tex

Checked by web search: Zhang, Lu & Shai, CIKM 2018 (low-degree norms overtake high-degree ones during training; L2 fix) and Landgraf & Bellay, arXiv:1705.09755 (weights match Eq. 9). Oyama, Karkada, Arora not re-checked; main.pdf not opened (placeholders only).

## 1. Contribution, and why it reads as incremental

**One sentence:** The paper takes the exact expected loss that Gensim minimizes on finite walks and finds the degree terms it adds to the Levy–Goldberg/NetMF optimum on a degree-corrected block model (only through context vectors, plus Gensim's context-exclusion term). It then measures the rank-d optimum numerically, and attributes the trained-minus-optimum gaps in norm to training features by intervention.

**Why it reads as incremental:**
- Sec. II is Levy–Goldberg Eq. 6, Qiu Thm 2.3 and Davison Lemma S9, put together. The paper itself says "this is the block-constant optimum of Davison". Directions = community is Davison, Zhang–Tang and Kojaku.
- Sec. III: the (1−α) log θ_j term is the familiar result that smoothing the noise distribution shifts PMI by context frequency (Levy, Goldberg & Dagan 2015, from memory). The context-exclusion term is a Gensim implementation detail. Its size is still "TODO", and at n=120 it is 0.25. A referee will ask whether it matters at all.
- Sec. IV: the frequency weights are Landgraf & Bellay's form, which I confirmed. The only new statement, what the weights do to lengths, is "we have no closed form". So the one place where degree enters the norm has no theory.
- Sec. V: the claim that rare items depart because of training is already in Oyama (App. G), Murray (SI), and Zhang–Lu–Shai (the reversal over training, on BlogCatalog, the same graph). Arora and Oyama already give optimum-side norm laws. Hashimoto already defines a corpus-level optimum. Karkada already compares a computed solution with trained word2vec over training.

The net reading: exact bookkeeping of known results, plus a numerical solver, plus interventions on a phenomenon others have already named. The "puzzle" in Fig. 1(b), a flat optimum with curved trained norms, is the strongest hook. But it is posed on a one-block graph, where the rank limit does nothing.

## 2. Ambitious directions

**(a) Predictive law for the optimal norm across many real networks.** This would change my assessment only if it is a *formula*, not the solver. For example, take ||u*_i|| as a closed-form function of (S_i, KL of i's context distribution, the spectrum of M). Fit it on a held-out subset of graphs, freeze it, then test it on the remaining families with the ledger's family sign test. The minimum evidence is the pre-registered error on the ~90 DCLP graphs plus BlogCatalog, reported per family, with failures counted. Otherwise "we ran a solver and it matches the solver" is a tautology. Overclaim line: calling Spearman(norm, specificity) a law, when both are functions of J (the ledger already concedes this).

**(b) Phase diagram of when degree enters the norm.** This is the most defensible ambition and the most physics-like (it fits PRE). The axes would be d/rank(M), degree heterogeneity (τ), W and α. The order parameter would be the slope of ||u*|| against degree within a block. The minimum evidence is a derived boundary (even asymptotic, e.g. the rank at which weighted PCA starts discarding low-weight rows) checked against a dense numerical grid. Overclaim line: a grid of heatmaps with no derived boundary is a "map", not a phase diagram. Don't use the word.

**(c) "Directions from the objective, lengths from training" as a general principle.** This would change my assessment most, but it is the most likely to be hype. Your own Sec. IV says the rank limit (objective, not training) brings degree into the length. So the principle is already false as stated in your own skeleton. A defensible version: "within-block direction is fixed at every level; within-block length is fixed by the objective only through the rank-limit weights, and the rest is training". That needs C4 and C9 to pass under their written rules on all families. If R-C9 fails, the principle is dead and must be reported as failed.

**(d) Practical diagnostic/correction.** Graph-ML readers would value this, but PRE values it less. The minimum evidence is a downstream task where using u* (or a training fix such as fresh walks) beats the trained vectors under a pre-written rule. The link-prediction pilot already failed its rule. Unless a new pre-registered task passes, don't sell this.

**(e) Transfer to words (hep-th) or other SGNS uses.** Cheap generality, if it works. The minimum evidence is the same prediction-vs-trained figure on hep-th, with the same rules, run before you look. Caveat: the closed-form block-model results do not transfer (there is no graph), so only the solver and intervention parts transfer. That makes the paper's claim *about SGNS*, and the novelty against Oyama/Karkada then gets harder, not easier. Whether the corpus exists: not checked.

## 3. Weak figures

- **Fig. 1(a):** words, orgs and networks at defaults. This is a known phenomenon (Schakel, Murray) and has no claim attached. Cut it or move it to the SI.
- **Fig. 1(b):** a good hook, but on one block the rank limit is inert, so it cannot separate rank from training. Also, the walk-start convention changed between figures before (meta-review T-010). State it.
- **Fig. 2:** the first two columns are pictures of equations already proven. "Each block collapses to a point" needs no figure. The third column is the only informative one, and it is "hypothetical".
- **Fig. 3:** the message "reproduces part, misses part, differs by network" is unfalsifiable as written. It needs a pre-stated metric and a sign test, or it is a gallery.
- **Fig. 4(a):** the budget-matched arm is not run, and SW already fails at −25%. (b) has one network. (c) "directions already match" is asserted before the run. In this figure, the message is written ahead of the evidence.

## 4. The single most valuable change

Derive (even asymptotically or perturbatively, in degree heterogeneity on a DCSBM) how the rank-d weighted-PCA optimum makes the within-block norm depend on S_i. Then test that derived dependence, frozen in advance, on real graphs. This turns Sec. IV from "we measure" into an exact or tested result. It is the only step where degree enters the norm through the objective. It is the theory under directions (a) and (b), and nothing in Levy–Goldberg, Qiu, Davison, Oyama, Landgraf–Bellay or Karkada supplies it, as far as I know.
