# The paper's argument (working narrative, 2026-12-03)

> **Status 2026-12-05.** Working narrative, subordinate to `paper/drafts/GG_draft/PLAN.md`; where
> they differ, PLAN.md wins. Its §5 "frequency is each node's clock" framing failed the overnight
> clock test across degree bins on 2026-12-04 (`analysis/overnight_spec.md`, `results/overnight/`).

This is the story the paper tells, written as an argument: each step answers the question the previous one
left open, and says why the result makes sense, not only what it is. Evidence strength is marked in square
brackets; the ledger at the end lists what is solid and what is missing. Numbers and their files are in
`analysis/findings_for_draft.md`, `analysis/blogcatalog_split_findings.md` and
`analysis/training_part_findings.md`.

---

## 1. A curve everyone reads, and no one can check

Train a word or node embedding and plot each vector's length against how often the item occurs. The length
first rises, then falls. It does so for organization vectors, for physics vocabulary and for the nodes of a
social network (Fig. 1a–c). Papers have read meaning into this curve: frequent-but-not-too-frequent words
are the significant ones; length measures how much information a word carries; long organization vectors
mark research-intensive institutions.

Every one of those readings assumes the curve comes from the data. But a trained vector is the product of
two things, the data and the procedure that fitted it, and nobody has separated them. The reason is
practical: to separate them you need to know what the vectors *should* be, the minimum of the training
objective, and for text that minimum is out of reach. There is a hint that the procedure matters: on the
same corpus, changing training settings moves the peak or removes it [solid].

So the first question is: **can the procedure alone draw this curve?**

## 2. Yes: training can draw the whole curve on data that contains none of it

Networks give us what text does not. The objective that word2vec and node2vec minimize can be written down
for a graph and its minimum computed directly. Start with the most innocent graph possible: the expected
Barabási–Albert graph, where every node's random walks see the same mix of contexts in proportion. Then
every node should get the same vector, and it does: the computed optimum gives every node exactly the same
length [exact].

Yet Gensim, trained on walks from this graph, produces lengths that vary with degree, and differently for
each training setting (Fig. 1d) [solid]. Splitting each trained vector into the part along the optimum and
the rest shows the optimum is there in full at every degree; all the degree dependence is in the rest, and
most of it appears only because the same finite corpus is reused across epochs [rule-first; three checks
still open].

So training alone can draw the curve. That makes the readings in Section 1 unsafe, but it does not tell us
what happens on real data, where the optimum itself depends on degree. **On a real graph, how much of the
curve is the data's, and how much is training's?**

## 3. On a real graph the data have a curve of their own, and training departs from it at the rare end

For BlogCatalog we compute the exact minimum of Gensim's own expected loss, at Gensim's default settings,
without running any training [exact; five solver starts agree within 0.3%; the formula reproduces Gensim's
own loss counter to 1e-4]. This is the curve the data alone would give. It is not flat: the optimal length
falls steadily from rare nodes (3.6) to hubs (2.4).

Trained runs follow it for nodes of degree above about 15 and fall short below: a degree-1 node reaches only
two thirds of its optimal length [solid, five seeds]. So at default settings the falling side of the
observed curve is the data's, and the rising side is training's.

That raises two questions, which the next two sections take in turn. **Why does the data's curve fall?** And
**why does training leave rare nodes short?**

## 4. What the optimum reads: how specific a node's contexts are

Think about what the objective asks a vector to do. It must give high scores to the contexts a node actually
has and low scores to random ones. A rare node in BlogCatalog sits in a small corner of the graph: its walks
keep returning to a handful of specific neighbours and almost never reach the rest. To score those few high
and everything else low, its vector must be long and point into that corner. A hub's walks spread over the
whole graph, so its contexts look almost like the random background; there is little to distinguish, and its
vector is short. The length should therefore measure **specificity**: how far a node's contexts depart from
the background. Frequency would matter only because, in this graph, rare nodes happen to be the specific ones.

That can be tested, because two nodes of the same degree can differ a lot in specificity. Holding degree
fixed, nodes with more specific contexts do have longer optimal vectors, in every degree group we can form
(rank correlations 0.67–0.92) [rule-first, one graph]. A small observation makes the point vivid: leaves
hanging off the same hub have identical contexts, and they get identical optimal lengths.

Frequency does leave a small trace: at equal specificity, hubs come out slightly longer. The algebra of the
loss says where that trace must come from. A node's own frequency multiplies its whole part of the loss, so
it cannot change where that node's vector should end up [exact]. Frequency can only enter through the node's
other role, as a context for others, where Gensim draws negatives in proportion to frequency^0.75. Draw them
in proportion to frequency instead, and the trace mostly vanishes (degree's extra effect falls from +0.41 to
−0.08) [rule-first; the exponent-1 optimum still needs more solver starts].

So the data's curve is a specificity curve seen through frequency. It falls on BlogCatalog because rare nodes
are specific there; on a graph where frequent nodes had the specific contexts it would rise. The shape of the
curve is a property of how frequency and specificity are tied together in the data.

If the optimum gives rare nodes their long vectors, **why does training stop short of them?**

## 5. Why training leaves rare nodes short: frequency is each node's clock

The obvious suspect is noise. A rare node appears in few training pairs, so its updates are few and noisy.
We tested this by replacing every one of Gensim's noisy updates with its exact average, keeping everything
else the same. If noise were the cause, the noise-free training would bring rare nodes home. It does the
opposite: rare nodes end even shorter (0.59 instead of 0.66 of their optimal length), even though the
noise-free run reaches a lower loss [rule-first]. Noise is not what holds them back. The loss is simply very
flat in the directions where rare nodes are short, so a run can be close to the optimum in loss and still far
from it in length.

The algebra from Section 4 explains what does hold them back. A node's share of the loss is its frequency
times a function of its context profile. The frequency factor does not change where the node is going; it
sets how hard the node is pushed there. Each training pair a node appears in gives it one push, so with a
single step size for all nodes a degree-1 node is pushed about a thousand times less per epoch than a hub.
Frequency is the node's clock [exact, given fixed context vectors]. Concretely, the steepness of each node's
own problem grows in proportion to its degree, spanning five orders of magnitude across the graph, and one
global step size cannot suit all of it [exact computation]. The training data agree: at fixed specificity,
how far a node falls short is set by its degree (partial correlation −0.79) [rule-first].

One qualification keeps this honest. The clock picture assumes the context vectors are already in place. In
the first half epoch they are still forming, everyone is held back together, and a node's own update count
does not predict its progress. After that, freezing the context vectors and moving only each node's own
vector reproduces training for every degree below 32 [rule-first].

If rare nodes are only slow, **does more training bring them to the optimum?**

## 6. More training gets the lengths right, with two catches

Training for 30 epochs instead of 5, on fresh walks each epoch, brings degree-1 nodes to 0.97 of their
optimal length and every degree within about 0.03 [exploratory]. Watching degree's extra effect on length
(at fixed specificity) during this run shows the two roles cleanly: it starts large (+0.84 at half an epoch,
because frequent nodes are further along), decays, and from about epoch 10 settles at +0.39, the value the
optimum itself has (+0.41) [exploratory]. **Specificity decides where a node's length is going; frequency
decides when it gets there.** Once training is complete, frequency matters only through what the objective
itself puts in.

The first catch is the corpus. With one corpus reused every epoch, which is what most users do, more epochs
do not just let rare nodes catch up: the model starts memorizing the walks' sampling noise, and rare nodes
overshoot instead (+30% under Schakel and Wilson's settings, and the whole curve on the expected BA graph in
Section 2) [solid]. So the training part has two components with opposite signs, too little training and
memorized noise, and a rising branch can come from either. The shape alone cannot tell you which.

The second catch is direction. Even after 30 epochs, when the lengths match, each vector still has about a
third of its optimal length pointing somewhere else [exploratory]. The length can come out right because a
shortfall along the right direction and a component in the wrong direction add up to the right total. A norm
curve that matches the optimum therefore does not show that training reached it.

This leaves the questions the paper still has to answer. **Can we predict how much of the curve is training
for given settings, before training? What is the leftover in direction, and does it matter for tasks like
link prediction?**

## 7. What remains, and the test that would make the story a theory

We understand the mechanism of the training part at default settings but cannot yet predict its size:
linearizing around the optimum, or treating each node's problem on its own, both fail, and the first half
epoch is not modelled. A degree-class (mean-field) reduction is the natural next theory, and it is real work.

The strongest test of the whole story is one only networks allow. The argument says the data's curve follows
specificity and the training part follows frequency. Build or choose graphs where the two are not tied
together, for example block models in which rare nodes sit inside large, well-mixed communities and so have
unspecific contexts. The story then predicts, before any training, that the optimum's curve stops falling
(or rises), while the training shortfall still lands on the rare nodes. If those predictions hold on graphs
we have not looked at, the paper has a law rather than a description.

---

## Evidence ledger

| Step | Claim | Grade | Missing |
|---|---|---|---|
| 1 | Curve is widespread and moves with settings | solid | quotes from each prior paper |
| 2 | Training alone draws the curve (expected BA) | exact optimum + solid runs | convergence to the optimum; theory-free split; remainder-is-noise test |
| 3 | Real-graph optimum falls; training short at the rare end | exact + solid | — |
| 4 | Optimum reads specificity; frequency enters via the negative exponent | rule-first, one graph | more exponent-1 starts; held-out graph; at exponent 1 specificity predicts less tightly (0.60–0.9) |
| 5 | Not noise; frequency is the clock; contexts form first | exact algebra + rule-first | the clock-law collapse test after epoch 0.5; formula mismatch caveat (cosine 0.97 at trained points) |
| 6 | Longer fresh training fixes lengths; reuse overshoots; directions stay off | exploratory (+ solid for reuse) | preregistered repeat on a new graph; explanation of the direction leftover |
| 7 | Size of the training part; decoupled-graph test | open | the theory and the test |
