# SGNS saturation: experiment protocol

Written before the production runs on 2026-11-13.
Exploratory diagnostics preceded this protocol: geometric-window SGNS on one hub sweep at (n, s) = (128, 32), (256, 32), and (256, 64), with background mean degree 12 and seed 4, gave mostly decreasing full-rank norms; rank-16 fits at five degrees for (256, 64) showed a small low-degree peak.
These diagnostics motivated retaining negative results and separating a whole-graph density intervention from a single-node degree intervention.

## Questions and estimands

1. Can a finite SGNS optimum have an interior norm peak without stochastic optimization?
2. Does its location follow total network size n or the size s of the context pool?
3. Does that mechanism also explain a single node's norm as its degree increases in a fixed background graph?

Use standard, collision-allowing, ordered SGNS with five negatives and noise q equal to the stationary distribution.
The unrestricted optimum is M_ij = log(P_ij / (5 q_j)).
Report the canonical balanced input norm from M = U V^T, U^T U = V^T V.
For reversible context kernels with stationary noise, M is symmetric and the input Gram matrix is |M|.
Also report distance from the unweighted global embedding centroid, with that centering applied after factorization.
These choices fix the factorization freedom; they do not assert that arbitrary raw SGNS factors have these norms.

## Exact saturation calibration

Use random undirected circulant graphs (a random nested ordering of offset pairs, with offset 1 present to ensure connectivity).
These graphs are regular and vertex-transitive, so every node has the same norm.
For n = 128, 256, 512, 1024, 2048 and five seeds, sweep degree from 2 to n-1.
The exact context model is P = beta A/d + (1-beta) J/n, beta = 1/2.
It describes a direct-neighbor context mixed with a fully mixed context; it is an explicitly specified SGNS context model.
Its score matrix is m0 J + Delta A, with Delta = log(1 + beta n / ((1-beta)d)).
Evaluate balanced norms from its exact Fourier spectrum, with no optimizer.
Also evaluate the geometric random-walk kernel with mean lag two, P = (1-rho) T (I-rho T)^(-1), rho = 1/2.
Record any nonpositive floating-point entries as numerical failures, without clipping or smoothing them.
Implementation amendment after the first calibration attempt: very small positive Fourier-inverted entries also made logarithms sensitive to roundoff.
Reject a row when its minimum probability is at most 1e-12 times its maximum; for retained rows, enforce the analytically exact reflection symmetry by averaging reflected entries after checking their absolute difference is below 1e-14.
This numerical check does not change the context model or add probability mass.

For local mixing, use equal isolated blocks of size s, local circulant adjacency, and the context model P = (1-tau)[beta A/d + (1-beta) H/s] + tau J/n, where H indicates common block and tau = 0.01.
Sweep n = 256, 512, 1024 and s = 32, 64, 128 independently, with five seeds.
This is a controlled context-pool experiment, not an ordinary walk on a connected simple graph.
Report both total norm and the component remaining after subtraction of the block centroid.
The latter has the exact finite-context saturation shape; the community centroid component is a separate readout.
Repeat tau = 0.001 and 0.1 to expose dependence on the background-context choice.

## Single-hub intervention

For n = 128, 256, 512, s = 32, 64, and seeds 0, 1, 2, generate a simple SBM background on nodes 1,...,n-1 with expected degree approximately 12 and between-block edge fraction 0.1.
Sample backgrounds until connected; record the number of attempts.
Node 0 belongs to block 0.
Add its neighbors in a nested weighted-without-replacement order, with per-node within/outside weight ratio 9(n-s)/(s-1).
This gives approximately 90% within-community choices initially and forces spillover as the s-1 local neighbors are exhausted.
Keep the background and neighbor order fixed throughout each degree sweep.
Use the unique rounded degrees from 17 logarithmically spaced values between 1 and n-1.
The background is fixed within a sweep; the degrees of selected neighbors and the stationary noise distribution necessarily change with the hub.
This is a structural intervention, not a fixed-degree rewiring experiment.

Use the exact geometric random-walk context kernel with mean lag two, with no teleportation or pseudocounts.
Connectedness makes every context probability strictly positive in exact arithmetic.
Record numerical support and reversibility checks, the unrestricted expected-loss optimum, raw balanced norm, global-centered norm, context KL, and cosine to the leave-hub-out community centroid.
Repeat the full-rank calculations with a uniform window of lags 1 through 10; retain any zero-support failures explicitly.

Fit rank-16 expected SGNS on each geometric-window hub target, with stationary center exposure.
Use both an SVD initialization and a random initialization, L-BFGS, a 1200-iteration cap, then a score-preserving balanced restart for 300 further iterations.
Use gtol = 1e-8, ftol = 1e-13, maxls = 40, and one numerical thread per worker.
Retain optimizer outcomes, loss gaps, gradient norms, and the change of the hub's balanced norm across the restart.
Do not call a fit converged solely because its loss changes little.
Report agreement between starts and mark fits with more than 1% final norm drift or a maximum factor gradient above 1e-6 as unresolved.
Rank 16 is a compression control; it is not a faithful reproduction of the manuscript's Gensim implementation.

## Peak and scaling rules

An interior peak must exceed both endpoint norms by at least 5% of its own height.
Record endpoint maxima and weak interior maxima separately.
Use maxima on the frozen degree grid; report grid resolution and seed variation.
Do not fit a scaling exponent to an endpoint maximum or to curves without a qualifying peak.
For the exact context models, compare dispersion of peak degree divided by n and by s, and regress log peak degree on log n and log s.
For hub fits, a scaling claim additionally requires qualifying peaks on at least two of three seeds in every size cell and agreement between initialization choices.
If these conditions fail, report that the experiment does not identify a universal peak scale.

The main figure will separate the exact global/local context calibration, the factorial hub intervention, and the finite-rank control.
All tested sizes, seeds, kernels, and failed numerical cases remain in the saved results.

## Follow-up size extension

The initial local calibration had weak or endpoint maxima for s = 32 and some s = 64 curves; all five s = 128 curves passed the peak criterion.
To distinguish a small-pool effect from the proposed asymptotic scaling, retain those results and add s = 128, 256, 512 crossed with n = 1024, 2048, 4096, using the same five seeds and all three tau values.
Also extend the global calibration to n = 4096 and 8192.
Save this explicitly exploratory extension separately as calibration_large.json.gz.
No hub targets, degree grids, or fitting choices change.
