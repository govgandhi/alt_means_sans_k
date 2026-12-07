# Issues 29 and 40: local audit, 2026-11-04

Issue [40](https://github.com/govgandhi/alt_means_sans_k/issues/40) identifies a
real weakness in the interpretation of the validation criteria. Issue
[29](https://github.com/govgandhi/alt_means_sans_k/issues/29) gives a correct
gradient-flow identity, but native Gensim factors are only approximately balanced.
This audit changes no manuscript, frozen protocol, original results, or PR.

## Issue 40: independently reproduced, including corrected results

The baseline is **degree plus threshold**, not degree alone. Degree alone fails
the pooled-correlation criterion in all three datasets below. All models use
the frozen ExtraTrees settings, with training outcomes drawn only from the
configuration-model calibration graphs. No target outcome enters fitting or
hyperparameter selection. These additional comparisons are post hoc; the PR35
corrected target evaluation is itself retrospective. The frozen predictions
are evaluated as saved; refitting their model reproduces every prediction exactly.
All original freeze hashes and the corrected completion manifest were verified.

The within-curve statistic below is the median of nine node-level Spearman
correlations, one per family and threshold, pooling its five replicates. It is
not correlation between six bin averages and is not a significance test.

| Data | Predictor | Median peak error (bins) | Peaks within one bin | Pooled Spearman | Within-curve Spearman, median [range] | All four pass |
|---|---|---:|---:|---:|---:|---|
| Original | Pairs + KL | 0 | 8/9 | .881 | .842 [.506, .935] | Yes |
| Original | Degree + threshold | 1 | 7/9 | .652 | .293 [.163, .610] | Yes |
| Corrected, retained-count noise | Pairs + KL | 0 | 8/9 | .875 | .835 [.548, .934] | Yes |
| Corrected, retained-count noise | Degree + threshold | 0 | 9/9 | .649 | .285 [.164, .602] | Yes |
| Corrected, raw-count noise | Pairs + KL | 0 | 8/9 | .873 | .817 [.543, .934] | Yes |
| Corrected, raw-count noise | Degree + threshold | 0 | 8/9 | .643 | .284 [.151, .595] | Yes |

The degree-and-threshold baseline actually does better on one peak-count
comparison. In the corrected raw-noise arm, the pairs-only model also passes
all four criteria (6/9 peaks, pooled Spearman .593, median within-curve .500).
The full model's advantage is therefore not unique passage of the criteria or
uniform superiority on peak localization. Its primary-response node ranking
is better than the degree-and-threshold comparator in all 45 individual
family/threshold/replicate groups in each dataset. Those groups are dependent:
thresholds share graphs, and NetScience replicates share one network.

The balanced-norm secondary response has the same overall pattern. Its
median within-curve scores for full/baseline are .840/.308 (original),
.831/.306 (corrected retained noise), and .801/.288 (corrected raw noise).
At the individual-replicate level the original balanced response has one
exception: full-model ranking is better in 44/45 groups, versus 45/45 in
each corrected arm. All per-curve and per-replicate results, including
pairs-only, KL-only and degree-only ablations, are in `baseline_audit.json`.

Criterion 4 reads only observed peaks, so every predictor has the same result.
It permits ties, exactly as declared. This is not a software bug or grounds to
rewrite the frozen record; it is a property of the observed response, rather
than a fourth test of predictive skill.

Recommended correction: retain the original result and protocol, add this
explicitly post hoc baseline comparison, distinguish the three predictive
tests from the observed-peak property, and support the narrower claim that
the two inputs improve node-norm prediction beyond this degree/threshold
baseline. Predictive improvement does not identify a causal two-force mechanism.
For the next genuinely new target test, preregister comparators, within-curve
metrics and replicate-level uncertainty before seeing outcomes. Do not set
new success cutoffs retrospectively from this table.

## Issue 29: exact statement and limits

Let U and V be real matrices with the same column dimension, M = UV^T,
and G = gradient_M L for a differentiable score-only loss. Under simultaneous
Euclidean gradient flow with the same learning-rate multiplier on both factors,

    dU/dt = -GV,    dV/dt = -G^T U,
    d(U^T U)/dt = d(V^T V)/dt = -V^T G^T U - U^T G V.

Thus D = U^T U - V^T V is conserved. If D = 0, then

    MM^T = U(V^T V)U^T = (UU^T)^2.

Since UU^T is positive semidefinite, uniqueness of the positive semidefinite
square root gives UU^T = sqrt(MM^T). This includes rank-deficient factors and
implies equality of raw and canonical balanced row norms. Conservation of D
does not drive a nonzero D to zero. In particular, small random U and V = 0
give small absolute imbalance but relative imbalance exactly one initially.
This is established implicit-regularization theory, not a new theorem:
[Du, Hu and Lee, NeurIPS 2018](https://papers.nips.cc/paper_files/paper/2018/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract.html).

For one simultaneous gradient-descent step with step size eta,

    D_next - D = eta^2 [V^T G^T G V - U^T G G^T U].

Symbolic expansion verifies the flow cancellation and this discrete identity.
The discrete formula assumes gradients at the same pre-update factors; it
must not be asserted verbatim for Gensim's sequential updates. Nor does the
identity establish convergence or structurally determined norms: balanced
factors can still drift as their score matrix changes, as PR38 demonstrates.

### Empirical check of native factors

The earlier Gensim runs saved norms and factor hashes, not factor arrays.
`check_balance.py` deterministically replays all 20 corrected PR36 controls:
five graph seeds at each of four existing thresholds. Graphs, corpora,
initialization, training-token counts and both final factor hashes match the
recorded source for every run. No balancing transformation is applied.

| Threshold | Relative Gram imbalance, range across 5 seeds | Relative L2 discrepancy of raw/balanced norm vectors | Largest individual relative norm discrepancy |
|---|---:|---:|---:|
| No filtering | .135–.163 | 1.05–1.15% | 12.45% |
| 0.0003 | .0786–.0803 | 0.548–0.567% | 1.88% |
| 0.001 | .0944–.1066 | 0.648–0.726% | 3.48% |
| 0.003 | .1264–.1491 | 0.874–0.968% | 6.68% |

Relative Gram imbalance is ||U^T U - V^T V||_F / ||U^T U||_F,
exactly the issue's diagnostic. The norm-vector discrepancy is
||r_raw - r_balanced||_2 / ||r_raw||_2. Individual discrepancies divide by
that node's raw norm. The initial absolute imbalance is .407–.411; final
values are 225–910. These finite-step runs do not preserve the initial
imbalance even approximately in absolute terms. Small aggregate norm error
also does not guarantee small error for every node.

Therefore report the conditional identity alongside the measured departures,
not a claim that native training is exactly balanced or that tiny conserved
initial imbalance quantitatively explains the observed norm agreement.
The audit covers corrected Gensim at the original five-epoch endpoints. The
separate custom mini-batch pipeline and later learning schedules have not been
replayed here. Already balanced PR38 outputs would not test natural balance.
Those scope limits should remain explicit if the issue is resolved with this
bounded empirical check.

## Reproduce

Use PR35's pinned patched runtime as documented in
`analysis/negative_sampling_control_protocol.md` at commit
`87e2785e6c12233c0b5b63cb7dce65e65eceb038`. Provide a PR36 checkout at
`029e6ba4c02e55ab265418e6fbed36e08126d065` for the native-factor replay.
The original data must retain their frozen hashes. From the root containing
this audit directory:

```sh
python3 reports/issue29_40_audit/check_baselines.py --corrected-root /path/to/pr35
python3 reports/issue29_40_audit/check_balance.py --source-root /path/to/pr36
python3 -m pytest -q reports/issue29_40_audit/test_balance.py
```

The optional algebra check is `python3 reports/issue29_40_audit/verify_balance_math.py`
in an environment with SymPy 1.14.0.

Each JSON output records source hashes and package versions and retains every
condition, not just aggregates. The balance tests include exact rank-deficient
balance, zero-context initialization, and unequal Gram matrices with identical
raw/balanced row norms. All three tests and Ruff pass. No PR was opened or changed.
