# Round 3: feasibility and provenance (2026-12-18)

## 1. Provenance of "exists" evidence

| Claim | Evidence cited | File present | Tracked | Script | Action |
|---|---|---|---|---|---|
| C1 | check_loss_formula.py, 2e-13 | yes | yes | same file | log/result file for "2e-13" not located; save output |
| C2, C3, C6 | `theory_check.md` items 1-3, 5, 6 | **no**: not found anywhere in repo | — | — | **restore or write**; three claims cite it |
| C5 | draft Eq., Sec. II.B | in main.tex | **no**: `paper/rescope/` is untracked as a whole | — | track paper/rescope (LEDGER.md, main.tex) |
| C6 | Fig. 1(c) uniform-start data | `results/paper_figs/fig1c_fresh.json`, `results/step0/optimum_ba_uniform.json` | **yes** (commit 5e178b8) | `scripts/sampled_target/optimum_ba_uniform.py` tracked | ledger's "untracked: must be tracked" is stale; fix the ledger |
| C10 | fig2_ratios.json (6 graphs) | yes | yes | not checked which script writes it | confirm script |
| C11 | fig1c_fresh.json | yes | yes | — | — |
| C9 | BlogCatalog epochs 5-20 | `results/sampled_target/blog/*.npz` | **no**: ignored (.npz, run.log) | blog.py tracked | arrays live only on disk/ash |
| C13 | linkpred pilot | `results/linkpred_pilot/*` | only split.json tracked; graph.npz, embeddings, logs ignored | linkpred.py tracked | no optimum files in linkpred_pilot; optima are elsewhere (not checked where) |
| all | input graphs `data/external/**` | yes (90 + BlogCatalog .mat) | **no**: `.gitignore` `**/data/` ignores all, incl. PROVENANCE.md | download scripts not checked | track PROVENANCE.md / a fetch script |

E-numbers (E9/E10, E34-E42) are in `analysis/evidence_inventory.md`; not individually checked.

## 2. Compute

Basis (from repo):
- O_d solve: `analysis/walk_starts_uniform_spec.md` l.101 "A100 times: 5-35 min at n~10^4, 150 min for Cora and AS" (n~23k). `results/sampled_target/blog/run.log`: BlogCatalog (n=10,312) starts finish 6-20 min apart with 4 in parallel. Target (J, N) 38 s (blog/target_defaults.log).
- Gensim: `results/linkpred_pilot/wiki-Vote/split0/train_s0.log` "226s" per 5-epoch run, workers=1 (n~7k). Screen: BlogCatalog 329 s.
- Graph sizes: max node id per file in dclp raw (approximation): median 4,087, max 26,518, 16 graphs >10k; Σ(n/10^4)^2 = 73.6, Σ n/10^4 = 57.3.

| Job | Model (extrapolated) | GPU/CPU-hours | Wall |
|---|---|---|---|
| O_d, 5 starts, 1 setting, 91 graphs | ~28 min × (n/10^4)^2 per start (fits Cora 150 min; quadratic scaling is my assumption) | ~34 GPU-h per start-sweep, **~170 GPU-h** for 5 | ~43 h on ash 0-3; ~17 h if ember+cinder (10 GPUs) available |
| each extra setting (murray, sw) | same | +170 GPU-h each | +43 h |
| Gensim 3 seeds × {reused, fresh} × epochs {5,10,20} | ~320 s per 10^4 nodes per 5 epochs, linear in n and epochs; 42 five-epoch units per graph | ~215 core-h (fresh-walk generation extra, not measured) | ~4-8 h on 32-64 cores |
| Community recovery (C4) | k-means on existing O_d/T vectors | negligible | <1 h |

Memory: solver keeps J, N dense (step1.py l.137). n=26,518: one n×n float32 = 2.8 GB, float64 = 5.6 GB. Solver ran Cora/AS on 32 GB V100s with 2,000-row blocks (spec l.112), so the solve fits. The torch target routine (target.py l.90-91) holds Jp plus up to W dense float64 n×n path matrices: at W=10 that is ~60 GB, exceeding a 40 GB A100 and a V100. Whether the CPU path was used for Cora/AS: not checked. Verify before launching the largest graphs.

## 3. Labels for C4

- BlogCatalog: `group` 10,312 × 39, **multi-label** (PROVENANCE.md: "unused"). AMI of k-means needs single labels, so a reduction rule must be frozen first.
- dclp raw (90 files): edge lists only. Facebook100 graphs (net_*) have dorm/year attributes in the original release, but those are **not on disk**.
- Cora (`subelj-cora-cora`): no label file found in data/external.
- `pnas_murray2023/.../org_shortlabels.csv` is word labels, not graph nodes.

So only BlogCatalog has labels on disk. R-C4 ("80% of labelled graphs") would rest on one graph unless FB100 attributes or Cora labels are downloaded.

## 4. Schedule (to 12-31)

- 12-18/19: track paper/rescope, restore theory_check.md, fix C6 ledger line, owner freezes R-rules and approves spec (CLAUDE.md: no run before approval). Check /nobackup free space and the target memory at n=26k.
- 12-19 to 12-21: O_d 1 start × all 91 graphs (~34 GPU-h, ~9 h on 4 GPUs). Gensim all arms on CPU in parallel.
- **12-22 decision point:** if the first sweep and the Gensim runs are complete, launch starts 2-5 (~1.5 days). Otherwise go to the cut list.
- 12-23 to 12-26: remaining starts, C4 on BlogCatalog, figures 3-5.
- 12-27 to 12-30: writing, pre-review, freeze. 12-31 submit.

Cut first, in order: (1) the extra settings beyond defaults; (2) 5 starts → 3 starts, or 5 starts only on graphs with n<10k (Σ falls sharply; the 16 graphs over 10k are most of the cost); (3) epochs 10 dropped (keep 5, 20); (4) C12 window-1 and C3 correction size become stated gaps; (5) C4 on real graphs becomes one graph (BlogCatalog), reported as such.

## 5. Infrastructure risks

- /nobackup quota: 147/191 GB at overnight launch (analysis/overnight_spec.md l.67); the mock review reports it ran out 12-07. 91 graphs × 5 starts of n×n float32 J/N caches would be up to ~2 × 2.8 GB at the largest n. Cache J/N per graph only, delete after, and store only vectors.
- Untracked inputs: all of data/external and the result arrays are gitignored; the entire paper/rescope directory is untracked. One wiped disk would mean regenerating everything.
- Env: torch 2.15 cu132 on ash; CUDA 13 builds have no V100 kernels, so ember needs 2.14.1+cu126 (spec l.52). Mixed versions should be logged per solve.
- GPU sharing: the spec waits for idle GPUs, so wall-time estimates assume no other users. Not verified for the holiday period.
- Missing theory_check.md is a provenance failure for three claims.
