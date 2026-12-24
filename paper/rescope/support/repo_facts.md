# Repo facts verified 2026-12-18 (by main session)

1. Deleted in working tree (tracked): results/overnight/rules.json, results/overnight/blog/{defaults,w3,w7,w10}/stats.json. Staged deletions: results/step0/optimum_ba.json, results/step0/runs/ba_A_s*.npz. Draft line 300 cites rules.json.
2. Uniform-start results not tracked: no results/step0 file matching uniform|fresh|compare in git ls-files.
3. DCSBM walk starts: scripts/split/graphs.py (E10 source, results/split/graphs/eval.json) and dcsbm.py use STATIONARY starts (docstring + closed form with L-(r+1)). A uniform-start variant scripts/split/dcsbm_uniform.py exists. R4's "degree-weighted" = stationary; correct that it differs from the uniform starts used in Fig. 1(c)/2 since 12-18. Not silent if stated per result; stationary is what the angle derivation needs.
4. Fresh-walk removal of the expected-BA excess (results/paper_figs/fig1c_fresh.json, 1 - excess_fresh/excess_reused per degree bin):
   - defaults (A): 73-84% across bins; 81% at the peak bin
   - Murray (B): 97-98%
   - Schakel-Wilson (SW): 83% at low degree falling to 14% and -25% (fresh excess larger) in the top two bins.
   "73-96%" in the mock review is wrong; SW high-degree bins are not explained by reuse.
5. Window-1 "79%": appears only in analysis/blogcatalog_split_findings.md and other notes; no result JSON found.
