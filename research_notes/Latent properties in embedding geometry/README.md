# Latent properties in embedding geometry — supporting material

Backs `reports/Latent properties in embedding geometry.md` (and its PDF). Searches run 2026-11-14.

| Path | What it is |
|---|---|
| `01_latent_spectral.md` | Lineage I (latent-space and spectral geometry): search log, genealogy, 55 paper cards, gaps |
| `02_hyperbolic_geometry.md` | Lineage II (hidden metric spaces, hyperbolic embeddings): 46 cards |
| `03_sgns_graph_theory.md` | Lineage III (skip-gram as factorization on graphs): 37 cards; its forward-citation pass was replaced by `verification/forward_screen_lineage3/` |
| `04_word_vector_norms.md` | Lineage IV (static word-vector norms and directions): 47 cards |
| `verification/verify_{graph,word,spectral}.md` | Independent checks of 25 load-bearing claims against primary sources |
| `verification/scripts/` | Numerical checks: Davison–Morgan–Ward negative-sampling simulation, Kojaku et al. Eq. 7/9, node2vec stationary measure (each `.py` with its `.out`) |
| `verification/forward_screen_lineage3/` | `fwd.py` (OpenAlex forward-citation pull + keyword screen) and its `screen.tsv` |
| `verification/check_refs.py`, `reference_check.txt` | DOI (Crossref) and arXiv-id check of the review's reference list |
| `figures/make_genealogy.py` | Generates `figures/genealogy.{dot,pdf,png}` (Fig. 1); needs Graphviz |

Reproduce:

```bash
python3 figures/make_genealogy.py
python3 -I verification/check_refs.py "../../reports/Latent properties in embedding geometry.md"
python3 -I verification/forward_screen_lineage3/fwd.py <empty_output_dir>
```

Raw API responses and downloaded PDFs stayed in the session scratchpad (untracked, not needed to read the review). OpenAlex results change over time, so a rerun of `fwd.py` will not reproduce `screen.tsv` exactly.
