"""Degree distribution of BlogCatalog as used in blog.py (symmetrized, no self-loops).

Run: python scripts/sampled_target/figure_blog_degree.py -> results/sampled_target/blog/blog_degree.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blog import ROOT, graph, log_bins  # noqa: E402

d = np.asarray(graph().sum(1)).ravel().astype(int)
print(f"n {len(d)}  mean {d.mean():.1f}  median {np.median(d):.0f}  range {d.min()}-{d.max()}  "
      f"degree<=4: {(d <= 4).mean():.1%}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
cnt = np.bincount(d)
k = np.flatnonzero(cnt)
ax[0].loglog(k, cnt[k], "o", ms=3, alpha=0.6)
ax[0].set(xlabel="degree", ylabel="number of nodes", title="counts per degree")
e = log_bins(d.astype(float))
h, _ = np.histogram(d, e)
ax[1].loglog(np.sqrt(e[:-1] * e[1:]), h / np.diff(e) / len(d), "o-", ms=4)
ax[1].set(xlabel="degree", ylabel="density", title="log bins (4 per decade, as in Fig. 1)")
fig.suptitle(f"BlogCatalog, {len(d)} nodes, mean degree {d.mean():.1f}")
fig.tight_layout()
fig.savefig(ROOT / "results/sampled_target/blog/blog_degree.png", dpi=150)
