"""Share of BlogCatalog link-prediction endpoints that sit where trained norms fall short (degree < 15).

Held-out edges drawn uniformly over edges and Aiyappa et al.'s degree-corrected negatives both pick each
endpoint with probability ~ k_i / 2E, so the endpoint share at degree < k0 is sum_{k_i<k0} k_i / sum k_i.
Uses the full-graph degrees stored in results/step0/runs/blog_A_s0.npz (field x) of the main checkout
(gitignored there, not in the worktree). Ignores the spanning-tree constraint, which only removes more
low-degree test edges. Run: uv run --no-project --with numpy python -I lp_endpoint_share.py PATH
"""
import sys
import numpy as np

x = np.load(sys.argv[1], allow_pickle=True)["x"]
print(f"nodes {x.size}, edges {x.sum() / 2:.0f}")
for k0 in (5, 10, 15):
    low = x < k0
    share = x[low].sum() / x.sum()
    print(f"degree < {k0}: {low.mean():.3f} of nodes, {share:.4f} of endpoints, "
          f"{1 - (1 - share) ** 2:.4f} of pairs touch one")
