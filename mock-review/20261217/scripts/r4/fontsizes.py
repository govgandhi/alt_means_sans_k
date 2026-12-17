"""Min/median font sizes in each figure PDF, scaled to the width it is included at."""
import sys, collections, fitz
WT = "<scratch>/round/wt/paper/current/figures/"
BP = 72/72.27
# (file, included width in bp)
figs = {
 "fig1_problem_v2.pdf": 510*BP,           # main, \textwidth (reprint 510pt)
 "fig2_real_networks.pdf": 510*BP,
 "fig3_linkpred.pdf": 246*BP,             # \columnwidth
 "bin_support.pdf": 0.8*468*BP,           # supp preprint textwidth 468pt
 "fig2_optimum_training.pdf": 468*BP,
 "figS3_raw_norms.pdf": 0.67*468*BP,
}
for f, w in figs.items():
    doc = fitz.open(WT+f); p = doc[0]
    s = w/p.rect.width
    sizes = collections.Counter()
    small = []
    for b in p.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for sp in l["spans"]:
                t = sp["text"].strip()
                if not t: continue
                sz = round(sp["size"]*s, 2)
                sizes[sz] += 1
                small.append((sz, t, sp["font"]))
    small.sort()
    print(f"== {f}: natural {p.rect.width:.1f}x{p.rect.height:.1f}bp, included {w:.1f}bp, scale {s:.3f}")
    print("   size histogram (pt at print):", sorted(sizes.items()))
    print("   smallest spans:", small[:8])
    if "--all" in sys.argv:
        for x in small: print("     ", x)
