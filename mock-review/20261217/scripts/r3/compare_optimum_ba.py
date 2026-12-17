"""R3 check: compare a from-scratch rebuild of results/step0/optimum_ba.json (ba_corpus.py + optimum_ba.py,
stock Gensim 4.4.0 wheel, Python 3.13) with the committed file.
Run: uv run --no-project --with numpy python -I checks/compare_optimum_ba.py REBUILT COMMITTED"""
import json, sys
import numpy as np
a, b = (json.load(open(p)) for p in sys.argv[1:3])
worst = 0.0
for s in b["settings"]:
    for ra, rb in zip(a["settings"][s]["runs"], b["settings"][s]["runs"]):
        for k in ("gensim", "qiu", "step0"):
            worst = max(worst, float(np.max(np.abs(np.array(ra["norm"][k]) - np.array(rb["norm"][k])))))
    print(s, {k: (round(a["settings"][s]["level_mean"][k], 6), round(b["settings"][s]["level_mean"][k], 6)) for k in ("gensim",)})
print("max |per-node norm difference| over all settings/seeds/lines:", worst)
print("mc_check equal:", a["mc_check"] == b["mc_check"])
