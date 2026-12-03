"""Forward-citation screen for lineage III seeds (OpenAlex, no key). Writes raw JSON + a screened TSV."""
import json, re, sys, time, urllib.request, urllib.parse
from pathlib import Path

OUT = Path(sys.argv[1])
SEEDS = {  # OpenAlex id: (label, extra search filter or None, pages)
    "W4291474301": ("NetMF", None, 4),
    "W3205249126": ("residual2vec", None, 1),
    "W4415799256": ("DMW2024", None, 1),
    "W4387950539": ("ZhangTang", None, 1),
    "W2962756421": ("node2vec+norm", "norm", 2),
    "W2154851992": ("DeepWalk+norm", "norm", 2),
    "W2962756421b": ("node2vec+degree bias", "degree bias", 1),
}
STRONG = re.compile(r"\bnorms?\b|length|magnitude|radial|radius|degree[- ]bias|degree heterogeneity|popularity|"
                    r"frequency|identifiab|gauge|geometry|anisotrop|interpretab|consisten|asymptotic|theor", re.I)
rows = []
for key, (label, search, pages) in SEEDS.items():
    wid = key.rstrip("b")
    filt = f"cites:{wid}" + (f",title_and_abstract.search:{search}" if search else "")
    for page in range(1, pages + 1):
        q = urllib.parse.urlencode({"filter": filt, "per-page": 200, "page": page, "sort": "cited_by_count:desc",
                                    "select": "id,display_name,publication_year,cited_by_count,doi,abstract_inverted_index"})
        with urllib.request.urlopen(f"https://api.openalex.org/works?{q}", timeout=60) as r:
            data = json.load(r)
        (OUT / f"{label.replace(' ', '_').replace('+', '_')}_p{page}.json").write_text(json.dumps(data))
        res = data["results"]
        print(label, page, data["meta"]["count"], len(res))
        for w in res:
            inv = w.get("abstract_inverted_index") or {}
            words = sorted(((p, t) for t, ps in inv.items() for p in ps))
            abstract = " ".join(t for _, t in words)
            hit = STRONG.findall(w["display_name"] + " " + abstract)
            rows.append((label, w["id"].split("/")[-1], w["publication_year"], w["cited_by_count"], w.get("doi") or "",
                         w["display_name"], ";".join(sorted({h.lower() for h in hit}))))
        if len(res) < 200:
            break
        time.sleep(1)
with open(OUT / "screen.tsv", "w") as f:
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
