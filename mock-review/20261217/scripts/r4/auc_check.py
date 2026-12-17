"""Check Fig. 3 caption/text numbers against results/linkpred_pilot/*/auc.json."""
import json, statistics as st
R="<scratch>/round/wt/results/linkpred_pilot/"
for g in ["wiki-Vote","ca-AstroPh","BlogCatalog-1202","subelj-cora-cora"]:
    d=json.load(open(R+g+"/auc.json"))
    print("==",g)
    allsd=[]; means={}
    for sp,v in d.items():
        a=v["auc"]
        tr=[a[f"trained_s{s}"] for s in range(5)]; trc=[a[f"trained_cos_s{s}"] for s in range(5)]
        sd=max(st.stdev(tr),st.stdev(trc)); allsd.append(sd)
        dm=a["optimum_s0"]-st.mean(tr); dc=a["optimum_cos_s0"]-st.mean(trc)
        print(f"  {sp}: PA {a['PA']:.4f} CN {a['CN']:.4f} trained {st.mean(tr):.4f} opt {a['optimum_s0']:.4f} d_model {dm:+.4f} | cos tr {st.mean(trc):.4f} opt {a['optimum_cos_s0']:.4f} d_cos {dc:+.4f} | seed sd {sd:.5f} gap {v.get('optimum_start_gap',float('nan')):.4f}")
        for k in ("PA","CN"): means.setdefault(k,[]).append(a[k])
        means.setdefault("tr",[]).append(st.mean(tr)); means.setdefault("opt",[]).append(a["optimum_s0"])
        means.setdefault("trc",[]).append(st.mean(trc)); means.setdefault("optc",[]).append(a["optimum_cos_s0"])
    print("  split means:", {k:round(st.mean(v),4) for k,v in means.items()}, "split sd:", {k:round(st.stdev(v),4) for k,v in means.items()})
    print("  max seed sd", round(max(allsd),5))
