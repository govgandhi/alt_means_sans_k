"""Print the status of every overnight job (analysis/overnight_spec.md).

Optimum lanes: one line per (graph, setting) with which stages are done and the acceptance result.
Training runs: one line per run from its status.json (phase, % done, elapsed, time left), plus totals.
Run: python -I scripts/overnight/status.py   (from the repo root on the servers)
"""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASES = {"BlogCatalog": ROOT / "results/sampled_target/blog"} | {
    g: ROOT / f"results/sampled_target/models/{g}" for g in ("rrg", "block", "neutral", "assort", "disassort")}
SETTINGS = {"BlogCatalog": ["w3", "defaults", "w7", "w10", "w4"]} | {g: ["defaults"] for g in BASES if g != "BlogCatalog"}


def num(x) -> str:
    return "-" if x is None else f"{x:.3g}"


def fmt(s: float | None) -> str:
    return "-" if s is None else f"{int(s) // 3600}h{int(s) % 3600 // 60:02d}m"


def main() -> None:
    print(f"status at {time.strftime('%Y-%m-%d %H:%M:%S')}\n\nOPTIMA")
    for g, base in BASES.items():
        for st in SETTINGS[g]:
            o = base / st
            if not (o / "setup.npz").exists():
                continue
            stats = json.loads((o / "stats.json").read_text()) if (o / "stats.json").exists() else {}
            flag = "accepted" if (o / "accepted.flag").exists() else "REJECTED" if (o / "rejected.flag").exists() else "pending"
            print(f"  {g:11s} {st:9s} target {'y' if (o / 'target.npy').exists() else '-'}  spec {'y' if (o / 'spec.npz').exists() else '-'}"
                  f"  starts {len(list(o.glob('opt_s*.npz')))}  D {num(stats.get('D_negative_weight_below_minus6'))}"
                  f"  spread {num(stats.get('start_bin_median_spread'))}  {flag}")
    print("\nTRAINING")
    tally, left = {}, []
    for g, base in BASES.items():
        for f in sorted(base.glob("*/runs/*/status.json")):
            s = json.loads(f.read_text())
            tally[s["phase"]] = tally.get(s["phase"], 0) + 1
            if s["phase"] == "training":
                left.append(s.get("left_s", 0))
            extra = f"{s.get('done_pct', 0):5.1f}%  elapsed {fmt(s.get('elapsed_s'))}  left {fmt(s.get('left_s'))}" if "done_pct" in s else s.get("reason", s.get("error", ""))[:60]
            print(f"  {g:11s} {f.parts[-4]:9s} {f.parts[-2]:9s} {s['phase']:20s} {extra}")
    print(f"\nruns by phase: {tally}; longest time left among running jobs: {fmt(max(left) if left else None)}")


if __name__ == "__main__":
    main()
