"""Look inside the simulation runs for one meeting.

    python src/diagnose.py --asof 2026-09-16 --suffix _v2 --member waller
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--asof", required=True)
ap.add_argument("--suffix", default="_v2")
ap.add_argument("--member", default="waller")
a = ap.parse_args()

f = ROOT / "outputs" / f"sim_{a.asof}{a.suffix}.jsonl"
runs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
print(f"{len(runs)} runs, decisions:", dict(Counter(r["decision"] for r in runs)))
print("proposals:", dict(Counter(r["proposal"] for r in runs)))
print(f"\n{a.member}: Stage A preference:", dict(Counter(r["prefs"][a.member] for r in runs)))
print(f"{a.member}: final vote:", dict(Counter(r["final"][a.member] for r in runs)))
print("\nby decision, how often does each member dissent, and what do they pick instead?")
for dec in sorted({r["decision"] for r in runs}):
    sub = [r for r in runs if r["decision"] == dec]
    print(f"\n  decision {dec} ({len(sub)} runs)")
    for m in sorted(sub[0]["final"]):
        d = [r["dissenters"][m] for r in sub if m in r["dissenters"]]
        if d:
            print(f"    {m:10} dissents {len(d) / len(sub):.0%}, instead picks {dict(Counter(d))}")
ex = next((r for r in runs if a.member in r["dissenters"]), None)
if ex:
    print(f"\nexample run {ex['run']}: proposal {ex['proposal']}, decision {ex['decision']}")
    print("  stage A rationale:", ex["rationales"].get(a.member))
    print("  stage C reason:", ex["why_c"].get(a.member))
