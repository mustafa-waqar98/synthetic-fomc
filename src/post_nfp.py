"""Rerun of the December committee after the Nov 6 jobs report, shown BESIDE the registered forecast. Nothing is registered or overwritten.

    python src/elicit.py --asof 2026-12-09 --known-on 2026-11-06 --pack data/packs/2026-12-09_postnfp.md --no-hedge --label postnfp
    python src/post_nfp.py

Compares the v4 committee simulation on the post-jobs-report elicitation with the registered Nov 3 elicitation.
Writes app/data/post_nfp.json (shown on the dashboard).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import committee_mc as mc4   # noqa: E402

ROOT = mc4.ROOT
STEPS = np.array([-2, -1, 0, 1, 2])
REGISTERED = "2026-12-09_nohedge__02b74e3713.json"      # the Nov 3 elicitation behind the registered v4 forecast


def run(name):
    st = json.loads((ROOT / "outputs" / "elicit" / name).read_text())
    members, S, D = mc4.arrays(st)
    chair = members.index(st["meta"]["chair"])
    dec, dis, _ = mc4.simulate(S, D, chair, 40000, 0.5, np.random.default_rng(7))
    pick = lambda m: float(np.mean([s["probs"]["hike_25"] + s["probs"]["hike_50"] for s in st["members"][m]]))
    others = [pick(m) for m in members if m != members[chair]]
    return {"file": name, "cutoff": st["meta"]["cutoff"], "p_hike": float((dec >= 3).mean()),
            "e_hikes": float(STEPS[dec].mean()), "e_dissents": float(dis.sum(1).mean()),
            "chair_p_hike": pick(members[chair]), "others_p_hike": float(np.mean(others)),
            "by_member": {m: pick(m) for m in members}}


def main():
    new = sorted((ROOT / "outputs" / "elicit").glob("2026-12-09_nohedge_postnfp__*.json"), key=lambda f: f.stat().st_mtime)
    if not new:
        sys.exit("No post-NFP elicitation file yet. Run src/elicit.py with --label postnfp first.")
    a, b = run(REGISTERED), run(new[-1].name)
    out = {"registered": a, "post_nfp": b, "note": "v4 only. Same prompts; the post run adds the Nov 6 jobs report and the Nov 5 to 6 market news to the data pack."}
    (ROOT / "app" / "data" / "post_nfp.json").write_text(json.dumps(out, indent=1))
    print(f"{'':<22}{'registered (Nov 3)':>20}{'after jobs report':>20}")
    for k, lab in (("p_hike", "Committee P(hike)"), ("e_hikes", "Expected 25bp hikes"), ("e_dissents", "Expected dissents"),
                   ("chair_p_hike", "Warsh P(hike)"), ("others_p_hike", "Other 11 avg P(hike)")):
        f = (lambda v: f"{v:.0%}") if "p_hike" in k else (lambda v: f"{v:+.2f}" if k == "e_hikes" else f"{v:.2f}")
        print(f"{lab:<22}{f(a[k]):>20}{f(b[k]):>20}")
    print("\nby member (P hike): " + ", ".join(f"{m} {a['by_member'][m]:.0%}->{b['by_member'][m]:.0%}" for m in a["by_member"]))
    print("\nsaved app/data/post_nfp.json")


if __name__ == "__main__":
    main()
