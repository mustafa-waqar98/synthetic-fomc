"""Collect everything the dashboard shows into app/data/ (small JSON files, committed to git).

    python src/export_results.py

Reads: forecasts/, outputs/mc_*_nohedge.json (v4), outputs/mc5_*.json (v5), outputs/ideal/<asof>_summary.json,
outputs/elicit/, profiles/transcript_stances/, corpus/history/votes_long.json, data/market_probs.csv.
Run the free steps first (committee_mc.py, ideal_points.py, committee_v5.py); src/refresh.py does all of it.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
import ideal_points as ip  # noqa: E402
import simulate as sim  # noqa: E402

ROOT = sim.ROOT
OUT = ROOT / "app" / "data"
LIVE = "2026-12-09"
ENGINES = {"v4": ("mc_", "_nohedge"), "v5_llm": ("mc5_", "_llm"), "v5_fused": ("mc5_", "_fused"), "v5_history": ("mc5_", "_history")}


def holdouts():
    mk = ev.market_probs()
    rows = []
    for m in ev.HOLDOUTS:
        dec, dis, members = ev.actual(m)
        hist = ev.history_rates(m, members)
        row = {"meeting": m, "actual": dec, "dissenters": dis, "members": members, "market_hike": mk.get(m),
               "history_rates": hist, "engines": {}}
        for name, (prefix, sfx) in ENGINES.items():
            r = ev.load_mc(m, sfx, prefix)
            if not r:
                continue
            p = r["probs"].get(dec, 0)
            row["engines"][name] = {"probs": r["probs"], "ci": r["ci"], "dissent_rate": r["rate"],
                                    "expected_dissents": r["exp_dis"], "logloss": -math.log(max(p, ev.EPS)),
                                    "brier": ev.brier(r["rate"], dis, members)}
        if m in mk:
            pm = mk[m] if dec.startswith("hike") else 1 - mk[m]
            row["market_logloss"] = -math.log(max(pm, ev.EPS))
        row["brier_none"] = ev.brier({}, dis, members)
        row["brier_history"] = ev.brier(hist, dis, members)
        rows.append(row)
    return rows


def members_live():
    import committee_mc as mc4
    store, _ = mc4.load(LIVE, "_nohedge")
    out = {}
    for m in store["meta"]["members"]:
        smp = store["members"][m]
        probs = {a: sum(s["probs"][a] for s in smp) / len(smp) for a in sim.ACTIONS}
        best = sorted(smp, key=lambda s: (not s["evidence_ok"], -len(s["evidence"])))[0]
        out[m] = {"name": sim.FULL[m], "role": sim.ROLES[m], "pref_probs": probs, "evidence": best["evidence"],
                  "evidence_verified": best["evidence_ok"], "rationale": best["rationale"], "samples": len(smp)}
    return out, store["meta"]


def transcript_highlights(names):
    tdir = ROOT / "profiles" / "transcript_stances"
    out = {n: [] for n in names}
    for f in sorted(tdir.glob("*.json")):
        for who, r in json.loads(f.read_text()).items():
            if who in out and r.get("quote_ok") and (r["disagreed"] or abs(r["stance"]) == 2):
                out[who].append({"date": f.stem, "stance": r["stance"], "disagreed": r["disagreed"],
                                 "quote": r["quote"], "note": r["note"]})
    for n in out:
        out[n] = sorted(out[n], key=lambda x: (-abs(x["stance"]) - x["disagreed"], x["date"]))[:6]
        out[n] = sorted(out[n], key=lambda x: x["date"])
    return out


def dissent_timeline():
    votes = ip.load_votes()
    rows = []
    for d, v in sorted(votes.items()):
        h = sum(1 for a in v["against"] if a.get("direction") == "hawk")
        dv = sum(1 for a in v["against"] if a.get("direction") == "dove")
        rows.append({"meeting": d, "hawk": h, "dove": dv, "other": len(v["against"]) - h - dv,
                     "names": [ip.last(a["name"]) for a in v["against"]],
                     "move_steps": ip.rate_move(ip.statement_text(d))})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    forecasts = {}
    for f in sorted((ROOT / "forecasts").glob("*.json")):
        forecasts[f.stem] = json.loads(f.read_text())
    (OUT / "forecasts.json").write_text(json.dumps(forecasts))
    # the holdout runs live in outputs/ (not committed), so on a fresh checkout (GitHub Actions) they are
    # missing; keep the committed file instead of overwriting it with empty results
    hold = holdouts()
    if any(r["engines"] for r in hold) or not (OUT / "holdouts.json").exists():
        (OUT / "holdouts.json").write_text(json.dumps(hold))
    else:
        print("  holdout runs not found here; keeping the committed app/data/holdouts.json")
    mem, meta = members_live()
    (OUT / "members_live.json").write_text(json.dumps({"meta": meta, "members": mem}))
    summ = json.loads((ROOT / "outputs" / "ideal" / f"{LIVE}_summary.json").read_text())
    # mark the meetings near which each member was actually observed (votes, transcripts, speeches),
    # so charts do not draw the random-walk bridge across years when someone was off the Committee
    D = ip.build_data(LIVE, summ["cutoff"])
    seen = {m: set() for m in D["members"]}
    for arr_m, arr_t in ((D["O"]["m"], D["O"]["t"]), (D["S"]["m"], D["S"]["t"])):
        for i, t in zip(arr_m.tolist(), arr_t.tolist()):
            seen[D["members"][i]].add(t)
    keep_paths = {}
    for k, v in summ["members"].items():
        obs = sorted(seen.get(k, ()))
        near = sorted({t + d for t in obs for d in range(-2, 3) if 0 <= t + d < len(summ["meetings"])})
        keep_paths[k] = {**v, "observed": near, "n_obs": len(obs)}
    (OUT / "ideal.json").write_text(json.dumps({**{k: v for k, v in summ.items() if k != "members"}, "members": keep_paths}))
    (OUT / "transcripts.json").write_text(json.dumps(transcript_highlights(list(sim.FULL) + ["hoenig", "fisher", "plosser", "bernanke", "yellen"])))
    (OUT / "dissents.json").write_text(json.dumps(dissent_timeline()))
    ledger = ROOT / "outputs" / "spend_ledger.jsonl"
    spent = sum(json.loads(l)["cost"] for l in ledger.read_text().splitlines() if l.strip()) if ledger.exists() else 0
    (OUT / "status.json").write_text(json.dumps({"exported": __import__("time").strftime("%Y-%m-%d %H:%M"),
                                                 "ledger_spend": round(spent, 2)}))
    for f in sorted(OUT.glob("*.json")):
        print(f"  {f.name:22} {f.stat().st_size / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
