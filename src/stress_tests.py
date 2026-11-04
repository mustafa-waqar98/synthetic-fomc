"""Stress tests for the December forecast. No API calls, nothing is registered or overwritten.

    python src/stress_tests.py

Writes app/data/stress.json (shown on the dashboard) and prints a short report. Tests:
  1  Run to run: the same prompts on three elicitation files (Nov 3 registered, two Nov 4 refreshes) through the v4 committee simulation.
  2  Common shock: how much the committee-wide shock (beta) changes P(hike).
  3  Fusion weight: v5 with the weight on the AI reading swept from 0 to 1.
  4  What it would take: the uniform shift in every voter's reading needed to reach the market's 79.5%.
  5  The Chair: P(hike) if Warsh's own preference is forced to hike, or to hold.
  6  Pivotal voters: P(hike) if one voter is forced to prefer a hike.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import committee_mc as mc4   # noqa: E402
import committee_v5 as v5    # noqa: E402

ROOT = mc4.ROOT
ASOF = "2026-12-09"
MARKET = 0.795
N = 40000
STEPS = np.array([-2, -1, 0, 1, 2])


def stats(dec, dis):
    return {"p_hike": float((dec >= 3).mean()), "e_hikes": float((STEPS[dec]).mean()), "e_dissents": float(dis.sum(1).mean())}


def v4(S, D, chair, beta=0.5, seed=7):
    dec, dis, _ = mc4.simulate(S, D, chair, N, beta, np.random.default_rng(seed))
    return stats(dec, dis)


def load_file(name):
    return json.loads((ROOT / "outputs" / "elicit" / name).read_text())


def fused(H, store, members, chair, w_llm, seed=11, per=60):
    """Same as committee_v5.run for the fused source, but with the weight on the AI reading set by hand (scalar or per member)."""
    rng = np.random.default_rng(seed)
    z0, tau, nu = v5.history_draws(H, members, per, rng)
    Sd = z0.shape[0]
    g = np.broadcast_to(H["gamma"][:, None], (Sd, per))
    want_h = z0 / g[..., None]
    want_l, _, _ = v5.llm_draws(store, members, (Sd, per), rng)
    w = np.full(len(members), w_llm) if np.isscalar(w_llm) else np.asarray(w_llm)
    want = (1 - w) * want_h + w * want_l
    conv = g[..., None] * want + rng.standard_normal(want.shape)
    tau_b = np.broadcast_to(tau[:, None, :], want.shape)
    dec, dis, _ = v5.vote(want.reshape(-1, len(members)), conv.reshape(-1, len(members)), g.reshape(-1),
                          tau_b.reshape(-1, len(members)), nu.reshape(-1), chair)
    return stats(dec, dis)


def tilt(S, t):
    out = []
    for s in S:
        x = s * np.exp(t * STEPS)[None, :]
        out.append(x / x.sum(1, keepdims=True))
    return out


def main():
    res = {"asof": ASOF, "market_p_hike": MARKET}
    files = sorted((ROOT / "outputs" / "elicit").glob(f"{ASOF}_nohedge__*.json"), key=lambda f: json.loads(f.read_text())["meta"]["created"])
    store0 = json.loads(files[0].read_text())
    members, S0, D0 = mc4.arrays(store0)
    chair = members.index(store0["meta"]["chair"])

    # 1 run to run
    runs = []
    for f in files:
        st = json.loads(f.read_text())
        m, S, D = mc4.arrays(st)
        if any(len(x) == 0 for x in S):      # every reply was rejected by the validator: a failed run, not a forecast
            n_rej = sum(len(v) for v in st.get("rejected", {}).values())
            runs.append({"file": f.name, "created": st["meta"]["created"], "cutoff": st["meta"]["cutoff"], "failed": True, "replies_rejected": n_rej})
            continue
        r = v4(S, D, m.index(st["meta"]["chair"]))
        runs.append({"file": f.name, "created": st["meta"]["created"], "cutoff": st["meta"]["cutoff"], "samples_per_voter": len(S[0]), **r})
    res["run_to_run"] = runs

    # 2 common shock
    res["beta"] = {str(b): v4(S0, D0, chair, beta=b) for b in (0.0, 0.5, 1.0)}

    # 3 fusion weight
    H = v5.load_history(ASOF)
    store_reg = store0
    sweep = {}
    for w in (0.0, 0.25, 0.5, 0.75, 0.93, 1.0):
        sweep[str(w)] = fused(H, store_reg, members, chair, w)
    res["fusion_weight"] = sweep

    # 4 what it would take
    base_move = float(np.mean([(s.mean(0) * STEPS).sum() for s in S0]))
    grid = np.linspace(0, 3, 31)
    curve = []
    for t in grid:
        r = v4(tilt(S0, t), D0, chair)
        move = float(np.mean([(s.mean(0) * STEPS).sum() for s in tilt(S0, t)]))
        curve.append({"t": float(t), "avg_voter_move_steps": move, **r})
    hit = next((c for c in curve if c["p_hike"] >= MARKET), None)
    res["what_it_takes"] = {"base_avg_voter_move_steps": base_move, "reaches_market_at": hit, "curve": curve[::3]}

    # 5 the chair
    ch = {}
    for label, vec in (("hike", [0, 0, 0, 1, 0]), ("hold", [0, 0, 1, 0, 0])):
        S = list(S0)
        S[chair] = np.tile(np.array(vec, float), (len(S0[chair]), 1))
        D = list(D0)
        D[chair] = np.zeros_like(D0[chair])
        ch[label] = v4(S, D, chair)
    res["chair"] = {"chair": members[chair], "forced": ch, "own_reading_p_hike": float(S0[chair].mean(0)[3:].sum()),
                    "chair_sample_range": [float(S0[chair][:, 3:].sum(1).min()), float(S0[chair][:, 3:].sum(1).max())],
                    "others_mean_p_hike": float(np.mean([S0[j].mean(0)[3:].sum() for j in range(len(members)) if j != chair]))}

    # 6 pivotal voters
    base = v4(S0, D0, chair)
    piv = {}
    for j, m in enumerate(members):
        if j == chair:
            continue
        S = list(S0)
        S[j] = np.tile(np.array([0, 0, 0, 1, 0], float), (len(S0[j]), 1))
        D = list(D0)
        D[j] = np.zeros_like(D0[j])
        piv[m] = v4(S, D, chair)["p_hike"] - base["p_hike"]
    res["pivotal"] = {"base_p_hike": base["p_hike"], "delta_if_voter_forced_to_hike": dict(sorted(piv.items(), key=lambda x: -x[1]))}

    (ROOT / "app" / "data" / "stress.json").write_text(json.dumps(res, indent=1))
    print("1 run to run (v4):")
    for r in runs:
        if r.get("failed"):
            print(f"   {r['created']}  FAILED: all {r['replies_rejected']} replies rejected by the validator, no forecast")
            continue
        print(f"   {r['created']}  cutoff {r['cutoff']}  P(hike) {r['p_hike']:.0%}  E[hikes] {r['e_hikes']:+.2f}  dissents {r['e_dissents']:.1f}")
    print("2 common shock beta:", {b: f"{v['p_hike']:.0%}" for b, v in res["beta"].items()})
    print("3 weight on AI reading (v5):", {w: f"{v['p_hike']:.0%}" for w, v in sweep.items()})
    if hit:
        print(f"4 to reach the market's {MARKET:.1%}: every voter shifted from {base_move:+.2f} to {hit['avg_voter_move_steps']:+.2f} steps (tilt {hit['t']:.1f})")
    else:
        print("4 market not reached within the tilt grid")
    print("5 chair forced:", {k: f"{v['p_hike']:.0%}" for k, v in ch.items()}, "| his own reading P(hike):", f"{res['chair']['own_reading_p_hike']:.0%}")
    print("6 pivotal voters (change in P(hike) if forced to hike):", {m: f"{d:+.0%}" for m, d in list(res['pivotal']['delta_if_voter_forced_to_hike'].items())[:6]})


if __name__ == "__main__":
    main()
