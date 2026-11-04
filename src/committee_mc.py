"""Simulate the committee thousands of times from the elicited probabilities. No API calls.

    python src/committee_mc.py --asof 2026-10-28
    python src/committee_mc.py --asof 2026-12-09 --register     # writes the pre-registered forecast

One simulated meeting:
  1. Common shock. Draw z ~ N(0,1) and tilt every member's distribution the same way
     (p(a) times exp(beta * z * steps(a)), steps = -2..+2 from cut_50 to hike_50). This is how
     members move together when the data surprise; without it, twelve independent draws make
     the committee look far more certain than it is. beta = 0.5 is fixed in advance, and the
     results are also reported for beta = 0 and 1 so nobody has to trust that choice.
  2. Each member draws a preferred action from their (tilted) distribution.
  3. Each member draws whether they would dissent from each possible action, using
     P(dissent | adopt X, member did not prefer X) = dissent_if[X] / (1 - probs[X]).
     A member never dissents from the action they drew as their preference.
  4. Agenda setting. The Chair proposes his own preferred action if a majority would vote for it.
     If not, he moves one step at a time toward the committee median until a majority would.
  5. The decision is that proposal; the dissenters are the members who would not vote for it.

Uncertainty: the elicitation samples for each member are resampled with replacement (bootstrap)
and the whole simulation is rerun, giving a 90% interval for every probability.

Output: outputs/mc_<asof><tag>.json   (+ forecasts/<asof>.json with --register)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulate as sim  # noqa: E402

ROOT = sim.ROOT
ACTIONS = sim.ACTIONS
STEPS = np.array([-2, -1, 0, 1, 2])
BETA_MAIN = 0.5
BETAS = [0.0, 0.5, 1.0]


def load(asof, tag):
    def order(f):   # newest information cutoff first, then creation time (file times are useless after a git checkout)
        m = json.loads(f.read_text())["meta"]
        return (m.get("cutoff", ""), m.get("created", ""))
    files = sorted((ROOT / "outputs" / "elicit").glob(f"{asof}{tag}__*.json"), key=order)
    if not files:
        sys.exit(f"No elicitation found for {asof}{tag}. Run: python src/elicit.py --asof {asof}")
    if len(files) > 1:
        print(f"note: {len(files)} elicitation files with different input fingerprints; using the latest cutoff, {files[-1].name}")
    return json.loads(files[-1].read_text()), files[-1].name


def arrays(store):
    members = store["meta"]["members"]
    S = [np.array([[s["probs"][a] for a in ACTIONS] for s in store["members"][m]]) for m in members]
    D = [np.array([[s["dissent_if"][a] for a in ACTIONS] for s in store["members"][m]]) for m in members]
    return members, S, D


def simulate(S, D, chair, n, beta, rng):
    M = len(S)
    P = np.empty((n, M, 5))
    DC = np.empty((n, M, 5))
    for m in range(M):
        k = rng.integers(0, len(S[m]), n)
        P[:, m] = S[m][k]
        DC[:, m] = np.minimum(1.0, D[m][k] / np.maximum(1 - S[m][k], 1e-6))
    if beta:
        z = rng.standard_normal(n)
        P = P * np.exp(beta * z[:, None, None] * STEPS[None, None, :])
        P /= P.sum(-1, keepdims=True)
    pref = np.minimum((rng.random((n, M, 1)) > P.cumsum(-1)).sum(-1), 4)
    u = rng.random((n, M))
    support = (pref[..., None] == np.arange(5)) | (u[..., None] >= DC)
    support[:, chair, :] = True
    nsup = support.sum(1)
    maj = M // 2 + 1
    c = pref[:, chair]
    srt = np.sort(pref, 1)
    lo, hi = srt[:, (M - 1) // 2], srt[:, M // 2]
    target = np.clip(c, lo, hi)
    step = np.sign(target - c)
    dec = np.full(n, -1)
    rows = np.arange(n)
    for k in range(5):
        cand = c + step * np.minimum(k, np.abs(target - c))
        ok = (dec < 0) & ((nsup[rows, cand] >= maj) | (cand == target))
        dec[ok] = cand[ok]
    dissent = ~support[rows[:, None], np.arange(M)[None, :], dec[:, None]]
    dissent[:, chair] = False
    return dec, dissent, pref


def summarize(dec, dissent, members):
    n = len(dec)
    return {"decision_probs": {a: float((dec == i).mean()) for i, a in enumerate(ACTIONS)},
            "p_hike": float((dec >= 3).mean()), "p_cut": float((dec <= 1).mean()),
            "dissent_rate": {m: float(dissent[:, j].mean()) for j, m in enumerate(members)},
            "expected_dissents": float(dissent.sum(1).mean()),
            "dissent_count_dist": {str(k): float((dissent.sum(1) == k).mean()) for k in range(len(members) + 1)
                                   if (dissent.sum(1) == k).any()},
            "draws": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", required=True)
    ap.add_argument("--tag", default="", help="e.g. _nopriors or _withmarket, matching the elicitation")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--register", action="store_true", help="save as a pre-registered forecast in forecasts/")
    args = ap.parse_args()
    tag = args.tag + ("_mock" if args.mock else "")

    store, fname = load(args.asof, tag)
    members, S, D = arrays(store)
    if any(len(s) == 0 for s in S):
        sys.exit("Some members have no valid samples: " + str([m for m, s in zip(members, S) if len(s) == 0]))
    chair = members.index(store["meta"]["chair"])
    rng = np.random.default_rng(args.seed)

    main_res = summarize(*simulate(S, D, chair, args.draws, BETA_MAIN, rng)[:2], members)
    sens = {}
    for b in BETAS:
        r = summarize(*simulate(S, D, chair, args.draws, b, rng)[:2], members)
        sens[str(b)] = {"decision_probs": r["decision_probs"], "p_hike": r["p_hike"], "expected_dissents": r["expected_dissents"]}

    boots = []
    for _ in range(args.boot):
        Sb, Db = [], []
        for s, d in zip(S, D):
            k = rng.integers(0, len(s), len(s))
            Sb.append(s[k])
            Db.append(d[k])
        dec, dis, _ = simulate(Sb, Db, chair, 3000, BETA_MAIN, rng)
        boots.append([(dec == i).mean() for i in range(5)] + [(dec >= 3).mean(), dis.sum(1).mean()])
    boots = np.array(boots)
    q = lambda col: [float(np.percentile(boots[:, col], 5)), float(np.percentile(boots[:, col], 95))]  # noqa: E731
    main_res["decision_ci90"] = {a: q(i) for i, a in enumerate(ACTIONS)}
    main_res["p_hike_ci90"] = q(5)
    main_res["expected_dissents_ci90"] = q(6)

    members_info = {}
    for m, s, d in zip(members, S, D):
        smp = store["members"][m]
        best = next((x for x in smp if x["evidence_ok"]), smp[0])
        members_info[m] = {"pref_probs": dict(zip(ACTIONS, s.mean(0).round(3).tolist())),
                           "dissent_if": dict(zip(ACTIONS, d.mean(0).round(3).tolist())),
                           "samples": len(smp), "evidence": best["evidence"], "evidence_verified": best["evidence_ok"],
                           "rationale": best["rationale"]}
    allsamp = [x for v in store["members"].values() for x in v]
    out = {"meta": {**store["meta"], "elicitation_file": fname, "beta_main": BETA_MAIN, "seed": args.seed,
                    "evidence_verified_rate": sum(x["evidence_ok"] for x in allsamp) / len(allsamp),
                    "computed": time.strftime("%Y-%m-%d %H:%M:%S")},
           "result": main_res, "sensitivity_beta": sens, "members": members_info}
    path = ROOT / "outputs" / f"mc_{args.asof}{tag}.json"
    path.write_text(json.dumps(out, indent=1))

    r = main_res
    print(f"{args.asof}: {len(members)} voters, {sum(len(s) for s in S)} elicitation samples, {args.draws:,} simulated meetings\n")
    print("decision probability (90% interval from resampling the elicitations):")
    for a in ACTIONS:
        if r["decision_probs"][a] > 0.005 or r["decision_ci90"][a][1] > 0.02:
            lo, hi = r["decision_ci90"][a]
            print(f"  {a:8} {r['decision_probs'][a]:6.1%}   [{lo:.0%}, {hi:.0%}]")
    print(f"expected dissents {r['expected_dissents']:.1f}  [{r['expected_dissents_ci90'][0]:.1f}, {r['expected_dissents_ci90'][1]:.1f}]")
    print("most likely dissenters:", ", ".join(f"{m} {v:.0%}" for m, v in sorted(r["dissent_rate"].items(), key=lambda x: -x[1])[:5]))
    print("\nsensitivity to the common-shock strength beta:")
    for b, x in sens.items():
        print(f"  beta {b}: P(hike) {x['p_hike']:.0%}, expected dissents {x['expected_dissents']:.1f}")
    print("\nsaved", path.relative_to(ROOT))

    if args.register:
        reg = ROOT / "forecasts" / f"{args.asof}.json"
        reg.parent.mkdir(exist_ok=True)
        if reg.exists():
            sys.exit(f"{reg.relative_to(ROOT)} already exists. A registered forecast is never overwritten; "
                     f"delete it by hand only if you are sure, and say so in the write-up.")
        body = json.dumps(out, indent=1, sort_keys=True)
        reg.write_text(body)
        print(f"\nREGISTERED {reg.relative_to(ROOT)}  sha256 {hashlib.sha256(body.encode()).hexdigest()[:16]}")
        print("Commit and push it now; the commit time is the timestamp.")


if __name__ == "__main__":
    main()
