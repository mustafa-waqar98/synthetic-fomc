"""Reasoning check on the Chair's reading, tested on the three past meetings before it is allowed anywhere near December.

    python src/chair_check.py --dry-run     # plan and cost, spends nothing
    python src/chair_check.py               # runs it (needs ANTHROPIC_API_KEY in .env)
    python src/chair_check.py --report      # rebuild the table from saved replies

Why: in 5 of 8 post-jobs-report samples the Warsh agent cites "conditions are not restrictive" and then leans to HOLD.
Not restrictive means policy is not yet tight, which is an argument for more tightening. The same words (his Aug 28 speech)
came before the unanimous September hike. This tests a symmetric reading guide that states the Fed logic in both directions:
  not restrictive / not yet tight  -> supports tightening
  restrictive / already tight      -> supports holding
It says nothing about December, the market, or the size of any answer.

The test that matters: run the control (existing replies) and the guide on all four meetings, Warsh only.
  Jul 29 hold, Sep 16 hike, Oct 28 hold, Dec (post-jobs-report pack, outcome unknown).
The guide is only credible if it helps or does no harm on the three known outcomes. If it lifts July and October too,
it is just a hawkish bias and it is rejected. Nothing registered is touched. Output: app/data/chair_check.json
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import committee_mc as mc4   # noqa: E402
import elicit as el          # noqa: E402
import extract_claims as ec  # noqa: E402
import guards                # noqa: E402
import simulate as sim       # noqa: E402

ROOT = sim.ROOT
WHO = "warsh"
GUIDE = ("Reading guide for monetary policy language. When a member says financial conditions or policy are not restrictive, "
         "or not yet tight enough for the inflation problem, that is an argument for further tightening. When a member says conditions "
         "or policy are already restrictive, or already tight enough, that is an argument for holding. Apply this to what the member actually said.\n\n")
GUIDED = el.ELICIT.replace("Give the forecast as probabilities.", GUIDE + "Give the forecast as probabilities.")

# meeting -> (actual outcome, pack, known-on, control elicitation file pattern)
MEETINGS = {
    "2026-07-29": ("hold", "data/packs/2026-07-29.md", None, "2026-07-29_nohedge__*.json"),
    "2026-09-16": ("hike", "data/packs/2026-09-16.md", None, "2026-09-16_nohedge__*.json"),
    "2026-10-28": ("hold", "data/packs/2026-10-28.md", None, "2026-10-28_nohedge__*.json"),
    "2026-12-09": ("unknown", "data/packs/2026-12-09_postnfp.md", "2026-11-06", "2026-12-09_nohedge_postnfp__*.json"),
}


def phike(samples):
    return [s["probs"]["hike_25"] + s["probs"]["hike_50"] for s in samples]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--model", default=sim.DEFAULT_MODEL)
    ap.add_argument("--budget", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    out = ROOT / "outputs" / "chair_check" / f"guided_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    store = json.loads(out.read_text()) if out.exists() else {"samples": {d: [] for d in MEETINGS}, "rejected": {d: [] for d in MEETINGS}}
    todo = [(d, i) for d in MEETINGS for i in range(len(store["samples"].get(d, [])), args.samples)]

    prep = {}
    for d, (_, pack, known, _) in MEETINGS.items():
        cutoff = known or (date.fromisoformat(d) - timedelta(days=1)).isoformat()
        card_date = (date.fromisoformat(cutoff) + timedelta(days=1)).isoformat()
        ctx = el.build_context(d, cutoff, str(ROOT / pack))
        card, _ = sim.short_card(WHO, card_date)
        allow = [d, (date.fromisoformat(d) - timedelta(days=1)).isoformat()]
        bad = guards.find_leaks(ctx, cutoff, allow) + guards.find_leaks(card, cutoff, allow) + guards.find_market(ctx)
        if bad:
            sys.exit(f"STOP: leak or market odds in {d}:\n" + "\n".join(bad))
        prep[d] = (ctx, card, sim.dissent_prior(card_date))

    toks = np.mean([len((c + k).split()) * 1.4 + 900 for c, k, _ in prep.values()])
    est = len(todo) * (toks / 1e6 * sim.PRICE_IN + 450 / 1e6 * sim.PRICE_OUT)
    ledger = guards.Ledger(ROOT)
    already = ledger.total()
    print(f"4 meetings x {args.samples} guided samples for {WHO}; {len(todo)} calls; estimated ${est:.2f}; ledger ${already:.2f}; budget ${args.budget:.2f}")

    if not (args.dry_run or args.report) and todo:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=True)
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("No ANTHROPIC_API_KEY in .env")
        if already + est > args.budget:
            sys.exit(f"STOP: this would take the ledger past ${args.budget:.2f}.")

        def job(item):
            d, i = item
            ctx, card, prior = prep[d]
            sysmsg = sim.PERSONA.format(name=sim.FULL[WHO], role=sim.ROLES[WHO], asof=d, card=card)
            norm = ec.norm(card)
            problem = None
            for _ in range(3):
                if already + sim.cost() >= args.budget:
                    sim.spent["stop"] = True
                    return d, None, "budget reached"
                res = sim.api(sysmsg, ctx + "\n" + GUIDED.format(prior=prior), args.model, max_tokens=1500)
                sample, problem = el.validate(res, norm)
                if sample:
                    return d, sample, None
            return d, None, problem

        try:
            with ThreadPoolExecutor(args.workers) as ex:
                for d, sample, problem in ex.map(job, todo):
                    (store["samples"][d].append(sample) if sample else store["rejected"][d].append(problem))
                    out.write_text(json.dumps(store, indent=1))
        finally:
            ledger.add("chair_check", "multi", sim.spent["in"], sim.spent["out"], sim.cost())
        print(f"spent this run ${sim.cost():.3f}; ledger total ${ledger.total():.2f}")
    elif args.dry_run:
        return

    rows = []
    for d, (actual, _, _, pat) in MEETINGS.items():
        files = sorted((ROOT / "outputs" / "elicit").glob(pat), key=lambda f: f.stat().st_mtime)
        ctrl = phike(json.loads(files[-1].read_text())["members"][WHO]) if files else []
        g = phike(store["samples"].get(d, []))
        if not g or not ctrl:
            continue
        rows.append({"meeting": d, "actual": actual, "control": float(np.mean(ctrl)), "guided": float(np.mean(g)),
                     "n_control": len(ctrl), "n_guided": len(g)})

    # December committee: swap the guided Chair into the post-jobs-report elicitation
    dec = None
    files = sorted((ROOT / "outputs" / "elicit").glob(MEETINGS["2026-12-09"][3]), key=lambda f: f.stat().st_mtime)
    if files and store["samples"].get("2026-12-09"):
        st = json.loads(files[-1].read_text())
        members, S, D = mc4.arrays(st)
        ci = members.index(WHO)
        G = store["samples"]["2026-12-09"]
        S[ci] = np.array([[s["probs"][a] for a in sim.ACTIONS] for s in G])
        D[ci] = np.array([[s["dissent_if"][a] for a in sim.ACTIONS] for s in G])
        dec_, _, _ = mc4.simulate(S, D, ci, 40000, 0.5, np.random.default_rng(7))
        dec = float((dec_ >= 3).mean())
    res = {"rows": rows, "december_committee_p_hike_guided": dec}
    (ROOT / "app" / "data" / "chair_check.json").write_text(json.dumps(res, indent=1))
    print(f"\n{'meeting':<12}{'actual':<9}{'Warsh P(hike) control':>24}{'with guide':>13}")
    for r in rows:
        print(f"{r['meeting']:<12}{r['actual']:<9}{r['control']:>24.0%}{r['guided']:>13.0%}")
    if dec is not None:
        print(f"\nDecember committee P(hike) with the guided Chair: {dec:.0%}  (control 49%)")
    print("\nSaved app/data/chair_check.json. Judge it on the first three rows, not on December.")


if __name__ == "__main__":
    main()
