"""Prompt wording stress test for the Chair. Uses the same evidence as the Nov 4 forecast, changes only the wording.

    python src/prompt_variants.py --dry-run      # shows the plan and the estimated cost, spends nothing
    python src/prompt_variants.py                # runs it (needs ANTHROPIC_API_KEY in .env)
    python src/prompt_variants.py --report       # just rebuilds the report from saved replies

Why the Chair: the committee forecast is mostly the Chair's reading (see stress_tests.py). So the useful question is
how much Warsh's number moves when the question is asked in a different way. Each variant asks only for Warsh,
N samples. The other eleven voters are taken from the Nov 4 elicitation file, so the committee number changes only
through Warsh. Nothing here is registered and no registered file is touched.

Output: outputs/prompt_variants/<asof>.json and app/data/prompt_variants.json (for the dashboard).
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
ASOF = "2026-12-09"
BASE_FILE = "2026-12-09_nohedge__3e0322cd23.json"
WHO = "warsh"
STEPS = np.array([-2, -1, 0, 1, 2])

BASE = el.ELICIT
NO_NUDGE = BASE.replace(" Use the evidence: if it is mixed, spread the probability; do not put 1.0 on one option unless the evidence leaves no doubt.", "")
VOTE_FRAME = BASE.replace("the probability that this member's own preferred action at this meeting is each option",
                          "the probability that this member votes for each option at this meeting")
RECENCY = BASE.replace("Give the forecast as probabilities.",
                       "Give the forecast as probabilities. Weigh this member's most recent statements and the current data more heavily than older speeches.")
STEELMAN = BASE.replace("Give the forecast as probabilities.",
                        "Give the forecast as probabilities. Before answering, think through the strongest case for the option you consider least likely, then decide.")
EVIDENCE_FIRST = BASE.replace(
    '{{"probs":{{"cut_50":0,"cut_25":0,"hold":0,"hike_25":0,"hike_50":0}},"dissent_if":{{"cut_50":0,"cut_25":0,"hold":0,"hike_25":0,"hike_50":0}},"evidence":"...","rationale":"..."}}',
    '{{"evidence":"...","rationale":"...","probs":{{"cut_50":0,"cut_25":0,"hold":0,"hike_25":0,"hike_50":0}},"dissent_if":{{"cut_50":0,"cut_25":0,"hold":0,"hike_25":0,"hike_50":0}}}}')
PLAIN_SYSTEM = ("You are an analyst. Estimate what {name} ({role}) will prefer at the {asof} FOMC meeting, using only the evidence below. "
                "Treat it as everything known on the meeting date.\n"
                "Policy options: cut_50, cut_25, hold, hike_25, hike_50.\n\nEVIDENCE ON {name}:\n{card}\n")

VARIANTS = [
    ("control", "Same wording as the registered forecast", BASE, sim.PERSONA),
    ("vote_frame", "Ask for the vote, not the preferred action", VOTE_FRAME, sim.PERSONA),
    ("no_spread_nudge", "Drop the line telling the model to spread probability", NO_NUDGE, sim.PERSONA),
    ("evidence_first", "Ask for the quote and rationale before the numbers", EVIDENCE_FIRST, sim.PERSONA),
    ("recency", "Tell the model to weigh recent statements more", RECENCY, sim.PERSONA),
    ("steelman", "Ask for the case against the likeliest option first", STEELMAN, sim.PERSONA),
    ("plain_system", "Shorter, neutral system prompt", BASE, PLAIN_SYSTEM),
]


def pick(vs, tag):
    return next(v for v in vs if v[0] == tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--model", default=sim.DEFAULT_MODEL)
    ap.add_argument("--budget", type=float, default=4.0, help="hard cap on the TOTAL in the spend ledger")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    base = json.loads((ROOT / "outputs" / "elicit" / BASE_FILE).read_text())
    meta = base["meta"]
    cutoff = meta["cutoff"]
    card_date = (date.fromisoformat(cutoff) + timedelta(days=1)).isoformat()
    pack = str(ROOT / meta["pack"])
    ctx = el.build_context(ASOF, cutoff, pack)
    card_text, _ = sim.short_card(WHO, card_date)
    prior = sim.dissent_prior(card_date)
    card_norm = ec.norm(card_text)

    allow = [ASOF, (date.fromisoformat(ASOF) - timedelta(days=1)).isoformat()]
    bad = guards.find_leaks(ctx, cutoff, allow) + guards.find_leaks(card_text, cutoff, allow)
    if bad or guards.find_market(ctx):
        sys.exit("STOP: leak or market odds in the inputs:\n" + "\n".join(bad + guards.find_market(ctx)))

    out = ROOT / "outputs" / "prompt_variants" / f"{ASOF}_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    store = json.loads(out.read_text()) if out.exists() else {"meta": {"asof": ASOF, "cutoff": cutoff, "who": WHO, "model": args.model},
                                                               "variants": {v[0]: [] for v in VARIANTS}, "rejected": {v[0]: [] for v in VARIANTS}}
    todo = [(v[0], i) for v in VARIANTS for i in range(len(store["variants"].get(v[0], [])), args.samples)]
    toks = int(len((ctx + card_text).split()) * 1.4) + 900
    est = len(todo) * (toks / 1e6 * sim.PRICE_IN + 450 / 1e6 * sim.PRICE_OUT)
    ledger = guards.Ledger(ROOT)
    already = ledger.total()
    print(f"{len(VARIANTS)} variants x {args.samples} samples for {WHO}; {len(todo)} calls to make; "
          f"estimated ${est:.2f}; ledger so far ${already:.2f}; budget ${args.budget:.2f}; model {args.model}")

    if not (args.dry_run or args.report) and todo:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=True)
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("No ANTHROPIC_API_KEY in .env")
        if already + est > args.budget:
            sys.exit(f"STOP: this would take the ledger past ${args.budget:.2f}. Raise --budget on purpose if you mean it.")

        def job(item):
            tag, i = item
            _, _, elicit_text, persona = pick(VARIANTS, tag)
            sysmsg = persona.format(name=sim.FULL[WHO], role=sim.ROLES[WHO], asof=ASOF, card=card_text)
            problem = None
            for _ in range(3):
                if already + sim.cost() >= args.budget:
                    sim.spent["stop"] = True
                    return tag, None, "budget reached"
                res = sim.api(sysmsg, ctx + "\n" + elicit_text.format(prior=prior), args.model, max_tokens=1500)
                sample, problem = el.validate(res, card_norm)
                if sample:
                    return tag, sample, None
            return tag, None, problem

        try:
            with ThreadPoolExecutor(args.workers) as ex:
                for tag, sample, problem in ex.map(job, todo):
                    (store["variants"][tag].append(sample) if sample else store["rejected"][tag].append(problem))
                    out.write_text(json.dumps(store, indent=1))
        finally:
            ledger.add("prompt_variants", ASOF, sim.spent["in"], sim.spent["out"], sim.cost())
        print(f"spent this run ${sim.cost():.3f}; ledger total ${ledger.total():.2f}")
    elif args.dry_run:
        return

    # ---- report: swap the Chair's samples into the Nov 4 committee and simulate
    members, S0, D0 = mc4.arrays(base)
    ci = members.index(WHO)
    rows = []
    for tag, desc, _, _ in VARIANTS:
        samples = store["variants"].get(tag, [])
        if len(samples) < 3:
            rows.append({"variant": tag, "what": desc, "n": len(samples), "failed": len(store["rejected"].get(tag, []))})
            continue
        P = np.array([[s["probs"][a] for a in sim.ACTIONS] for s in samples])
        Dd = np.array([[s["dissent_if"][a] for a in sim.ACTIONS] for s in samples])
        S, D = list(S0), list(D0)
        S[ci], D[ci] = P, Dd
        dec, dis, _ = mc4.simulate(S, D, ci, 40000, 0.5, np.random.default_rng(7))
        pm = P.mean(0)
        sd = P[:, 3:].sum(1)
        rows.append({"variant": tag, "what": desc, "n": len(samples), "failed": len(store["rejected"].get(tag, [])),
                     "warsh_hike": float(pm[3] + pm[4]), "warsh_hike_sd": float(sd.std()),
                     "warsh_hold": float(pm[2]), "committee_p_hike": float((dec >= 3).mean())})
    ctrl = next((r for r in rows if r["variant"] == "control" and "warsh_hike" in r), None)
    good = [r for r in rows if "warsh_hike" in r]
    summary = {"asof": ASOF, "model": args.model, "samples": args.samples, "rows": rows,
               "range_warsh": [min(r["warsh_hike"] for r in good), max(r["warsh_hike"] for r in good)] if good else None,
               "range_committee": [min(r["committee_p_hike"] for r in good), max(r["committee_p_hike"] for r in good)] if good else None,
               "control": ctrl}
    (ROOT / "app" / "data" / "prompt_variants.json").write_text(json.dumps(summary, indent=1))
    print(f"\n{'variant':<17}{'n':>3}{'fail':>5}{'Warsh P(hike)':>15}{'sd':>7}{'committee P(hike)':>19}")
    for r in rows:
        if "warsh_hike" in r:
            print(f"{r['variant']:<17}{r['n']:>3}{r['failed']:>5}{r['warsh_hike']:>15.0%}{r['warsh_hike_sd']:>7.2f}{r['committee_p_hike']:>19.0%}")
        else:
            print(f"{r['variant']:<17}{r['n']:>3}{r['failed']:>5}   too few valid replies")
    if good:
        print(f"\nWarsh P(hike) ranges {summary['range_warsh'][0]:.0%} to {summary['range_warsh'][1]:.0%}; "
              f"committee P(hike) {summary['range_committee'][0]:.0%} to {summary['range_committee'][1]:.0%}; market 79.5%")
    print("saved app/data/prompt_variants.json (not shown on the dashboard until I wire it in)")


if __name__ == "__main__":
    main()
