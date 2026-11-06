"""Ask the model, for each voter, for a probability distribution instead of a single vote.

    python src/elicit.py --asof 2026-10-28 --dry-run
    python src/elicit.py --asof 2026-10-28                         # 12 voters x 8 samples
    python src/elicit.py --asof 2026-12-09 --known-on 2026-11-03   # live forecast
    python src/elicit.py --asof 2026-10-28 --mock                  # no API, tests the plumbing

Why this design (v4) instead of the chat-style simulation in simulate.py:
  The chat version asked each agent for one answer and repeated the whole committee 60 times.
  Run-to-run differences then came from sampling noise in the model, not from real uncertainty,
  and agents could contradict themselves (dissenting from the action they had just said they
  preferred). Here each voter's agent is asked directly for
    probs       P(this member's preferred action = each option)
    dissent_if  P(this member formally dissents | the Committee adopts that option)
    evidence    one exact quote from their own record that supports the forecast
  a few times (--samples), and committee_mc.py then simulates the meeting thousands of times
  for free from those numbers.

Guardrails (see guards.py): leakage scan on everything the model reads, market odds blocked,
inputs fingerprinted (results saved under the fingerprint, never mixed), spend ledger with a
hard budget, every reply validated (probabilities must sum to 1, dissent_if must be coherent),
and every evidence quote checked word for word against the member's card.

Output: outputs/elicit/<asof>__<fingerprint>.json   (re-running tops up missing samples only)
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_claims as ec  # noqa: E402
import guards  # noqa: E402
import simulate as sim  # noqa: E402

ROOT = sim.ROOT
ACTIONS = sim.ACTIONS

ELICIT = """Give the forecast as probabilities.

1. probs: the probability that this member's own preferred action at this meeting is each option. The five numbers must sum to 1. Use the evidence: if it is mixed, spread the probability; do not put 1.0 on one option unless the evidence leaves no doubt.
2. dissent_if: for each option, the probability that this member casts a formal dissent if the Committee adopts that option. {prior}A member never dissents from their own preferred action, so options they would find acceptable get values near 0. Formal dissent needs strong, persistent disagreement.
3. evidence: ONE exact quote, copied word for word from the EVIDENCE section above, that best supports the forecast (20 to 45 words).
4. rationale: at most 40 words.

Reply with JSON only and nothing else:
{{"probs":{{"cut_50":0,"cut_25":0,"hold":0,"hike_25":0,"hike_50":0}},"dissent_if":{{"cut_50":0,"cut_25":0,"hold":0,"hike_25":0,"hike_50":0}},"evidence":"...","rationale":"..."}}"""


def build_context(asof, cutoff, pack_path):
    """Same content as simulate.context, but cut at the information cutoff, not the meeting."""
    after = (date.fromisoformat(cutoff) + timedelta(days=1)).isoformat()   # files dated <= cutoff
    st = sim.last_before("statements", after)
    statement = st.read_text(encoding="utf-8") if st else ""
    pc = sim.last_before("pressconf", after)
    chair = " ".join(ec.chair_only(pc.read_text(encoding="utf-8")).split()[:700]) if pc else ""
    pack = Path(pack_path).read_text(encoding="utf-8") if Path(pack_path).exists() else ""
    auto = ROOT / "data" / "packs" / "auto" / f"{Path(pack_path).stem}.md"   # same as {asof}.md for the default pack
    if auto.exists():
        pack = "\n".join(l for l in pack.splitlines() if "__" not in l) + "\n\n" + auto.read_text(encoding="utf-8")
    pack = "\n".join(l for l in pack.splitlines() if "Market-implied probabilities for the meeting" not in l)
    return (f"MEETING DATE: {asof}. Information below is everything known on {cutoff}.\n\n"
            f"=== DATA AND NEWS ===\n{pack}\n\n"
            f"=== LAST FOMC STATEMENT ({st.stem if st else 'n/a'}) ===\n{statement}\n\n"
            f"=== OPENING OF THE CHAIR'S LAST PRESS CONFERENCE ({pc.stem if pc else 'n/a'}) ===\n{chair}\n")


def validate(res, card_norm):
    """Return (clean sample, problem). Problems make the sample invalid, so it is asked again."""
    if not isinstance(res, dict):
        return None, "not a JSON object"
    p, d = res.get("probs"), res.get("dissent_if")
    if not isinstance(p, dict) or not isinstance(d, dict):
        return None, "missing probs or dissent_if"
    try:
        p = {a: float(p.get(a, 0) or 0) for a in ACTIONS}
        d = {a: float(d.get(a, 0) or 0) for a in ACTIONS}
    except (TypeError, ValueError):
        return None, "non-numeric value"
    if any(v < 0 for v in p.values()) or not 0.95 <= sum(p.values()) <= 1.05:
        return None, f"probs sum to {sum(p.values()):.2f}"
    s = sum(p.values())
    p = {a: v / s for a, v in p.items()}
    if any(not 0 <= v <= 1 for v in d.values()):
        return None, "dissent_if outside 0..1"
    # coherence: you cannot dissent from X more often than you prefer something other than X
    clipped = 0
    for a in ACTIONS:
        cap = 1 - p[a]
        if d[a] > cap + 1e-9:
            d[a], clipped = cap, clipped + 1
    ev = res.get("evidence") or ""
    return {"probs": p, "dissent_if": d, "evidence": ev,
            "evidence_ok": ec.verify(ev, card_norm), "rationale": res.get("rationale", ""),
            "clipped": clipped}, None


def mock_sample(card_p, rng):
    b = (card_p["dimensions"]["policy_bias"]["score"] or 0) + rng.gauss(0, 0.4)
    w = [pow(2.718, -((i - 2) - b) ** 2) for i in range(5)]
    s = sum(w)
    p = {a: x / s for a, x in zip(ACTIONS, w)}
    d = {a: min(1 - p[a], 0.4 * abs(i - 2 - b) / 2) for i, a in enumerate(ACTIONS)}
    return {"probs": p, "dissent_if": d, "evidence": "mock", "evidence_ok": False, "rationale": "mock", "clipped": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", required=True, help="meeting decision date")
    ap.add_argument("--known-on", default=None, help="information cutoff (default: the day before the meeting)")
    ap.add_argument("--pack", default=None)
    ap.add_argument("--samples", type=int, default=8, help="independent elicitations per voter")
    ap.add_argument("--model", default=sim.DEFAULT_MODEL)
    ap.add_argument("--budget", type=float, default=4.0, help="hard cap on the TOTAL in the spend ledger, all scripts")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-dissent-prior", action="store_true")
    ap.add_argument("--allow-dates", nargs="*", default=[], help="dates the leak scan should accept")
    ap.add_argument("--with-market", action="store_true", help="ablation only: allow market odds in the pack")
    ap.add_argument("--no-hedge", action="store_true",
                    help="keep the factual coverage line on each card but drop the 'be less certain' instruction")
    ap.add_argument("--label", default="", help="adds _<label> to the output file name, so a side run never mixes with the registered inputs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    sim.HEDGE_NOTE["on"] = not args.no_hedge

    cutoff = args.known_on or (date.fromisoformat(args.asof) - timedelta(days=1)).isoformat()
    card_date = (date.fromisoformat(cutoff) + timedelta(days=1)).isoformat()   # claims dated <= cutoff
    pack = args.pack or str(ROOT / "data" / "packs" / f"{args.asof}.md")
    members = sim.roster(args.asof)
    chair = "warsh" if "warsh" in members else members[0]
    ctx = build_context(args.asof, cutoff, pack)
    cards = {m: sim.short_card(m, card_date) for m in members}
    prior = "" if args.no_dissent_prior else sim.dissent_prior(card_date)

    # ---- guardrails before any money is spent
    allow = [args.asof, (date.fromisoformat(args.asof) - timedelta(days=1)).isoformat()] + args.allow_dates
    leaks = guards.find_leaks(ctx, cutoff, allow) + [f"[{m} card] {l}" for m in members
                                                      for l in guards.find_leaks(cards[m][0], cutoff, allow)]
    market = guards.find_market(ctx)
    print(f"meeting {args.asof}, information cutoff {cutoff}, chair {chair}, {len(members)} voters")
    print(f"pack: {'found' if Path(pack).exists() else 'MISSING'}; auto numbers: "
          f"{'found' if (ROOT / 'data' / 'packs' / 'auto' / (Path(pack).stem + '.md')).exists() else 'missing (run build_pack_numbers.py)'}")
    if leaks:
        print("\nSTOP: text dated after the cutoff would reach the model:")
        print("\n".join("  " + l for l in leaks))
        sys.exit("Fix the pack (or pass --allow-dates for a date that is a scheduled event).")
    if market and not args.with_market:
        print("\nSTOP: market odds would reach the model:")
        print("\n".join("  " + l for l in market))
        sys.exit("Remove these lines; the model has to be blind to the market for the comparison to mean anything.")
    print("leak scan: clean; market blinding: " + ("OFF (ablation)" if args.with_market else "clean"))

    fp = guards.fingerprint(args.model, sim.PERSONA, ELICIT, prior, ctx, *[cards[m][0] for m in members])
    tag = ("_nopriors" if args.no_dissent_prior else "") + ("_nohedge" if args.no_hedge else "") + ("_withmarket" if args.with_market else "") + ("_mock" if args.mock else "") + (f"_{args.label}" if args.label else "")
    out = ROOT / "outputs" / "elicit" / f"{args.asof}{tag}__{fp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    store = json.loads(out.read_text()) if out.exists() else {
        "meta": {"asof": args.asof, "cutoff": cutoff, "chair": chair, "members": members, "model": args.model,
                 "fingerprint": fp, "dissent_prior": not args.no_dissent_prior, "with_market": args.with_market,
                 "pack": str(Path(pack).resolve().relative_to(ROOT)) if Path(pack).exists() else None,
                 "created": time.strftime("%Y-%m-%d %H:%M:%S")},
        "members": {m: [] for m in members}, "rejected": {m: [] for m in members}}
    todo = [(m, i) for m in members for i in range(len(store["members"][m]), args.samples)]

    toks = sum(int(len((ctx + cards[m][0]).split()) * 1.4) + 900 for m, _ in todo)
    est = toks / 1e6 * sim.PRICE_IN + len(todo) * 450 / 1e6 * sim.PRICE_OUT
    ledger = guards.Ledger(ROOT)
    already = ledger.total()
    print(f"fingerprint {fp}; {len(todo)} calls to make; estimated ${est:.2f}; "
          f"ledger so far ${already:.2f}; budget ${args.budget:.2f}")
    if args.dry_run or not todo:
        if not todo:
            print("nothing to do, all samples already exist for these exact inputs:", out.name)
        return
    if not args.mock:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=True)
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("No ANTHROPIC_API_KEY in .env")
        if already + est > args.budget:
            sys.exit(f"STOP: this run would take the ledger past the ${args.budget:.2f} budget. Raise --budget deliberately if you mean it.")

    def job(item):
        m, i = item
        if args.mock:
            return m, mock_sample(cards[m][1], random.Random(hash((m, i)))), None
        sysmsg = sim.PERSONA.format(name=sim.FULL[m], role=sim.ROLES[m], asof=args.asof, card=cards[m][0])
        card_norm = ec.norm(cards[m][0])
        problem = None
        for _ in range(3):
            if already + sim.cost() >= args.budget:
                sim.spent["stop"] = True
                return m, None, "budget reached"
            res = sim.api(sysmsg, ctx + "\n" + ELICIT.format(prior=prior), args.model, max_tokens=1500)
            sample, problem = validate(res, card_norm)
            if sample:
                return m, sample, None
        return m, None, problem

    done = 0
    try:
        with ThreadPoolExecutor(args.workers) as ex:
            for m, sample, problem in ex.map(job, todo):
                if sample:
                    store["members"][m].append(sample)
                    done += 1
                else:
                    store["rejected"][m].append(problem)
                out.write_text(json.dumps(store, indent=1))
    finally:
        ledger.add("elicit", args.asof, sim.spent["in"], sim.spent["out"], sim.cost())

    n = {m: len(v) for m, v in store["members"].items()}
    allsamp = [s for v in store["members"].values() for s in v]
    ev = sum(s["evidence_ok"] for s in allsamp) / max(len(allsamp), 1)
    clip = sum(s["clipped"] > 0 for s in allsamp) / max(len(allsamp), 1)
    print(f"\n{done} new samples. per member: {n}")
    print(f"evidence quotes verified word for word: {ev:.0%}; samples with incoherent dissent_if clipped: {clip:.0%}")
    rej = {m: len(v) for m, v in store["rejected"].items() if v}
    if rej:
        print("rejected after 3 tries:", rej)
    print(f"spent this run ${sim.cost():.3f}; ledger total ${ledger.total():.2f}")
    print("saved", out.relative_to(ROOT))
    print(f"next: python src/committee_mc.py --asof {args.asof}" + (" --mock" if args.mock else ""))


if __name__ == "__main__":
    main()
