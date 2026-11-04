"""Score what each member argued for inside the meeting room, from the FOMC transcripts (2006-2020).

    python src/score_transcripts.py --dry-run          # counts and cost, no API calls
    python src/score_transcripts.py                    # voters + current members
    python src/score_transcripts.py --all              # every participant who spoke (about 40% more)

For every member at every meeting, the model reads that member's policy-round remarks (their
last long turns) and the statement the Committee adopted, and returns
    stance       -2 wanted much more accommodation than adopted ... 0 supported it ... +2 wanted much tighter
    disagreed    did they voice disagreement or serious reservations about the adopted action
    quote        an exact sentence of theirs that shows it (checked word for word, as with the speeches)
This is the piece no speech can give: members who disagreed in the room and still voted yes.

Also labels the direction (hawk / dove) of every historical dissent from the statement and
minutes text (the regex labels from ingest_history.py are only a first guess).

Output: profiles/transcript_stances/<date>.json  and  corpus/history/votes_long.json (directions)
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_claims as ec  # noqa: E402
import guards  # noqa: E402
import simulate as sim  # noqa: E402

ROOT = sim.ROOT
TRANS = ROOT / "corpus" / "transcripts"
HIST = ROOT / "corpus" / "history"
OUT = ROOT / "profiles" / "transcript_stances"
CURRENT = set(sim.FULL)
# people who spoke at meetings as staff before they became policymakers
STAFF_UNTIL = {"logan": "2022-08-01", "williams": "2011-03-01", "paulson": "2025-04-01", "hammack": "2024-08-01"}
MAX_WORDS = 2500

SYSTEM = """You read one FOMC participant's remarks from a confidential meeting transcript (now public) and record their policy position. Be literal: score what they argued, not what you know about them from elsewhere.

Return JSON only:
{"stance": <integer -2..2>, "disagreed": <true/false>, "quote": "<one exact sentence of theirs, copied word for word, max 45 words>", "note": "<max 20 words>"}

stance is relative to the policy action the Committee ADOPTED at this meeting (shown below):
 -2 argued for clearly more accommodation (larger cut, more purchases, stronger easing guidance)
 -1 leaned toward more accommodation, or supported it with dovish reservations
  0 supported the adopted action
 +1 leaned toward less accommodation, or supported it with hawkish reservations
 +2 argued for clearly tighter policy (hike, fewer purchases, removing accommodation)
disagreed is true only if they said they could not support the action, or expressed serious reservations about it. If the remarks contain nothing about policy, use stance 0, disagreed false, and say so in the note."""

DIR_SYSTEM = """Classify an FOMC dissent. Reply JSON only: {"direction": "hawk" or "dove" or "other"}.
hawk = wanted tighter policy than adopted (higher rate, fewer purchases, less accommodation). dove = wanted easier policy. other = neither (e.g. objected to a communication or procedure only)."""


def member_text(turns):
    long = [t for t in turns if len(t.split()) >= 60]
    take, n = [], 0
    for t in reversed(long):
        take.insert(0, t)
        n += len(t.split())
        if n >= MAX_WORDS:
            break
    return " ".join(" ".join(take).split()[-MAX_WORDS:])


def participants(date, votes):
    """Policymakers who could speak at this meeting: anyone who voted within 4 years either side."""
    from datetime import date as D
    y = int(date[:4])
    names = set()
    for d, v in votes.items():
        if abs(int(d[:4]) - y) <= 4:
            names |= {n.split()[-1].lower() for n in v["for"]} | {a["name"].split()[-1].lower() for a in v["against"]}
    return {n for n in names if not (n in STAFF_UNTIL and date < STAFF_UNTIL[n])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="score every participant, not just voters and current members")
    ap.add_argument("--model", default=sim.DEFAULT_MODEL)
    ap.add_argument("--budget", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    votes = json.loads((HIST / "votes_long.json").read_text())
    jobs = []
    for f in sorted(TRANS.glob("*.json")):
        tr = json.loads(f.read_text())
        d = tr["date"]
        out = OUT / f"{d}.json"
        done = json.loads(out.read_text()) if out.exists() else {}
        voters = set()
        if d in votes:
            voters = {n.split()[-1].lower() for n in votes[d]["for"]} | {a["name"].split()[-1].lower() for a in votes[d]["against"]}
        keep = participants(d, votes) if args.all else (voters | CURRENT) & participants(d, votes)
        stmt = HIST / "statements" / f"{d}.txt"
        statement = " ".join(stmt.read_text(encoding="utf-8").split()[:900]) if stmt.exists() else "(statement not available)"
        for who, turns in tr["turns"].items():
            if who in keep and who not in done:
                text = member_text(turns)
                if len(text.split()) >= 150:
                    jobs.append((d, who, text, statement, who in voters))

    # the regex labels in ingest_history.py are unreliable (e.g. "maintain" vs "lower"), so every
    # dissent is labelled by the model from the statement and minutes text
    unclear = [(d, i) for d, v in votes.items() for i, x in enumerate(v["against"]) if x.get("direction_source") != "model"]
    words = sum(len(j[2].split()) + len(j[3].split()) for j in jobs)
    est = (words * 1.4 + len(jobs) * 500) / 1e6 * sim.PRICE_IN + len(jobs) * 150 / 1e6 * sim.PRICE_OUT
    ledger = guards.Ledger(ROOT)
    print(f"{len(list(TRANS.glob('*.json')))} transcripts; {len(jobs)} member-meetings to score "
          f"({len({j[1] for j in jobs})} people); {len(unclear)} dissents to classify")
    print(f"estimated ${est:.2f}; ledger so far ${ledger.total():.2f}; budget ${args.budget:.2f}")
    if args.dry_run:
        by = {}
        for j in jobs:
            by[j[1]] = by.get(j[1], 0) + 1
        print("member-meetings per person:", dict(sorted(by.items(), key=lambda x: -x[1])))
        return
    if not args.mock:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=True)
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("No ANTHROPIC_API_KEY in .env")
        if ledger.total() + est > args.budget:
            sys.exit("STOP: would pass the budget.")
    start = ledger.total()

    def job(j):
        d, who, text, statement, voter = j
        if args.mock:
            return j, {"stance": 0, "disagreed": False, "quote": text.split(".")[0], "note": "mock"}
        if start + sim.cost() >= args.budget:
            sim.spent["stop"] = True
            return j, None
        user = (f"Meeting date: {d}. Speaker: {who.title()} ({'voting member' if voter else 'non-voting participant'}).\n\n"
                f"POLICY ACTION ADOPTED (the statement):\n{statement}\n\nTHE SPEAKER'S REMARKS:\n{text}")
        return j, sim.api(SYSTEM, user, args.model, max_tokens=600)

    results, bad = {}, 0
    try:
        with ThreadPoolExecutor(args.workers) as ex:
            for (d, who, text, _, voter), res in ex.map(job, jobs):
                if not isinstance(res, dict) or not isinstance(res.get("stance"), int) or not -2 <= res["stance"] <= 2:
                    bad += 1
                    continue
                q = res.get("quote", "")
                rec = {"stance": res["stance"], "disagreed": bool(res.get("disagreed")), "quote": q,
                       "quote_ok": ec.verify(q, ec.norm(text)), "note": res.get("note", ""), "voter": voter,
                       "words": len(text.split())}
                results.setdefault(d, {})[who] = rec
        for d, recs in results.items():
            out = OUT / f"{d}.json"
            old = json.loads(out.read_text()) if out.exists() else {}
            old.update(recs)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(old, indent=1))

        # classify unclear dissent directions
        for d, i in unclear:
            x = votes[d]["against"][i]
            if args.mock:
                continue
            res = sim.api(DIR_SYSTEM, f"Meeting {d}. Dissenter {x['name']}. Statement: {x['preferred']}. Minutes: {x.get('explanation', '')}",
                          args.model, max_tokens=100)
            if isinstance(res, dict) and res.get("direction") in ("hawk", "dove", "other"):
                x["direction"] = res["direction"]
                x["direction_source"] = "model"
        (HIST / "votes_long.json").write_text(json.dumps(votes, indent=1))
    finally:
        ledger.add("score_transcripts", "2006-2020", sim.spent["in"], sim.spent["out"], sim.cost())

    recs = [r for f in OUT.glob("*.json") for r in json.loads(f.read_text()).values()]
    print(f"\nscored {sum(len(v) for v in results.values())} new member-meetings ({bad} unusable replies)")
    if recs:
        print(f"total {len(recs)}; quotes verified {sum(r['quote_ok'] for r in recs) / len(recs):.0%}; "
              f"voiced disagreement in {sum(r['disagreed'] for r in recs) / len(recs):.0%}")
    print(f"spent ${sim.cost():.3f}; ledger ${ledger.total():.2f}")


if __name__ == "__main__":
    main()
