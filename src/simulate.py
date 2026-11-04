"""Simulate one FOMC meeting many times with one LLM agent per voter.

    python src/simulate.py --asof 2026-10-28 --runs 100 --dry-run
    python src/simulate.py --asof 2026-10-28 --runs 100 --max-cost 1.0
    python src/simulate.py --asof 2026-12-09 --runs 200 --pack data/packs/2026-12-09.md
    python src/simulate.py --asof 2026-10-28 --runs 20 --mock       # no API, tests the plumbing

How a run works (24 model calls):
  A. Each of the 12 voters, alone, reads their own profile card (built only from material
     dated before the meeting), the data pack and the last statement, and gives a preferred
     action. No one sees anyone else yet.
  B. The Chair reads everyone's preference and proposes an action.
  C. Each other voter reads the proposal and either supports it or dissents for a different action.
  The decision is the plurality of final votes. Dissenters are the voters who differ from it.

Output: outputs/sim_<asof>.jsonl, one line per run. Safe to stop and restart, it continues.
A running cost counter stops the job if --max-cost is reached.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_profiles as bp  # noqa: E402

ROOT = bp.ROOT
CORPUS = ROOT / "corpus"
PRICE_IN, PRICE_OUT = 0.10, 0.50       # $ per million tokens, under 100K prompt. CHECK on the pricing page.
DEFAULT_MODEL = "claude-haiku-5-5"
ACTIONS = ["cut_50", "cut_25", "hold", "hike_25", "hike_50"]
ROLES = {"warsh": "Chair", "williams": "Vice Chair (President, New York Fed)",
         "barr": "Governor", "bowman": "Governor", "cook": "Governor", "jefferson": "Governor",
         "powell": "Governor", "waller": "Governor", "hammack": "President, Cleveland Fed",
         "kashkari": "President, Minneapolis Fed", "logan": "President, Dallas Fed",
         "paulson": "President, Philadelphia Fed"}
FULL = {"warsh": "Kevin Warsh", "williams": "John Williams", "barr": "Michael Barr",
        "bowman": "Michelle Bowman", "cook": "Lisa Cook", "jefferson": "Philip Jefferson",
        "powell": "Jerome Powell", "waller": "Christopher Waller", "hammack": "Beth Hammack",
        "kashkari": "Neel Kashkari", "logan": "Lorie Logan", "paulson": "Anna Paulson"}

HEDGE_NOTE = {"on": True}   # tell the model to be less certain when a record is thin or stale
lock = threading.Lock()
spent = {"in": 0, "out": 0, "stop": False}
use_thinking_off = {"on": True}   # try to switch off hidden reasoning; fall back if the API rejects it


def cost():
    return spent["in"] / 1e6 * PRICE_IN + spent["out"] / 1e6 * PRICE_OUT


def roster(asof):
    votes = json.loads((CORPUS / "votes.json").read_text())
    if asof in votes:
        v = votes[asof]
        names = v["for"] + [a["name"] for a in v["against"]]
    else:
        prior = [d for d in sorted(votes) if d < asof]
        v = votes[prior[-1]]
        names = v["for"] + [a["name"] for a in v["against"]]
    return [n.split()[-1].lower() for n in names if n.split()[-1].lower() in FULL]


def dissent_prior(asof):
    """Historical dissent base rate from the corpus, using meetings before asof only."""
    votes = json.loads((CORPUS / "votes.json").read_text())
    ms = [d for d in sorted(votes) if d < asof]
    total = sum(len(votes[d]["for"]) + len(votes[d]["against"]) for d in ms)
    dis = sum(len(votes[d]["against"]) for d in ms)
    if not ms or not total:
        return ""
    return (f"Background on dissent: over the previous {len(ms)} meetings, {dis} of {total} individual votes "
            f"({dis / total:.0%}) were dissents, an average of {dis / len(ms):.1f} per meeting. Dissenting is a costly, "
            f"public act. Members who would marginally prefer a different action usually vote with the Chair; they "
            f"dissent when their disagreement is strong and persistent, as their own record shows. ")


def last_before(folder, asof):
    files = sorted(f for f in (CORPUS / folder).glob("*.txt") if f.stem < asof)
    return files[-1] if files else None


def context(asof, pack_path):
    st = last_before("statements", asof)
    statement = st.read_text(encoding="utf-8") if st else ""
    pc = last_before("pressconf", asof)
    chair = ""
    if pc:
        import extract_claims as ec
        chair = " ".join(ec.chair_only(pc.read_text(encoding="utf-8")).split()[:700])
    pack = Path(pack_path).read_text(encoding="utf-8") if pack_path and Path(pack_path).exists() else \
        "(No data pack supplied. Rely on the last statement and the profile.)"
    auto = ROOT / "data" / "packs" / "auto" / f"{asof}.md"
    if auto.exists():
        # numbers come from the point-in-time file, so drop the unfilled "__" lines from the hand pack
        pack = "\n".join(l for l in pack.splitlines() if "__" not in l) + "\n\n" + auto.read_text(encoding="utf-8")
    return (f"MEETING DATE: {asof}\n\n=== DATA AND NEWS KNOWN BEFORE THE MEETING ===\n{pack}\n\n"
            f"=== LAST FOMC STATEMENT ({st.stem if st else 'n/a'}) ===\n{statement}\n\n"
            f"=== OPENING OF THE CHAIR'S LAST PRESS CONFERENCE ({pc.stem if pc else 'n/a'}) ===\n{chair}\n")


def short_card(member, asof):
    p = bp.build(member, asof)
    claims = bp.load_claims(member, asof)
    docs = {(c["date"], c["source"]) for c in claims}
    latest = max((c["date"] for c in claims), default=None)
    gap = (bp.d2(asof) - bp.d2(latest)).days if latest else None
    thin = len(docs) < 8 or (gap is not None and gap > 60)
    lines = [f"Evidence coverage: {len(claims)} verified claims from {len(docs)} documents; most recent dated "
             f"{latest or 'n/a'}" + (f" ({gap} days before this information cutoff)" if gap is not None else "") + "."
             + (" The record is THIN or STALE, so views may have shifted unobserved; keep the forecast less certain."
                if thin and HEDGE_NOTE["on"] else ""),
             f"Voting record in the last two years: {p['votes']['meetings']} meetings, "
             f"{len(p['votes']['dissents'])} dissents."]
    for d in p["votes"]["dissents"]:
        lines.append(f"  Dissented {d['meeting']}: {d['preferred'] or 'direction not recorded'}")
    if p["votes"]["recent"]:
        lines.append("Most recent meetings (decision, and how this member voted):")
        for r in p["votes"]["recent"]:
            lines.append(f"  {r['meeting']}: Committee decision {r['decision']}; {r['vote']}")
    for dim in bp.DIMS:
        x = p["dimensions"][dim]
        if x["score"] is None:
            continue
        lines.append(f"{dim}: score {x['score']:+.1f} on a -2..+2 scale (recent: {x['recent']})")
        for q in x["quotes"][:2]:
            lines.append(f'   "{q["quote"]}" ({q["date"]})')
    return "\n".join(lines), p


def api(system, user, model, max_tokens=2500):
    err = None
    for attempt in range(4):
        if spent["stop"]:
            return None
        try:
            r = requests.post("https://api.anthropic.com/v1/messages",
                              headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                                       "anthropic-version": "2023-06-01", "content-type": "application/json"},
                              json=dict({"model": model, "max_tokens": max_tokens, "system": system,
                                         "messages": [{"role": "user", "content": user}]},
                                        **({"thinking": {"type": "disabled"}} if use_thinking_off["on"] else {})),
                              timeout=120)
            if r.status_code == 400 and use_thinking_off["on"] and "thinking" in r.text.lower():
                use_thinking_off["on"] = False      # this model does not accept that setting
                continue
            if r.status_code != 200:
                err = f"HTTP {r.status_code} {r.text[:150]}"
                if r.status_code in (400, 401, 403, 404):
                    break
                time.sleep(3 * (attempt + 1))
                continue
            body = r.json()
            with lock:
                spent["in"] += body["usage"]["input_tokens"]
                spent["out"] += body["usage"]["output_tokens"]
            raw = "".join(b.get("text", "") for b in body["content"] if b.get("type") == "text")
            a, b = raw.find("{"), raw.rfind("}")
            if a < 0 or b < a:
                err = f"reply was not JSON (stop_reason={body.get('stop_reason')}): {raw[:300]!r}"
                time.sleep(2)
                continue
            return json.loads(raw[a:b + 1])
        except Exception as e:
            err = repr(e)[:150]
            time.sleep(2 * (attempt + 1))
    print("  call failed:", err)
    return None


PERSONA = """You are a monetary-policy forecasting analyst. Your job is to predict how {name} ({role}) will vote at the {asof} FOMC meeting, based only on the evidence below: their own public statements, their voting record, and the information available before the meeting.
This is a research forecast about a public official's likely behavior, not an impersonation. Predict what they are most likely to prefer given how they have actually reasoned and voted, even if you would decide differently.
Use only the information given. Treat it as everything known on the meeting date. If you think you remember what actually happened at or after this meeting, ignore that memory.
Policy options: cut_50, cut_25, hold, hike_25, hike_50 (changes to the federal funds target range).

EVIDENCE ON {name} (built only from public statements and votes before the meeting):
{card}
"""

A_FORMAT = """Reply with JSON only and nothing else: {"preferred":"<one option>","confidence":<0 to 1>,"rationale":"<max 40 words: the likely reasoning, tied to their stated views>","would_change_mind":"<max 20 words>"}"""
B_FORMAT = """Forecast what the Chair will propose to the Committee: the action the Chair believes the Committee can support, given where everyone stands. Reply with JSON only and nothing else: {"proposal":"<one option>","reason":"<max 30 words>"}"""
B_FORMAT_V2 = """Forecast what the Chair will propose to the Committee. A Chair wants a proposal that a majority of the voting members will support, and rarely puts forward an action that most voters oppose, because a proposal that loses the vote costs the Chair credibility. At the same time, the Chair has real influence and weighs their own stated reasoning. Use the head count above together with the Chair's own record. Reply with JSON only and nothing else: {"proposal":"<one option>","reason":"<max 30 words>"}"""
C_FORMAT = """Forecast this member's vote on the proposal. Reply with JSON only and nothing else: {"vote":"support" or "dissent","preferred_if_dissent":"<one option, or null if you support>","reason":"<max 25 words>"}"""


def clean(opt):
    return opt if opt in ACTIONS else None


def run_once(i, asof, members, ctx, cards, model, mock, prior='', variant='v2'):
    rng = random.Random(i)
    chair = "warsh" if "warsh" in members else members[0]
    # A. independent preferences
    A = {}
    for m in members:
        if mock:
            b = cards[m][1]["dimensions"]["policy_bias"]["score"] or 0
            x = b + rng.gauss(0, 0.7)
            pref = "hike_25" if x > 0.9 else "cut_25" if x < -0.9 else "hold"
            A[m] = {"preferred": pref, "confidence": 0.6, "rationale": "mock"}
            continue
        sysmsg = PERSONA.format(name=FULL[m], role=ROLES[m], asof=asof, card=cards[m][0])
        res = api(sysmsg, ctx + "\n" + A_FORMAT, model)
        if not res or not clean(res.get("preferred")):
            return None
        A[m] = res
    # B. chair proposal
    tally = "\n".join(f"- {FULL[m]}: {A[m]['preferred']} ({A[m].get('rationale', '')})" for m in members if m != chair)
    if variant in ("v2", "v3"):
        counts = Counter(A[m]["preferred"] for m in members)
        tally += "\nHead count of preferred actions (all voters including the Chair): " + ", ".join(f"{k}: {v}" for k, v in counts.most_common())
    if mock:
        c = Counter(a["preferred"] for a in A.values()).most_common(1)[0][0]
        proposal = c
    else:
        sysmsg = PERSONA.format(name=FULL[chair], role=ROLES[chair], asof=asof, card=cards[chair][0])
        res = api(sysmsg, ctx + f"\nThe Chair's own preferred action (forecast above): {A[chair]['preferred']}.\nWhere the others stand:\n{tally}\n\n" + (B_FORMAT if variant == "v1" else B_FORMAT_V2), model)
        if not res or not clean(res.get("proposal")):
            return None
        proposal = res["proposal"]
    # C. everyone else votes on the proposal
    final = {chair: proposal}
    why = {}
    for m in members:
        if m == chair:
            continue
        if mock:
            final[m] = proposal if A[m]["preferred"] == proposal or rng.random() < 0.8 else A[m]["preferred"]
            continue
        if variant == "v3" and A[m]["preferred"] == proposal:
            final[m] = proposal        # nobody dissents from the action they themselves preferred
            why[m] = "preferred the proposal"
            continue
        sysmsg = PERSONA.format(name=FULL[m], role=ROLES[m], asof=asof, card=cards[m][0])
        res = api(sysmsg, ctx + f"\nThe Chair proposes: {proposal}.\nThis member's own earlier preferred action (forecast above): {A[m]['preferred']}.\n{prior}\n" + C_FORMAT, model)
        if not res:
            return None
        v = clean(res.get("preferred_if_dissent")) if res.get("vote") == "dissent" else None
        final[m] = v or proposal
        why[m] = res.get("reason", "")
    decision = Counter(final.values()).most_common()
    top = [a for a, n in decision if n == decision[0][1]]
    dec = proposal if proposal in top else top[0]
    return {"run": i, "asof": asof, "prefs": {m: A[m]["preferred"] for m in members},
            "proposal": proposal, "final": final, "decision": dec,
            "dissenters": {m: a for m, a in final.items() if a != dec},
            "rationales": {m: A[m].get("rationale", "") for m in members}, "why_c": why}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", required=True, help="meeting decision date, e.g. 2026-10-28")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--pack", default=None, help="data pack markdown (default data/packs/<asof>.md)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-cost", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-dissent-prior", action="store_true", help="ablation: do not tell the agents the dissent base rate")
    ap.add_argument("--variant", default="v3", choices=["v1", "v2", "v3"], help="v2 = Chair sees the head count and aims for a majority; v3 = v2 plus members who preferred the proposal support it; v1 = original")
    args = ap.parse_args()

    pack = args.pack or str(ROOT / "data" / "packs" / f"{args.asof}.md")
    members = roster(args.asof)
    ctx = context(args.asof, pack)
    cards = {m: short_card(m, args.asof) for m in members}
    toks_ctx = int(len(ctx.split()) * 1.4)
    toks_card = {m: int(len(cards[m][0].split()) * 1.4) for m in members}
    per_run_in = sum(2 * (toks_ctx + toks_card[m] + 350) for m in members) + 800 * len(members)
    per_run_out = 24 * 500
    est = args.runs * (per_run_in / 1e6 * PRICE_IN + per_run_out / 1e6 * PRICE_OUT)
    print(f"meeting {args.asof}: {len(members)} voters {members}")
    print(f"context {toks_ctx} tokens, cards avg {sum(toks_card.values()) // len(members)} tokens, pack: {'found' if Path(pack).exists() else 'MISSING'}")
    print(f"estimated cost for {args.runs} runs: ${est:.2f}  (prices ${PRICE_IN}/M in, ${PRICE_OUT}/M out; check them)")
    auto_exists = (ROOT / "data" / "packs" / "auto" / f"{args.asof}.md").exists()
    if Path(pack).exists() and "__" in Path(pack).read_text() and not auto_exists:
        print("WARNING: the data pack still has blanks (__). Fill them from Bloomberg before a real run.")
    if args.dry_run:
        return
    if not args.mock:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=True)
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("No ANTHROPIC_API_KEY in .env")

    prior = "" if args.no_dissent_prior else dissent_prior(args.asof)
    tag = ("_nopriors" if args.no_dissent_prior else "") + ("" if args.variant == "v1" else "_" + args.variant)
    out = ROOT / "outputs" / f"sim_{args.asof}{tag}{'_mock' if args.mock else ''}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["run"] for l in out.read_text().splitlines() if l.strip()}
    todo = [i for i in range(args.runs) if i not in done]
    print(f"{len(done)} runs already done, {len(todo)} to go")

    def job(i):
        if spent["stop"]:
            return None
        r = run_once(i, args.asof, members, ctx, cards, args.model, args.mock, prior, args.variant)
        if r:
            with lock:
                with out.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                if cost() >= args.max_cost:
                    spent["stop"] = True
        return r

    n = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for r in ex.map(job, todo):
            if r:
                n += 1
                if n % 10 == 0:
                    print(f"  {n} runs, spent ${cost():.2f}")
    if not out.exists():
        sys.exit("\nNo runs completed. See the 'call failed' lines above for the reason.")
    allr = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    dec = Counter(r["decision"] for r in allr)
    nd = Counter(len(r["dissenters"]) for r in allr)
    print(f"\n{len(allr)} runs in {out.name}. spent this session ${cost():.2f}{' (STOPPED at cost limit)' if spent['stop'] else ''}")
    print("decision:", {k: f"{v / len(allr):.0%}" for k, v in dec.most_common()})
    print("dissent count:", dict(sorted(nd.items())))


if __name__ == "__main__":
    main()
