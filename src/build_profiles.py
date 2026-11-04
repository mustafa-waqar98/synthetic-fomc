"""Build each voter's profile "as of" a date from the dated, quote-verified claims.

    python src/build_profiles.py --asof 2026-10-28
    python src/build_profiles.py --asof 2026-07-29 --members hammack logan

Only claims dated strictly before --asof are used, so a July profile cannot see August
speeches. Recent claims count more (half-life 150 days). Vote history is also cut off at
the as-of date.

Output: profiles/asof_<date>/<member>.json and <member>.md  (the .md card is what the
simulation will read), plus a printed table of the whole committee.
"""
import argparse
import json
import os
from datetime import date
from pathlib import Path

ROOT = Path(os.environ.get("FOMC_ROOT", Path(__file__).resolve().parent.parent))
CLAIMS = ROOT / "profiles" / "claims"
VOTES = ROOT / "corpus" / "votes.json"

VOTERS = ["warsh", "powell", "jefferson", "barr", "bowman", "cook", "waller",
          "williams", "hammack", "kashkari", "logan", "paulson"]
DIMS = ["inflation_concern", "labor_concern", "supply_shock_response",
        "policy_bias", "policy_restrictiveness", "guidance_preference", "balance_sheet"]
HALF_LIFE_DAYS = 150


def d2(s):
    y, m, d = s.split("-")
    return date(int(y), int(m), int(d))


def load_claims(member, asof):
    out = []
    for f in sorted((CLAIMS / member).glob("*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        if not doc.get("complete") or doc["date"] >= asof:
            continue
        for c in doc["claims"]:
            out.append({**c, "date": doc["date"], "source": doc["source"]})
    return out


import re


def decision_label(meeting):
    """hold / hike 25bp / cut 50bp ... read from that meeting's FOMC statement."""
    f = ROOT / "corpus" / "statements" / f"{meeting}.txt"
    if not f.exists():
        return "unknown"
    t = re.sub(r"\s+", " ", f.read_text(encoding="utf-8"))
    m = re.search(r"decided to (maintain|raise|lower|leave)", t)
    if not m:
        return "unknown"
    if m.group(1) in ("maintain", "leave"):
        return "hold"
    amt = "50bp" if re.search(r"1/2 percentage point", t) else "25bp"
    return ("hike " if m.group(1) == "raise" else "cut ") + amt


def vote_history(member, asof):
    if not VOTES.exists():
        return {"meetings": 0, "dissents": [], "recent": []}
    votes = json.loads(VOTES.read_text())
    meetings, dissents, seq = 0, [], []
    for d, v in sorted(votes.items()):
        if d >= asof:
            continue
        names = [n.split()[-1].lower() for n in v["for"]] + [a["name"].split()[-1].lower() for a in v["against"]]
        if member not in names:
            continue
        meetings += 1
        mine = [a for a in v["against"] if a["name"].split()[-1].lower() == member]
        for a in mine:
            dissents.append({"meeting": d, "preferred": a.get("preferred", "")})
        seq.append({"meeting": d, "decision": decision_label(d),
                    "vote": "dissented" if mine else "voted with the majority"})
    return {"meetings": meetings, "dissents": dissents, "recent": seq[-6:]}


def build(member, asof):
    claims = load_claims(member, asof)
    t0 = d2(asof)
    prof = {"member": member, "asof": asof, "n_claims": len(claims), "dimensions": {}}
    for dim in DIMS:
        cs = [c for c in claims if c["dimension"] == dim and c["stance"] is not None]
        if not cs:
            prof["dimensions"][dim] = {"score": None, "n": 0, "recent": None, "quotes": []}
            continue
        ws = []
        for c in cs:
            age = (t0 - d2(c["date"])).days
            ws.append(0.5 ** (age / HALF_LIFE_DAYS))
        score = sum(w * c["stance"] for w, c in zip(ws, cs)) / sum(ws)
        rec = [c["stance"] for c in cs if (t0 - d2(c["date"])).days <= 90]
        ranked = sorted(zip(ws, cs), key=lambda x: -(x[0] * (1 + abs(x[1]["stance"]))))
        quotes, seen = [], set()
        for w, c in ranked:
            key = c["quote"][:60]
            if key in seen:
                continue
            seen.add(key)
            quotes.append({"quote": c["quote"], "date": c["date"], "stance": c["stance"]})
            if len(quotes) == 3:
                break
        prof["dimensions"][dim] = {"score": round(score, 2), "n": len(cs),
                                   "recent": round(sum(rec) / len(rec), 2) if rec else None,
                                   "quotes": quotes}
    prof["votes"] = vote_history(member, asof)
    return prof


def card(p):
    lines = [f"# {p['member'].title()} (profile as of {p['asof']})", ""]
    v = p["votes"]
    lines.append(f"Voting record in the corpus window: {v['meetings']} meetings, {len(v['dissents'])} dissents.")
    for d in v["dissents"]:
        lines.append(f"- Dissented {d['meeting']}: {d['preferred'] or 'direction not captured'}")
    lines.append("")
    for dim in DIMS:
        x = p["dimensions"][dim]
        if x["score"] is None:
            continue
        lines.append(f"## {dim}  score {x['score']:+.2f} (n={x['n']}, last 90 days: {x['recent'] if x['recent'] is not None else 'no data'})")
        for q in x["quotes"]:
            lines.append(f'- "{q["quote"]}" ({q["date"]})')
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=str(date.today()))
    ap.add_argument("--members", nargs="*", default=VOTERS)
    args = ap.parse_args()

    out = ROOT / "profiles" / f"asof_{args.asof}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in args.members:
        p = build(m, args.asof)
        (out / f"{m}.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
        (out / f"{m}.md").write_text(card(p), encoding="utf-8")
        rows.append(p)

    short = {"inflation_concern": "infl", "labor_concern": "labor", "supply_shock_response": "supply",
             "policy_bias": "bias", "policy_restrictiveness": "restr", "guidance_preference": "guide",
             "balance_sheet": "bsheet"}
    print(f"\nCommittee as of {args.asof} (scores -2 to +2; policy bias: + means hike)\n")
    print(f"{'member':10} {'claims':>6} " + " ".join(f"{short[d]:>7}" for d in DIMS) + "  dissents")
    for p in sorted(rows, key=lambda r: -(r["dimensions"]["policy_bias"]["score"] or -9)):
        cells = []
        for d in DIMS:
            s = p["dimensions"][d]["score"]
            cells.append(f"{s:+7.2f}" if s is not None else f"{'-':>7}")
        print(f"{p['member']:10} {p['n_claims']:>6} " + " ".join(cells) + f"  {len(p['votes']['dissents'])}")


if __name__ == "__main__":
    main()
