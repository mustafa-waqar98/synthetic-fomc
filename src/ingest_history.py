"""Download 20 years of FOMC history: every policy vote, the meeting transcripts, and the dot plots.

Run on your own machine (needs normal internet):

    python src/ingest_history.py                 # 2006 to today, about 15 to 25 minutes
    python src/ingest_history.py --from 2010 --to 2012 --skip-transcripts    # quick test

What it saves
  corpus/history/votes_long.json     every scheduled meeting since 2006: who voted for, who
                                     dissented and what they preferred (parsed from the minutes)
  corpus/history/statements/<date>.txt
  corpus/history/sep/<date>.txt      dot plot tables (Summary of Economic Projections), 2012+
  corpus/transcripts/<date>.json     transcript turns per speaker (released with a 5-year lag,
                                     so 2006-2020). Large, not committed to git.

How meetings are found: the Fed's yearly "historical materials" pages (fomchistoricalYYYY.htm)
and the current calendar page (fomccalendars.htm). Every link on those pages that looks like
a minutes / transcript / SEP / statement file is collected by pattern, so a URL that changed
style over the years is still found. Anything that fails is listed at the end.
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

import ingest_fed as fed

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "corpus" / "history"
TRANS = ROOT / "corpus" / "transcripts"
BASE = "https://www.federalreserve.gov"
HEADERS = {"User-Agent": "synthetic-fomc research project (student)"}

PATTERNS = {
    "minutes": re.compile(r"/monetarypolicy/(?:files/)?fomcminutes(\d{8})\.(?:htm|pdf)"),
    "transcript": re.compile(r"/monetarypolicy/files/FOMC(\d{8})meeting\.pdf", re.I),
    "sep": re.compile(r"/monetarypolicy/(?:files/)?fomcprojtabl(\d{8})\.(?:htm|pdf)"),
    "statement": re.compile(r"/newsevents/press(?:releases)?/monetary/?(\d{8})a\.htm"),
}

# Spot checks: dissents that are well documented. Printed at the end so a parsing problem shows up.
KNOWN = {"2008-03-18": {"fisher", "plosser"}, "2010-11-03": {"hoenig"},
         "2011-08-09": {"fisher", "kocherlakota", "plosser"}, "2016-09-21": {"george", "mester", "rosengren"},
         "2019-07-31": {"george", "rosengren"}, "2025-12-10": None}

HONORIFIC = re.compile(r"^(?:Messrs|Mses|Mmes|Mr|Ms|Mrs|Dr)\.?\s+")
SPEAKER = re.compile(r"(?:^|\n|\.\s|\?\s|\"\s)((?:MR|MS|MRS)\.|CHAIRMAN|CHAIRWOMAN|CHAIR|VICE CHAIRMAN|VICE CHAIR)\s+([A-Z][A-Z'\-]{2,})\.\s")


def get(url, binary=False):
    try:
        r = requests.get(url, headers=HEADERS, timeout=60)
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None
    if binary:
        return r.content
    r.encoding = "utf-8"
    return r.text


def discover(y0, y1):
    found = {}   # date -> {kind: url}
    pages = [f"{BASE}/monetarypolicy/fomchistorical{y}.htm" for y in range(y0, y1 + 1)]
    pages.append(f"{BASE}/monetarypolicy/fomccalendars.htm")
    for p in pages:
        html = get(p)
        print(f"  {p.rsplit('/', 1)[1]:28} {'ok' if html else 'not found'}")
        if not html:
            continue
        for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
            href = a["href"]
            for kind, pat in PATTERNS.items():
                m = pat.search(href)
                if m:
                    k = m.group(1)
                    d = f"{k[:4]}-{k[4:6]}-{k[6:]}"
                    if not y0 <= int(k[:4]) <= y1:
                        continue
                    url = href if href.startswith("http") else BASE + href
                    prev = found.setdefault(d, {}).get(kind)
                    if not prev or url.endswith(".htm"):      # prefer the HTML version
                        found[d][kind] = url
        time.sleep(0.5)
    return found


def clean_names(chunk):
    out = []
    for n in fed.split_names(chunk):
        n = HONORIFIC.sub("", n).strip()
        if n and n.lower() not in ("none", "messrs", "mses"):
            out.append(n)
    return out


def parse_votes(text):
    """All 'Voting for / Votes for this action' blocks; keep the one for the policy directive."""
    lines = [l.strip() for l in text.splitlines()]
    blocks = []
    for i, l in enumerate(lines):
        m = re.match(r"(?:Voting|Votes) for (?:this|the) action\s*:\s*(.*)$", l)
        if not m:
            continue
        against = ""
        for j in range(i + 1, min(i + 4, len(lines))):
            mm = re.match(r"(?:Voting|Votes) against (?:this|the) action\s*:\s*(.*)$", lines[j])
            if mm:
                against = re.split(r"\. (?:Consistent|The Board|It was agreed|Mr\.|Ms\.|Messrs\.|President|Governor)", mm.group(1))[0]
                break
        before = " ".join(lines[max(0, i - 25):i]).lower()
        blocks.append({"for": m.group(1), "against": against.strip().rstrip("."),
                       "directive": ("directive" in before or "federal funds rate" in before or "target range" in before)})
    if not blocks:
        return None
    pick = [b for b in blocks if b["directive"]] or blocks
    b = pick[-1]
    dissents = []
    if b["against"] and not b["against"].lower().startswith("none"):
        for piece in fed.split_clauses(b["against"]):
            piece = re.sub(r"^\s*and\s+", "", piece.strip())
            m = re.match(r"(.*?),? who ((?:preferred|supported|would have|wanted|favored|believed) .*?)\.?$", piece)
            who, pref = (m.group(1), m.group(2)) if m else (piece, "")
            for name in clean_names(who):
                dissents.append({"name": name, "preferred": pref})
    return {"for": clean_names(b["for"].rstrip(". ")), "against": dissents, "n_vote_blocks": len(blocks)}


def direction(pref, explanation=""):
    t = (pref + " " + explanation).lower()
    hawk = re.search(r"\braise\b|\bincrease (?:of|in) (?:\d+ basis points|the (?:federal funds )?(?:rate|target))|\bincrease the target|"
                     r"\btighten|\bfirming|\bhigher\b|\breduce (?:the pace of )?(?:asset |securities )?purchases|"
                     r"(?:risks?|costs?) of (?:additional|further) (?:securities|asset) purchases|\bmaintain the (?:existing )?target range\b(?! for longer)|"
                     r"\bleave the target|\bkeep the target|\bend (?:the )?purchases|\binflation risks?", t)
    dove = re.search(r"\blower\b|\breduce the target|\bcut\b|\bease\b|\beasing\b|more accommodat|additional accommodat|"
                     r"\bincrease (?:the pace of )?(?:asset |securities )?purchases|stronger commitment|for longer", t)
    if hawk and not dove:
        return "hawk"
    if dove and not hawk:
        return "dove"
    return "unclear"


def dissent_reasons(text):
    """Minutes explain each dissent in a paragraph like 'Mr. Hoenig dissented because he believed ...'."""
    out = {}
    flat = re.sub(r"\s+", " ", text)
    for m in re.finditer(r"(?:Mr\.|Ms\.|Mrs\.|President|Governor)\s+([A-Z][a-z'\-]+)\s+dissented (?:because|from|in)(.{0,600}?\.)", flat):
        out.setdefault(m.group(1).lower(), m.group(2))
    return out


def votes_from_statement(text):
    """Older minutes use layouts the parser misses; statements since 2002 list the vote, e.g.
    'Voting for the FOMC monetary policy action were: Ben S. Bernanke, Chairman; ...; Voting against
    the action was Jeffrey M. Lacker, who preferred ...'."""
    flat = re.sub(r"\s+", " ", text)
    m = re.search(r"Voting for (?:the FOMC monetary policy action|the action|this action)[^:]*?(?:were|was)\s*:?\s*(.*?)(?:\.\s+(?:Voting|In taking|Ms\.|Mr\.|In a related|The Committee|Implementation)|$)", flat)
    if not m:
        return None
    voted_for = clean_names(m.group(1))
    dissents = []
    a = re.search(r"Voting against (?:the action|the FOMC monetary policy action|this action)?\s*(?:were|was)\s*:?\s*(.*?)(?:\.\s+(?:In a related|In taking|Implementation|The Committee|For release)|$)", flat)
    if a and not a.group(1).lower().startswith("none"):
        for piece in fed.split_clauses(a.group(1)):
            piece = re.sub(r"^\s*and\s+", "", piece.strip())
            mm = re.match(r"(.*?),? who ((?:preferred|supported|would have|wanted|favored|believed|did not) .*?)\.?$", piece)
            who, pref = (mm.group(1), mm.group(2)) if mm else (piece, "")
            for name in clean_names(who):
                dissents.append({"name": name, "preferred": pref, "direction": direction(pref)})
    if len(voted_for) < 4:
        return None
    return {"for": voted_for, "against": dissents, "source": "statement"}


def fill_from_statements(votes):
    added = 0
    for f in sorted((HIST / "statements").glob("*.txt")):
        d = f.stem
        if d in votes:
            continue
        v = votes_from_statement(f.read_text(encoding="utf-8"))
        if v:
            votes[d] = v
            added += 1
    return added


def split_turns(text):
    parts = SPEAKER.split(text)
    turns = {}
    # SPEAKER.split gives [pre, title, NAME, body, title, NAME, body, ...]
    for i in range(1, len(parts) - 2, 3):
        name = parts[i + 1].lower()
        body = parts[i + 2].strip()
        if len(body) > 20:
            turns.setdefault(name, []).append(body)
    return turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="y0", type=int, default=2006)
    ap.add_argument("--to", dest="y1", type=int, default=2026)
    ap.add_argument("--skip-transcripts", action="store_true")
    ap.add_argument("--pause", type=float, default=0.7)
    ap.add_argument("--offline", action="store_true", help="only re-parse saved statements into votes, no downloads")
    args = ap.parse_args()
    if args.offline:
        vpath = HIST / "votes_long.json"
        votes = json.loads(vpath.read_text())
        print("filled", fill_from_statements(votes), "meetings from statements")
        vpath.write_text(json.dumps(dict(sorted(votes.items())), indent=1))
        print(len(votes), "meetings,", min(votes), "to", max(votes))
        return

    print("finding meetings ...")
    found = discover(args.y0, args.y1)
    meetings = sorted(d for d, k in found.items() if "minutes" in k or "transcript" in k)
    print(f"{len(meetings)} meetings with minutes or a transcript between {args.y0} and {args.y1}")
    print("links by kind:", {k: sum(k in v for v in found.values()) for k in PATTERNS})

    vpath = HIST / "votes_long.json"
    votes = json.loads(vpath.read_text()) if vpath.exists() else {}
    missing = []
    for d in meetings:
        k = found[d]
        if "minutes" in k and d not in votes:
            if k["minutes"].endswith(".pdf"):
                data = get(k["minutes"], binary=True)
                text = fed.pdf_to_text(data) if data else None
            else:
                html = get(k["minutes"])
                text = fed.html_to_text(html) if html else None
            v = parse_votes(text) if text else None
            if v:
                why = dissent_reasons(text)
                for x in v["against"]:
                    last = x["name"].split()[-1].lower()
                    x["explanation"] = why.get(last, "")
                    x["direction"] = direction(x["preferred"], x["explanation"])
                votes[d] = v
            else:
                missing.append(("votes", d, k["minutes"]))
            time.sleep(args.pause)
        if "statement" in k and not (HIST / "statements" / f"{d}.txt").exists():
            html = get(k["statement"])
            if html:
                fed.save(HIST / "statements" / f"{d}.txt", fed.html_to_text(html))
            time.sleep(args.pause)
        if "sep" in k and not (HIST / "sep" / f"{d}.txt").exists():
            if k["sep"].endswith(".htm"):
                html = get(k["sep"])
                if html:
                    soup = BeautifulSoup(html, "html.parser")
                    tables = []
                    for t in soup.find_all("table"):
                        rows = [" | ".join(c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])) for tr in t.find_all("tr")]
                        cap = t.find("caption")
                        tables.append(("CAPTION: " + cap.get_text(" ", strip=True) if cap else "TABLE") + "\n" + "\n".join(rows))
                    fed.save(HIST / "sep" / f"{d}.txt", "\n\n".join(tables))
            else:
                data = get(k["sep"], binary=True)
                text = fed.pdf_to_text(data) if data else None
                if text:
                    fed.save(HIST / "sep" / f"{d}.txt", text)
            time.sleep(args.pause)
        if "transcript" in k and not args.skip_transcripts and not (TRANS / f"{d}.json").exists():
            data = get(k["transcript"], binary=True)
            text = fed.pdf_to_text(data) if data else None
            if text:
                turns = split_turns(text)
                fed.save(TRANS / f"{d}.json", json.dumps({"date": d, "url": k["transcript"], "turns": turns}))
                print(f"  transcript {d}: {len(turns)} speakers, {sum(len(' '.join(t).split()) for t in turns.values()):,} words")
            else:
                missing.append(("transcript", d, k["transcript"]))
            time.sleep(args.pause)
        vpath.parent.mkdir(parents=True, exist_ok=True)
        vpath.write_text(json.dumps(votes, indent=1))

    added = fill_from_statements(votes)
    vpath.write_text(json.dumps(dict(sorted(votes.items())), indent=1))
    print(f"\nfilled {added} meetings from the statements (older minutes layouts)")
    n_dis = sum(len(v["against"]) for v in votes.values())
    print(f"\nvotes for {len(votes)} meetings, {n_dis} dissents in total")
    dirs = {}
    for v in votes.values():
        for x in v["against"]:
            dirs[x["direction"]] = dirs.get(x["direction"], 0) + 1
    print("dissent directions:", dirs)
    print("\nspot checks (expected vs parsed):")
    for d, exp in KNOWN.items():
        if d in votes and exp is not None:
            got = {x["name"].split()[-1].lower() for x in votes[d]["against"]}
            print(f"  {d}: expected {sorted(exp)}, got {sorted(got)}  {'OK' if got == exp else 'CHECK'}")
    print(f"transcripts saved: {len(list(TRANS.glob('*.json')))}; dot plot tables saved: {len(list((HIST / 'sep').glob('*.txt')))}")
    if missing:
        print("\nfailed:")
        for m in missing:
            print("  ", *m)


if __name__ == "__main__":
    main()
