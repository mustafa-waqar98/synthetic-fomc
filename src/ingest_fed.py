"""Download FOMC statements, minutes and press conference transcripts from federalreserve.gov.

Run this on your own machine (it needs normal internet access):

    python src/ingest_fed.py --since 2025-01-01

Output goes to corpus/:
    corpus/statements/YYYY-MM-DD.txt
    corpus/minutes/YYYY-MM-DD.txt
    corpus/pressconf/YYYY-MM-DD.txt
    corpus/votes.json   who voted for / against at each meeting, parsed from the statements

The statement text is the authoritative source for who voted and who dissented,
so votes.json is what we use to build the voter list, not news articles.
"""
import argparse
import json
import re
import time
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
HEADERS = {"User-Agent": "synthetic-fomc research project (student)"}

# Decision day (second day of each meeting). Check these against the Fed calendar.
MEETINGS = [
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28",
]


def ymd(d):
    return d.replace("-", "")


def fetch(url, binary=False):
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return None
    if binary:
        return r.content
    r.encoding = "utf-8"
    return r.text


def html_to_text(html):
    soup = BeautifulSoup(html, "html.parser")
    body = soup.find(id="article") or soup.find("main") or soup
    for tag in body(["script", "style", "nav"]):
        tag.decompose()
    paras = [p.get_text(" ", strip=True) for p in body.find_all(["p", "h3", "h4", "li"])]
    return "\n\n".join(p for p in paras if p)


ROLE_WORDS = {"Chair", "Chairman", "Vice Chair", "Vice Chairman"}


def split_names(chunk):
    """Split 'A, Chair; B, Vice Chair; C; and D' or 'A, B, and C' into clean names."""
    out = []
    for piece in re.split(r";|,| and ", chunk):
        piece = piece.strip().strip(".").strip()
        piece = re.sub(r"^and\s+", "", piece)
        if piece and piece not in ROLE_WORDS and piece.lower() != "none":
            out.append(piece)
    return out


def split_clauses(text):
    """Split a dissent line into one clause per group of dissenters.
    Clauses are separated by ';' or by ' and ' once the previous clause already has its 'who preferred ...' part.
    """
    pieces = re.split(r"(;\s*(?:and\s+)?|,?\s+and\s+)", text)
    clauses, cur = [], ""
    i = 0
    while i < len(pieces):
        tok = pieces[i]
        is_sep = i % 2 == 1
        if is_sep:
            nxt = pieces[i + 1] if i + 1 < len(pieces) else ""
            if tok.startswith(";") or (" who " in cur and nxt[:1].isupper()):
                clauses.append(cur)
                cur = ""
            else:
                cur += tok
        else:
            cur += tok
        i += 1
    if cur:
        clauses.append(cur)
    return clauses


def parse_minutes_votes(text):
    """The minutes carry two lines, each on its own line in the extracted text:
      'Voting for this action: A, Chair; B; ...'
      'Voting against this action: X, who preferred to ...; and Y and Z, who preferred ...'
    (the colon sometimes has a space before it, and the 'against' line can have more
    text after it). Returns names for, and a list of dissents with what each preferred.
    """
    voted_for, against_text = [], ""
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"Voting for this action\s*:\s*(.*)$", line)
        if m:
            voted_for = split_names(m.group(1).rstrip(". "))
        m = re.match(r"Voting against this action\s*:\s*(.*)$", line)
        if m:
            against_text = re.split(r"\. (?:Consistent|The Board|It was agreed)", m.group(1))[0].strip().rstrip(".").strip()
    dissents = []
    if against_text and not against_text.lower().startswith("none"):
        for piece in split_clauses(against_text):
            piece = re.sub(r"^\s*and\s+", "", piece.strip())
            m = re.match(r"(.*?),? who ((?:preferred|supported) .*?)\.?$", piece)
            who, pref = (m.group(1), m.group(2)) if m else (piece, "")
            for name in split_names(who):
                dissents.append({"name": name, "preferred": pref})
    return {"for": voted_for, "against": dissents}


def parse_statement_dissents(text):
    """Fallback when the minutes are not out yet (the newest meeting).
    Statements name only the dissenters, e.g.
      'Voting against the monetary policy action were A and B, who preferred to ...'
    """
    flat = re.sub(r"\s+", " ", text)
    m = re.search(r"Voting against (?:the monetary policy action|this action) (?:were|was) (.*?)(?:\. For |\. Implementation|$)", flat)
    out = []
    if m:
        for piece in split_clauses(m.group(1)):
            piece = re.sub(r"^\s*and\s+", "", piece.strip())
            mm = re.match(r"(.*?),? who ((?:preferred|supported) .*?)\.?$", piece)
            who, pref = (mm.group(1), mm.group(2)) if mm else (piece, "")
            for name in split_names(who):
                out.append({"name": name, "preferred": pref})
    return out


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def pdf_to_text(data):
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    import io
    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2025-01-01")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    args = ap.parse_args()

    votes_path = CORPUS / "votes.json"
    votes = {}
    missing = []
    stmt_dissents = {}

    for d in MEETINGS:
        if d < args.since:
            continue
        k = ymd(d)

        # statement
        url = f"https://www.federalreserve.gov/newsevents/pressreleases/monetary{k}a.htm"
        html = fetch(url)
        if html:
            text = html_to_text(html)
            save(CORPUS / "statements" / f"{d}.txt", text)
            stmt_dissents[d] = parse_statement_dissents(text)
        else:
            missing.append(("statement", d, url))
        time.sleep(args.pause)

        # minutes (published about three weeks later, so recent ones may not exist yet)
        url = f"https://www.federalreserve.gov/monetarypolicy/fomcminutes{k}.htm"
        html = fetch(url)
        if html:
            mtext = html_to_text(html)
            save(CORPUS / "minutes" / f"{d}.txt", mtext)
            votes[d] = parse_minutes_votes(mtext)
            votes[d]["source"] = "minutes"
        else:
            missing.append(("minutes", d, url))
        time.sleep(args.pause)

        # press conference transcript (PDF)
        url = f"https://www.federalreserve.gov/mediacenter/files/FOMCpresconf{k}.pdf"
        data = fetch(url, binary=True)
        if data:
            text = pdf_to_text(data)
            if text:
                save(CORPUS / "pressconf" / f"{d}.txt", text)
            else:
                missing.append(("pressconf (install pypdf)", d, url))
        else:
            missing.append(("pressconf", d, url))
        time.sleep(args.pause)

        print("done", d)

    # Newest meeting: minutes are not published yet, so use the statement's dissenters
    # and assume the voter roster is the same as the previous meeting's.
    prev = None
    for d in MEETINGS:
        if d < args.since:
            continue
        if d not in votes and d in stmt_dissents and prev:
            dis = stmt_dissents[d]
            dis_names = {x["name"] for x in dis}
            votes[d] = {
                "for": [n for n in prev["for"] + [x["name"] for x in prev["against"]] if n not in dis_names],
                "against": dis,
                "source": "statement dissenters + previous meeting roster (minutes not out yet)",
            }
        prev = votes.get(d, prev)

    save(votes_path, json.dumps(votes, indent=2))
    print(f"\nSaved votes for {len(votes)} meetings to {votes_path}")
    if missing:
        print("\nNot found (check the URL by hand, or the file may not be published yet):")
        for kind, d, url in missing:
            print(f"  {kind:10} {d}  {url}")


if __name__ == "__main__":
    main()
