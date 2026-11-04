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
    return r.content if binary else r.text


def html_to_text(html):
    soup = BeautifulSoup(html, "html.parser")
    body = soup.find(id="article") or soup.find("main") or soup
    for tag in body(["script", "style", "nav"]):
        tag.decompose()
    paras = [p.get_text(" ", strip=True) for p in body.find_all(["p", "h3", "h4", "li"])]
    return "\n\n".join(p for p in paras if p)


def parse_votes(text):
    """Pull the voter list out of a statement.

    The statement has a sentence like:
      'Voting for the monetary policy action were Name, Role; Name, Role; ...
       Voting against this action were Name, Role, who preferred to ...'
    """
    flat = re.sub(r"\s+", " ", text)
    m_for = re.search(r"Voting for(?: the monetary policy action)? (?:were|was) (.*?)(?:\. Voting against|\. (?:For|Implementation)\b|$)", flat)
    m_against = re.search(r"Voting against (?:this action|the action) (?:were|was) (.*?)(?:\. (?:For|Implementation)\b|\.$|$)", flat)

    def names(chunk):
        if not chunk:
            return []
        out = []
        for part in chunk.split(";"):
            part = part.strip().strip(".")
            part = re.sub(r"^and\s+", "", part)
            part = re.sub(r",? who .*$", "", part)
            if part:
                out.append(part)
        return out

    return {
        "for": names(m_for.group(1) if m_for else None),
        "against": names(m_against.group(1) if m_against else None),
    }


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
    votes = json.loads(votes_path.read_text()) if votes_path.exists() else {}
    missing = []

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
            votes[d] = parse_votes(text)
        else:
            missing.append(("statement", d, url))
        time.sleep(args.pause)

        # minutes (published about three weeks later, so recent ones may not exist yet)
        url = f"https://www.federalreserve.gov/monetarypolicy/fomcminutes{k}.htm"
        html = fetch(url)
        if html:
            save(CORPUS / "minutes" / f"{d}.txt", html_to_text(html))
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

    save(votes_path, json.dumps(votes, indent=2))
    print(f"\nSaved votes for {len(votes)} meetings to {votes_path}")
    if missing:
        print("\nNot found (check the URL by hand, or the file may not be published yet):")
        for kind, d, url in missing:
            print(f"  {kind:10} {d}  {url}")


if __name__ == "__main__":
    main()
