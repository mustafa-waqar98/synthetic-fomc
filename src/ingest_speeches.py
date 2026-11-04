"""Download Board of Governors speeches and testimony from federalreserve.gov.

Run on your own machine:

    python src/ingest_speeches.py --since 2025-01-01

Saves corpus/speeches/<lastname>/<date><letter>.txt

Why this exists: the FOMC minutes do not say who said what ("some participants",
"a few"). Individual views come from speeches, testimony and dissent statements.

The speech URLs look like /newsevents/speech/waller20260610a.htm, so the speaker and
date can be read straight off the file name. The script tries the Fed's JSON feed
first and falls back to the yearly list pages, and prints what it saw so we can fix
it quickly if the site layout is different from what I expect.
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "corpus" / "speeches"
HEADERS = {"User-Agent": "synthetic-fomc research project (student)"}
BASE = "https://www.federalreserve.gov"

# Board members who vote. Reserve bank presidents are on their own sites (separate script).
SPEAKERS = ["warsh", "powell", "jefferson", "barr", "bowman", "cook", "waller", "miran"]

LINK_RE = re.compile(r"/newsevents/(?:speech|testimony)/([a-z]+)(\d{8})([a-z]?)\.htm")


def get(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.encoding = "utf-8"
    return r


def links_from_json(obj, found):
    """Walk any JSON structure and collect strings that look like speech links."""
    if isinstance(obj, dict):
        for v in obj.values():
            links_from_json(v, found)
    elif isinstance(obj, list):
        for v in obj:
            links_from_json(v, found)
    elif isinstance(obj, str):
        m = LINK_RE.search(obj)
        if m:
            found.add(m.group(0))


def discover(years):
    found = set()

    # strategy 1: JSON feed
    r = get(f"{BASE}/json/ne-speeches.json")
    print("json feed:", r.status_code, len(r.text), "bytes")
    if r.status_code == 200:
        try:
            links_from_json(json.loads(r.text.lstrip("﻿")), found)
        except Exception as e:
            print("  could not parse json:", e, r.text[:200])

    # strategy 2: yearly list pages (a few URL styles have been used over time). The JSON feed
    # only covers recent years, so the list pages are always used for anything before 2020.
    n_json = len(found)
    for y in years:
        if n_json and y >= 2020:
            continue
        for u in (f"{BASE}/newsevents/speech/{y}-speeches.htm",
                  f"{BASE}/newsevents/speech/{y}speech.htm",
                  f"{BASE}/newsevents/testimony/{y}testimony.htm",
                  f"{BASE}/newsevents/testimony/{y}-testimony.htm",
                  f"{BASE}/newsevents/speeches/{y}-speeches.htm",
                  f"{BASE}/newsevents/{y}-speeches.htm"):
            r = get(u)
            print("list page:", u, r.status_code, len(r.text), "bytes")
            if r.status_code == 200:
                for a in BeautifulSoup(r.text, "html.parser").find_all("a", href=True):
                    m = LINK_RE.search(a["href"])
                    if m:
                        found.add(m.group(0))
    return sorted(found)


def html_to_text(html):
    soup = BeautifulSoup(html, "html.parser")
    body = soup.find(id="article") or soup.find("main") or soup
    for tag in body(["script", "style", "nav"]):
        tag.decompose()
    paras = [p.get_text(" ", strip=True) for p in body.find_all(["p", "h3", "h4", "li"])]
    return "\n\n".join(p for p in paras if p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2025-01-01")
    ap.add_argument("--pause", type=float, default=1.0)
    args = ap.parse_args()

    since = args.since.replace("-", "")
    years = range(int(args.since[:4]), 2027)
    links = discover(years)
    print(f"\nfound {len(links)} speech/testimony links in total")

    wanted = []
    for link in links:
        m = LINK_RE.search(link)
        who, date, letter = m.group(1), m.group(2), m.group(3)
        if who in SPEAKERS and date >= since:
            wanted.append((who, date, letter, link))
    print(f"{len(wanted)} from voters since {args.since}\n")

    saved, failed = 0, []
    for who, date, letter, link in wanted:
        path = OUT / who / f"{date}{letter}.txt"
        if path.exists():
            continue
        r = get(BASE + link)
        if r.status_code != 200:
            failed.append((link, r.status_code))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html_to_text(r.text), encoding="utf-8")
        saved += 1
        time.sleep(args.pause)

    print(f"saved {saved} new files")
    counts = {}
    for who, *_ in wanted:
        counts[who] = counts.get(who, 0) + 1
    print("by speaker:", counts)
    if failed:
        print("failed:", failed)


if __name__ == "__main__":
    main()
