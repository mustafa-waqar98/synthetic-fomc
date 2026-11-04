"""Download Reserve Bank president speeches and dissent statements.

Run on your own machine:

    python src/ingest_bank_speeches.py --since 2025-01-01

Reads data/bank_seeds.txt (URLs I found by search, plus listing pages to crawl) and
saves corpus/bank/<lastname>/<date>-<slug>.txt. Each file starts with TITLE, DATE, URL
lines, then the text. The sites all look different, so the text extraction is generic
(take the paragraphs from the main/article block, or read the PDF).
"""
import argparse
import io
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
SEEDS = ROOT / "data" / "bank_seeds.txt"
OUT = ROOT / "corpus" / "bank"
HEADERS = {"User-Agent": "synthetic-fomc research project (student)"}
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS.split("|"))}


def get(url):
    r = requests.get(url, headers=HEADERS, timeout=40)
    return r


def date_from_url(url):
    for pat, fmt in ((r"sp-(\d{8})", "ymd8"), (r"/[a-z]{2,3}(\d{6})(?:[^\d]|$)", "ymd6"),
                     (r"nr(\d{6})", "ymd6"), (r"/(\d{6})-", "ymd6"), (r"wil(\d{6})", "ymd6")):
        m = re.search(pat, url)
        if m:
            s = m.group(1)
            if fmt == "ymd6":
                s = "20" + s
            if 2024 <= int(s[:4]) <= 2027 and 1 <= int(s[4:6]) <= 12 and 1 <= int(s[6:8]) <= 31:
                return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return None


def date_from_text(text):
    m = re.search(rf"({MONTHS})\s+(\d{{1,2}}),\s+(20\d\d)", text[:3000])
    if m:
        return f"{m.group(3)}-{MONTH_NUM[m.group(1)]:02d}-{int(m.group(2)):02d}"
    return None


def extract(resp, url):
    """Return (title, text)."""
    ctype = resp.headers.get("content-type", "")
    if url.lower().endswith(".pdf") or "pdf" in ctype:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(resp.content))
        text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
        return url.rsplit("/", 1)[-1], text
    resp.encoding = "utf-8"
    soup = BeautifulSoup(resp.text, "html.parser")
    title = (soup.find("h1") or soup.find("title"))
    title = title.get_text(" ", strip=True) if title else url
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()
    body = soup.find("article") or soup.find("main") or soup.body or soup
    paras = [p.get_text(" ", strip=True) for p in body.find_all(["p", "h2", "h3", "li", "blockquote"])]
    text = "\n\n".join(p for p in paras if len(p) > 1)
    return title, text


def slug(url):
    s = re.sub(r"\.(htm|html|pdf)$", "", url.rstrip("/").rsplit("/", 1)[-1])
    return re.sub(r"[^a-zA-Z0-9-]+", "-", s)[:60]


def read_seeds():
    seeds, lists = [], []
    for line in SEEDS.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if parts[0] == "LIST":
            lists.append(tuple(parts[1:4]))
        else:
            seeds.append((parts[0], parts[1]))
    return seeds, lists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2025-01-01")
    ap.add_argument("--pause", type=float, default=1.0)
    args = ap.parse_args()

    seeds, lists = read_seeds()
    urls = {u: who for who, u in seeds}

    # crawl listing pages for more links
    for who, list_url, pattern in lists:
        try:
            r = get(list_url)
        except Exception as e:
            print("list failed", list_url, e)
            continue
        found = 0
        if r.status_code == 200:
            base = "/".join(list_url.split("/")[:3])
            for a in BeautifulSoup(r.text, "html.parser").find_all("a", href=True):
                if re.search(pattern, a["href"]):
                    href = a["href"] if a["href"].startswith("http") else base + a["href"]
                    if href not in urls:
                        urls[href] = who
                        found += 1
        print(f"list {who}: {r.status_code}, {found} extra links from {list_url}")
        time.sleep(args.pause)

    print(f"\n{len(urls)} pages to fetch\n")
    saved, skipped_old, failed = 0, 0, []
    counts = {}
    for url, who in urls.items():
        d = date_from_url(url)
        if d and d < args.since:
            skipped_old += 1
            continue
        try:
            r = get(url)
        except Exception as e:
            failed.append((url, str(e)[:60]))
            continue
        if r.status_code != 200:
            failed.append((url, r.status_code))
            continue
        try:
            title, text = extract(r, url)
        except Exception as e:
            failed.append((url, "extract: " + str(e)[:60]))
            continue
        d = d or date_from_text(text) or "unknown"
        if d != "unknown" and d < args.since:
            skipped_old += 1
            continue
        if len(text.split()) < 150:
            failed.append((url, f"only {len(text.split())} words (maybe video or JS page)"))
            continue
        path = OUT / who / f"{d}-{slug(url)}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"TITLE: {title}\nDATE: {d}\nURL: {url}\n\n{text}", encoding="utf-8")
        saved += 1
        counts[who] = counts.get(who, 0) + 1
        time.sleep(args.pause)

    print(f"saved {saved}, skipped {skipped_old} older than {args.since}")
    print("by speaker:", counts)
    if failed:
        print("\nproblems:")
        for f in failed:
            print("  ", f)


if __name__ == "__main__":
    main()
