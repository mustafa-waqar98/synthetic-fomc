"""Add the newest FOMC minutes to the auto data pack, but only once they were public.

    python src/build_pack_news.py --meeting 2026-12-09 --known-on 2026-11-30

Why: the hand-written news section of the pack stops on the day it was written, and the minutes
are the Committee's own account of where it stands. The October minutes (out 18 Nov) say almost
all participants saw further hikes as appropriate, which a model that stops at the 28 Oct
statement cannot know.

Rules
  - Minutes of meeting M count as public from M + 21 days (the Fed's standard lag; 28 Oct -> 18 Nov).
    Before that date nothing is added, so a back-test with an early --known-on stays leak-free.
  - Only the policy-discussion paragraphs are taken (what participants said about the current
    meeting and the path ahead). Financial-stability, staff and market-desk sections are left out.
  - Runs after build_pack_numbers.py, which rewrites the auto pack; this appends one marked block
    and is safe to re-run (it replaces its own block).
The elicit leak scan and market blinding still run over the result before any money is spent.
"""
import argparse
import re
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guards
import ingest_fed as fed

ROOT = fed.ROOT
BEGIN, END = "<!-- minutes:begin -->", "<!-- minutes:end -->"
LAG_DAYS = 21
START = re.compile(r"Participants acknowledged that inflation", re.I)
STOP = re.compile(r"Committee Policy Action|^Voting for this action|^Votes? for this action", re.I)


def released(meeting):
    return date.fromisoformat(meeting) + timedelta(days=LAG_DAYS)


def minutes_text(meeting):
    p = fed.CORPUS / "minutes" / f"{meeting}.txt"
    if p.exists():
        return p.read_text(encoding="utf-8")
    html = fed.fetch(f"https://www.federalreserve.gov/monetarypolicy/fomcminutes{fed.ymd(meeting)}.htm")
    if not html:
        return None
    text = fed.html_to_text(html)
    fed.save(p, text)
    return text


def policy_paragraphs(text):
    paras = [re.sub(r"\s+", " ", p).strip() for p in text.split("\n\n")]
    start = next((i for i, p in enumerate(paras) if START.search(p)), None)
    if start is None:
        return []
    out = []
    for p in paras[start:]:
        if STOP.search(p) or p.startswith("It was agreed that the next meeting"):
            break
        out.append(p)
    # the first paragraph carries a heading glued on by the page; drop everything before the sentence
    out[0] = out[0][START.search(out[0]).start():]
    return out


def blind(paras):
    """Drop every sentence the market filter would flag (the minutes quote market pricing in places).
    Returns the cleaned paragraphs and how many sentences were removed."""
    kept, dropped = [], 0
    for p in paras:
        sents = re.split(r"(?<=[.;])\s+(?=[A-Z])", p)
        good = [x for x in sents if not guards.find_market(x)]
        dropped += len(sents) - len(good)
        if good:
            kept.append(" ".join(good))
    return kept, dropped


def build(meeting, known_on):
    cut = date.fromisoformat(known_on)
    pick = [m for m in fed.MEETINGS if m < meeting and released(m) <= cut]
    if not pick:
        return None
    m = max(pick)
    text = minutes_text(m)
    if not text:
        return None
    paras, dropped = blind(policy_paragraphs(text))
    if not paras:
        return None
    if dropped:
        print(f"removed {dropped} sentence(s) that quote market pricing (market blinding)")
    head = f"## FOMC minutes of the {m} meeting (released {released(m).isoformat()}): the policy discussion"
    return "\n".join([BEGIN, head, ""] + [f"- {p}" for p in paras] + ["", END, ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meeting", required=True)
    ap.add_argument("--known-on", required=True)
    args = ap.parse_args()
    auto = ROOT / "data" / "packs" / "auto" / f"{args.meeting}.md"
    base = auto.read_text(encoding="utf-8") if auto.exists() else ""
    base = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n?", "", base, flags=re.S).rstrip() + "\n"
    block = build(args.meeting, args.known_on)
    if not block:
        print(f"no minutes public on {args.known_on} that are not already in the pack; nothing added")
        auto.write_text(base, encoding="utf-8")
        return
    auto.write_text(base + "\n" + block, encoding="utf-8")
    print(f"added minutes block ({len(block.split())} words) to {auto.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
