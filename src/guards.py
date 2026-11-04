"""Guardrails shared by the elicitation and Monte Carlo scripts.

1. Leakage scan: no date after the information cutoff may appear in what the model reads,
   except in lines that announce a scheduled release ("due", "scheduled", "upcoming").
2. Market blinding: the model must not see market-implied odds for the meeting, otherwise
   "model vs market" would just be the market twice.
3. Fingerprint: a short hash of everything the model reads plus the prompt and model name.
   Results are stored under that hash, so runs made with different inputs never get mixed.
4. Spend ledger: every paid run appends its real token usage to outputs/spend_ledger.jsonl,
   and scripts refuse to start or stop early when the running total would pass the budget.
"""
import hashlib
import json
import re
import time
from datetime import date
from pathlib import Path

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
WORD = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+(\d{1,2})(?:-\d{1,2})?(?:,\s*(20\d\d))?\b")
FORWARD = re.compile(r"\b(due|scheduled|upcoming|will be released|next meeting|is set for)\b", re.I)
MARKET = re.compile(r"fedwatch|\bwirp\b|market[- ]implied|implied probabilit|futures (?:imply|price|show)|"
                    r"\bpriced (?:in|for)\b|\bodds\b|traders (?:see|expect|bet)", re.I)


def find_leaks(text, cutoff, allow=()):
    """Lines mentioning a date after `cutoff` (YYYY-MM-DD). Dates in `allow` are fine."""
    cut = date.fromisoformat(cutoff)
    allow = {date.fromisoformat(a) for a in allow}
    bad = []
    for line in text.splitlines():
        if FORWARD.search(line):
            continue
        found = []
        for y, m, d in ISO.findall(line):
            try:
                found.append(date(int(y), int(m), int(d)))
            except ValueError:
                pass
        # a date without a year belongs to the year of the line's own source date if it has one
        ctx_year = max(found).year if found else cut.year
        for mon, d, y in WORD.findall(line):
            try:
                found.append(date(int(y) if y else ctx_year, MONTHS[mon[:3].lower()], int(d)))
            except ValueError:
                pass
        if any(f > cut and f not in allow for f in found):
            bad.append(line.strip()[:160])
    return bad


def find_market(text):
    return [l.strip()[:160] for l in text.splitlines() if MARKET.search(l)]


def fingerprint(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:10]


class Ledger:
    def __init__(self, root):
        self.path = Path(root) / "outputs" / "spend_ledger.jsonl"
        self.path.parent.mkdir(exist_ok=True)

    def total(self):
        if not self.path.exists():
            return 0.0
        return sum(json.loads(l)["cost"] for l in self.path.read_text().splitlines() if l.strip())

    def add(self, script, asof, tok_in, tok_out, cost):
        if tok_in == 0 and tok_out == 0:
            return
        with self.path.open("a") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "script": script, "asof": asof,
                                "in": tok_in, "out": tok_out, "cost": round(cost, 4)}) + "\n")
