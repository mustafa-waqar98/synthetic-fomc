"""Turn each voter's speeches into dated, quote-backed claims.

For every document by a voter, ask the model to pull out the speaker's own views on a
fixed set of dimensions, each with an exact quote. Every quote is then checked against
the source text, and any quote that is not found word for word is thrown away. That
check is the main defense against made-up quotes.

Because each claim carries the date of its source, a profile "as of" any meeting date is
just the claims dated before that meeting. No second model call needed, and no leakage
from later speeches into earlier meetings.

Usage (run on your machine, needs ANTHROPIC_API_KEY in .env):

    python src/extract_claims.py --dry-run          # counts words and estimates cost, no API calls
    python src/extract_claims.py --members hammack  # one member first, to check quality
    python src/extract_claims.py                    # everyone

Output: profiles/claims/<member>/<docid>.json
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
OUT = ROOT / "profiles" / "claims"

VOTERS = ["warsh", "powell", "jefferson", "barr", "bowman", "cook", "waller",
          "williams", "hammack", "kashkari", "logan", "paulson"]
CHAIR_SWITCH = "2026-05-22"   # Warsh became Chair; before this the press conference is Powell's

# Price per million tokens for prompts under 100K tokens. CHECK THESE on the Anthropic pricing page.
PRICE_IN, PRICE_OUT = 0.10, 0.50
DEFAULT_MODEL = "claude-haiku-5-5"
CHUNK_WORDS = 5000

DIMENSIONS = """
inflation_concern      -2 not worried about inflation ... +2 very worried, wants a forceful response
labor_concern          -2 sees the labor market as strong/tight, not a worry ... +2 very worried about labor weakness
supply_shock_response  -2 look through supply shocks (oil, tariffs) ... +2 respond to them / worried about repeated shocks
policy_bias            -2 favors cutting rates ... 0 hold ... +2 favors hiking rates (their own preferred direction now)
policy_restrictiveness -2 sees policy as accommodative/too loose ... +2 sees policy as very restrictive/too tight
guidance_preference    -2 avoids forward guidance, purely data dependent ... +2 favors explicit guidance on the path
balance_sheet          -2 wants a smaller balance sheet ... +2 wants a larger one / more asset purchases
other                  anything else clearly informative about how they would vote (stance may be null)
""".strip()

SYSTEM = f"""You extract a central banker's own stated views from their speech, for a research project.

Rules:
- Only views the SPEAKER holds. Ignore background, thanks, jokes, descriptions of other people's views, and generic textbook statements.
- Each claim needs a dimension, an integer stance on the scale (or null if not scorable), and an EXACT quote copied word for word from the text, at most 45 words. Never paraphrase inside the quote, never join separate sentences with "...".
- Add a short note (max 15 words) saying what the claim shows.
- Return at most 12 claims, the most informative ones. Return fewer, or none, if the text has little.
- Output ONLY valid JSON, no other text, in this shape:
{{"claims":[{{"dimension":"inflation_concern","stance":2,"quote":"...","note":"..."}}]}}

Dimensions and scales:
{DIMENSIONS}
"""


def norm(s):
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


def verify(quote, source_norm):
    q = norm(quote).strip(" .,;:\"'")
    if len(q) < 20 or "..." in q or "…" in q:
        return False
    return q in source_norm


def chair_only(text):
    """Keep only the Chair's turns from a press conference transcript."""
    blocks = re.split(r"\n(?=(?:CHAIR(?:MAN|WOMAN)?|[A-Z][A-Z .'\-]{2,30})\s+[A-Z]*\.\s)", text)
    keep = [b for b in blocks if re.match(r"CHAIR(?:MAN|WOMAN)?\s", b.strip())]
    return "\n\n".join(keep) if keep else text


def header_date(text, fallback):
    m = re.search(r"^DATE:\s*(\d{4}-\d{2}-\d{2})", text, re.M)
    return m.group(1) if m else fallback


def is_copy(path):
    """macOS / iCloud sync conflicts create 'name 2.txt' copies; never treat them as new documents."""
    return " " in path.stem


def list_docs(members):
    docs = []
    for d in sorted((CORPUS / "speeches").glob("*/*.txt")):
        if is_copy(d):
            continue
        who = d.parent.name
        m = re.match(r"(\d{4})(\d{2})(\d{2})", d.stem)
        if who in members and m:
            docs.append((who, f"{m.group(1)}-{m.group(2)}-{m.group(3)}", d, "speech"))
    for d in sorted((CORPUS / "bank").glob("*/*.txt")):
        if is_copy(d):
            continue
        who = d.parent.name
        if who in members:
            text = d.read_text(encoding="utf-8")
            m = re.match(r"(\d{4}-\d{2}-\d{2})", d.name)
            date = header_date(text, m.group(1) if m else None)
            if date:
                docs.append((who, date, d, "speech"))
    for d in sorted((CORPUS / "pressconf").glob("*.txt")):
        date = d.stem
        who = "warsh" if date >= CHAIR_SWITCH else "powell"
        if who in members:
            docs.append((who, date, d, "pressconf"))
    return docs


def chunks(text):
    paras = [p for p in text.split("\n\n") if p.strip()]
    out, cur, n = [], [], 0
    for p in paras:
        w = len(p.split())
        if n + w > CHUNK_WORDS and cur:
            out.append("\n\n".join(cur))
            cur, n = [], 0
        cur.append(p)
        n += w
    if cur:
        out.append("\n\n".join(cur))
    return out


def call_model(client, model, text, who, date, mock):
    if mock:
        first = re.split(r"(?<=[.!?])\s+", text.strip())[2] if len(text) > 200 else text[:60]
        return {"claims": [{"dimension": "other", "stance": None, "quote": first[:200], "note": "mock"}]}
    user = f"Speaker: {who}. Document date: {date}.\n\nTEXT:\n{text}"
    # Plain HTTP call to the Messages API. This avoids SDK/dependency version problems.
    err = None
    for attempt in range(4):
        try:
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": client, "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json={"model": model, "max_tokens": 3000, "system": SYSTEM,
                      "messages": [{"role": "user", "content": user}]},
                timeout=120)
            if r.status_code != 200:
                err = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code in (400, 401, 403, 404):
                    break          # retrying will not help
                time.sleep(3 * (attempt + 1))
                continue
            body = r.json()
            raw = "".join(blk.get("text", "") for blk in body.get("content", []) if blk.get("type") == "text")
            if not raw.strip():
                err = f"no text in reply (stop_reason={body.get('stop_reason')}, blocks={[b.get('type') for b in body.get('content', [])]})"
                time.sleep(2 * (attempt + 1))
                continue
            a, b = raw.find("{"), raw.rfind("}")
            return json.loads(raw[a:b + 1])
        except Exception as e:
            err = repr(e)[:200]
            time.sleep(2 * (attempt + 1))
    print("  failed:", who, date, err)
    return None


def process(job, client, model, mock):
    who, date, path, kind = job
    docid = path.stem if kind == "speech" else f"pressconf-{date}"
    out = OUT / who / f"{date}-{docid}.json"
    if out.exists() and json.loads(out.read_text(encoding="utf-8")).get("complete"):
        return who, 0, 0, 0
    raw = path.read_text(encoding="utf-8")
    text = chair_only(raw) if kind == "pressconf" else raw
    src_norm = norm(text)
    kept, dropped, failed = [], 0, False
    for ch in chunks(text):
        res = call_model(client, model, ch, who, date, mock)
        if res is None:
            failed = True
            continue
        for c in res.get("claims", []):
            if isinstance(c, dict) and c.get("quote") and verify(c["quote"], src_norm):
                c["stance"] = c["stance"] if isinstance(c.get("stance"), int) and -2 <= c["stance"] <= 2 else None
                kept.append(c)
            else:
                dropped += 1
    if failed:
        return who, 0, 0, 0   # write nothing, so the next run retries this document
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"member": who, "date": date, "source": str(path.relative_to(ROOT)),
                               "claims": kept, "dropped_unverified": dropped, "complete": True},
                              indent=1), encoding="utf-8")
    return who, len(kept), dropped, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*", default=VOTERS)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true", help="fake model, for testing the plumbing")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    docs = list_docs(set(args.members))
    words = 0
    for who, date, path, kind in docs:
        t = path.read_text(encoding="utf-8")
        words += len((chair_only(t) if kind == "pressconf" else t).split())
    tok_in = int(words * 1.4) + len(docs) * 600
    tok_out = len(docs) * 900
    cost = tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT
    print(f"{len(docs)} documents, {words:,} words, about {tok_in:,} input and {tok_out:,} output tokens")
    print(f"estimated cost at ${PRICE_IN}/M in and ${PRICE_OUT}/M out: ${cost:.2f}  (check the prices!)")
    by = {}
    for who, *_ in docs:
        by[who] = by.get(who, 0) + 1
    print("documents per member:", by)
    if args.dry_run:
        return

    client = None
    if not args.mock:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=True)
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("No ANTHROPIC_API_KEY found in .env")
        client = os.getenv("ANTHROPIC_API_KEY")   # passed through as the API key

    kept = dropped = done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for who, k, d, n in ex.map(lambda j: process(j, client, args.model, args.mock), docs):
            kept, dropped, done = kept + k, dropped + d, done + n
    tot = kept + dropped
    rate = f"{kept / tot:.0%}" if tot else "n/a"
    print(f"\nprocessed {done} new documents: {kept} claims kept, {dropped} dropped as unverified (quote check pass rate {rate})")


if __name__ == "__main__":
    main()
