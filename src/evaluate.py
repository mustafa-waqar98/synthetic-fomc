"""Score the simulated committee against what actually happened, and against the market.

    python src/evaluate.py                      # the three holdout meetings
    python src/evaluate.py --suffix _nopriors   # the ablation runs

Holdouts are the meetings after the model's June 2026 knowledge cutoff, so it cannot have
memorized the outcomes.

Scores:
  decision      probability the model gave to what the Committee actually did, next to the market's
  log loss      -ln(probability on the actual outcome); lower is better, 0.69 = a coin flip
  dissent count average simulated dissents per meeting vs the actual count
  dissent rank  did the real dissenters rank at the top of the model's dissent probabilities
  dissent Brier squared error of each member's simulated dissent probability vs what happened (0/1)
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import build_profiles as bp  # noqa: E402  (sys.path set by running from repo root with src on path)

ROOT = bp.ROOT
HOLDOUTS = ["2026-07-29", "2026-09-16", "2026-10-28"]


def actual(meeting):
    votes = json.loads((ROOT / "corpus" / "votes.json").read_text())[meeting]
    dissenters = [a["name"].split()[-1].lower() for a in votes["against"]]
    members = [n.split()[-1].lower() for n in votes["for"]] + dissenters
    return bp.decision_label(meeting).replace("bp", "").replace(" ", "_"), dissenters, members


def market_probs():
    """Market-implied probability of a hike at each meeting (from news reports of CME FedWatch)."""
    f = ROOT / "data" / "market_probs.csv"
    out = {}
    if f.exists():
        for row in csv.DictReader(f.open()):
            out[row["meeting"]] = float(row["hike_prob"])
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    ap.add_argument("--meetings", nargs="*", default=HOLDOUTS)
    args = ap.parse_args()
    mk = market_probs()

    lines = ["# Holdout scorecard", ""]
    tot = {"model_ll": 0, "mkt_ll": 0, "n": 0, "brier": 0, "bn": 0}
    for m in args.meetings:
        f = ROOT / "outputs" / f"sim_{m}{args.suffix}.jsonl"
        if not f.exists():
            lines.append(f"{m}: no runs found ({f.name})")
            continue
        runs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        dec, dis, members = actual(m)
        N = len(runs)
        dcount = Counter(r["decision"] for r in runs)
        p_true = dcount.get(dec, 0) / N
        hike_p_model = sum(v for k, v in dcount.items() if k.startswith("hike")) / N
        actual_hike = dec.startswith("hike")
        lines.append(f"## {m}   actual: {dec.replace('_', ' ')}, {len(dis)} dissent(s): {', '.join(dis) or 'none'}   ({N} runs)")
        lines.append("")
        lines.append("| | P(hike) | P(actual decision) | log loss |")
        lines.append("|---|---|---|---|")
        eps = 0.02
        ll_m = -math.log(max(p_true, eps))
        lines.append(f"| Simulated committee | {hike_p_model:.0%} | {p_true:.0%} | {ll_m:.2f} |")
        if m in mk:
            p_mkt_true = mk[m] if actual_hike else 1 - mk[m]
            ll_k = -math.log(max(p_mkt_true, eps))
            lines.append(f"| Market (news-reported FedWatch) | {mk[m]:.0%} | {p_mkt_true:.0%} | {ll_k:.2f} |")
            tot["mkt_ll"] += ll_k
        tot["model_ll"] += ll_m
        tot["n"] += 1
        lines.append("")

        # dissent
        n_dis = [len(r["dissenters"]) for r in runs]
        avg = sum(n_dis) / N
        rate = {mem: sum(1 for r in runs if mem in r["dissenters"]) / N for mem in members}
        ranked = sorted(rate, key=lambda x: -rate[x])
        # top-k hits; members tied at the k-th rate all count, and the tie is flagged
        hit = None
        if dis:
            kth = sorted(rate.values(), reverse=True)[len(dis) - 1]
            top = [mem for mem in rate if rate[mem] >= kth]
            hit = len(set(top) & set(dis))
        brier = sum((rate[mem] - (1 if mem in dis else 0)) ** 2 for mem in members) / len(members)
        tot["brier"] += brier
        tot["bn"] += 1
        lines.append(f"Dissent: simulated average {avg:.1f} per meeting vs actual {len(dis)}. "
                     f"Real dissenters inside the top-{len(dis)} by simulated rate (ties included, so generous): {hit}/{len(dis)}. Brier {brier:.3f} "
                     f"(always saying 'no dissent' scores {len(dis) / len(members):.3f}).")
        lines.append("")
        lines.append("| member | simulated dissent rate | actual |")
        lines.append("|---|---|---|")
        for mem in ranked:
            lines.append(f"| {mem} | {rate[mem]:.0%} | {'DISSENTED' if mem in dis else ''} |")
        lines.append("")

    if tot["n"]:
        lines.insert(2, f"Average decision log loss, simulated committee: {tot['model_ll'] / tot['n']:.2f}"
                        + (f"; market: {tot['mkt_ll'] / tot['n']:.2f}" if tot["mkt_ll"] else "")
                        + f"; average dissent Brier {tot['brier'] / max(tot['bn'], 1):.3f}. "
                        + "Three meetings is a very small sample, so treat all of this as descriptive.")
        lines.insert(3, "")
    text = "\n".join(lines)
    print(text)
    out = ROOT / "outputs" / f"holdout_report{args.suffix}.md"
    out.write_text(text, encoding="utf-8")
    print("\nsaved", out)


if __name__ == "__main__":
    main()
