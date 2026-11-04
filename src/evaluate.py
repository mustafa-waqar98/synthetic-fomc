"""Score the simulated committee against what actually happened, against the market, and against
simple baselines that any model has to beat to be worth anything.

    python src/evaluate.py --engine mc5 --suffix _fused   # v5: 20-year model fused with the LLM (also _history, _llm)
    python src/evaluate.py --engine mc                 # v4: elicitation + Monte Carlo (outputs/mc_<asof>.json)
    python src/evaluate.py --engine chat --suffix _v3  # chat-style runs (outputs/sim_<asof>_v3.jsonl)

Holdouts are the meetings after the model's June 2026 knowledge cutoff, so it cannot have
memorized the outcomes. Note: the chat engine's Chair and voting rules were changed after
looking at these same meetings, so they are not a clean test. The December forecast is.

Scores:
  decision log loss  -ln(probability given to what the Committee did); lower is better
  dissent Brier      mean over voters of (simulated dissent probability - actual 0/1)^2
Baselines:
  market             news-reported FedWatch probability of a hike (replace with Bloomberg WIRP)
  no-dissent         every voter gets 0% dissent
  history            every voter gets their own dissent frequency over the previous meetings
"""
import argparse
import csv
import json
import math
from collections import Counter

import build_profiles as bp  # run from src/

ROOT = bp.ROOT
HOLDOUTS = ["2026-07-29", "2026-09-16", "2026-10-28"]
EPS = 0.02


def actual(meeting):
    votes = json.loads((ROOT / "corpus" / "votes.json").read_text())[meeting]
    dissenters = [a["name"].split()[-1].lower() for a in votes["against"]]
    members = [n.split()[-1].lower() for n in votes["for"]] + dissenters
    return bp.decision_label(meeting).replace("bp", "").replace(" ", "_"), dissenters, members


def history_rates(meeting, members):
    votes = json.loads((ROOT / "corpus" / "votes.json").read_text())
    rate = {}
    for m in members:
        n = d = 0
        for day, v in votes.items():
            if day >= meeting:
                continue
            names = [x.split()[-1].lower() for x in v["for"]] + [a["name"].split()[-1].lower() for a in v["against"]]
            if m in names:
                n += 1
                d += any(a["name"].split()[-1].lower() == m for a in v["against"])
        rate[m] = d / n if n else 0.0
    return rate


def market_probs():
    f = ROOT / "data" / "market_probs.csv"
    return {r["meeting"]: float(r["hike_prob"]) for r in csv.DictReader(f.open())} if f.exists() else {}


def load_chat(m, suffix):
    f = ROOT / "outputs" / f"sim_{m}{suffix}.jsonl"
    if not f.exists():
        return None
    runs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    N = len(runs)
    dc = Counter(r["decision"] for r in runs)
    members = runs[0]["final"].keys()
    return {"probs": {k: v / N for k, v in dc.items()}, "ci": {}, "n": f"{N} runs",
            "rate": {mem: sum(mem in r["dissenters"] for r in runs) / N for mem in members},
            "exp_dis": sum(len(r["dissenters"]) for r in runs) / N}


def load_mc(m, suffix, prefix="mc_"):
    f = ROOT / "outputs" / f"{prefix}{m}{suffix}.json"
    if not f.exists():
        return None
    x = json.loads(f.read_text())
    r = x["result"]
    return {"probs": r["decision_probs"], "ci": r["decision_ci90"], "n": f"{r['draws']:,} draws",
            "rate": r["dissent_rate"], "exp_dis": r["expected_dissents"], "exp_ci": r["expected_dissents_ci90"],
            "sens": x.get("sensitivity_beta", {}), "ev": x["meta"].get("evidence_verified_rate"),
            "draws_label": r.get("draws")}


def brier(rate, dis, members):
    return sum((rate.get(m, 0) - (m in dis)) ** 2 for m in members) / len(members)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["mc5", "mc", "chat"], default="mc5",
                    help="mc5 = 20-year model (+ LLM), use --suffix _fused / _history / _llm")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--meetings", nargs="*", default=HOLDOUTS)
    args = ap.parse_args()
    mk = market_probs()
    if args.engine == "mc5" and not args.suffix:
        args.suffix = "_fused"
    loader = {"mc": load_mc, "chat": load_chat, "mc5": lambda m, sfx: load_mc(m, sfx, "mc5_")}[args.engine]

    L = ["# Holdout scorecard", ""]
    T = Counter()
    for m in args.meetings:
        res = loader(m, args.suffix)
        if not res:
            L.append(f"{m}: no results for engine {args.engine}{args.suffix}\n")
            continue
        dec, dis, members = actual(m)
        p_true = res["probs"].get(dec, 0)
        p_hike = sum(v for k, v in res["probs"].items() if k.startswith("hike"))
        ci = res["ci"].get(dec)
        L.append(f"## {m}   actual: {dec.replace('_', ' ')}, {len(dis)} dissent(s): {', '.join(dis) or 'none'}   ({res['n']})")
        L.append("")
        L.append("| | P(hike) | P(actual decision) | log loss |")
        L.append("|---|---|---|---|")
        ll = -math.log(max(p_true, EPS))
        L.append(f"| Simulated committee | {p_hike:.0%} | {p_true:.0%}"
                 + (f" (90%: {ci[0]:.0%} to {ci[1]:.0%})" if ci else "") + f" | {ll:.2f} |")
        T["model_ll"] += ll
        T["n"] += 1
        if m in mk:
            pk = mk[m] if dec.startswith("hike") else 1 - mk[m]
            llk = -math.log(max(pk, EPS))
            L.append(f"| Market (news-reported FedWatch) | {mk[m]:.0%} | {pk:.0%} | {llk:.2f} |")
            T["mkt_ll"] += llk
            T["mkt_n"] += 1
        L.append("")
        hist = history_rates(m, members)
        b_model, b_none, b_hist = brier(res["rate"], dis, members), brier({}, dis, members), brier(hist, dis, members)
        T["b_model"] += b_model
        T["b_none"] += b_none
        T["b_hist"] += b_hist
        kth = sorted(res["rate"].get(x, 0) for x in members)[-len(dis)] if dis else None
        hits = sum(res["rate"].get(x, 0) >= kth for x in dis) if dis else None
        L.append(f"Dissents: expected {res['exp_dis']:.1f}"
                 + (f" (90%: {res['exp_ci'][0]:.1f} to {res['exp_ci'][1]:.1f})" if res.get("exp_ci") else "")
                 + f" vs actual {len(dis)}. Real dissenters in the model's top {len(dis)} (ties count): {hits if dis else 'n/a'}"
                 + (f"/{len(dis)}" if dis else "") + ".")
        L.append(f"Dissent Brier: model {b_model:.3f}, no-dissent baseline {b_none:.3f}, own-history baseline {b_hist:.3f}.")
        L.append("")
        L.append("| member | model dissent prob | own history | actual |")
        L.append("|---|---|---|---|")
        for x in sorted(members, key=lambda y: -res["rate"].get(y, 0)):
            L.append(f"| {x} | {res['rate'].get(x, 0):.0%} | {hist[x]:.0%} | {'DISSENTED' if x in dis else ''} |")
        if res.get("sens"):
            L.append("")
            L.append("Sensitivity to the common-shock strength: " + "; ".join(
                f"beta {b}: P(actual) {s['decision_probs'].get(dec, 0):.0%}, dissents {s['expected_dissents']:.1f}"
                for b, s in res["sens"].items()))
        if res.get("ev") is not None:
            L.append(f"Evidence quotes verified word for word: {res['ev']:.0%}.")
        L.append("")

    if T["n"]:
        n = T["n"]
        head = [f"Engine: {args.engine}{args.suffix}. Meetings scored: {n}. This is a tiny sample; read it as descriptive.", "",
                "| | decision log loss | dissent Brier |", "|---|---|---|",
                f"| Simulated committee | {T['model_ll'] / n:.2f} | {T['b_model'] / n:.3f} |"]
        if T["mkt_n"]:
            head.append(f"| Market | {T['mkt_ll'] / T['mkt_n']:.2f} | n/a |")
        head += [f"| No-dissent baseline | n/a | {T['b_none'] / n:.3f} |",
                 f"| Own-history baseline | n/a | {T['b_hist'] / n:.3f} |", ""]
        L[2:2] = head
    text = "\n".join(L)
    print(text)
    out = ROOT / "outputs" / f"holdout_report_{args.engine}{args.suffix}.md"
    out.write_text(text, encoding="utf-8")
    print("\nsaved", out)


if __name__ == "__main__":
    main()
