# synthetic-fomc

A simulated Federal Reserve committee built from LLM agents, compared against what the market is pricing.

Built for the TenGen Week 4 AI showcase (Nov 3 to Nov 8, 2026).

## The question

If you give an LLM agent a Fed voter's real public statements and ask it to vote on the next meeting, and you do that for the whole committee hundreds of times, does the resulting distribution of outcomes differ from what fed funds futures and rate options are pricing? Where it does, what is the cheapest option structure that expresses the difference?

The goal is not to claim the model beats the market. It is a disciplined way to generate scenario probabilities, find disagreement with pricing, and test that honestly out of sample.

## How it works

1. **Corpus.** FOMC statements, minutes, press conference transcripts and voter speeches, pulled from public Fed sources and stored with dates.
2. **Profiles (text layer).** An LLM reads each voter's material and extracts a structured reaction function: how much weight they put on inflation, labor, oil, financial conditions and balance sheet policy. Every extracted claim keeps a verbatim quote, and each quote is checked against the source text to catch invented ones.
3. **Simulation.** Each run plays out one meeting: the committee sees the same data pack (CPI, jobs, oil, financial conditions), debates, and votes. Output is the decision, the dissent count, and the statement tone. One structured call per run keeps cost low. Many runs per scenario, and the spread is reported, not just the average.
4. **Market comparison.** The model's distribution is set against market-implied probabilities (Bloomberg WIRP, fed funds futures, SOFR options).
5. **Trade layer.** Disagreements are mapped to illustrative option structures with payoff diagrams. These are examples, not claimed edge.
6. **Dashboard (Streamlit).** Committee cards with quotes, outcome distributions, model vs. market, trade ideas, and a limits tab.

## Validation

- **Holdouts.** The July, September and October 2026 meetings, which fall after the simulating model's knowledge cutoff, so it cannot have memorized the outcomes. Only three meetings, and we say so.
- **Variance.** Spread across runs, and sensitivity to small prompt changes.
- **Quote check.** Share of extracted quotes that verify against source text.
- **Ablation.** Grounded agents vs. ungrounded agents. Does the grounding actually change anything?
- **Live forecast.** A timestamped December forecast committed before the event.

## Limits

- Three clean holdout meetings is a small sample.
- LLM outputs vary run to run; we report distributions for that reason.
- The market is the benchmark. Disagreement is a hypothesis, not a signal.
- The cutoff date of whichever model runs the simulations has to be confirmed before the holdout results mean anything.
- Bloomberg terminal exports stay out of the repo (data license). Only derived numbers are committed.

## Budget

Hard cap of $5 on API spend. Heavy reasoning work (profile design, code) happens in the assistant chat, not through the API. Bulk simulation runs use one compact call per run and a small model. A cost estimate is computed before any large run.

## Layout

```
corpus/            Fed texts, dated
profiles/          extracted voter profiles with verified quotes
src/               ingest, profiles, simulate, market, trades
app/               Streamlit dashboard
data/processed/    derived market data (committed)
data/bloomberg_raw terminal exports (not committed)
docs/              methodology, Bloomberg pull list
outputs/           simulation results
.github/workflows/ nightly refresh
```

## Status

- [ ] Repo and scaffold
- [ ] Voter list and corpus
- [ ] Voter profiles with verified quotes
- [ ] Bloomberg snapshot
- [ ] Simulation engine
- [ ] Holdout runs (Jul, Sep, Oct)
- [ ] Market comparison
- [ ] Dashboard
- [ ] Nightly job
- [ ] December forecast
