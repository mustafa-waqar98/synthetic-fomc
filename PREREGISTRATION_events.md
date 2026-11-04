# Pre-registration: dissents, event volatility and the options view

Written before any event-study code was run on real data. Committed to git; the commit time is the timestamp.
Changes after seeing results go in a dated addendum at the bottom, never as edits to this text.

## Question

The decision is priced efficiently by the market (see the scorecard). Is the *event* priced efficiently? That is,
does the split in the Committee tell us something about how big the market reaction will be, and whether the
volatility the market charges for the meeting is too high or too low?

## Scope boundary (protects the FIN552 proposal)

The FIN552 proposal ("The Pre-FOMC Announcement Drift After 2020") fixes its own 2020 to 2026 test, to be run once.
Nothing here estimates that drift. Specifically:

- No signed S&P 500 return over any window that ends before the 2:00 pm release is computed or reported for 2020 onward.
- The outcomes below are absolute moves and changes in volatility measured on the decision day and the day after,
  not the signed pre-announcement return that the proposal tests.
- Anything touching the proposal's own test waits until the proposal is frozen and run.

## Data (all public or Bloomberg, no model output)

Daily closes: VIX (FRED VIXCLS), 2-year and 10-year Treasury yields (FRED DGS2, DGS10), S&P 500 (Stooq or Yahoo).
Meetings and dissents: the 167 meetings 2006-01-31 to 2026-10-28 already in `app/data/dissents.json`.
Committee state: the 20-year model's committee desired move (`app/data/ideal.json`).

## Variables

- Decision day d = the statement date. Previous trading day p. Next trading day n.
- Excess move = absolute move on d (or from p to n) minus the average absolute move on ordinary days
  (non-meeting days) over the previous 60 trading days. This removes the volatility regime.
- Outcomes: excess |2y yield change| (bp), excess |S&P log return| (bp), change in VIX from p to d (points).
- Dissents = number of dissenting votes at the meeting. Rate move = size of the decision in 25bp steps.
- Controls: size of the rate move, log VIX on p (standardised).

## Hypotheses (one-sided, in advance)

- H1. More dissents mean a bigger excess move in the 2-year yield and in the S&P 500 (positive coefficient on dissents).
- H2. More dissents mean a smaller VIX drop on the decision day, i.e. a less negative change in VIX (positive coefficient).
- H3. The Fed put. The vol response to a split vote depends on the Committee's desired move: in dovish states the VIX
  drop is larger (the interaction of dissents and the desired move is positive for the VIX change).

## Tests and decision rules

OLS with heteroskedasticity-robust (HC1) standard errors, plus a permutation test that shuffles dissent counts within VIX terciles
(10,000 shuffles). Significance 5%, one-sided, Holm-adjusted across H1 to H3. Every result is reported, including nulls.
The sample is split pre-2020 and 2020 onward only to report stability, not to choose a specification.
A null result is a result: it means the split vote carries no information about the reaction.

## The options layer

From the same data, scenario moves: the average excess move by outcome (hold, hike, cut) and by dissent bucket (0, 1, 2 or more).
Model value of a straddle across the meeting = sum over scenarios of probability times expected absolute move, using the
December probabilities that were registered in `forecasts/`. Market value = event variance backed out of implied
volatilities for expiries on either side of the meeting (`src/event_variance.py`), entered from Bloomberg on the day.
The gap between the two is the rich/cheap signal. It is a hypothesis for a trade idea, not a recommendation.

## Live test

On December 8 the Bloomberg inputs (implied vol for the expiries either side of December 9, VIX, the 2-year yield) are recorded
before the meeting, and on December 10 the realized outcome is recorded next to the prediction. This is the only clean out-of-sample test.

## Addenda

(none yet)
