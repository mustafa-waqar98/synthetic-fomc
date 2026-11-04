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

### Addendum 1 (2026-11-03, written before any intraday data has been pulled or looked at)

Why: the daily test above (run once, as registered) found no link between dissents and the reaction. H1 to H3 all had Holm-adjusted p above 0.4, and
the test could only detect about 1bp of 2-year yield move or 23bp of S&P move per dissent. Daily closes mix the 2pm news with five hours of other
news, so the test was low-powered by construction. The result stands as the answer to H1 to H3 and is not re-run.

New outcome, measured only after the release, so it does not overlap the FIN552 pre-announcement window:

- Release time r: taken from the public meeting calendar (14:00 or 14:15 Eastern, depending on the year).
- Instrument: SPY (WRDS TAQ), 1-minute prices. ES futures from Bloomberg as a cross-check where available.
- R30 = |log return from r to r + 30 minutes|, in bp. RV30 = realized volatility from 1-minute returns over the same 30 minutes.
- Excess = the outcome minus the average of the same clock-time window (r to r + 30 minutes) on the previous 60 ordinary trading days.
  This removes time-of-day effects and the volatility regime.
- Predictors and controls unchanged: dissents, size of the rate move, log VIX on the previous day.

Hypotheses (one-sided, primary):

- H4. More dissents mean a larger excess R30.
- H5. More dissents mean a larger excess RV30.

Secondary (exploratory, reported but not part of the Holm family): H6. The signed post-release return falls with the number of hawkish dissents and
rises with the number of dovish ones. This uses signed returns only after the release; no pre-release window is touched.

Same rules as above: OLS with HC1 errors, permutation test within VIX terciles (10,000 shuffles), Holm across H4 and H5, all results reported.
The same pre-2020 and 2020 onward split is shown for stability only. Meetings without clean intraday data are dropped and counted, not imputed.
The code is written and frozen before the data is loaded; the test is run once.

### Addendum 2 (2026-11-03, written before any intraday data has been loaded)

Why: the WRDS account is not subscribed to the TAQ millisecond tables from 2018 onward (permission denied for schema taqm_2018), so SPY
minute bars are not available for the full sample. The ES futures one-minute bars (Databento, ES.v.0) were already downloaded for the FIN552 project and cover June 2010 onward.

Changes to Addendum 1, and nothing else:

- Instrument: ES futures (front contract by volume), not SPY. The release time, windows (R30, RV30, signed return), baseline (the same clock window on the previous
  60 ordinary days), predictors, tests and decision rules are exactly as in Addendum 1.
- Sample: meetings from June 2010 onward (about 130), not from 2006.
- Roll rule: a window is dropped if the futures contract id changes between one minute before the release and 30 minutes after it. The same rule applies to baseline days.
- Release times: the calendar lists 14:15 for all 2006 to 2012 meetings and marks every time unverified. Before the test is run, `--check-times` compares each listed time with the
  minute of peak ES volume (volume only, no returns). Any meeting where the two disagree by more than three minutes is reviewed against the Fed's own release timestamp
  and corrected or dropped. Corrections are made before the test is run and logged here.
- SPY from WRDS is not used. The code for it stays in the repo, unused.

### Addendum 3 (2026-11-03, written before the real intraday test has been run)

The release-time check in Addendum 2 (compare the listed time with the minute of peak volume) was run once and is too crude: for 2013 onward the busiest
minute near the release is usually the start of the press conference at 14:30, not the statement. It flagged 85 of about 130 meetings, mostly for that reason, so the
flags carry no information about the listed times.

Replacement, still using volume only and no returns: for each meeting, the volume spike (busiest of the bars labelled t-1 to t+2 divided by the median bar volume
in the 35 minutes before) is computed at the three candidate times 12:30, 14:00 and 14:15. A meeting is confirmed if the listed time has the sharpest spike and the ratio is at least 3.
It is changed if another candidate has a ratio of at least 3 and at least 1.5 times the listed one; the detected time is then used. Otherwise it is unclear and the meeting is dropped.
The test code applies this automatically and reports how many meetings were confirmed, changed and dropped. Nothing else in the registered design changes.

### Addendum 4 (2026-11-03, written after seeing the release-time check output, which used volume only, and before any return data was used)

The check in Addendum 3 confirmed the listed time for 112 of 130 meetings and showed that several 2012 meetings were released at 12:30 rather than 14:15. It also showed that 14:00 and
14:15 cannot be told apart by a volume spike (the two windows are 15 minutes apart), and two post-2013 meetings (2018-11-08, 2026-03-18) were moved to 14:15 on thin margins.
Refinement: for meetings from 2013-03-01 onward the only candidate is 14:00 (statements have been at 2:00 pm since the 2013 change); such a meeting is confirmed if its spike ratio is at least 3 and
unclear, so dropped, otherwise. Before March 2013 the three candidates and the rule of Addendum 3 apply unchanged. Nothing else changes.
