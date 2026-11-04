# Bloomberg pull list

Verify each ticker on the terminal. Save exports to data/bloomberg_raw/ (not committed).

## Highest priority (needed for the holdouts)

For each of the Jul, Sep and Oct 2026 meetings, the market state as of the close the day before the meeting:
- WIRP: implied probabilities of each outcome for that meeting
- Fed funds futures and SOFR futures strip
- 2y yield, 10y yield
- SPX, VIX, MOVE
- Fed funds target upper bound (FDTR Index)

Also the same snapshot for today, and the upcoming December meeting WIRP.

## Second priority

- Daily history, Jan 2025 to now: 2y and 10y yields, MOVE, VIX, SPX, EURUSD, WTI (CL1), gold
- EURUSD 1M 25-delta risk reversal and ATM implied vol
- SPX 1M and 3M skew (OMON or VOL surface)
- 10y breakeven inflation
- ECO calendar: CPI, core PCE, nonfarm payrolls, unemployment, with actual, consensus and surprise, Jan 2025 to now
- SOFR options chain around the December meeting (OMON)

## Nice to have

- Swaption vol for 1y into 2y
- Treasury futures implied vol
