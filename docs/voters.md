# Voter list (PROVISIONAL, verify before use)

Compiled from news coverage, not from the Fed. The authoritative list is the "Voting for / against" paragraph in each FOMC statement. Running `src/ingest_fed.py` parses that into `corpus/votes.json`. Compare the two and fix this file.

## 2026 voters as reported

Chair: Kevin Warsh (reported as chair since May 22, 2026)
Vice Chair: John C. Williams (NY Fed)
Governors: Michael Barr, Michelle Bowman, Lisa Cook, Philip Jefferson, Jerome Powell, Christopher Waller
Rotating presidents: Beth Hammack (Cleveland), Neel Kashkari (Minneapolis), Lorie Logan (Dallas), Anna Paulson (Philadelphia)

## Reported decisions and dissents (secondary sources, conflicting in places)

- Target range 3.75% to 4.00% after a 25bp hike at the Sep 16 meeting (reported as the first hike in three years)
- Oct 28: hold, reported 10-2, with Hammack and Cook dissenting in favor of a 25bp hike (Fox Business)
- Dec 8-9: next meeting; CME FedWatch about 73% for a hike as of Oct 27 (Kiplinger live blog)
- One tracker (fattail.ai) reports earlier 2026 dissents by Miran (dovish), Waller (Jan, dovish), and Hammack, Kashkari, Logan (hawkish). It lists Sep as 12-0 and Powell as a voting governor. Miran is not in its voter list. These need checking against the statements.

## To verify against the Fed's own statements

1. Who actually voted at each meeting, and the Miran and Powell status
2. Exact dissent direction and wording at Apr, Jul, Sep and Oct
3. Whether Cook really dissented hawkishly in October (only one source so far)
4. Whether Sep was unanimous

Do not build agent profiles from this page. Build them from `corpus/votes.json` and the primary texts.
