"""Pull SPY one-minute bars around the FOMC release from TAQ. Run this on WRDS (Cloud or Jupyter terminal), not here.

    python wrds_spy_minutes.py --probe             one day, prints the column map and the first rows, then stops
    python wrds_spy_minutes.py --dry-run           print the SQL only
    python wrds_spy_minutes.py --out spy_minutes   full run, resumable (finished days are skipped), takes hours

For every trading day since 2006 it records, for each minute between 12:00 and 15:50 Eastern, the last SPY trade price in that
minute (bucket m covers [m, m+1)) and the number of trades. Ordinary days are needed as the baseline for the excess-move calculation.
Output: <out>/spy_minutes_<year>.csv with columns date, mn (minute of day, 14:00 = 840), px, n.
Copy the folder to data/events/spy_minutes/ in the synthetic-fomc repo (do NOT commit it: TAQ is licensed; it is gitignored).
Copied from the pre-FOMC drift scripts: schema and column look-ups, no percent signs in SQL (the WRDS driver reads them as parameters).
"""
import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd

START, END = "2006-01-01", time.strftime("%Y-%m-%d")
FROM_T, TO_T = "12:00", "15:50"
PROBE_DAY = "2018-06-13"
SCHEMAS = ["taqmsec", "taq"]
CANDIDATES = {"time": ["time_m", "time"], "price": ["price"], "size": ["size"], "corr": ["tr_corr", "corr"],
              "root": ["sym_root", "symbol"], "suffix": ["sym_suffix"], "seq": ["tr_seqnum"]}
REQUIRED = ["time", "price", "size", "corr", "root"]
DEFAULT_MAP = {"time": "time_m", "price": "price", "size": "size", "corr": "tr_corr", "root": "sym_root", "suffix": "sym_suffix", "seq": "tr_seqnum"}


def build_sql(schema, table, m):
    suffix = "and %s is null" % m["suffix"] if m.get("suffix") else ""
    seq_col = ", %s as sq" % m["seq"] if m.get("seq") else ", 0 as sq"
    return f"""
with t as (
  select {m['time']} as tm, {m['price']} as px{seq_col}
  from {schema}.{table}
  where {m['root']} = 'SPY' {suffix}
    and cast({m['corr']} as text) in ('0', '00')
    and {m['price']} > 0 and {m['size']} > 0
    and {m['time']} >= time '{FROM_T}' and {m['time']} < time '{TO_T}'
),
b as (select (extract(hour from tm) * 60 + extract(minute from tm))::int as mn, tm, px, sq from t),
c as (select mn, count(*) as n from b group by mn)
select distinct on (b.mn) b.mn, b.px, c.n
from b join c on c.mn = b.mn
order by b.mn, b.tm desc, b.sq desc
"""


def list_days(db, schema):
    sql = ("select table_name from information_schema.tables where table_schema = '%s' and table_name ~ '^ctm?_[0-9]{8}$'" % schema)
    days = {}
    for n in db.raw_sql(sql)["table_name"].tolist():
        mo = re.fullmatch(r"ctm?_(\d{4})(\d{2})(\d{2})", n)
        if mo:
            days["%s-%s-%s" % mo.groups()] = n
    return days


def resolve_columns(db, schema, table):
    have = set(db.raw_sql("select column_name from information_schema.columns where table_schema = '%s' and table_name = '%s'" % (schema, table))["column_name"].str.lower())
    m = {k: next(o for o in v if o in have) for k, v in CANDIDATES.items() if any(o in have for o in v)}
    missing = [k for k in REQUIRED if k not in m]
    if missing:
        raise RuntimeError("columns not found in %s.%s for %s. Present: %s" % (schema, table, missing, sorted(have)))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="spy_minutes")
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=END)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(build_sql("taqmsec", "ctm_%s" % PROBE_DAY.replace("-", ""), DEFAULT_MAP))
        return
    import wrds
    db = wrds.Connection()
    day_map = {}
    for s in reversed(SCHEMAS):
        for d, t in list_days(db, s).items():
            day_map[d] = (s, t)
    days = sorted(d for d in day_map if a.start <= d <= a.end)
    print("trading days found: %d (%s to %s)" % (len(days), days[0], days[-1]))
    if a.probe:
        s, t = day_map[PROBE_DAY]
        m = resolve_columns(db, s, t)
        print("table:", s, t, "\ncolumn map:", m)
        df = db.raw_sql(build_sql(s, t, m))
        print(len(df), "minute rows\n", df.head(8).to_string(), "\n...\n", df[(df.mn >= 838) & (df.mn <= 845)].to_string())
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cur_year, done = None, set()
    for i, d in enumerate(days):
        y = int(d[:4])
        f = out / ("spy_minutes_%d.csv" % y)
        if y != cur_year:
            cur_year = y
            done = set(pd.read_csv(f, usecols=["date"])["date"]) if f.exists() else set()
        if d in done:
            continue
        s, t = day_map[d]
        try:
            m = resolve_columns(db, s, t)
            df = db.raw_sql(build_sql(s, t, m))
        except Exception as e:
            print("FAILED", d, str(e)[:160], file=sys.stderr)
            continue
        df.insert(0, "date", d)
        df.to_csv(f, mode="a", header=not f.exists(), index=False)
        if i % 50 == 0:
            print(i, "of", len(days), d, flush=True)
    print("done")


if __name__ == "__main__":
    main()
