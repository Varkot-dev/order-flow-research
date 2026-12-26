#!/usr/bin/env python3
"""Extract Kalshi Fed-market trades around scheduled releases from the Hugging Face
dataset TrevorJS/kalshi-trades (CC-BY-4.0), using DuckDB range reads over HTTPS.

Never calls api.elections.kalshi.com. Never downloads whole shards: DuckDB reads
only the parquet footer and the column chunks it needs. Per-shard filtered results
are cached under /tmp (raw caches only in /tmp).

Inputs (read-only):
  markets_all.csv  tickers with series_ticker in {KXFED, KXFEDDECISION} (this includes
                   the legacy FED- tickers, which carry series_ticker KXFED). Only the
                   ticker and open_time columns are used; markets opened on or after
                   2026-02-01 are dropped so nothing dated after the cutoff is used.
  releases.csv     release time = actual_release_time_utc when it is non-blank and
                   differs from scheduled_time_utc, otherwise scheduled_time_utc.
                   Only releases whose release time is 2025-01-01..2026-01-31 (UTC).
Window: [release - 30 min, release + 60 min], both edges inclusive.

Output columns: event_id, ticker, trade_time_utc, yes_price, contracts, taker_side, trade_id (source id; real fills can share a microsecond, so never dedupe on ticker and time).
yes_price is in cents (source units, integer 1..99); contracts is the source `count`.
No wallet, user or name fields exist in the source schema or output.
No price moves, returns or reactions are computed.

Usage: python3 kalshi_hf_fed_windows.py [--qc-only]
"""
import argparse
import json
import os
import sys

import duckdb
import pandas as pd

HIST = "/mnt/project-files/news-lag/historical"
MARKETS = f"{HIST}/kalshi/markets_all.csv"
RELEASES = f"{HIST}/releases.csv"
OUT = f"{HIST}/kalshi/fed_release_trades.csv.gz"
API_WINDOWS = f"{HIST}/kalshi/windows/trades_windows.csv"
CACHE = "/tmp/hf_kalshi_cache"
BASE = "https://huggingface.co/datasets/TrevorJS/kalshi-trades/resolve/main/"
N_SHARDS = 16
SERIES = ["KXFED", "KXFEDDECISION"]
DATE_LO, DATE_HI = "2025-01-01T00:00:00Z", "2026-02-01T00:00:00Z"  # hi exclusive
PRE, POST = pd.Timedelta(minutes=30), pd.Timedelta(minutes=60)


def build_inputs():
    m = pd.read_csv(MARKETS, usecols=["ticker", "series_ticker", "open_time"])
    m = m[m.series_ticker.isin(SERIES)]
    m = m[m.open_time < DATE_HI]
    tickers = m[["ticker"]].drop_duplicates()

    r = pd.read_csv(RELEASES, dtype=str, keep_default_na=False)
    sched = pd.to_datetime(r.scheduled_time_utc, utc=True)
    act = r.actual_release_time_utc.str.strip()
    use_act = (act != "") & (act != r.scheduled_time_utc)
    r["release_time"] = sched.where(~use_act, pd.to_datetime(act.where(use_act, None), utc=True))
    r["time_source"] = use_act.map({True: "actual", False: "scheduled"})
    r = r[(r.release_time >= pd.Timestamp(DATE_LO)) & (r.release_time < pd.Timestamp(DATE_HI))].copy()
    r["win_start"] = r.release_time - PRE
    r["win_end"] = r.release_time + POST
    return tickers, r.reset_index(drop=True)


def connect():
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    return con


def fetch_shards(con, tickers, rel):
    os.makedirs(CACHE, exist_ok=True)
    con.register("tk", tickers)
    lo = (rel.win_start.min()).strftime("%Y-%m-%d %H:%M:%S+00")
    hi = (rel.win_end.max()).strftime("%Y-%m-%d %H:%M:%S+00")
    for i in range(N_SHARDS):
        dst = f"{CACHE}/shard_{i:04d}.parquet"
        if os.path.exists(dst):
            continue
        url = f"{BASE}trades-{i:04d}.parquet"
        tmp = dst + ".tmp"
        # created_time range is the coarse filter; exact windows are applied later.
        con.execute(f"""
            COPY (SELECT trade_id, ticker, created_time, yes_price, count, taker_side, {i} AS shard
                  FROM read_parquet('{url}')
                  WHERE ticker IN (SELECT ticker FROM tk)
                    AND created_time >= TIMESTAMPTZ '{lo}' AND created_time <= TIMESTAMPTZ '{hi}')
            TO '{tmp}' (FORMAT PARQUET)""").fetchall()
        os.replace(tmp, dst)
        n = con.execute(f"SELECT count(*) FROM read_parquet('{dst}')").fetchone()[0]
        print(f"shard {i}: {n} coarse rows", flush=True)


def build_output(con, rel):
    w = rel[["event_id", "win_start", "win_end"]].copy()
    w["win_start"] = w.win_start.dt.tz_convert("UTC")
    w["win_end"] = w.win_end.dt.tz_convert("UTC")
    con.register("win", w)
    con.execute(f"""
        CREATE OR REPLACE TABLE out AS
        SELECT w.event_id, t.ticker, t.created_time AS ts, t.trade_id,
               t.yes_price, t.count AS contracts, t.taker_side, t.shard
        FROM read_parquet('{CACHE}/shard_*.parquet') t
        JOIN win w ON t.created_time >= w.win_start AND t.created_time <= w.win_end
        ORDER BY w.event_id, t.ticker, t.created_time, t.trade_id""").fetchall()
    con.execute(f"""
        COPY (SELECT event_id, ticker,
                     strftime(ts AT TIME ZONE 'UTC', '%Y-%m-%dT%H:%M:%S.%fZ') AS trade_time_utc,
                     yes_price, contracts, taker_side, trade_id FROM out)
        TO '{OUT}' (FORMAT CSV, HEADER, COMPRESSION GZIP)""").fetchall()


def qc(con, rel, tickers):
    q = {}
    out = con.execute("SELECT * FROM out").df()
    q["rows"] = len(out)
    per = out.groupby("event_id").size()
    rel = rel.set_index("event_id")
    per = per.reindex(rel.index).fillna(0).astype(int)
    q["n_releases"] = len(rel)
    q["rows_per_release_describe"] = per.describe().round(1).to_dict()
    q["releases_zero_rows"] = sorted(per[per == 0].index)
    q["n_zero_rows"] = len(q["releases_zero_rows"])
    q["time_source_counts"] = rel.time_source.value_counts().to_dict()
    # duplicates
    q["dup_trade_id_within_event"] = int(out.duplicated(["event_id", "trade_id"]).sum())
    q["dup_trade_id_global_distinct_rows"] = int(out.drop_duplicates(["event_id", "trade_id"]).trade_id.duplicated().sum())
    q["trade_ids_in_multiple_events"] = int(out.drop_duplicates(["event_id", "trade_id"]).trade_id.duplicated(keep=False).sum())
    q["dup_full_row_within_event_excluding_id"] = int(out.duplicated(["event_id", "ticker", "ts", "yes_price", "contracts", "taker_side"]).sum())
    # price and units
    q["yes_price_min_max"] = [int(out.yes_price.min()), int(out.yes_price.max())]
    q["contracts_min_max"] = [int(out.contracts.min()), int(out.contracts.max())]
    q["taker_side_counts"] = out.taker_side.value_counts().to_dict()
    # window edges
    o = out.merge(rel[["win_start", "win_end", "release_time"]], left_on="event_id", right_index=True)
    q["outside_window_rows"] = int(((o.ts < o.win_start) | (o.ts > o.win_end)).sum())
    q["first_trade_offset_min_from_release"] = round(float(((o.ts - o.release_time).dt.total_seconds() / 60).min()), 3)
    q["last_trade_offset_min_from_release"] = round(float(((o.ts - o.release_time).dt.total_seconds() / 60).max()), 3)
    q["rows_exactly_on_start_edge"] = int((o.ts == o.win_start).sum())
    q["rows_exactly_on_end_edge"] = int((o.ts == o.win_end).sum())
    q["ts_min"] = str(out.ts.min())
    q["ts_max"] = str(out.ts.max())
    q["n_tickers"] = int(out.ticker.nunique())
    ev = out.drop_duplicates(["event_id", "trade_id"])
    shared = ev[ev.trade_id.duplicated(keep=False)].groupby("trade_id").event_id.apply(lambda x: tuple(sorted(x)))
    q["event_pairs_sharing_trades_top"] = {" | ".join(k): int(v) for k, v in shared.value_counts().head(10).items()}
    q["per_release_rows"] = per.to_dict()

    # comparison with earlier API windows (read-only local file; no API call)
    api = pd.read_csv(API_WINDOWS, usecols=["release_event_id", "ticker", "created_time", "yes_price_dollars",
                                              "count_fp", "taker_side", "trade_id"])
    api["ts"] = pd.to_datetime(api.created_time, utc=True)
    api["yes_price"] = (api.yes_price_dollars * 100).round().astype(int)
    api = api.merge(rel[["win_start", "win_end"]], left_on="release_event_id", right_index=True)
    api = api[(api.ts >= api.win_start) & (api.ts <= api.win_end)]
    q["api_rows_in_windows_non_fed_tickers_excluded"] = int((~api.ticker.isin(tickers.ticker)).sum())
    api = api[api.ticker.isin(tickers.ticker)]
    q["api_rows_in_our_windows"] = len(api)
    # compare in microseconds as ints to avoid unit-dependent datetime dtypes
    out["ts_us"] = out.ts.dt.tz_convert("UTC").astype("datetime64[us, UTC]").astype("int64")
    api["ts_us"] = api.ts.dt.tz_convert("UTC").astype("datetime64[us, UTC]").astype("int64")
    api = api.rename(columns={"release_event_id": "event_id"})
    # (a) by trade_id
    j = api.merge(out, on=["event_id", "ticker", "trade_id"], how="left", suffixes=("_api", "_hf"), indicator=True)
    q["api_rows_trade_id_found_in_hf"] = int((j._merge == "both").sum())
    b = j[j._merge == "both"]
    q["trade_id_matched_exact_time"] = int((b.ts_us_api == b.ts_us_hf).sum())
    q["trade_id_matched_exact_price"] = int((b.yes_price_api == b.yes_price_hf).sum())
    q["trade_id_matched_exact_count"] = int((b.count_fp == b.contracts).sum())
    q["trade_id_matched_exact_side"] = int((b.taker_side_api == b.taker_side_hf).sum())
    q["api_count_fp_fractional_rows"] = int((api.count_fp % 1 != 0).sum())
    # (b) by key without trade_id
    key = ["event_id", "ticker", "ts_us", "yes_price"]
    kh = out.groupby(key).agg(n_hf=("contracts", "size"), c_hf=("contracts", "sum")).reset_index()
    ka = api.groupby(key).agg(n_api=("count_fp", "size"), c_api=("count_fp", "sum")).reset_index()
    jj = ka.merge(kh, on=key, how="outer")
    q["key_groups_api"] = len(ka)
    q["key_groups_exact_match_rows_and_contracts"] = int(((jj.n_api == jj.n_hf) & (jj.c_api == jj.c_hf)).sum())
    # (c) per market-window sums
    sa = api.groupby(["event_id", "ticker"]).agg(rows_api=("count_fp", "size"), sum_api=("count_fp", "sum"))
    sh = out.groupby(["event_id", "ticker"]).agg(rows_hf=("contracts", "size"), sum_hf=("contracts", "sum"))
    s = sa.join(sh, how="outer").fillna(0)
    both = s[(s.rows_api > 0) & (s.rows_hf > 0)]
    q["market_windows_api_nonempty"] = int((s.rows_api > 0).sum())
    q["market_windows_hf_nonempty"] = int((s.rows_hf > 0).sum())
    q["market_windows_both_nonempty"] = len(both)
    q["market_windows_sum_equal"] = int((s.sum_api == s.sum_hf).sum())
    q["market_windows_rows_equal"] = int((s.rows_api == s.rows_hf).sum())
    q["market_windows_union"] = len(s)
    q["sum_contracts_api_total"] = float(s.sum_api.sum())
    q["sum_contracts_hf_total"] = float(s.sum_hf.sum())
    q["rel_diff_total"] = float((s.sum_hf.sum() - s.sum_api.sum()) / max(s.sum_api.sum(), 1))
    mism = s[s.sum_api != s.sum_hf]
    q["mismatched_market_windows_head"] = mism.head(15).reset_index().astype(str).to_dict("records")
    # five sample matches for timestamp display
    five = b.head(5)[["event_id", "ticker", "created_time", "ts_hf", "yes_price_api", "yes_price_hf", "count_fp", "contracts"]]
    q["five_samples"] = five.astype(str).to_dict("records")
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qc-only", action="store_true", help="skip fetching; reuse /tmp cache and output")
    a = ap.parse_args()
    tickers, rel = build_inputs()
    print(f"tickers: {len(tickers)}; releases in range: {len(rel)}", flush=True)
    con = connect()
    if not a.qc_only:
        fetch_shards(con, tickers, rel)
    build_output(con, rel)
    q = qc(con, rel, tickers)
    with open(f"{CACHE}/qc.json", "w") as f:
        json.dump(q, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in q.items() if k != "per_release_rows"}, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
