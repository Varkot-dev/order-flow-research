"""Kalshi public data fetcher: settled market metadata, trade tape, 1-minute candles.

Public, unauthenticated endpoints only. Data is routed between the live and the
historical tiers using GET /historical/cutoff (see docs.kalshi.com
getting_started/historical_data):

  markets  : live GET /markets?status=settled (filter=finalized) and
             GET /historical/markets for markets settled before market_settled_ts
  trades   : GET /historical/trades for fills before trades_created_ts,
             GET /markets/trades for fills at or after it
  candles  : GET /series/{s}/markets/{t}/candlesticks (live) or
             GET /historical/markets/{t}/candlesticks (archived)

Usage (run from this directory):
  python3 kalshi_tape.py series   OUTDIR
  python3 kalshi_tape.py markets  OUTDIR [--since 2025-01-01]
  python3 kalshi_tape.py samples  OUTDIR            (3 sample markets, full tape + candles)
  python3 kalshi_tape.py trades   OUTDIR TICKER [--start ISO] [--end ISO]
  python3 kalshi_tape.py candles  OUTDIR TICKER SERIES --start ISO --end ISO

Times are UTC. Epoch seconds are used on the wire.
"""
import argparse, csv, datetime as dt, json, os, sys
from common import PoliteClient

BASE = "https://api.elections.kalshi.com/trade-api/v2"
# Verified against GET /series/{ticker} on 2026-12-25 (see series subcommand).
SERIES = ["KXCPI", "KXCPIYOY", "KXPAYROLLS", "KXU3", "KXFED", "KXFEDDECISION",
          "KXGDP", "KXJOBLESSCLAIMS",
          # extra, added for the BEA PCE release windows (verified in GET /series on 2026-12-25)
          "KXPCEHEAD", "KXPCECORE"]
# release_calendar.csv event_type -> Kalshi series whose markets close at that release
RELEASE_SERIES = {"FOMC statement": ["KXFEDDECISION", "KXFED"],
                  "BEA GDP": ["KXGDP"],
                  "BEA PCE": ["KXPCEHEAD", "KXPCECORE"]}
WINDOW_BEFORE = 2 * 3600
WINDOW_AFTER = 24 * 3600
RELEASE_CAL = "/mnt/project-files/news-lag/historical/release_calendar.csv"
CANDLE_CHUNK_PERIODS = 4000   # API cap is 5000 periods per request
PAGE = 1000                   # API cap for limit

def iso_to_epoch(s):
    d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp())

def epoch_to_iso(t):
    return dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def qs(**kw):
    from urllib.parse import urlencode
    return urlencode({k: v for k, v in kw.items() if v not in (None, "")})

def norm_candle(c):
    """Map live (volume_fp, *_dollars) and historical (volume, bare) candle fields to one schema."""
    out = {}
    for k, v in c.items():
        k2 = {"volume_fp": "volume", "open_interest_fp": "open_interest"}.get(k, k)
        if isinstance(v, dict):
            v = {(kk[:-8] if kk.endswith("_dollars") else kk): vv for kk, vv in v.items()}
        out[k2] = v
    return out

class Kalshi:
    def __init__(self, min_interval=0.2):
        self.http = PoliteClient(min_interval=min_interval)
        self._cutoff = None

    def cutoff(self):
        if self._cutoff is None:
            self._cutoff = self.http.get_json(BASE + "/historical/cutoff")
        return self._cutoff

    def paged(self, path, key, **params):
        """Follow the cursor until it is empty. Yields (page_items, page_index)."""
        cursor, n = "", 0
        while True:
            url = BASE + path + "?" + qs(**params, cursor=cursor, limit=PAGE)
            d = self.http.get_json(url)
            items = d.get(key) or []
            n += 1
            yield items, n
            cursor = d.get("cursor") or ""
            if not cursor or not items:
                break

    # ---- markets -------------------------------------------------------
    def settled_markets(self, series, since_iso):
        since = iso_to_epoch(since_iso)
        out = {}
        for items, _ in self.paged("/markets", "markets", series_ticker=series, status="settled"):
            for m in items:
                m["_source"] = "live"
                m["series_ticker"] = series
                out[m["ticker"]] = m
        for items, _ in self.paged("/historical/markets", "markets", series_ticker=series):
            for m in items:
                if m["ticker"] not in out:
                    m["_source"] = "historical"
                    m["series_ticker"] = series
                    out[m["ticker"]] = m
        rows = []
        for m in out.values():
            ct = m.get("close_time") or ""
            if not ct or iso_to_epoch(ct) < since:
                continue
            if m.get("status") not in ("finalized", "settled", "determined", "amended") and not m.get("result"):
                continue
            rows.append(m)
        rows.sort(key=lambda m: (m.get("close_time", ""), m["ticker"]))
        return rows

    # ---- trades --------------------------------------------------------
    def trades(self, ticker, min_ts=None, max_ts=None):
        """Full tape for a ticker in [min_ts, max_ts] (epoch seconds), split at the cutoff."""
        co = iso_to_epoch(self.cutoff()["trades_created_ts"])
        segments = []
        if min_ts is None or min_ts < co:
            hi = co - 1 if max_ts is None else min(max_ts, co - 1)
            if min_ts is None or hi >= min_ts:
                segments.append(("historical", "/historical/trades", min_ts, hi))
        if max_ts is None or max_ts >= co:
            lo = co if min_ts is None else max(min_ts, co)
            segments.append(("live", "/markets/trades", lo, max_ts))
        rows, raw_pages = [], []
        for source, path, lo, hi in segments:
            for items, _ in self.paged(path, "trades", ticker=ticker, min_ts=lo, max_ts=hi):
                raw_pages.append(len(items))
                for t in items:
                    t["_source"] = source
                    rows.append(t)
        return rows, raw_pages, co

    # ---- candles -------------------------------------------------------
    def candles(self, ticker, series, start_ts, end_ts, period=1, settled_ts=None):
        """Candles for one market. Routing is by settlement time, not by window:
        markets settled before market_settled_ts are archived in full, so every
        candle comes from /historical; later-settled markets come from the live tier."""
        co_m = iso_to_epoch(self.cutoff()["market_settled_ts"])
        settled = settled_ts if settled_ts is not None else end_ts
        source = "historical" if settled < co_m else "live"
        segments = [(source, start_ts, end_ts)]
        step = CANDLE_CHUNK_PERIODS * period * 60
        out, seen = [], set()
        for source, lo, hi in segments:
            t0 = lo
            while t0 < hi:
                t1 = min(hi, t0 + step)
                if source == "historical":
                    url = f"{BASE}/historical/markets/{ticker}/candlesticks?" + qs(
                        start_ts=t0, end_ts=t1, period_interval=period)
                else:
                    url = f"{BASE}/series/{series}/markets/{ticker}/candlesticks?" + qs(
                        start_ts=t0, end_ts=t1, period_interval=period)
                d = self.http.get_json(url)
                for c in d.get("candlesticks") or []:
                    k = c.get("end_period_ts")
                    if k not in seen:
                        seen.add(k)
                        c = norm_candle(c)
                        c["_source"] = source
                        out.append(c)
                t0 = t1
        out.sort(key=lambda c: c["end_period_ts"])
        return out, source, co_m

# ---- CSV writers ----------------------------------------------------------
MARKET_FIELDS = ["ticker", "series_ticker", "event_ticker", "title", "subtitle", "yes_sub_title",
                 "strike_type", "floor_strike", "cap_strike", "open_time", "close_time",
                 "expected_expiration_time", "expiration_time", "settlement_ts", "status",
                 "result", "expiration_value", "settlement_value_dollars", "volume_fp",
                 "open_interest_fp", "data_source"]

def write_markets(path, markets):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, MARKET_FIELDS, extrasaction="ignore")
        w.writeheader()
        for m in markets:
            row = dict(m)
            row["series_ticker"] = m.get("series_ticker") or series_of(m["ticker"])  # queried series
            row["data_source"] = m.get("_source", "")
            w.writerow(row)

def series_of(ticker):
    return ticker.split("-")[0]

TRADE_FIELDS = ["trade_id", "ticker", "created_time", "yes_price_dollars", "no_price_dollars",
                "count_fp", "taker_side", "taker_outcome_side", "taker_book_side",
                "is_block_trade", "data_source"]

def write_trades(path, rows):
    rows = sorted(rows, key=lambda t: (t["created_time"], t["trade_id"]))
    seen, out = set(), []
    for t in rows:
        if t["trade_id"] in seen:
            continue
        seen.add(t["trade_id"])
        t = dict(t)
        t["data_source"] = t.pop("_source", "")
        out.append(t)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, TRADE_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    return out

def flatten(prefix, obj, into):
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(f"{prefix}_{k}" if prefix else k, v, into)
    else:
        into[prefix] = obj

def write_candles(path, ticker, candles):
    flat = []
    for c in candles:
        r = {"ticker": ticker, "data_source": c.get("_source", ""),
             "end_period_ts": c["end_period_ts"],
             "end_period_utc": epoch_to_iso(c["end_period_ts"])}
        for k, v in c.items():
            if k in ("end_period_ts", "_source"):
                continue
            flatten(k, v, r)
        flat.append(r)
    cols = []
    for r in flat:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(flat)
    return flat

# ---- QC -----------------------------------------------------------------
def qc_trades(rows_raw, rows_out, min_ts, max_ts, raw_pages, reported_volume):
    raw_ids = [t["trade_id"] for t in rows_raw]
    raw_ts = [t["created_time"] for t in rows_raw]
    inversions = sum(1 for a, b in zip(raw_ts, raw_ts[1:]) if b < a)
    ascending = sum(1 for a, b in zip(raw_ts, raw_ts[1:]) if b > a)
    descending = sum(1 for a, b in zip(raw_ts, raw_ts[1:]) if b < a)
    out_ts = [t["created_time"] for t in rows_out]
    px_bad = sum(1 for t in rows_out for k in ("yes_price_dollars", "no_price_dollars")
                 if not (0.0 <= float(t[k]) <= 1.0))
    win_bad = 0
    if min_ts is not None or max_ts is not None:
        for t in rows_out:
            e = iso_to_epoch(t["created_time"])
            if (min_ts is not None and e < min_ts) or (max_ts is not None and e > max_ts):
                win_bad += 1
    total_contracts = sum(float(t["count_fp"]) for t in rows_out)
    return {
        "raw_rows": len(rows_raw),
        "pages": len(raw_pages),
        "raw_duplicate_trade_ids": len(raw_ids) - len(set(raw_ids)),
        "output_rows": len(rows_out),
        "raw_order_ascending_steps": ascending,
        "raw_order_descending_steps": descending,
        "raw_order_inversions": inversions,
        "output_monotonic_nondecreasing": all(a <= b for a, b in zip(out_ts, out_ts[1:])),
        "price_out_of_range_0_1": px_bad,
        "rows_outside_window": win_bad,
        "timestamps_utc_suffix_Z": all(t.endswith("Z") for t in out_ts),
        "sum_count_fp": round(total_contracts, 2),
        "reported_market_volume_fp": reported_volume,
        "volume_match": (None if reported_volume in (None, "") else
                         abs(float(reported_volume) - total_contracts) < 0.01),
    }

# ---- commands -------------------------------------------------------------
def cmd_series(api, outdir, args):
    rows = []
    for s in SERIES:
        d = api.http.get_json(f"{BASE}/series/{s}")["series"]
        rows.append({"series_ticker": s, "title": d.get("title"), "frequency": d.get("frequency"),
                     "category": d.get("category"), "fee_type": d.get("fee_type"),
                     "verified": "yes"})
        print("verified", s, "|", d.get("title"), "|", d.get("frequency"))
    with open(os.path.join(outdir, "series_verified.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

def cmd_markets(api, outdir, args):
    allm = []
    per_series = {}
    for s in SERIES:
        ms = api.settled_markets(s, args.since)
        per_series[s] = len(ms)
        print(s, len(ms), "settled since", args.since, flush=True)
        allm.extend(ms)
    write_markets(os.path.join(outdir, "markets.csv"), allm)
    print("markets.csv rows:", len(allm))
    return allm, per_series

def load_markets(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def fetch_sample(api, outdir, markets, tickers=None):
    """Full trade tape and 1-minute candles for sample markets (earliest 2025 market per series)."""
    if tickers is None:
        # highest-volume market per series that closed in calendar 2025: a multi-page tape
        tickers = []
        for s in ["KXCPI", "KXPAYROLLS", "KXFEDDECISION"]:
            cand = [m for m in markets if m["series_ticker"] == s and m["close_time"][:4] == "2025"]
            if cand:
                best = max(cand, key=lambda m: float(m.get("volume_fp") or 0))
                tickers.append(best["ticker"])
    report = {}
    for tk in tickers:
        m = next(x for x in markets if x["ticker"] == tk)
        start = iso_to_epoch(m["open_time"])
        end_src = m.get("settlement_ts") or m["close_time"]
        end = iso_to_epoch(end_src) + 3600
        rows, pages, co = api.trades(tk, start, end)
        out = write_trades(os.path.join(outdir, "samples", f"trades_{tk}.csv"), rows)
        q = qc_trades(rows, out, start, end, pages, m.get("volume_fp"))
        candles, src, _ = api.candles(tk, m["series_ticker"], start, end, 1,
                                       settled_ts=iso_to_epoch(end_src))
        crow = write_candles(os.path.join(outdir, "samples", f"candles_{tk}.csv"), tk, candles)
        csum = sum(float(c.get("volume") or 0) for c in candles)
        q["candle_rows"] = len(crow)
        q["candle_source"] = src
        q["candle_volume_sum"] = round(csum, 2)
        q["window_utc"] = [epoch_to_iso(start), epoch_to_iso(end)]
        q["earliest_trade_utc"] = out[0]["created_time"] if out else None
        q["latest_trade_utc"] = out[-1]["created_time"] if out else None
        report[tk] = q
        print(tk, json.dumps({k: q[k] for k in ("output_rows", "pages", "volume_match", "sum_count_fp",
                                                 "candle_rows", "earliest_trade_utc")}), flush=True)
    return report

def cmd_samples(api, outdir, args):
    markets = load_markets(os.path.join(outdir, "markets.csv"))
    report = fetch_sample(api, outdir, markets)
    with open(os.path.join(outdir, "qc_kalshi_samples.json"), "w") as f:
        json.dump({"samples": report, "rate_limit_stats": api.http.stats,
                   "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
                  f, indent=2)
    print("rate stats", api.http.stats)

def cmd_windows(api, outdir, args):
    """Trades and 1-minute candles in [release-2h, release+24h] for markets whose close_time
    falls in that window, for each row of release_calendar.csv that maps to a Kalshi series."""
    markets = load_markets(os.path.join(outdir, "markets.csv"))
    with open(RELEASE_CAL) as f:
        releases = list(csv.DictReader(f))
    tdir = os.path.join(outdir, "windows")
    os.makedirs(tdir, exist_ok=True)
    trade_rows, candle_rows, index = [], [], []
    seen = set()
    for rel in releases:
        series_list = RELEASE_SERIES.get(rel["event_type"])
        if not series_list:
            continue
        T = iso_to_epoch(rel["scheduled_time_utc"])
        lo, hi = T - WINDOW_BEFORE, T + WINDOW_AFTER
        hits = [m for m in markets if m["series_ticker"] in series_list
                and m["close_time"] and lo <= iso_to_epoch(m["close_time"]) <= hi]
        for m in hits:
            rows, pages, co = api.trades(m["ticker"], lo, hi)
            out = write_trades_rows(trade_rows, rel["event_id"], rel["scheduled_time_utc"], lo, hi, m["ticker"], rows, seen)
            cand, src, _ = api.candles(m["ticker"], m["series_ticker"], lo, hi, 1,
                                       settled_ts=iso_to_epoch(m.get("settlement_ts") or m["close_time"]))
            for c in cand:
                c = dict(c)
                flat = {"release_event_id": rel["event_id"], "ticker": m["ticker"],
                        "end_period_ts": c["end_period_ts"], "end_period_utc": epoch_to_iso(c["end_period_ts"]),
                        "data_source": c.get("_source", "")}
                for k, v in c.items():
                    if k in ("end_period_ts", "_source"):
                        continue
                    flatten(k, v, flat)
                candle_rows.append(flat)
            index.append({"release_event_id": rel["event_id"], "release_utc": rel["scheduled_time_utc"],
                          "ticker": m["ticker"], "series": m["series_ticker"],
                          "window_start_utc": epoch_to_iso(lo), "window_end_utc": epoch_to_iso(hi),
                          "trade_rows": len(rows), "trade_pages": len(pages), "candle_rows": len(cand),
                          "candle_source": src, "trade_sum_count_fp": round(sum(float(r["count_fp"]) for r in rows), 2),
                          "market_volume_fp": m.get("volume_fp", "")})
        print(rel["event_id"], "markets", len(hits), flush=True)
    trade_rows.sort(key=lambda r: (r["release_event_id"], r["ticker"], r["created_time"], r["trade_id"]))
    with open(os.path.join(tdir, "trades_windows.csv"), "w", newline="") as f:
        cols = ["release_event_id", "release_utc", "window_start_utc", "window_end_utc"] + TRADE_FIELDS
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader(); w.writerows(trade_rows)
    cols = []
    for r in candle_rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(os.path.join(tdir, "candles_windows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader(); w.writerows(candle_rows)
    with open(os.path.join(tdir, "windows_index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(index[0].keys()))
        w.writeheader(); w.writerows(index)
    print("windows", len(index), "trade rows", len(trade_rows), "candle rows", len(candle_rows))

def write_trades_rows(acc, release_id, release_utc, lo, hi, ticker, rows, seen):
    n_dup = 0
    for t in rows:
        key = (ticker, t["trade_id"], release_id)
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        t = dict(t)
        t["data_source"] = t.pop("_source", "")
        acc.append({"release_event_id": release_id, "release_utc": release_utc,
                    "window_start_utc": epoch_to_iso(lo), "window_end_utc": epoch_to_iso(hi), **t})
    return n_dup

def cmd_trades(api, outdir, args):
    s = iso_to_epoch(args.start) if args.start else None
    e = iso_to_epoch(args.end) if args.end else None
    rows, pages, co = api.trades(args.ticker, s, e)
    out = write_trades(os.path.join(outdir, f"trades_{args.ticker}.csv"), rows)
    print(json.dumps(qc_trades(rows, out, s, e, pages, None), indent=1))

def cmd_candles(api, outdir, args):
    s, e = iso_to_epoch(args.start), iso_to_epoch(args.end)
    candles, src, _ = api.candles(args.ticker, args.series, s, e, 1)
    write_candles(os.path.join(outdir, f"candles_{args.ticker}.csv"), args.ticker, candles)
    print("candles", len(candles), "source", src)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["series", "markets", "samples", "trades", "candles", "cutoff", "windows"])
    ap.add_argument("outdir")
    ap.add_argument("ticker", nargs="?")
    ap.add_argument("series", nargs="?")
    ap.add_argument("--since", default="2025-01-01T00:00:00Z")
    ap.add_argument("--start")
    ap.add_argument("--end")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.outdir, "samples"), exist_ok=True)
    api = Kalshi()
    if args.cmd == "cutoff":
        print(json.dumps(api.cutoff(), indent=1))
    elif args.cmd == "series":
        cmd_series(api, args.outdir, args)
    elif args.cmd == "markets":
        cmd_markets(api, args.outdir, args)
    elif args.cmd == "samples":
        cmd_samples(api, args.outdir, args)
    elif args.cmd == "trades":
        cmd_trades(api, args.outdir, args)
    elif args.cmd == "candles":
        cmd_candles(api, args.outdir, args)
    elif args.cmd == "windows":
        cmd_windows(api, args.outdir, args)
    print("rate stats", json.dumps(api.http.stats))

if __name__ == "__main__":
    sys.exit(main())
