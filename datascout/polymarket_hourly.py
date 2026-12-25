#!/usr/bin/env python3
"""Hourly Polymarket price history for resolved binary markets, built from the free HF dataset
SII-WANGZJ/Polymarket_data (MIT, release v2026-12-23). No token. The 51.9 GB trades file is never
downloaded: DuckDB reads only the needed columns by HTTP range requests (same approach as polymarket_hf.py).
Raw caches live in /tmp/pmhf_raw (outside any repo). No returns, rules or predictions are computed.

Subcommands (order): eligible -> gamma -> hourly -> verify   (or `all`)
  eligible  resolved binary markets, created >= 2023-01-01, >= MIN_TRADES trades (from trade_counts.parquet
            made by polymarket_hf.py select; rebuilt here if absent), excluding *-updown-* unless --include-updown.
  gamma     closedTime for each eligible market from the public gamma API (no key), ids batched, cached.
  hourly    one range-read pass over trades.parquet; hourly buckets per (market, hour_utc); see README section.
  verify    quality checks, 20 rows recomputed from raw trades, 10 rows against the live data-api.

Definitions
  outcome token: token1 = answer1 of the markets table (not always YES). Prices of token2 fills are
    converted to the token1 side as 1 - price. The dataset's `price` is the price of `nonusdc_side`.
  Only trades with timestamp < closed_time are aggregated; buckets with hour_utc >= closed_time cannot exist.
  Hours without trades produce no row (no forward fill).
"""
import argparse, json, os, random, subprocess, sys, time, urllib.request, urllib.error, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ID = "SII-WANGZJ/Polymarket_data"
REVISION = "v2026-12-23"
BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/2026-12-23"
TRADES_URL = f"{BASE}/trades.parquet"
MARKETS_URL = f"{BASE}/markets.parquet"
GAMMA = "https://gamma-api.polymarket.com/markets"
DATA_API = "https://data-api.polymarket.com/v2/prices-history"
CLOB_API = "https://clob.polymarket.com/prices-history"
UA = "research-data-scout/1.0 (generic academic client)"
RAW = "/tmp/pmhf_raw"
OUT = "/mnt/project-files/news-lag/polymarket_hf"
CLEAN = "('[''0'', ''1'']', '[''1'', ''0'']')"


def duck(threads=4, mem="9GB"):
    import duckdb
    c = duckdb.connect()
    c.sql("install httpfs; load httpfs")
    c.sql(f"set threads={threads}; set memory_limit='{mem}'; set temp_directory='/tmp/duck_tmp'; set preserve_insertion_order=false")
    return c


def http_get(url, tries=6, timeout=60):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                break
            time.sleep(min(60, 2 ** (i + 1)))
        except Exception as e:
            last = e
            time.sleep(2 ** i)
    raise last


def tag(a):
    return "with_updown" if a.include_updown else "main"


def cmd_eligible(a):
    raw = Path(a.raw); raw.mkdir(parents=True, exist_ok=True)
    m = raw / "markets.parquet"
    if not m.exists():
        subprocess.run(["curl", "-sSL", "--fail", "-o", str(m), MARKETS_URL], check=True)
    c = duck(a.threads)
    cnt = raw / "trade_counts.parquet"
    if not cnt.exists():
        c.sql(f"copy (select market_id, count(*) n from read_parquet('{TRADES_URL}') group by 1) to '{cnt}'")
    ud = "" if a.include_updown else "and m.slug not like '%-updown-%'"
    dest = raw / f"eligible_{tag(a)}.parquet"
    c.sql(f"""copy (select m.id as market_id, m.slug, m.token1, m.token2, m.answer1, m.answer2, m.created_at,
                 m.outcome_prices, n.n as n_trades_total
        from read_parquet('{m}') m join read_parquet('{cnt}') n on n.market_id = m.id
        where m.closed = 1 and m.token1 is not null and m.token2 is not null and m.answer1 is not null and m.answer2 is not null
          and m.outcome_prices in {CLEAN} and n.n >= {a.min_trades} and m.created_at >= timestamptz '2023-01-01 00:00:00+00' {ud})
        to '{dest}' (format parquet)""")
    print("eligible", c.sql(f"select count(*), sum(n_trades_total) from read_parquet('{dest}')").fetchall())


def cmd_gamma(a):
    raw = Path(a.raw)
    elig = raw / f"eligible_{tag(a)}.parquet"
    cache = raw / "gamma_closed.json"  # id -> closedTime string or null (not returned / not set)
    gc = json.loads(cache.read_text()) if cache.exists() else {}
    import duckdb
    ids = [r[0] for r in duckdb.sql(f"select market_id from read_parquet('{elig}') order by 1").fetchall()]
    todo = [i for i in ids if i not in gc]
    chunks = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    print(f"gamma: {len(ids)} ids, {len(todo)} to fetch in {len(chunks)} calls", flush=True)

    def one(ch):
        q = "&".join(f"id={i}" for i in ch) + f"&closed=true&limit={len(ch)}"
        try:
            j = json.loads(http_get(f"{GAMMA}?{q}"))
        except Exception as e:
            return ch, None
        got = {str(x["id"]): x.get("closedTime") for x in j}
        return ch, got

    t = time.time(); done = 0; failed = 0
    with ThreadPoolExecutor(a.gamma_workers) as ex:
        for ch, got in ex.map(one, chunks):
            if got is None:
                failed += 1
            else:
                for i in ch:
                    gc[i] = got.get(i)
            done += 1
            if done % 200 == 0:
                cache.write_text(json.dumps(gc)); print(f"gamma {done}/{len(chunks)} {time.time()-t:.0f}s failed={failed}", flush=True)
    cache.write_text(json.dumps(gc))
    miss = sum(1 for i in ids if gc.get(i) is None)
    print(f"gamma done in {time.time()-t:.0f}s, failed batches {failed}, ids without closedTime {miss}/{len(ids)}")


def cmd_hourly(a):
    raw = Path(a.raw); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c = duck(a.threads, a.mem)
    gc = json.loads((raw / "gamma_closed.json").read_text())
    c.sql("create table gc(market_id varchar, closed_str varchar)")
    c.executemany("insert into gc values (?, ?)", [(k, v) for k, v in gc.items()])
    c.sql(f"""create table sel as select e.market_id, e.token1, e.n_trades_total, try_cast(g.closed_str as timestamptz) as closed_time
              from read_parquet('{raw}/eligible_{tag(a)}.parquet') e left join gc g using (market_id)""")
    r = c.sql("select count(*), count(closed_time) from sel").fetchall()[0]
    print(f"eligible {r[0]}, with parsable closed_time {r[1]}")
    c.sql("create table sel2 as select market_id, closed_time from sel where closed_time is not null")
    t0 = time.time()
    bucket = f"""
      select t.market_id, date_trunc('hour', to_timestamp(t.timestamp)) as hour_utc,
        arg_max(case when t.nonusdc_side = 'token1' then t.price else 1 - t.price end,
                (t.timestamp, t.block_number, t.log_index)) as last_price,
        sum((case when t.nonusdc_side = 'token1' then t.price else 1 - t.price end) * t.token_amount) / nullif(sum(t.token_amount), 0) as vwap,
        count(*)::int as n_trades, sum(t.token_amount) as volume,
        any_value(s.closed_time) as closed_time
      from read_parquet('{TRADES_URL}') t join sel2 s on s.market_id = t.market_id
      where to_timestamp(t.timestamp) < s.closed_time
      group by 1, 2"""
    stage = Path(a.raw) / f"hourly_stage_{tag(a)}.parquet"
    c.sql(f"copy ({bucket}) to '{stage}' (format parquet, compression zstd)")
    print(f"aggregation pass {time.time()-t0:.0f}s")
    final = out / ("hourly_prices.parquet" if not a.include_updown else "hourly_prices_with_updown.parquet")
    min_tr = a.min_trades_out
    c.sql(f"""create table nt as select market_id, n_trades_total from sel""")
    c.sql(f"""copy (
      with b as (select b.* from read_parquet('{stage}') b join nt using (market_id) where nt.n_trades_total >= {min_tr}),
      w as (select *, lag(hour_utc) over (partition by market_id order by hour_utc) as prev_h,
                     max(hour_utc) over (partition by market_id) as last_h from b)
      select market_id, hour_utc, last_price::float as last_price, vwap::float as vwap, n_trades,
             round(volume, 2)::double as volume,
             coalesce(prev_h is not null and hour_utc - prev_h > interval 1 hour, false) as gap_before,
             case when prev_h is null then null else (epoch(hour_utc - prev_h) / 3600)::int end as hours_since_prev_bucket,
             (hour_utc = last_h) as is_final_preclose_bucket,
             (hour_utc = date_trunc('hour', closed_time)) as is_close_hour_partial
      from w order by market_id, hour_utc)
      to '{final}' (format parquet, compression zstd, compression_level 12, row_group_size 500000)""")
    print("wrote", final, f"{final.stat().st_size/1e6:.1f} MB", f"total {time.time()-t0:.0f}s")


def cmd_verify(a):
    import duckdb
    raw = Path(a.raw); out = Path(a.out)
    H = f"read_parquet('{out}/hourly_prices.parquet')"
    q = lambda s: duckdb.sql(s).fetchall()
    res = {}
    res["rows"] = q(f"select count(*) from {H}")[0][0]
    res["markets"] = q(f"select count(distinct market_id) from {H}")[0][0]
    res["rows_by_year"] = q(f"select year(hour_utc), count(*), count(distinct market_id), sum(n_trades) from {H} group by 1 order by 1")
    res["duplicate_market_hour"] = q(f"select count(*) - count(distinct (market_id, hour_utc)) from {H}")[0][0]
    res["price_min_max_nulls"] = q(f"select min(last_price), max(last_price), min(vwap), max(vwap), count(*) filter (where last_price is null or vwap is null) from {H}")[0]
    res["price_outside_0_1"] = q(f"select count(*) from {H} where last_price<0 or last_price>1 or vwap<0 or vwap>1")[0][0]
    res["hours_with_trades_vs_span_hours"] = q(f"""select sum(1), sum(epoch(mx - mn)/3600 + 1) from
        (select market_id, min(hour_utc) mn, max(hour_utc) mx from {H} group by 1)""")[0]
    res["total_trades_aggregated"] = q(f"select sum(n_trades) from {H}")[0][0]
    res["max_hour_vs_closed"] = "enforced in build: trades with timestamp >= closed_time are excluded"
    mk = f"read_parquet('{raw}/eligible_{tag(a)}.parquet')"
    res["markets_hourly_vs_eligible"] = q(f"select (select count(distinct market_id) from {H}), (select count(*) from {mk})")[0]
    # 20 hourly rows recomputed from raw trades
    rows = q(f"select market_id, hour_utc, last_price, vwap, n_trades, volume from {H} using sample 20 rows (reservoir, {a.seed})")
    gc = json.loads((raw / "gamma_closed.json").read_text())
    c = duck(a.threads, "4GB")
    spot = []
    for mid, h, lp, vw, n, vol in rows:
        r = c.sql(f"""select count(*), arg_max(case when nonusdc_side='token1' then price else 1-price end, (timestamp, block_number, log_index)),
            sum((case when nonusdc_side='token1' then price else 1-price end)*token_amount)/sum(token_amount), sum(token_amount)
            from read_parquet('{TRADES_URL}') where market_id = '{mid}'
              and timestamp >= epoch(timestamptz '{h}') and timestamp < epoch(timestamptz '{h}') + 3600
              and to_timestamp(timestamp) < timestamptz '{gc[mid].replace("+00", "+00:00") if gc[mid] else "infinity"}'""").fetchall()[0]
        ok = r[0] == n and abs(r[1] - lp) < 1e-5 and abs(r[2] - vw) < 1e-5 and abs(r[3] - vol) < 0.011
        spot.append({"market_id": mid, "hour_utc": str(h), "ok": bool(ok), "n": [n, r[0]], "last": [lp, r[1]], "vwap": [vw, r[2]], "vol": [vol, r[3]]})
    res["spot_check_raw_trades"] = {"n": len(spot), "n_ok": sum(s["ok"] for s in spot), "detail": spot}
    # live data-api check. The v2 endpoint takes tokenId, start, end (span <= 15 days), bucketSeconds. Its series is a
    # price series (looks like order-book mid or similar, forward-filled), NOT last trade, so only closeness is checked.
    tok = {r[0]: r[1] for r in q(f"select market_id, token1 from {mk}")}
    rows = (q(f"""select market_id, hour_utc, last_price, vwap, n_trades from {H} where hour_utc >= timestamptz '2026-12-01' order by hash(market_id || hour_utc::varchar || '{a.seed}a') limit 5""")
            + q(f"""select market_id, hour_utc, last_price, vwap, n_trades from {H} where hour_utc < timestamptz '2026-12-01' order by hash(market_id || hour_utc::varchar || '{a.seed}b') limit 5"""))
    live = []
    for mid, h, lp, vw, n in rows:
        t0 = int(h.timestamp())
        d = {"market_id": mid, "hour_utc": str(h), "n_trades": n, "ours_last": round(lp, 4), "ours_vwap": round(vw, 4)}
        try:
            params = {"tokenId": tok[mid], "start": t0 - 3600, "end": t0 + 7200, "bucketSeconds": 3600}
            body = json.loads(http_get(DATA_API + "?" + urllib.parse.urlencode(params), tries=3))
            pts = {x["timestamp"]: x["price"] for x in body.get("data", [])}
            if pts:
                d["source"] = "hourly bucket"
                d["live_at_hour_start"] = pts.get(t0); d["live_at_hour_end"] = pts.get(t0 + 3600)
                d["abs_diff_last_vs_start"] = None if pts.get(t0) is None else round(abs(pts[t0] - lp), 4)
                d["abs_diff_last_vs_end"] = None if pts.get(t0 + 3600) is None else round(abs(pts[t0 + 3600] - lp), 4)
            else:  # hourly history is not retained for older windows; use the coarse full-history series
                body = json.loads(http_get(DATA_API + "?" + urllib.parse.urlencode({"tokenId": tok[mid], "interval": "max"}), tries=3))
                pts = [(x["timestamp"], x["price"], x["resolution_seconds"]) for x in body.get("data", [])]
                near = [x for x in pts if x[0] <= t0 + 1800 < x[0] + x[2]]
                d["source"] = "interval=max coarse"
                if near:
                    d["live_point"] = near[0]; d["abs_diff_last_vs_live"] = round(abs(near[0][1] - lp), 4)
                else:
                    d["live_point"] = None; d["n_live_points"] = len(pts)
        except Exception as e:
            d["error"] = str(e)[:100]
        live.append(d)
        time.sleep(0.3)
    res["live_api_check"] = live
    (out / "hourly_verification.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["eligible", "gamma", "hourly", "verify", "all"])
    p.add_argument("--out", default=OUT); p.add_argument("--raw", default=RAW)
    p.add_argument("--min-trades", type=int, default=50)
    p.add_argument("--min-trades-out", type=int, default=50, help="markets with fewer total trades are dropped from the output file")
    p.add_argument("--include-updown", action="store_true")
    p.add_argument("--threads", type=int, default=4); p.add_argument("--mem", default="9GB")
    p.add_argument("--batch", type=int, default=100); p.add_argument("--gamma-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    fs = {"eligible": cmd_eligible, "gamma": cmd_gamma, "hourly": cmd_hourly, "verify": cmd_verify}
    for f in ([fs[k] for k in ("eligible", "gamma", "hourly", "verify")] if a.cmd == "all" else [fs[a.cmd]]):
        f(a)


if __name__ == "__main__":
    main()
