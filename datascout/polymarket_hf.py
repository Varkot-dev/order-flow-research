#!/usr/bin/env python3
"""Streaming ingestion of the Hugging Face dataset SII-WANGZJ/Polymarket_data (MIT per card).

Source: https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data, release 2026-12-23
(tag v2026-12-23, data through 2026-12-22 23:59:59 UTC). Not gated, no token needed.

The 52 GB trades file is never downloaded. DuckDB reads it with HTTP range requests and
only the columns it needs. Only the 0.9 GB markets file is cached, in RAW_DIR (default
/tmp/pmhf_raw, never inside a repository).

Subcommands (run in this order, or use `all`):
  select    count trades per market from the market_id column (about 70 MB of range
            reads), keep resolved binary markets with >= MIN_TRADES trades, draw a
            seeded sample of N markets, write selection.parquet.
  trades    stream the trades of the selected markets into trades_sample.parquet with
            the schema timestamp_utc, market_id, outcome_token, price, size, taker_side
            (+ block_number, log_index as the unique trade key).
            `trades --full` streams ALL trades (1.44 billion rows, tens of GB of output)
            into a directory of per-month parquet files. It refuses to run unless
            --out is outside any git repository and --yes-full is given.
  markets   build markets.parquet for the selected markets: dataset fields plus the
            fields the dataset lacks (category, fee setting, closed/resolved times),
            fetched from the public Polymarket gamma API (no key).
  verify    checks on trades and markets, and a cross-check of a random 100 markets
            against the live gamma API. Writes verification.json.

Definitions (all stated in README.md next to the outputs):
  resolved binary market: closed = 1, answer1 and answer2 and token1 and token2 present,
    outcome_prices exactly ["0","1"] or ["1","0"] (a clean 0/1 settlement).
  outcome_token: token1 (answer1, normally YES/Up/Over) or token2 (answer2), copied from
    the dataset column nonusdc_side. price is the price of that token.
  size: token_amount (outcome tokens, 2 decimals) from the dataset.
  taker_side: taker_direction (BUY or SELL of that token).
  timestamp_utc: block time, UTC, from the integer unix `timestamp` column.
"""
import argparse, json, os, random, subprocess, sys, time, urllib.request, urllib.error
from pathlib import Path

REPO_ID = "SII-WANGZJ/Polymarket_data"
REVISION = "v2026-12-23"
FOLDER = "2026-12-23"
BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{FOLDER}"
TRADES_URL = f"{BASE}/trades.parquet"
MARKETS_URL = f"{BASE}/markets.parquet"
GAMMA = "https://gamma-api.polymarket.com/markets"
UA = "research-data-scout/1.0 (generic academic client)"
DEFAULT_RAW = "/tmp/pmhf_raw"
DEFAULT_OUT = "/mnt/project-files/news-lag/polymarket_hf"

CLEAN_PRICES = ("['0', '1']", "['1', '0']")


def duck(threads=8):
    import duckdb
    c = duckdb.connect()
    c.sql("install httpfs; load httpfs")
    c.sql(f"set threads={threads}")
    return c


def http_get(url, tries=5, timeout=60):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            time.sleep(min(60, 2 ** (i + 1)) if e.code in (429, 500, 502, 503, 504) else 1)
            if e.code not in (429, 500, 502, 503, 504):
                break
        except Exception as e:
            last = e
            time.sleep(2 ** i)
    raise last


def need_disk(path, gb):
    st = os.statvfs(path)
    free = st.f_bavail * st.f_frsize / 1e9
    if free < gb:
        sys.exit(f"only {free:.1f} GB free at {path}, need {gb} GB. Run df -h first.")


def ensure_markets(raw):
    raw = Path(raw); raw.mkdir(parents=True, exist_ok=True)
    f = raw / "markets.parquet"
    if not f.exists():
        need_disk(raw, 3)
        subprocess.run(["curl", "-sSL", "--fail", "-o", str(f), MARKETS_URL], check=True)
    return f


def eligible_sql(markets, counts, min_trades, max_trades, exclude_updown):
    ud = "and m.slug not like '%-updown-%'" if exclude_updown else ""
    return f"""
      select m.*, n.n as n_trades
      from read_parquet('{markets}') m join read_parquet('{counts}') n on n.market_id = m.id
      where m.closed = 1 and m.token1 is not null and m.token2 is not null
        and m.answer1 is not null and m.answer2 is not null
        and m.outcome_prices in ('{CLEAN_PRICES[0].replace("'", "''")}', '{CLEAN_PRICES[1].replace("'", "''")}')
        and n.n >= {min_trades} and n.n <= {max_trades} {ud}"""


def cmd_select(a):
    raw = Path(a.raw); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    markets = ensure_markets(raw)
    c = duck(a.threads)
    counts = raw / "trade_counts.parquet"
    if not counts.exists():
        t = time.time()
        c.sql(f"copy (select market_id, count(*) n from read_parquet('{TRADES_URL}') group by 1) to '{counts}'")
        print(f"counted trades per market in {time.time()-t:.0f}s")
    tot = c.sql(f"select count(*), sum(n) from read_parquet('{counts}')").fetchall()[0]
    print(f"markets with >=1 trade: {tot[0]}, trades in table: {tot[1]}")
    stats = {}
    for label, mx, ud in (("all_resolved_binary_ge50", 10**12, False),
                          ("excl_updown_ge50", 10**12, True),
                          ("selection_pool", a.max_trades, a.exclude_updown)):
        r = c.sql(f"select count(*), coalesce(sum(n_trades),0) from ({eligible_sql(markets, counts, a.min_trades, mx, ud)})").fetchall()[0]
        stats[label] = {"markets": r[0], "trades": int(r[1])}
        print(label, stats[label])
    pool = eligible_sql(markets, counts, a.min_trades, a.max_trades, a.exclude_updown)
    sel = out / "selection.parquet"
    c.sql(f"""copy (select * from ({pool}) order by md5(id || '{a.seed}') limit {a.n_markets}) to '{sel}' (format parquet, compression zstd)""")
    r = c.sql(f"select count(*), sum(n_trades), min(n_trades), max(n_trades) from read_parquet('{sel}')").fetchall()[0]
    stats["selected"] = {"markets": r[0], "trades": int(r[1]), "min_trades": r[2], "max_trades": r[3]}
    stats["params"] = {"min_trades": a.min_trades, "max_trades": a.max_trades, "n_markets": a.n_markets,
                       "seed": a.seed, "exclude_updown": a.exclude_updown, "revision": REVISION}
    (out / "selection_stats.json").write_text(json.dumps(stats, indent=1))
    print("selected", stats["selected"])


TRADE_COLS = """
  to_timestamp(t.timestamp) as timestamp_utc_tz,
  t.market_id, t.nonusdc_side as outcome_token, t.price, t.token_amount as size,
  t.taker_direction as taker_side, t.block_number, t.log_index"""


def cmd_trades(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c = duck(a.threads)
    if a.full:
        if not a.yes_full:
            sys.exit("--full streams 1.44 billion rows; pass --yes-full and an --out directory with enough space")
        o = Path(a.out).resolve()
        if any((p / ".git").exists() for p in [o, *o.parents]):
            sys.exit("--out is inside a git repository; raw-scale output must not go in a repo")
        need_disk(o, 120)
        c.sql(f"""copy (select {TRADE_COLS.replace('timestamp_utc_tz','timestamp_utc')}
                        , strftime(to_timestamp(t.timestamp), '%Y-%m') as month
                        from read_parquet('{TRADES_URL}') t)
                  to '{o}/trades_full' (format parquet, compression zstd, partition_by (month), overwrite_or_ignore true)""")
        print("wrote", o / "trades_full")
        return
    sel = out / "selection.parquet"
    if not sel.exists():
        sys.exit("run `select` first")
    t0 = time.time()
    dest = out / "trades_sample.parquet"
    c.sql(f"create table sel as select id from read_parquet('{sel}')")
    c.sql(f"""copy (
        select {TRADE_COLS.replace('timestamp_utc_tz','timestamp_utc')}
        from read_parquet('{TRADES_URL}') t semi join sel on sel.id = t.market_id
        order by t.market_id, t.timestamp, t.block_number, t.log_index)
      to '{dest}' (format parquet, compression zstd, compression_level 19, row_group_size 200000)""")
    r = c.sql(f"select count(*), count(distinct market_id) from read_parquet('{dest}')").fetchall()[0]
    print(f"trades_sample: {r[0]} rows, {r[1]} markets, {dest.stat().st_size/1e6:.1f} MB, {time.time()-t0:.0f}s")


def gamma_one(mid):
    j = json.loads(http_get(f"{GAMMA}?id={mid}&closed=true&include_tag=true"))
    return j[0] if j else None


def pick_category(g):
    if not g:
        return None, None
    cat = g.get("category")
    if cat:
        return cat, "gamma.market.category"
    if g.get("tags"):
        return "|".join(g["tags"]), "gamma.market.tags (include_tag=true)"
    for e in g.get("events") or []:
        if e.get("category"):
            return e["category"], "gamma.event.category"
    for e in g.get("events") or []:
        tags = [t.get("label") for t in (e.get("tags") or []) if t.get("label")]
        if tags:
            return "|".join(tags), "gamma.event.tags"
    return None, None


def cmd_markets(a):
    import duckdb
    out = Path(a.out)
    sel = out / "selection.parquet"
    cache = Path(a.raw) / "gamma_cache.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    gc = json.loads(cache.read_text()) if cache.exists() else {}
    ids = [r[0] for r in duckdb.sql(f"select id from read_parquet('{sel}') order by id").fetchall()]
    t = time.time()
    for i, mid in enumerate(ids):
        if mid in gc and (gc[mid] is None or "tags" in gc[mid]):
            continue
        try:
            g = gamma_one(mid)
        except Exception as e:
            g = {"_error": str(e)}
        gc[mid] = None if g is None else {k: g.get(k) for k in (
            "id", "closed", "outcomePrices", "closedTime", "endDate", "umaEndDate", "createdAt",
            "category", "feesEnabled", "feeType", "feeSchedule", "takerBaseFee", "makerBaseFee",
            "umaResolutionStatus", "enableOrderBook", "_error")} | {
            "tags": [t.get("label") for t in (g.get("tags") or []) if t.get("label")],
            "events": [{"category": e.get("category"), "tags": [{"label": x.get("label")} for x in (e.get("tags") or [])]}
                       for e in (g.get("events") or [])[:1]]}
        time.sleep(a.gamma_pause)
        if i % 250 == 0:
            cache.write_text(json.dumps(gc)); print(f"gamma {i}/{len(ids)} {time.time()-t:.0f}s", flush=True)
    cache.write_text(json.dumps(gc))
    rows = []
    for r in duckdb.sql(f"select * from read_parquet('{sel}') order by id").fetchall():
        d = dict(zip([x[0] for x in duckdb.sql(f"describe select * from read_parquet('{sel}')").fetchall()], r))
        g = gc.get(d["id"])
        cat, cat_src = pick_category(g)
        win1 = d["outcome_prices"] == CLEAN_PRICES[1]  # ['1','0'] means answer1 won
        fee = None
        if g and not g.get("_error"):
            fee = json.dumps({"feesEnabled": g.get("feesEnabled"), "feeType": g.get("feeType"),
                              "feeSchedule": g.get("feeSchedule"), "takerBaseFee": g.get("takerBaseFee"),
                              "makerBaseFee": g.get("makerBaseFee")}, sort_keys=True)
        rows.append({
            "market_id": d["id"], "condition_id": d["condition_id"], "question": d["question"], "slug": d["slug"],
            "event_title": d["event_title"], "category": cat, "category_source": cat_src,
            "answer1": d["answer1"], "answer2": d["answer2"], "token1": d["token1"], "token2": d["token2"],
            "created_utc": d["created_at"], "end_date_utc": d["end_date"],
            "closed_time_utc": parse_ts(g.get("closedTime")) if g else None,
            "uma_end_date_utc": parse_ts(g.get("umaEndDate")) if g else None,
            "uma_resolution_status": g.get("umaResolutionStatus") if g else None,
            "dataset_updated_utc": d["updated_at"],
            "outcome_prices": d["outcome_prices"],
            "winning_outcome": d["answer1"] if win1 else d["answer2"],
            "winning_token": "token1" if win1 else "token2",
            "fee_setting_json": fee, "neg_risk": d["neg_risk"], "volume_usd": d["volume"], "n_trades": d["n_trades"],
            "gamma_found": bool(g and not g.get("_error")),
        })
    import pyarrow as pa, pyarrow.parquet as pq
    tbl = pa.Table.from_pylist(rows)
    pq.write_table(tbl, out / "markets.parquet", compression="zstd")
    print("markets.parquet rows", tbl.num_rows, "gamma_found", sum(r["gamma_found"] for r in rows))


def parse_ts(s):
    """Parse gamma time strings (ISO with Z or '2025-05-25 05:32:35+00') to aware UTC datetime."""
    from datetime import datetime, timezone
    if not s:
        return None
    s = s.strip().replace("Z", "+00:00")
    if len(s) > 3 and s[-3] in "+-" and s[-6:-5] != ":":
        s += ":00"
    try:
        d = datetime.fromisoformat(s.replace(" ", "T", 1) if "T" not in s else s)
    except ValueError:
        return None  # unparseable gamma string; counted as missing by callers
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def cmd_verify(a):
    import duckdb
    out = Path(a.out)
    T = f"read_parquet('{out}/trades_sample.parquet')"
    M = f"read_parquet('{out}/markets.parquet')"
    res = {"release": REVISION}
    q = lambda s: duckdb.sql(s).fetchall()[0]
    n, = q(f"select count(*) from {T}")
    res["trades_rows"] = n
    res["markets_rows"] = q(f"select count(*) from {M}")[0]
    res["markets_with_trades"] = q(f"select count(distinct market_id) from {T}")[0]
    res["markets_with_ge50_trades_in_sample"] = q(f"select count(*) from (select market_id from {T} group by 1 having count(*)>=50)")[0]
    res["trade_count_mismatch_vs_counts_table"] = q(f"""select count(*) from (select m.market_id, m.n_trades, count(t.market_id) c from {M} m
        left join {T} t using (market_id) group by 1,2) where n_trades <> c""")[0]
    res["duplicate_trade_keys"] = q(f"select count(*) - count(distinct (block_number, log_index)) from {T}")[0]
    res["price_outside_0_1_or_null"] = q(f"select count(*) from {T} where price is null or price < 0 or price > 1")[0]
    res["price_exactly_0_or_1"] = q(f"select count(*) from {T} where price in (0,1)")[0]
    res["size_not_positive_or_null"] = q(f"select count(*) from {T} where size is null or size <= 0")[0]
    res["bad_taker_side"] = q(f"select count(*) from {T} where taker_side not in ('BUY','SELL') or taker_side is null")[0]
    res["bad_outcome_token"] = q(f"select count(*) from {T} where outcome_token not in ('token1','token2') or outcome_token is null")[0]
    res["null_any_core_field"] = q(f"select count(*) from {T} where timestamp_utc is null or market_id is null")[0]
    res["trades_before_created"] = q(f"select count(*) from {T} t join {M} m using (market_id) where t.timestamp_utc < m.created_utc")[0]
    res["trades_before_created_by_more_than_60s"] = q(f"select count(*) from {T} t join {M} m using (market_id) where t.timestamp_utc < m.created_utc - interval 60 second")[0]
    # Resolution reference: gamma closedTime; fallback uma_end_date; dataset has no resolved-time column.
    ref = "coalesce(closed_time_utc, uma_end_date_utc)"
    res["markets_with_reference_resolution_time"] = q(f"select count(*) from {M} where {ref} is not null")[0]
    for slack in (0, 3600, 86400):
        res[f"trades_after_gamma_closed_time_slack_{slack}s"] = q(f"""select count(*) from {T} t join {M} m using (market_id)
            where {ref} is not null and t.timestamp_utc > {ref} + interval {slack} second""")[0]
    res["trades_after_end_date_by_gt_1day"] = q(f"select count(*) from {T} t join {M} m using (market_id) where t.timestamp_utc > m.end_date_utc + interval 1 day")[0]
    res["markets_with_trades_after_closed_time_gt_1h"] = q(f"""select count(distinct market_id) from {T} t join {M} m using (market_id)
        where {ref} is not null and t.timestamp_utc > {ref} + interval 3600 second""")[0]
    res["tz_note"] = ("timestamp_utc is to_timestamp() of the integer unix seconds column, "
                      "stored as TIMESTAMPTZ (instant in UTC); markets times are timestamptz UTC; gamma times carry Z or +00.")
    res["timestamp_min"], res["timestamp_max"] = [str(x) for x in q(f"select min(timestamp_utc), max(timestamp_utc) from {T}")]
    res["sample_resolution_outcome_internal"] = {
        "winner_matches_outcome_prices": q(f"select count(*) from {M} where (winning_token='token1') <> (outcome_prices = '[''1'', ''0'']')")[0]}
    # Live gamma cross-check on random markets
    rng = random.Random(a.seed)
    ids = sorted(r[0] for r in duckdb.sql(f"select market_id from {M}").fetchall())
    pick = rng.sample(ids, min(a.xcheck_n, len(ids)))
    rows = {r[0]: r for r in duckdb.sql(f"""select market_id, winning_outcome, winning_token, answer1, answer2, created_utc, end_date_utc,
        closed_time_utc, uma_end_date_utc, outcome_prices from {M}""").fetchall()}
    err = {"not_found": 0, "not_closed": 0, "outcome_prices_not_clean": 0, "winner_mismatch": 0,
           "end_date_mismatch_gt_60s": 0, "closed_time_missing": 0, "closed_time_differs_from_stored_gt_60s": 0,
           "created_mismatch_gt_60s": 0, "uma_not_resolved": 0}
    detail = []
    for mid in pick:
        r = rows[mid]
        try:
            j = json.loads(http_get(f"{GAMMA}?id={mid}&closed=true")); g = j[0] if j else None
        except Exception as e:
            g = None
        time.sleep(a.gamma_pause)
        if not g:
            err["not_found"] += 1; detail.append((mid, "not_found")); continue
        flags = []
        if not g.get("closed"):
            err["not_closed"] += 1; flags.append("not_closed")
        try:
            p = [float(x) for x in json.loads(g["outcomePrices"])]
        except Exception:
            p = []
        if sorted(p) != [0.0, 1.0]:
            err["outcome_prices_not_clean"] += 1; flags.append("prices_not_clean")
        else:
            gw = "token1" if p[0] == 1.0 else "token2"
            if gw != r[2]:
                err["winner_mismatch"] += 1; flags.append("winner_mismatch")
        ed = parse_ts(g.get("endDate"))
        if ed and abs((ed - r[6]).total_seconds()) > 60:
            err["end_date_mismatch_gt_60s"] += 1; flags.append("end_date")
        cr = parse_ts(g.get("createdAt"))
        if cr and abs((cr - r[5]).total_seconds()) > 60:
            err["created_mismatch_gt_60s"] += 1; flags.append("created")
        ct = parse_ts(g.get("closedTime"))
        if not ct:
            err["closed_time_missing"] += 1; flags.append("closed_time_missing")
        elif r[7] is not None and abs((ct - r[7]).total_seconds()) > 60:
            err["closed_time_differs_from_stored_gt_60s"] += 1; flags.append("closed_time_drift")
        if g.get("umaResolutionStatus") != "resolved":
            err["uma_not_resolved"] += 1; flags.append("uma:" + str(g.get("umaResolutionStatus")))
        if flags:
            detail.append((mid, flags))
    res["gamma_crosscheck"] = {"n": len(pick), "seed": a.seed, "counts": err,
                               "rates": {k: v / len(pick) for k, v in err.items()},
                               "flagged_examples": detail[:40]}
    (out / "verification.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["select", "trades", "markets", "verify", "all"])
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--raw", default=DEFAULT_RAW, help="cache for raw files; keep outside any repo")
    p.add_argument("--n-markets", type=int, default=5000)
    p.add_argument("--min-trades", type=int, default=50)
    p.add_argument("--max-trades", type=int, default=6000,
                   help="upper bound on trades per selected market so the sample fits the size cap")
    p.add_argument("--no-exclude-updown", dest="exclude_updown", action="store_false",
                   help="keep the auto-generated *-updown-* short crypto markets in the pool")
    p.add_argument("--seed", default="pmhf-1")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--full", action="store_true"); p.add_argument("--yes-full", action="store_true")
    p.add_argument("--gamma-pause", type=float, default=0.15)
    p.add_argument("--xcheck-n", type=int, default=100)
    a = p.parse_args()
    if a.cmd == "all":
        for f in (cmd_select, cmd_trades, cmd_markets, cmd_verify):
            f(a)
    else:
        {"select": cmd_select, "trades": cmd_trades, "markets": cmd_markets, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
