#!/usr/bin/env python3
"""Fetch and validate Binance public aggTrades archives (data.binance.vision).

Public data, no key. Terms: github.com/binance/binance-public-data/blob/master/
TERMS_AND_CONDITIONS.md says the datasets are CC BY-NC-SA 4.0, non-commercial
research use only, no redistribution or hosting of the datasets, attribution to
"Binance Vision" required. Keep any output private and do not publish rows.

Subcommands
  plan   print the sampled dates (fixed seed) as a comma list
  fetch  download zip + .CHECKSUM, verify SHA256, validate, write parquet
  check  print the manifest summary of an output directory

Markets: --market spot  -> data/spot/<period>/aggTrades/<SYM>/
         --market um    -> data/futures/um/<period>/aggTrades/<SYM>/
Period:  daily (default) or --monthly (one zip per month).

Output columns (parquet, zstd): agg_trade_id, price, qty, first_trade_id,
last_trade_id, timestamp_ms, is_buyer_maker.
  * price, qty are float64 (8 decimal source strings; float64 holds them to ~15
    significant digits, so values are not bit-exact decimals).
  * The spot column "was best price match" is dropped.
  * Timestamp unit: spot files from 2025-01-01 carry microseconds (16 digits),
    earlier spot files and futures files carry milliseconds (13 digits). The
    unit is detected per file from magnitude (>= 1e14 means microseconds) and
    converted with floor division by 1000. Sub-millisecond order is therefore
    not kept, but the monotone check is done on the raw unit before conversion.
    The detected unit is recorded in the manifest.

Quality checks per file (manifest.jsonl, one JSON per zip):
  checksum_ok, rows, id_gap_events and id_missing (agg_trade_id not +1),
  id_non_increasing, ts_non_monotone (raw unit), ts_equal_prev, bad_price,
  bad_qty, first_gt_last, out_of_day_rows (daily only), hours_covered (of 24),
  first/last timestamp, max_gap_seconds, parquet row count equals csv row count.
Nothing here computes returns or signals.

Reproduction (the 42 file spot sample; 14 days chosen by plan, seed 20261225,
two stratified whole weeks in 2025-06-30..2026-11-29; add --market um for futures):
  python3 binance_aggtrades.py fetch --symbols BTCUSDT,ETHUSDT,SOLUSDT \\
    --dates $(python3 binance_aggtrades.py plan) --out OUTDIR --raw-dir /tmp/binance_raw
Full year per symbol (daily): --start 2025-01-01 --end 2025-12-31 (add --monthly with
--start 2025-01 --end 2025-12 for the monthly zips). Re-running skips days already
in manifest.jsonl with a passing checksum.
"""
import argparse, calendar, datetime as dt, hashlib, json, os, random, shutil
import sys, time, urllib.error, urllib.request, zipfile

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

BASE = "https://data.binance.vision/data"
LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
UA = "research-data-scout/1.0 (generic academic client)"
COLS = ["agg_trade_id", "price", "qty", "first_trade_id", "last_trade_id",
        "timestamp", "is_buyer_maker", "best_match"]
OUT_COLS = ["agg_trade_id", "price", "qty", "first_trade_id", "last_trade_id",
            "timestamp_ms", "is_buyer_maker"]
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SEED = 20261225


def prefix(market, period, sym):
    root = "spot" if market == "spot" else "futures/um"
    return f"{root}/{period}/aggTrades/{sym}"


def name_for(sym, key):
    return f"{sym}-aggTrades-{key}"


def http(url, method="GET", timeout=120, retries=4):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, method=method, headers={"User-Agent": UA})
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
            last = e
        except Exception as e:
            last = e
        time.sleep(2 ** i)
    raise last


def remote_size(url):
    try:
        with http(url, "HEAD") as r:
            return int(r.headers["Content-Length"])
    except urllib.error.HTTPError:
        return None


def download(url, dest):
    t0 = time.time()
    tmp = dest + ".part"
    with http(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, dest)
    return time.time() - t0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sample_dates(n, seed, start, end, per_week=7):
    """Fixed-seed choice of whole 7 day windows (Monday start) in [start, end];
    returns n days made of n/7 whole weeks, one per equal-width block of the span."""
    s = dt.date.fromisoformat(start)
    e = dt.date.fromisoformat(end)
    mondays = []
    d = s + dt.timedelta(days=(7 - s.weekday()) % 7)
    while d + dt.timedelta(days=6) <= e:
        mondays.append(d)
        d += dt.timedelta(days=7)
    k = max(1, n // per_week)
    rng = random.Random(seed)
    # stratified: one week drawn at random from each of k equal-width blocks
    # of the span, so the sample is spread over the whole period
    blocks = [mondays[i * len(mondays) // k:(i + 1) * len(mondays) // k] for i in range(k)]
    pick = sorted(rng.choice(b) for b in blocks)
    return [(m + dt.timedelta(days=i)).isoformat() for m in pick for i in range(per_week)]


def daterange(start, end):
    d = dt.date.fromisoformat(start)
    e = dt.date.fromisoformat(end)
    while d <= e:
        yield d.isoformat()
        d += dt.timedelta(days=1)


def monthrange(start, end):
    y, m = int(start[:4]), int(start[5:7])
    ey, em = int(end[:4]), int(end[5:7])
    while (y, m) <= (ey, em):
        yield f"{y:04d}-{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


class Stats:
    def __init__(self, day_start_ms=None, day_end_ms=None):
        self.rows = 0
        self.last_id = None
        self.last_ts = None
        self.gap_events = 0
        self.missing = 0
        self.non_inc = 0
        self.ts_back = 0
        self.ts_equal = 0
        self.bad_price = 0
        self.bad_qty = 0
        self.first_gt_last = 0
        self.out_of_day = 0
        self.hours = set()
        self.first_ts = None
        self.max_gap_ms = 0
        self.units = set()
        self.day_rows = {}
        self.ds, self.de = day_start_ms, day_end_ms

    def add(self, tbl):
        ids = tbl["agg_trade_id"].to_numpy()
        ts = tbl["timestamp"].to_numpy()
        px = tbl["price"].to_numpy()
        q = tbl["qty"].to_numpy()
        f = tbl["first_trade_id"].to_numpy()
        l = tbl["last_trade_id"].to_numpy()
        n = len(ids)
        if n == 0:
            return None
        unit = "us" if ts.max() >= 10 ** 14 else "ms"
        self.units.add(unit)
        ts_ms = ts // 1000 if unit == "us" else ts
        if self.last_id is not None:
            ids_c = np.concatenate([[self.last_id], ids])
            ts_c = np.concatenate([[self.last_ts], ts])
        else:
            ids_c, ts_c = ids, ts
        d = np.diff(ids_c)
        self.non_inc += int((d <= 0).sum())
        g = d > 1
        self.gap_events += int(g.sum())
        self.missing += int((d[g] - 1).sum())
        dt_ = np.diff(ts_c)
        self.ts_back += int((dt_ < 0).sum())
        self.ts_equal += int((dt_ == 0).sum())
        div = 1000 if unit == "us" else 1
        if len(dt_):
            self.max_gap_ms = max(self.max_gap_ms, int(dt_.max() // div))
        self.bad_price += int((~(px > 0)).sum())
        self.bad_qty += int((~(q > 0)).sum())
        self.first_gt_last += int((f > l).sum())
        if self.first_ts is None:
            self.first_ts = int(ts_ms[0])
        if self.ds is not None:
            self.out_of_day += int(((ts_ms < self.ds) | (ts_ms >= self.de)).sum())
        hrs = np.unique(ts_ms // 3_600_000)
        self.hours.update(int(h) for h in hrs)
        days, cnt = np.unique(ts_ms // 86_400_000, return_counts=True)
        for dd, c in zip(days, cnt):
            self.day_rows[int(dd)] = self.day_rows.get(int(dd), 0) + int(c)
        self.rows += n
        self.last_id, self.last_ts = int(ids[-1]), int(ts[-1])
        self.last_ts_ms = int(ts_ms[-1])
        return ts_ms


def convert_zip(zpath, ppath, key, monthly):
    """Stream the csv inside the zip to parquet; return stats dict."""
    if monthly:
        y, m = int(key[:4]), int(key[5:7])
        ds = None
    else:
        d0 = dt.datetime.fromisoformat(key).replace(tzinfo=dt.timezone.utc)
        ds = int(d0.timestamp() * 1000)
    st = Stats(ds, None if ds is None else ds + 86_400_000)
    with zipfile.ZipFile(zpath) as zf:
        members = [i for i in zf.infolist() if i.filename.endswith(".csv")]
        if len(members) != 1:
            raise RuntimeError(f"expected one csv in zip, got {len(members)}")
        with zf.open(members[0]) as raw:
            head = raw.peek(200)[:200].decode("ascii", "replace")
            header = head.lower().startswith("agg_trade_id")
            ncol = head.split("\n")[0].count(",") + 1
            names = COLS[:ncol]
            types = {"agg_trade_id": pa.int64(), "price": pa.float64(), "qty": pa.float64(),
                     "first_trade_id": pa.int64(), "last_trade_id": pa.int64(),
                     "timestamp": pa.int64(), "is_buyer_maker": pa.bool_()}
            if ncol == 8:
                types["best_match"] = pa.bool_()
            rd = pacsv.open_csv(
                raw,
                read_options=pacsv.ReadOptions(column_names=names, skip_rows=1 if header else 0,
                                               block_size=1 << 25),
                convert_options=pacsv.ConvertOptions(column_types=types,
                                                     true_values=["true", "True", "TRUE"],
                                                     false_values=["false", "False", "FALSE"]))
            schema = pa.schema([("agg_trade_id", pa.int64()), ("price", pa.float64()),
                                ("qty", pa.float64()), ("first_trade_id", pa.int64()),
                                ("last_trade_id", pa.int64()), ("timestamp_ms", pa.int64()),
                                ("is_buyer_maker", pa.bool_())])
            tmp = ppath + ".part"
            with pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=6) as w:
                for batch in rd:
                    tbl = pa.Table.from_batches([batch])
                    ts_ms = st.add(tbl)
                    if ts_ms is None:
                        continue
                    out = pa.table({
                        "agg_trade_id": tbl["agg_trade_id"], "price": tbl["price"],
                        "qty": tbl["qty"], "first_trade_id": tbl["first_trade_id"],
                        "last_trade_id": tbl["last_trade_id"],
                        "timestamp_ms": pa.array(ts_ms, pa.int64()),
                        "is_buyer_maker": tbl["is_buyer_maker"]}, schema=schema)
                    w.write_table(out)
            os.replace(tmp, ppath)
    prows = pq.ParquetFile(ppath).metadata.num_rows
    res = {
        "rows": st.rows, "parquet_rows": prows, "rows_match": prows == st.rows,
        "ts_unit_raw": sorted(st.units), "has_header": header, "csv_columns": ncol,
        "id_gap_events": st.gap_events, "id_missing": st.missing,
        "id_non_increasing": st.non_inc, "ts_non_monotone": st.ts_back,
        "ts_equal_prev": st.ts_equal, "bad_price": st.bad_price, "bad_qty": st.bad_qty,
        "first_gt_last": st.first_gt_last, "hours_covered": len(st.hours),
        "first_ts_ms": st.first_ts, "last_ts_ms": getattr(st, "last_ts_ms", None),
        "max_gap_seconds": round(st.max_gap_ms / 1000, 3),
        "days_present": len(st.day_rows),
    }
    if not monthly:
        res["out_of_day_rows"] = st.out_of_day
        res["utc_day_ok"] = st.out_of_day == 0 and st.rows > 0
        res["day_full_24h"] = len(st.hours) == 24
    else:
        ndays = calendar.monthrange(int(key[:4]), int(key[5:7]))[1]
        res["expected_days"] = ndays
        res["day_rows"] = {dt.datetime.fromtimestamp(k * 86400, dt.timezone.utc).date().isoformat(): v
                           for k, v in sorted(st.day_rows.items())}
    res["quality_ok"] = (res["rows_match"] and st.non_inc == 0 and st.ts_back == 0
                         and st.bad_price == 0 and st.bad_qty == 0 and st.first_gt_last == 0
                         and (monthly or res["utc_day_ok"]))
    return res


def load_manifest(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            done[(r["market"], r["symbol"], r["key"])] = r
    return done


def cmd_plan(a):
    print(",".join(sample_dates(a.n, a.seed, a.span_start, a.span_end)))


def cmd_fetch(a):
    period = "monthly" if a.monthly else "daily"
    syms = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
    if a.dates:
        keys = a.dates.split(",")
    elif a.monthly:
        keys = list(monthrange(a.start, a.end))
    else:
        keys = list(daterange(a.start, a.end))
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.raw_dir, exist_ok=True)
    mpath = os.path.join(a.out, "manifest.jsonl")
    done = load_manifest(mpath)
    jobs = [(s, k) for s in syms for k in keys]
    # disk estimate from HEAD sizes
    sizes = {}
    for s, k in jobs:
        url = f"{BASE}/{prefix(a.market, period, s)}/{name_for(s, k)}.zip"
        sizes[(s, k)] = remote_size(url)
    have = [v for v in sizes.values() if v]
    zip_total = sum(have)
    est_parquet = zip_total * a.parquet_ratio
    free_tmp = shutil.disk_usage(a.raw_dir).free
    free_out = shutil.disk_usage(a.out).free
    print(f"jobs={len(jobs)} available={len(have)} missing_remote={len(jobs) - len(have)} "
          f"zip_total={zip_total / 1e9:.2f} GB est_parquet={est_parquet / 1e9:.2f} GB "
          f"(ratio {a.parquet_ratio}) free_raw_dir={free_tmp / 1e9:.1f} GB free_out={free_out / 1e9:.1f} GB",
          flush=True)
    need_raw = max(have) if have else 0
    if free_tmp < need_raw * 3 or free_out < est_parquet * 1.2:
        sys.exit("not enough disk")
    if a.dry_run:
        return
    for s, k in jobs:
        if (a.market, s, k) in done and done[(a.market, s, k)].get("checksum_ok") and not a.force:
            continue
        rec = {"market": a.market, "period": period, "symbol": s, "key": k,
               "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        if sizes[(s, k)] is None:
            rec.update(available=False, checksum_ok=False)
            _log(mpath, rec)
            print(f"{s} {k} not available (404)", flush=True)
            continue
        base_url = f"{BASE}/{prefix(a.market, period, s)}/{name_for(s, k)}"
        zpath = os.path.join(a.raw_dir, name_for(s, k) + ".zip")
        pdir = os.path.join(a.out, a.market, period, s)
        os.makedirs(pdir, exist_ok=True)
        ppath = os.path.join(pdir, name_for(s, k) + ".parquet")
        try:
            secs = download(base_url + ".zip", zpath)
            expected = http(base_url + ".zip.CHECKSUM").read().decode().split()[0].lower()
            actual = sha256_file(zpath)
            rec.update(available=True, zip_bytes=os.path.getsize(zpath), download_seconds=round(secs, 2),
                       sha256_expected=expected, sha256_actual=actual, checksum_ok=expected == actual)
            if rec["checksum_ok"]:
                t1 = time.time()
                rec.update(convert_zip(zpath, ppath, k, a.monthly))
                rec["convert_seconds"] = round(time.time() - t1, 2)
                rec["parquet_bytes"] = os.path.getsize(ppath)
                rec["parquet_path"] = ppath
            else:
                if os.path.exists(ppath):
                    os.remove(ppath)
        except Exception as e:
            rec.update(error=repr(e), checksum_ok=rec.get("checksum_ok", False), quality_ok=False)
        finally:
            if not a.keep_raw and os.path.exists(zpath):
                os.remove(zpath)
        _log(mpath, rec)
        print(f"{s} {k} ck={rec.get('checksum_ok')} q={rec.get('quality_ok')} rows={rec.get('rows')} "
              f"gaps={rec.get('id_gap_events')} dl={rec.get('download_seconds')}s "
              f"pq={rec.get('parquet_bytes', 0) / 1e6:.1f}MB unit={rec.get('ts_unit_raw')}", flush=True)


def _log(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_check(a):
    rows = list(load_manifest(os.path.join(a.out, "manifest.jsonl")).values())
    av = [r for r in rows if r.get("available")]
    ck = sum(1 for r in av if r.get("checksum_ok"))
    print(f"files={len(rows)} available={len(av)} checksum_ok={ck} quality_ok="
          f"{sum(1 for r in av if r.get('quality_ok'))} rows={sum(r.get('rows', 0) for r in av)} "
          f"id_missing={sum(r.get('id_missing', 0) for r in av)} "
          f"gap_events={sum(r.get('id_gap_events', 0) for r in av)} "
          f"parquet_GB={sum(r.get('parquet_bytes', 0) for r in av) / 1e9:.3f} "
          f"zip_GB={sum(r.get('zip_bytes', 0) for r in av) / 1e9:.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--n", type=int, default=14)
    pl.add_argument("--seed", type=int, default=SEED)
    pl.add_argument("--span-start", default="2025-01-06")
    pl.add_argument("--span-end", default="2026-12-20")
    pl.set_defaults(fn=cmd_plan)
    f = sub.add_parser("fetch")
    f.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    f.add_argument("--start")
    f.add_argument("--end")
    f.add_argument("--dates", help="comma list of YYYY-MM-DD (or YYYY-MM with --monthly); overrides start/end")
    f.add_argument("--out", required=True)
    f.add_argument("--market", choices=["spot", "um"], default="spot")
    f.add_argument("--monthly", action="store_true")
    f.add_argument("--raw-dir", default="/tmp/binance_raw")
    f.add_argument("--keep-raw", action="store_true")
    f.add_argument("--parquet-ratio", type=float, default=0.8,
                   help="assumed parquet bytes / zip bytes (measured 0.72 on 42 spot days) for the disk estimate")
    f.add_argument("--dry-run", action="store_true")
    f.add_argument("--force", action="store_true")
    f.set_defaults(fn=cmd_fetch)
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_check)
    a = p.parse_args()
    if a.cmd == "fetch" and not (a.dates or (a.start and a.end)):
        p.error("fetch needs --dates or --start and --end")
    a.fn(a)


if __name__ == "__main__":
    main()
