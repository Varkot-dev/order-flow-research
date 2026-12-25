#!/usr/bin/env python3
"""Backfill GDELT 2.0 GKG metadata for an unscheduled-news index.

Stores metadata only: GKG record id, 15-minute file stamp (UTC, used as the
earliest public time), source domain, article URL, full V2 theme list and the
overall tone. Article text is never stored, article URLs are never fetched,
and person names are dropped. Only public GDELT files are used.

Source: GDELT Project, GDELT 2.0 Global Knowledge Graph,
http://data.gdeltproject.org/gdeltv2/ (see masterfilelist.txt for the index).

Usage:
  python3 gdelt_gkg.py run   --start 2025-03-03 --end 2025-03-03 --out DIR [--cache DIR]
  python3 gdelt_gkg.py probe --stamps 20250102000000 [--cache DIR]
"""
import argparse
import collections
import concurrent.futures as cf
import datetime as dt
import gzip
import io
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile

BASE = "http://data.gdeltproject.org/gdeltv2/"
MASTER_URL = BASE + "masterfilelist.txt"
UA = "gdelt-gkg-backfill/1.0 (generic research client)"
GKG_COLS = 27          # GKG 2.1 tab-separated columns, no header row
COL_ID, COL_DATE, COL_DOMAIN, COL_URL = 0, 1, 3, 4
COL_V2THEMES, COL_V2TONE = 8, 15
STAMP_FMT = "%Y%m%d%H%M%S"

# Keyword groups. A record is kept if at least one V2 theme name (offset
# removed) matches a pattern in at least one group. Patterns are regexes
# matched with re.search against the theme name. Fixed before the real run.
THEME_GROUPS = {
    "macro": [
        r"^ECON_(INFLATION|DEFLATION|INTEREST_RATES|STOCKMARKET|DEBT|SOVEREIGN_DEBT|"
        r"BUDGET_DEFICIT|CURRENCY_EXCHANGE_RATE|EMERGINGECON|RECESSION|GDP|UNEMPLOYMENT)$",
        r"^WB_442_INFLATION$",
        r"^WB_444_MONETARY_POLICY$",
        r"^WB_1098_MONETARY_AND_FINANCIAL_STABILITY$",
        r"^EPU_POLICY_(MONETARY_POLICY|INTEREST_RATES?)$",
    ],
    "central_bank": [
        r"^(ECON_CENTRALBANK|CENTRAL_BANKS?|FED|FEDERAL_RESERVE|ECON_FEDERALRESERVE)$",
        r"^WB_1235_CENTRAL_BANKS$",
        r"^EPU_POLICY_(CENTRAL_BANK|FEDERAL_RESERVE)$",
    ],
    "tariffs_trade": [
        r"TARIFF",
        r"^ECON_TRADE_DISPUTE$",
        r"^ECON_FREETRADE$",
        r"^TAX_ECON_FREETRADEAGREEMENTS",
        r"^EPU_CATS_TRADE_POLICY$",
        r"^EPU_POLICY_WORLD_TRADE_ORGANIZATION$",
        r"^WB_\d+_TRADE_(POLICY|FACILITATION|IN_GOODS|LINKAGES)",
    ],
    "shipping_ports": [
        r"^WB_\d+_PORTS?$",
        r"^MARITIME",
        r"^WB_\d+_MARITIME",
        r"^WB_\d+_SHIPPING",
    ],
    "energy": [
        r"^ECON_(OILPRICE|GASOLINEPRICE|DIESELPRICE|HEATINGOIL|ELECTRICALPRICE|NATURALGASPRICE)$",
        r"^ENV_(OIL|NATURALGAS)$",
        r"^WB_\d+_OIL_AND_GAS",
        r"^WB_\d+_LIQUEFIED_NATURAL_GAS$",
        r"^WB_\d+_NATIONAL_OIL_COMPANIES$",
        r"^OPEC",
    ],
}
GROUP_RE = {g: [re.compile(p) for p in pats] for g, pats in THEME_GROUPS.items()}


def classify(themes):
    hit = set()
    for t in themes:
        for g, rxs in GROUP_RE.items():
            if g not in hit and any(rx.search(t) for rx in rxs):
                hit.add(g)
    return sorted(hit)


def slots_for_day(day):
    """96 15-minute GKG stamps for a UTC calendar day."""
    base = dt.datetime(day.year, day.month, day.day)
    return [(base + dt.timedelta(minutes=15 * i)).strftime(STAMP_FMT) for i in range(96)]


def download(url, dest, retries=4, timeout=120):
    """Return (status, nbytes). status 200 or 404. Follows redirects (urllib does)."""
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            return 200, os.path.getsize(dest)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, 0
            last = e
        except Exception as e:  # network reset, timeout, etc.
            last = e
        time.sleep(2 ** attempt)
    raise RuntimeError(f"download failed for {url}: {last}")


def load_master(cache):
    path = os.path.join(cache, "masterfilelist.txt")
    if not os.path.exists(path):
        tmp = path + ".part"
        status, _ = download(MASTER_URL, tmp)
        if status != 200:
            raise RuntimeError("masterfilelist.txt not available")
        os.replace(tmp, path)
    stamps = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3 or not parts[2].endswith(".gkg.csv.zip"):
                continue
            stamp = os.path.basename(parts[2]).split(".")[0]
            stamps[stamp] = parts[2]
    return stamps


def process_zip(stamp, path):
    """Filter one GKG file. Returns (kept_rows, stats). No article text is read or kept."""
    stats = collections.Counter()
    lag = collections.Counter()
    kept = []
    file_stamp = dt.datetime.strptime(stamp, STAMP_FMT)
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        with z.open(name) as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline=""):
                f = line.rstrip("\r\n").split("\t")
                stats["records"] += 1
                if len(f) != GKG_COLS:
                    stats["malformed"] += 1
                    continue
                try:
                    d = dt.datetime.strptime(f[COL_DATE], STAMP_FMT)
                    diff = int((d - file_stamp).total_seconds() // 60)
                    lag[str(diff)] += 1
                    if diff > 0:
                        stats["date_col_after_file_stamp"] += 1
                except ValueError:
                    stats["bad_date"] += 1
                url = f[COL_URL].strip()
                if not url:
                    stats["no_url"] += 1
                    continue
                themes = [t.split(",")[0] for t in f[COL_V2THEMES].split(";") if t]
                groups = classify(themes)
                if not groups:
                    continue
                tone = f[COL_V2TONE].split(",")[0]
                kept.append({
                    "gkg_id": f[COL_ID],
                    "stamp": stamp,
                    "gkg_date_col": f[COL_DATE],
                    "domain": f[COL_DOMAIN],
                    "url": url,
                    "tone": tone,
                    "themes": ";".join(themes),
                    "groups": ",".join(groups),
                })
    stats["kept_before_dedupe"] = len(kept)
    stats["date_col_minus_stamp_minutes"] = dict(lag)
    return kept, stats


def fetch_one(stamp, url, cache, delay):
    tmp = os.path.join(cache, f"{stamp}.gkg.csv.zip.tmp")
    try:
        status, nbytes = download(url, tmp)
        if status != 200:
            return stamp, "404", None, None, 0
        kept, stats = process_zip(stamp, tmp)
        return stamp, "ok", kept, stats, nbytes
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)  # raw GDELT files are not kept
        time.sleep(delay)


def cmd_probe(args):
    os.makedirs(args.cache, exist_ok=True)
    master = load_master(args.cache)
    for stamp in args.stamps:
        in_master = stamp in master
        url = BASE + f"{stamp}.gkg.csv.zip"
        tmp = os.path.join(args.cache, f"probe_{stamp}.zip")
        status, nbytes = download(url, tmp)
        n = None
        if status == 200:
            kept, stats = process_zip(stamp, tmp)
            n = stats["records"]
            os.remove(tmp)
        print(json.dumps({"stamp": stamp, "in_masterfilelist": in_master,
                          "http_status": status, "zip_bytes": nbytes,
                          "records": n}))
        time.sleep(args.delay)


def cmd_run(args):
    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    master = load_master(args.cache)

    if args.dates:
        days = sorted({dt.date.fromisoformat(x) for x in args.dates})
    else:
        start = dt.date.fromisoformat(args.start)
        end = dt.date.fromisoformat(args.end)
        days = []
        d = start
        while d <= end:
            days.append(d)
            d += dt.timedelta(days=1)

    expected = {}
    todo = []
    for day in days:
        for s in slots_for_day(day):
            expected.setdefault(day.isoformat(), []).append(s)
            if s in master:
                todo.append((s, master[s]))
            # slots absent from the master list are recorded as gaps below

    per_stamp = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_one, s, u, args.cache, args.delay): s for s, u in todo}
        for fu in cf.as_completed(futs):
            stamp, status, kept, stats, nbytes = fu.result()
            per_stamp[stamp] = (status, kept, stats, nbytes)
            print(f"{stamp} {status} bytes={nbytes}", file=sys.stderr)

    all_kept = []
    day_report = {}
    for day in days:
        key = day.isoformat()
        slots = expected[key]
        missing_master = [s for s in slots if s not in master]
        missing_404 = [s for s in slots if s in per_stamp and per_stamp[s][0] == "404"]
        present = [s for s in slots if s in per_stamp and per_stamp[s][0] == "ok"]
        recs = sum(per_stamp[s][2]["records"] for s in present)
        kept_n = sum(per_stamp[s][2]["kept_before_dedupe"] for s in present)
        raw_bytes = sum(per_stamp[s][3] for s in present)
        lag = collections.Counter()
        for s in present:
            lag.update(per_stamp[s][2]["date_col_minus_stamp_minutes"])
        for s in present:
            all_kept.extend(per_stamp[s][1])
        day_report[key] = {
            "slots_expected": len(slots),
            "files_present": len(present),
            "gaps_not_in_masterfilelist": missing_master,
            "gaps_http_404": missing_404,
            "records_total": recs,
            "kept_before_dedupe": kept_n,
            "raw_zip_bytes_downloaded": raw_bytes,
            "date_col_minus_stamp_minutes": dict(lag),
            "date_col_after_file_stamp": sum(per_stamp[s][2].get("date_col_after_file_stamp", 0) for s in present),
            "malformed_rows": sum(per_stamp[s][2].get("malformed", 0) for s in present),
        }

    # Dedupe by URL across the whole run, keeping the earliest 15-minute stamp.
    all_kept.sort(key=lambda r: (r["stamp"], r["gkg_id"]))
    seen = {}
    unique = []
    dup_within_day = collections.Counter()
    dup_cross_day = 0
    for r in all_kept:
        if r["url"] in seen:
            first = seen[r["url"]]
            if first[:8] == r["stamp"][:8]:
                dup_within_day[r["stamp"][:8]] += 1
            else:
                dup_cross_day += 1
            continue
        seen[r["url"]] = r["stamp"]
        unique.append(r)

    cols = ["gkg_id", "stamp", "gkg_date_col", "domain", "url", "tone", "themes", "groups"]
    for day in days:
        key = day.isoformat()
        rows = [r for r in unique if r["stamp"][:8] == day.strftime("%Y%m%d")]
        path = os.path.join(args.out, f"gkg_filtered_{key}.tsv.gz")
        with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
            f.write("\t".join(cols) + "\n")
            for r in rows:
                f.write("\t".join(str(r[c]).replace("\t", " ").replace("\n", " ") for c in cols) + "\n")
        day_report[key]["rows_kept_after_dedupe"] = len(rows)
        day_report[key]["duplicate_urls_within_day"] = dup_within_day.get(day.strftime("%Y%m%d"), 0)
        day_report[key]["output_bytes"] = os.path.getsize(path)

    report = {
        "days": day_report,
        "duplicate_urls_across_days": dup_cross_day,
        "total_rows_kept": len(unique),
        "themes_groups": THEME_GROUPS,
    }
    with open(os.path.join(args.out, "run_stats.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in report.items() if k != "themes_groups"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--start")
    r.add_argument("--end")
    r.add_argument("--dates", nargs="+", help="explicit UTC dates YYYY-MM-DD (overrides start/end)")
    r.add_argument("--out", required=True)
    r.add_argument("--cache", default="/tmp/gdelt_cache")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--delay", type=float, default=1.0)
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("probe")
    p.add_argument("--stamps", nargs="+", required=True)
    p.add_argument("--cache", default="/tmp/gdelt_cache")
    p.add_argument("--delay", type=float, default=1.0)
    p.set_defaults(fn=cmd_probe)
    args = ap.parse_args()
    args.workers = min(getattr(args, "workers", 2), 2)  # politeness cap
    args.fn(args)


if __name__ == "__main__":
    main()
