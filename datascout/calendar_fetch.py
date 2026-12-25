"""Fetch public release-calendar sources for the scheduled macro release CSV.

Polite fetching: generic User-Agent, one request per second, cached raw copies
in datascout/raw/. A source that returns 403 or fails is recorded in
raw/fetch_log.json and is NOT retried in the same run. Use --refresh to refetch
cached files. robots.txt is fetched once per host and recorded.

Usage:
    python3 calendar_fetch.py            # fetch only files missing from raw/
    python3 calendar_fetch.py --refresh  # refetch everything
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
UA = "public-calendar-research-script/1.0 (generic; contact not provided)"
DELAY = 1.0  # seconds between requests

# (cache file name, URL)
SOURCES = [
    ("fed_fomccalendars.htm", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"),
    ("bea_full_2025.htm", "https://www.bea.gov/news/schedule/full-2025"),
    ("bea_full_2026.htm", "https://www.bea.gov/news/schedule/full"),
    ("bea_next_year_2027.htm", "https://www.bea.gov/news/schedule/next-year"),
    ("bea_online_calendar_subscription.ics", "https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics"),
    ("bls_cpi_schedule.htm", "https://www.bls.gov/schedule/news_release/cpi.htm"),
    ("bls_empsit_schedule.htm", "https://www.bls.gov/schedule/news_release/empsit.htm"),
    ("dol_ui_data.pdf", "https://www.dol.gov/ui/data.pdf"),
    ("fred_ICSA.csv", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=ICSA"),
    ("fred_CPIAUCSL.csv", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"),
    ("fred_PAYEMS.csv", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PAYEMS"),
    ("fred_A191RL1Q225SBEA.csv", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=A191RL1Q225SBEA"),
    ("fred_PCEPI.csv", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PCEPI"),
]
ROBOTS_HOSTS = [
    "https://www.federalreserve.gov", "https://www.bls.gov", "https://www.bea.gov",
    "https://www.dol.gov", "https://fred.stlouisfed.org",
]


def fetch(url, log, last):
    wait = DELAY - (time.time() - last[0])
    if wait > 0:
        time.sleep(wait)
    last[0] = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    entry = {"url": url, "time_utc": datetime.now(timezone.utc).isoformat()}
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            entry.update(status=r.status, body=r.read())
    except urllib.error.HTTPError as e:
        entry.update(status=e.code, body=None, error=str(e.reason))
    except Exception as e:  # network / TLS / protocol errors
        entry.update(status=None, body=None, error=repr(e))
    log.append({k: v for k, v in entry.items() if k != "body"})
    return entry


def fetch_fomc_statements(args, log, last):
    """Cache each FOMC statement page linked from the Fed calendar (federalreserve.gov)."""
    import re
    cal = os.path.join(RAW, "fed_fomccalendars.htm")
    if not os.path.exists(cal):
        return
    text = open(cal, encoding="utf-8", errors="replace").read()
    paths = sorted(set(re.findall(r'href="(/newsevents/pressreleases/monetary\d{8}[a-z]?\.htm)"', text)))
    outdir = os.path.join(RAW, "fomc_statements")
    os.makedirs(outdir, exist_ok=True)
    for path in paths:
        name = os.path.basename(path)
        dest = os.path.join(outdir, name)
        if os.path.exists(dest) and not args.refresh:
            continue
        e = fetch("https://www.federalreserve.gov" + path, log, last)
        if e.get("body") is not None and e["status"] == 200:
            open(dest, "wb").write(e["body"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    log_path = os.path.join(RAW, "fetch_log.json")
    log = []
    last = [0.0]
    for host in ROBOTS_HOSTS:
        name = "robots_" + host.split("//")[1].replace(".", "_") + ".txt"
        path = os.path.join(RAW, name)
        if os.path.exists(path) and not args.refresh:
            continue
        e = fetch(host + "/robots.txt", log, last)
        if e.get("body") is not None and e["status"] == 200:
            open(path, "wb").write(e["body"])
    for fname, url in SOURCES:
        path = os.path.join(RAW, fname)
        if os.path.exists(path) and not args.refresh:
            continue
        e = fetch(url, log, last)
        if e.get("body") is not None and e["status"] == 200:
            open(path, "wb").write(e["body"])
    fetch_fomc_statements(args, log, last)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    for row in log:
        print(row.get("status"), row["url"], row.get("error", ""))


if __name__ == "__main__":
    main()
