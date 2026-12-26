"""Polymarket Fed-decision market fetcher: market metadata, price history, trade feed.

Public, unauthenticated endpoints only:
  gamma-api.polymarket.com  public-search (event search), events (cross-check)
  data-api.polymarket.com/v2 prices-history (price series), trades (fill feed)

The old clob prices-history endpoint and data-api v1 routes are retired
(data-api v1 returns 410). See docs.polymarket.com migrate/data-api-v1-to-v2.

Usage (run from this directory):
  python3 polymarket_fed.py discover OUTDIR [--since 2025-01-01]
  python3 polymarket_fed.py prices   OUTDIR            (grains 10800 and 43200 for every market)
  python3 polymarket_fed.py trades   OUTDIR            (full feed for 3 sample markets)
  python3 polymarket_fed.py probe    OUTDIR            (grain and window availability checks)

Times are UTC; epoch seconds on the wire.
"""
import argparse, csv, datetime as dt, json, os, re, sys
from urllib.parse import urlencode
from common import PoliteClient

GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com/v2"
# Terms that find Fed rate-decision events. Broad queries are filtered by FED_RE below.
QUERIES = ["fed decision", "fed rate", "interest rate", "fomc", "federal funds", "fed funds"]
# Rate-decision events only (not Fed chair, governor or personnel markets).
FED_RE = re.compile(r"fed (decision|rate|funds|cut|hike|meeting)|federal funds|fomc|interest rate|rate (cut|hike)", re.I)
# Exclude other central banks and non-rate markets that share the words "interest rate".
NOT_FED_RE = re.compile(r"\becb\b|bank of england|bank of canada|people'?s bank|\bboe\b|\bboc\b|\bboj\b|\bpboc\b|\brba\b|mortgage|credit card|student loan|treasury yield|bitcoin|crypto|ethereum|car loan|savings", re.I)
DECISION_RE = re.compile(r"^fed decisions?\b|fed decision (in|&)|fed decisions \(|next three fed decisions|fed decision", re.I)
DISSENT_RE = re.compile(r"dissent", re.I)
PERMANENT_GRAINS = [10800, 43200]   # 3-hour and 12-hour series are kept back to 2022-11-18

def iso_to_epoch(s):
    d = dt.datetime.fromisoformat(s.replace("Z", "+00:00").replace(" ", "T"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp())

def epoch_to_iso(t):
    return dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def qs(**kw):
    return urlencode({k: v for k, v in kw.items() if v not in (None, "")})

class Poly:
    def __init__(self, min_interval=0.2):
        self.http = PoliteClient(min_interval=min_interval)

    def search(self, q):
        """All pages of public-search for one query. Returns (events, reported_total, pages)."""
        events, page, pages, total = {}, 1, 0, None
        while True:
            url = f"{GAMMA}/public-search?" + qs(q=q, limit_per_type=50, page=page)
            d = self.http.get_json(url)
            pages += 1
            for e in d.get("events") or []:
                events[e["id"]] = e
            pg = d.get("pagination") or {}
            total = pg.get("totalResults", total)
            if not pg.get("hasMore") or pages > 200:
                break
            page += 1
        return list(events.values()), total, pages

    def prices(self, token_id, bucket, start=None, end=None, interval=None):
        """Follow next_cursor. Returns (points, pages)."""
        points, cursor, pages = [], None, 0
        while True:
            params = {"token_id": token_id, "bucket_seconds": bucket, "start": start, "end": end,
                      "interval": interval, "cursor": cursor}
            d = self.http.get_json(f"{DATA}/prices-history?" + qs(**params))
            pages += 1
            points.extend(d.get("data") or [])
            cursor = (d.get("pagination") or {}).get("next_cursor")
            if not cursor:
                break
        return points, pages

    def trades(self, condition_id, limit=1000):
        """Follow next_cursor on the condition feed. Returns (rows, pages)."""
        rows, cursor, pages = [], None, 0
        while True:
            d = self.http.get_json(f"{DATA}/trades?" + qs(condition=condition_id, limit=limit, cursor=cursor))
            pages += 1
            rows.extend(d.get("data") or [])
            pg = d.get("pagination") or {}
            cursor = pg.get("next_cursor")
            if not cursor or not d.get("data") or pages > 2000:
                break
        return rows, pages

# ---- discovery ----------------------------------------------------------
def is_fed_event(e):
    text = " ".join(str(e.get(k) or "") for k in ("title", "slug", "ticker"))
    return bool(FED_RE.search(text)) and not NOT_FED_RE.search(text)

def event_type(e):
    t = e.get("title") or ""
    if DISSENT_RE.search(t):
        return "dissent"
    if DECISION_RE.search(t):
        return "meeting_decision"
    return "aggregate_or_other"

def event_start(e):
    return e.get("startDate") or e.get("createdAt") or ""

def discover(api, outdir, since_iso):
    since = iso_to_epoch(since_iso)
    found, report = {}, {}
    for q in QUERIES:
        evs, total, pages = api.search(q)
        report[q] = {"reported_total": total, "events_returned": len(evs), "pages": pages}
        for e in evs:
            found[e["id"]] = e
        print("query", q, report[q], flush=True)
    kept = []
    for e in found.values():
        if not is_fed_event(e):
            continue
        dates = [x for x in (e.get("endDate"), event_start(e)) if x]
        if not dates or max(iso_to_epoch(x) for x in dates) < since:
            continue
        kept.append(e)
    rows = []
    for e in kept:
        for m in e.get("markets") or []:
            toks = json.loads(m.get("clobTokenIds") or "[]")
            outs = json.loads(m.get("outcomes") or "[]")
            prices = json.loads(m.get("outcomePrices") or "[]") if m.get("outcomePrices") else []
            resolved = ""
            if m.get("closed") and prices and len(prices) == len(outs):
                winners = [o for o, p in zip(outs, prices) if str(p) in ("1", "1.0")]
                resolved = winners[0] if len(winners) == 1 else "unclear"
            rows.append({
                "event_id": e["id"], "event_slug": e.get("slug"), "event_title": e.get("title"),
                "market_id": m["id"], "market_slug": m.get("slug"), "question": m.get("question"),
                "group_item_title": m.get("groupItemTitle"), "condition_id": m.get("conditionId"),
                "yes_token_id": toks[0] if len(toks) > 0 else "", "no_token_id": toks[1] if len(toks) > 1 else "",
                "outcomes": json.dumps(outs), "start_date": m.get("startDate") or e.get("startDate"),
                "end_date": m.get("endDate") or e.get("endDate"), "closed": m.get("closed"),
                "closed_time": m.get("closedTime") or "", "uma_status": m.get("umaResolutionStatus") or "",
                "resolved_outcome": resolved, "volume_usd": m.get("volumeNum") or m.get("volume") or "",
                "liquidity_usd": m.get("liquidityNum") or m.get("liquidity") or "",
                "active": m.get("active"), "event_type": event_type(e),
            })
    rows = [r for r in rows if r["yes_token_id"] and r["start_date"] and r["end_date"]]
    rows.sort(key=lambda r: (r["end_date"], r["market_id"]))
    path = os.path.join(outdir, "markets.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    ev_path = os.path.join(outdir, "events_discovered.csv")
    with open(ev_path, "w", newline="") as f:
        cols = ["event_id", "event_slug", "event_title", "event_type", "start_date", "end_date", "closed", "n_markets"]
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for e in sorted(kept, key=lambda e: event_start(e)):
            w.writerow({"event_id": e["id"], "event_slug": e.get("slug"), "event_title": e.get("title"),
                        "event_type": event_type(e),
                        "start_date": event_start(e), "end_date": e.get("endDate"),
                        "closed": e.get("closed"), "n_markets": len(e.get("markets") or [])})
    print("events kept", len(kept), "markets", len(rows), flush=True)
    return rows, report, len(kept)

# ---- prices -------------------------------------------------------------------
PRICE_FIELDS = ["timestamp", "timestamp_utc", "price", "resolution_seconds", "is_terminal_point"]

def write_prices(path, points, terminal_at_end=True):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PRICE_FIELDS)
        for p in points:
            ts = int(p["timestamp"])
            rs = p.get("resolution_seconds")
            w.writerow([ts, epoch_to_iso(ts), p["price"], rs, "yes" if rs == 0 else ""])

def qc_prices(points, pages):
    ts = [int(p["timestamp"]) for p in points]
    px = [float(p["price"]) for p in points]
    return {
        "points": len(points), "pages": pages,
        "monotonic_nondecreasing": all(a <= b for a, b in zip(ts, ts[1:])),
        "duplicate_timestamps": len(ts) - len(set(ts)),
        "price_out_of_range_0_1": sum(1 for x in px if not (0.0 <= x <= 1.0)),
        "first_utc": epoch_to_iso(ts[0]) if ts else None,
        "last_utc": epoch_to_iso(ts[-1]) if ts else None,
        "resolution_seconds_seen": sorted({p.get("resolution_seconds") for p in points}, key=lambda x: (x is None, x)),
    }

def cmd_prices(api, outdir):
    markets = read_csv(os.path.join(outdir, "markets.csv"))
    pdir = os.path.join(outdir, "prices")
    os.makedirs(pdir, exist_ok=True)
    qc = {}
    for m in markets:
        for g in PERMANENT_GRAINS:
            pts, pages = api.prices(m["yes_token_id"], g, interval="max")
            path = os.path.join(pdir, f"{m['market_id']}_{g}s.csv")
            write_prices(path, pts)
            qc[f"{m['market_id']}_{g}"] = qc_prices(pts, pages)
        print(m["market_id"], m["question"][:60], {g: qc[f"{m['market_id']}_{g}"]["points"] for g in PERMANENT_GRAINS}, flush=True)
    return qc

# ---- trades -------------------------------------------------------------------

def cmd_trades(api, outdir, tickers=None):
    markets = read_csv(os.path.join(outdir, "markets.csv"))
    closed = [m for m in markets if m["closed"] in ("True", "true", True)]
    if tickers is None:
        closed.sort(key=lambda m: m["end_date"])
        picks = [closed[0], closed[len(closed) // 2], closed[-1]] if closed else []
    else:
        picks = [m for m in markets if m["market_id"] in tickers]
    tdir = os.path.join(outdir, "trades")
    os.makedirs(tdir, exist_ok=True)
    qc = {}
    for m in picks:
        rows, pages = api.trades(m["condition_id"])
        if not rows:
            qc[m["market_id"]] = {"rows": 0, "pages": pages}
            continue
        # drop identity fields (wallet, display name, pseudonym, bio, profile images): not needed and personal
        DROP = {"proxy_wallet", "name", "pseudonym", "bio", "profile_image", "profile_image_optimized"}
        cols = [c for c in rows[0].keys() if c not in DROP]
        ids = [r.get("transaction_hash", "") + "|" + str(r.get("sequence_id", "")) for r in rows]
        ts_raw = [int(r["timestamp"]) for r in rows]
        clean = sorted(rows, key=lambda r: (int(r["timestamp"]), str(r.get("sequence_id", ""))))
        path = os.path.join(tdir, f"trades_{m['market_id']}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            for r in clean:
                w.writerow(r)
        usd = sum(float(r["size"]) * float(r["price"]) for r in rows)
        prices = [float(r["price"]) for r in rows]
        qc[m["market_id"]] = {
            "question": m["question"], "end_date": m["end_date"],
            "rows": len(rows), "pages": pages,
            "raw_order_ascending_steps": sum(1 for a, b in zip(ts_raw, ts_raw[1:]) if b > a),
            "raw_order_descending_steps": sum(1 for a, b in zip(ts_raw, ts_raw[1:]) if b < a),
            "duplicate_rows_by_hash_seq": len(ids) - len(set(ids)),
            "price_out_of_range_0_1": sum(1 for p in prices if not (0 <= p <= 1)),
            "earliest_utc": epoch_to_iso(min(ts_raw)), "latest_utc": epoch_to_iso(max(ts_raw)),
            "sum_size_x_price_usd": round(usd, 2), "gamma_volume_usd": m["volume_usd"],
            "volume_ratio": (round(usd / float(m["volume_usd"]), 4) if m["volume_usd"] else None),
            "fields": cols,
        }
        print(m["market_id"], json.dumps({k: qc[m["market_id"]][k] for k in ("rows", "pages", "earliest_utc", "latest_utc", "volume_ratio")}), flush=True)
    return qc

def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def cmd_probe(api, outdir, markets):
    """Availability of fine grains: 1-minute bars for a recent window on an open market, and
    the interval=max / bucket_seconds pairing rule."""
    out = {}
    open_m = [m for m in markets if m["closed"] not in ("True", "true", True)]
    now = int(dt.datetime.now(dt.timezone.utc).timestamp())
    if open_m:
        m = open_m[0]
        for bucket in (60, 600, 3600):
            pts, pages = api.prices(m["yes_token_id"], bucket, start=now - 5 * 86400, end=now)
            out[f"open_market_last5d_bucket{bucket}"] = {"market": m["market_id"], **qc_prices(pts, pages)}
    closed = [m for m in markets if m["closed"] in ("True", "true", True)]
    if closed:
        m = closed[0]
        for bucket in (60, 600, 1800, 3600, 10800, 43200):
            try:
                pts, pages = api.prices(m["yes_token_id"], bucket, interval="max")
                out[f"earliest_closed_max_bucket{bucket}"] = {"market": m["market_id"], **qc_prices(pts, pages)}
            except Exception as e:  # server returns 400 for pairings it refuses
                out[f"earliest_closed_max_bucket{bucket}"] = {"market": m["market_id"], "error": str(e)[:200]}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["discover", "prices", "trades", "probe"])
    ap.add_argument("outdir")
    ap.add_argument("--since", default="2025-01-01T00:00:00Z")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    api = Poly()
    if args.cmd == "discover":
        rows, report, n = discover(api, args.outdir, args.since)
        with open(os.path.join(args.outdir, "qc_discovery.json"), "w") as f:
            json.dump({"queries": report, "events_kept": n, "markets": len(rows),
                       "rate_limit_stats": api.http.stats}, f, indent=2)
    elif args.cmd == "prices":
        qc = cmd_prices(api, args.outdir)
        with open(os.path.join(args.outdir, "qc_prices.json"), "w") as f:
            json.dump({"series": qc, "rate_limit_stats": api.http.stats}, f, indent=2)
    elif args.cmd == "trades":
        qc = cmd_trades(api, args.outdir)
        with open(os.path.join(args.outdir, "qc_trades.json"), "w") as f:
            json.dump({"samples": qc, "rate_limit_stats": api.http.stats}, f, indent=2)
    elif args.cmd == "probe":
        markets = read_csv(os.path.join(args.outdir, "markets.csv"))
        out = cmd_probe(api, args.outdir, markets)
        with open(os.path.join(args.outdir, "qc_grain_probe.json"), "w") as f:
            json.dump({"probe": out, "rate_limit_stats": api.http.stats}, f, indent=2)
    print("rate stats", json.dumps(api.http.stats))

if __name__ == "__main__":
    sys.exit(main())
