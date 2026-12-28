"""Kalshi hourly order-book sampler (public, no key). Cost-aware: <= ~10 rate tokens/s.
  kalshi_books.py universe OUTDIR [--n 200]   choose a stratified fixed universe of open markets
  kalshi_books.py snapshot OUTDIR             append one snapshot for the universe (markets still open)
Output: OUTDIR/universe.csv, OUTDIR/books.csv (appended). Orderbook call costs 10 tokens, list calls 100.
Never touches settled/holdout data. depth fields: size within 2 and 5 cents of best on each side."""
import sys, csv, os, json, time, random, datetime, urllib.parse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get
B = "https://api.elections.kalshi.com/trade-api/v2"
GAP = 0.4  # ~25 tokens/s for 10-token calls; limit is free (benchmark download finished)

def call(path, cost=10):
    d = None
    for k in range(10):  # shared rate limit: back off on 429 up to ~10 min
        try:
            d = get(B + path, pause=0, retries=1); break
        except Exception as e:
            if "429" not in str(e) or k == 9: raise
            time.sleep(min(60, 5 * (k + 1)))
    time.sleep(GAP if cost <= 10 else GAP * 10)
    return d

def f(x):
    try: return float(x)
    except (TypeError, ValueError): return None

def universe(out, n=200):
    os.makedirs(out, exist_ok=True)
    pool, cur = [], None
    for _ in range(12):
        q = "/events?status=open&with_nested_markets=true&limit=200" + (f"&cursor={cur}" if cur else "")
        d = call(q, 100)
        for e in d["events"]:
            if e["event_ticker"].startswith("KXMVE"): continue  # multivariate combos
            for m in e.get("markets", []):
                if m.get("status") in ("active", "open"):
                    pool.append((e.get("category") or "NA", e["event_ticker"], e.get("series_ticker"), m))
        cur = d.get("cursor")
        if not cur: break
    random.seed(20251225)
    cats = sorted({p[0] for p in pool}); per = max(1, n // max(1, len(cats))); pick = []
    for c in cats:
        items = [p for p in pool if p[0] == c]; random.shuffle(items)
        # stratify price: take half near-extreme, half mid
        mid = [p for p in items if 0.15 <= (f(p[3].get("last_price_dollars")) or 0.5) <= 0.85]
        ext = [p for p in items if p not in mid]
        pick += mid[: per // 2 + 1] + ext[: per // 2]
    random.shuffle(pick); pick = pick[:n]
    with open(os.path.join(out, "universe.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["ticker", "event", "series", "category", "close_time"])
        for c, e, s, m in pick: w.writerow([m["ticker"], e, s, c, m.get("close_time")])
    print("pool", len(pool), "categories", len(cats), "picked", len(pick))

def side(levels):
    lv = sorted(((f(p), f(s)) for p, s in levels if f(p) is not None), reverse=True)
    return lv

def snapshot(out):
    uni = list(csv.DictReader(open(os.path.join(out, "universe.csv"))))
    path = os.path.join(out, "books.csv"); new = not os.path.exists(path)
    cols = ["ts_utc","ticker","event","series","bid_yes","size_bid_yes","ask_yes","size_ask_yes",
            "depth_bid_2c","depth_bid_5c","depth_ask_2c","depth_ask_5c","last_price","volume_24h","close_time","status"]
    n = 0
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new: w.writerow(cols)
        meta = {}
        for i in range(0, len(uni), 100):
            ts = ",".join(u["ticker"] for u in uni[i:i+100])
            try:
                for m in call("/markets?tickers=" + ts + "&limit=100", 100)["markets"]: meta[m["ticker"]] = m
            except Exception as e:  # keep going: books still get recorded, market fields left blank
                print("meta batch failed", e)
        for u in uni:
            try:
                m = meta.get(u["ticker"], {})
                ob = call(f"/markets/{u['ticker']}/orderbook?depth=50")["orderbook_fp"]
            except Exception as e:
                print("skip", u["ticker"], e); continue
            # yes_dollars = resting yes bids; no_dollars = resting no bids (a no bid at p is a yes ask at 1-p)
            yb = side(ob.get("yes_dollars") or []); nb = side(ob.get("no_dollars") or [])
            ya = sorted((round(1 - p, 4), s) for p, s in nb)
            bb = yb[0] if yb else (None, None); ba = ya[0] if ya else (None, None)
            d = lambda lv, ref, sign: sum(s for p, s in lv if sign * (ref - p) <= 0.02 + 1e-9 and sign*(ref-p) >= -1e-9) if ref is not None else None
            def depth(lv, ref, c, bid):
                if ref is None: return None
                return sum(s for p, s in lv if (ref - p if bid else p - ref) <= c + 1e-9)
            w.writerow([datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), u["ticker"], u["event"], u["series"],
                bb[0], bb[1], ba[0], ba[1], depth(yb, bb[0], .02, True), depth(yb, bb[0], .05, True),
                depth(ya, ba[0], .02, False), depth(ya, ba[0], .05, False),
                m.get("last_price_dollars"), m.get("volume_24h_fp"), m.get("close_time"), m.get("status")])
            n += 1
    print("rows", n)

if __name__ == "__main__":
    if sys.argv[1] == "universe": universe(sys.argv[2], int(sys.argv[4]) if len(sys.argv) > 4 else 200)
    else: snapshot(sys.argv[2])
