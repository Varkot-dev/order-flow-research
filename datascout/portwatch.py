"""IMF PortWatch daily port and chokepoint transit counts (free, ArcGIS FeatureServer).
Usage: portwatch.py {ports|chokepoints} OUT.csv [START_DATE YYYY-MM-DD]
Note: 'date' is the activity date; PortWatch publishes with a lag (see catalog)."""
import sys, csv, urllib.parse
from common import get
BASE = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/{}/FeatureServer/0/query"
LAYERS = {"ports": "Daily_Ports_Data", "chokepoints": "Daily_Chokepoints_Data"}

def fetch(kind, start="2019-01-01"):
    url0 = BASE.format(LAYERS[kind]); off = 0; rows = []
    while True:
        q = urllib.parse.urlencode({"where": f"date >= DATE '{start}'", "outFields": "*",
            "orderByFields": "ObjectId", "resultOffset": off, "resultRecordCount": 2000, "f": "json"})
        d = get(url0 + "?" + q)
        if "error" in d: raise RuntimeError(d["error"])
        feats = [f["attributes"] for f in d.get("features", [])]
        rows += feats; off += len(feats)
        if not feats or not d.get("exceededTransferLimit"): break
    return rows

if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    rows = fetch(kind, sys.argv[3] if len(sys.argv) > 3 else "2019-01-01")
    # esriFieldTypeDateOnly may return ms epoch or string; normalise
    import datetime
    for r in rows:
        if isinstance(r.get("date"), (int, float)):
            r["date"] = datetime.datetime.fromtimestamp(r["date"]/1000, datetime.UTC).strftime("%Y-%m-%d")
    cols = list(rows[0].keys())
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    print(kind, len(rows), "rows", rows[0]["date"], "to", rows[-1]["date"])
