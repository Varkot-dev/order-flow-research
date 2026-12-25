"""Build the scheduled US macro release calendar from cached official snapshots.

Inputs (under datascout/raw/, written by calendar_fetch.py):
  fed_fomccalendars.htm            federalreserve.gov FOMC calendar (meeting ranges)
  fomc_statements/monetaryYYYYMMDDa.htm   Fed statement pages ("For release at ...")
  bea_full_2025.htm, bea_full_2026.htm    bea.gov release schedule (ET wall-clock times)
  bea_online_calendar_subscription.ics    bea.gov ICS feed (UTC), used as cross-check

Not built here: BLS CPI, BLS Employment Situation, DOL weekly claims, FRED/ALFRED
headline values. Those sources returned 403 or dropped connections in the run that
produced this snapshot, so no rows are emitted for them (see README).

Usage: python3 calendar_build.py --out /mnt/project-files/news-lag/historical/release_calendar.csv
"""
import argparse
import csv
import html
import os
import re
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
ET = ZoneInfo("America/New_York")
UTC = timezone.utc
START, END = date(2025, 1, 1), date(2026, 12, 25)
COLUMNS = [
    "event_id", "event_type", "scheduled_time_utc", "actual_release_time_utc",
    "time_source_url", "time_precision_seconds", "headline_value", "consensus_value",
    "consensus_source_url", "notes",
]
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}
MONTH_RE = "|".join(MONTHS)
BEA_HTML_URL = {2025: "https://www.bea.gov/news/schedule/full-2025",
                2026: "https://www.bea.gov/news/schedule/full"}
BEA_ICS_URL = "https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics"
# BEA HTML snapshot rows that BEA has since superseded. Each is excluded and recorded
# here, with the reason, rather than emitted as a release that did not happen on that date.
SUPERSEDED_BEA = {
    (date(2025, 10, 30), "Gross Domestic Product, 3rd Quarter 2025 (Advance Estimate)"):
        "Earlier date still listed in the BEA snapshot. The ICS feed has no entry on this date, and the "
        "snapshot lists Q3 2025 Initial Estimate on Dec 23 2025 instead.",
}


def clean(s):
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s))).strip()


def to_utc(d, hh, mm):
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=ET).astimezone(UTC)


def iso_z(dt):
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read(name):
    return open(os.path.join(RAW, name), encoding="utf-8", errors="replace").read()


def parse_fomc_ranges():
    """Map (year, month, end_day) -> 'Month a-b' from the Fed calendar text."""
    t = clean(re.sub(r"<script.*?</script>|<style.*?</style>", "", read("fed_fomccalendars.htm"), flags=re.S))
    heads = [(m.start(), int(m.group(1))) for m in re.finditer(r"(20\d\d) FOMC Meetings", t)]
    ranges = {}
    for i, (pos, year) in enumerate(heads):
        seg = t[pos: heads[i + 1][0] if i + 1 < len(heads) else len(t)]
        if f"{year} FOMC Meetings" not in seg[:40] or "January" not in seg[:200]:
            continue
        for mon, days in re.findall(rf"({MONTH_RE})\s+(\d{{1,2}}(?:-\d{{1,2}})?)\*?\s", seg):
            a, b = (days.split("-") + [days])[:2] if "-" in days else (days, days)
            ranges[(year, MONTHS[mon], int(b))] = f"{mon} {a}-{b}"
    return ranges


def parse_fomc():
    """(statement_date, statement_utc, url, header_text) for regular FOMC meeting statements."""
    cal = read("fed_fomccalendars.htm")
    out = []
    for path, ymd in sorted(set(re.findall(r'href="(/newsevents/pressreleases/monetary(\d{8})a\.htm)"', cal))):
        d = date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:]))
        if not (START <= d <= END):
            continue
        page = read(os.path.join("fomc_statements", os.path.basename(path)))
        title = re.search(r"<title>(.*?)</title>", page, flags=re.S).group(1)
        if "issues FOMC statement" not in title:
            continue  # e.g. Statement on Longer-Run Goals (2025-08-22); not a meeting statement
        m = re.search(r"For release at\s+(\d{1,2}):(\d{2})\s*([ap])\.m\.\s*(EST|EDT)", page, flags=re.I)
        if not m:
            raise SystemExit(f"no release-time line in {path}")
        hh = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
        out.append((d, to_utc(d, hh, int(m.group(2))), "https://www.federalreserve.gov" + path, m.group(0)))
    return out


def parse_bea_html(name, year):
    rows = []
    for r in re.findall(r'<tr class="scheduled-releases-type[^"]*">(.*?)</tr>', read(name), flags=re.S):
        d = re.search(r'class="release-date">(.*?)</div>', r, flags=re.S)
        tm = re.search(r"<small[^>]*>(.*?)</small>", r, flags=re.S)
        ti = re.search(r'class="release-title[^"]*"[^>]*>(.*?)</td>', r, flags=re.S)
        if not (d and tm and ti):
            continue
        dm = re.match(rf"({MONTH_RE}) (\d{{1,2}})$", clean(d.group(1)))
        tmm = re.match(r"(\d{1,2}):(\d{2}) (AM|PM)$", clean(tm.group(1)))
        if not (dm and tmm):
            raise SystemExit(f"unparsed BEA row in {name}: {clean(d.group(1))} / {clean(tm.group(1))}")
        hh = int(tmm.group(1)) % 12 + (12 if tmm.group(3) == "PM" else 0)
        dt = date(year, MONTHS[dm.group(1)], int(dm.group(2)))
        rows.append({"date": dt, "time_utc": to_utc(dt, hh, int(tmm.group(2))), "title": clean(ti.group(1)),
                     "et_text": f"{clean(d.group(1))} {clean(tm.group(1))} ET"})
    return rows


def parse_bea_ics():
    raw = re.sub(r"\r?\n[ \t]", "", read("bea_online_calendar_subscription.ics"))
    out = []
    for e in raw.split("BEGIN:VEVENT")[1:]:
        s = re.search(r"SUMMARY[^:]*:(.*)", e)
        st = re.search(r"DTSTART[^:]*:(\d{8}T\d{6}Z)", e)
        if s and st:
            out.append({"time_utc": datetime.strptime(st.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC),
                        "title": s.group(1).replace("\\,", ",").strip()})
    return out


def bea_kind(title):
    if re.match(r"^(Gross Domestic Product(,| \()|GDP \()", title):
        return "GDP"
    if title.startswith("Personal Income and Outlays"):
        return "PCE"
    return None


def gdp_vintage(title):
    if "Advance Estimate" in title:
        return "advance"
    if "Initial Estimate" in title:
        return "advance (listed by BEA as 'Initial Estimate')"
    if "Second Estimate" in title:
        return "second"
    if "Updated Estimate" in title:
        return "second (listed by BEA as 'Updated Estimate')"
    if "Third Estimate" in title:
        return "third"
    return "unlabelled"


def build_rows():
    rows = []
    for d, t, url, header in parse_fomc():
        rng = parse_fomc_ranges().get((d.year, d.month, d.day), "range not parsed")
        rows.append({
            "event_id": f"FOMC-{d:%Y%m%d}", "event_type": "FOMC statement",
            "scheduled_time_utc": iso_z(t), "time_source_url": url, "sort": t,
            "notes": (f"Meeting {rng}, {d.year}; statement dated {d.isoformat()}. Time from the statement "
                      f"header ('{header}'). Scheduled time only."),
        })
    ics = [x for x in parse_bea_ics() if bea_kind(x["title"]) and START <= x["time_utc"].astimezone(ET).date() <= END]
    for year, name in ((2025, "bea_full_2025.htm"), (2026, "bea_full_2026.htm")):
        for r in parse_bea_html(name, year):
            k = bea_kind(r["title"])
            if not k or not (START <= r["date"] <= END):
                continue
            if (r["date"], r["title"]) in SUPERSEDED_BEA:
                print("excluded superseded row:", r["date"], r["title"], "-", SUPERSEDED_BEA[(r["date"], r["title"])])
                continue
            match = [x for x in ics if bea_kind(x["title"]) == k and x["time_utc"].astimezone(ET).date() == r["date"]]
            if not match:
                ics_note = "No BEA ICS entry on this date."
            elif abs((match[0]["time_utc"] - r["time_utc"]).total_seconds()) < 1:
                ics_note = "BEA ICS feed gives the same timestamp."
            else:
                ics_note = f"BEA ICS feed gives {iso_z(match[0]['time_utc'])}; HTML used."
            if k == "GDP":
                q = re.search(r"(\d)(?:st|nd|rd|th) Quarter(?:\s+and\s+Year)?\s+(\d{4})", r["title"])
                ref = f"Q{q.group(1)} {q.group(2)}" if q else "reference period not parsed"
                nt = f"Reference {ref}; vintage: {gdp_vintage(r['title'])}."
                if "Initial Estimate" in r["title"]:
                    nt += (" Date is later than the Oct 30 2025 date that the BEA snapshot also lists for this quarter "
                           "(superseded row, excluded). Shutdown cause not stated in the retrieved snapshot. "
                           "No third-estimate row for Q3 2025 appears in the BEA snapshot.")
                ev_id, ev_type = f"BEA-GDP-{r['date']:%Y%m%d}", "BEA GDP"
            else:
                m = re.search(r"Personal Income and Outlays, (.*)$", r["title"])
                ref = m.group(1) if m else "reference period not parsed"
                nt = f"Reference {ref}."
                if "and November 2025" in r["title"]:
                    nt += (" Combined Oct and Nov 2025 release: the BEA snapshot has no separate Oct or Nov 2025 PCE "
                           "row. Reason not stated in the retrieved snapshot.")
                if r["date"] == date(2025, 12, 5):
                    nt += " Late relative to the monthly pattern; original date not in the retrieved snapshot."
                ev_id, ev_type = f"BEA-PCE-{r['date']:%Y%m%d}", "BEA PCE"
            rows.append({"event_id": ev_id, "event_type": ev_type,
                         "scheduled_time_utc": iso_z(r["time_utc"]),
                         "time_source_url": BEA_HTML_URL[year],
                         "notes": f"Title as listed: '{r['title']}'. Listed at {r['et_text']} in BEA snapshot. {ics_note} "
                                  f"Source cross-check: {BEA_ICS_URL}.",
                         "sort": r["time_utc"]})
    rows.sort(key=lambda x: (x["sort"], x["event_id"]))
    return rows


def finalize(rows):
    out, ids = [], set()
    for r in rows:
        assert r["event_id"] not in ids, f"duplicate event_id {r['event_id']}"
        ids.add(r["event_id"])
        out.append({
            "event_id": r["event_id"], "event_type": r["event_type"],
            "scheduled_time_utc": r["scheduled_time_utc"], "actual_release_time_utc": "",
            "time_source_url": r["time_source_url"], "time_precision_seconds": 60,
            "headline_value": "", "consensus_value": "", "consensus_source_url": "",
            "notes": (r["notes"] + " Actual release time blank: no official actual-time source retrieved. "
                      "headline_value blank: FRED/ALFRED not retrieved in this run."),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = finalize(build_rows())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
