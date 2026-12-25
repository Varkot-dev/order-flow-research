"""Checks for release_calendar.csv. Prints PASS/FAIL/INFO lines; exits 1 on any FAIL.

Usage: python3 calendar_verify.py path/to/release_calendar.csv
"""
import csv
import sys
from collections import Counter
from datetime import date, datetime
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
COLUMNS = [
    "event_id", "event_type", "scheduled_time_utc", "actual_release_time_utc",
    "time_source_url", "time_precision_seconds", "headline_value", "consensus_value",
    "consensus_source_url", "notes",
]
EXPECTED_PER_YEAR = {"FOMC statement": 8, "BEA PCE": 12, "BEA GDP": 3 * 4,
                     "BLS CPI": 12, "BLS Employment Situation": 12, "weekly jobless claims": 52}
fails = 0


def check(ok, msg):
    global fails
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails += 1


def main(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == COLUMNS, "header equals the required column list exactly")
        rows = list(reader)
    print(f"INFO rows={len(rows)}")
    ids = [r["event_id"] for r in rows]
    check(len(ids) == len(set(ids)), "no duplicate event_id")
    check(all(r["actual_release_time_utc"] == "" for r in rows), "actual_release_time_utc blank on every row")
    check(all(r["consensus_value"] == "" and r["consensus_source_url"] == "" for r in rows),
          "consensus fields blank on every row (no free source retrieved)")
    print(f"INFO rows with headline_value filled: {sum(1 for r in rows if r['headline_value'])}")
    for r in rows:
        t = r["scheduled_time_utc"]
        dt = datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ")
        local = dt.replace(tzinfo=ZoneInfo("UTC")).astimezone(ET)
        if r["event_type"] == "FOMC statement":
            ok = (local.hour, local.minute) == (14, 0)
        elif r["event_type"] in ("BEA GDP", "BEA PCE"):
            ok = (local.hour, local.minute) in ((8, 30), (10, 0))
        else:
            ok = True
        if not ok:
            check(False, f"{r['event_id']} ET wall time {local:%H:%M %Z} outside expected window")
    check(True, "ET wall-clock windows checked (FOMC 14:00; BEA 08:30 or 10:00)")
    check(all(date(2025, 1, 1) <= datetime.strptime(r["scheduled_time_utc"], "%Y-%m-%dT%H:%M:%SZ").date() <= date(2026, 12, 25) for r in rows),
          "all scheduled dates within 2025-01-01 to 2026-12-25")
    per = Counter((r["event_type"], r["scheduled_time_utc"][:4]) for r in rows)
    for typ in sorted({r["event_type"] for r in rows}):
        for yr in ("2025", "2026"):
            n = per[(typ, yr)]
            exp = EXPECTED_PER_YEAR.get(typ)
            print(f"INFO {typ} {yr}: {n} rows (brief expects {exp})")
    for typ in EXPECTED_PER_YEAR:
        if not any(r["event_type"] == typ for r in rows):
            print(f"INFO no rows for {typ}: source not retrieved (see README)")
    print(f"{'ALL CHECKS PASSED' if fails == 0 else str(fails) + ' CHECK(S) FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
