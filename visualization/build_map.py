"""Writes visualization/map.html: the events in data/osint.db on an ASCII satellite map.

    python visualization/build_map.py                 # from the Osint V3 folder
    python visualization/build_map.py --days 30       # only events dated within 30 days of today

The page is one self-contained file (events embedded as JSON, no server). Open it in a browser; it needs
internet only for the Esri map tiles. The daily run rebuilds it at the end (pipeline/daily.py).
"""
import argparse
import json
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = HERE / "map_template.html"
OUT = HERE / "map.html"
DB = ROOT / "data" / "osint.db"


def load_events(db_path=DB, days=None):
    """Events with a pin, each with its sources (article url, title, outlet). days: keep events dated within
    +-days of today (events without a date are kept)."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    events = []
    for e in conn.execute("SELECT * FROM events WHERE lat IS NOT NULL ORDER BY event_date"):
        if days is not None and e["event_date"]:
            if abs((date.fromisoformat(e["event_date"]) - date.today()).days) > days:
                continue
        sources = [dict(url=a["url"], title=a["title"] or "", source=a["source"] or "")
                   for a in conn.execute("SELECT url, title, source FROM articles WHERE event_id = ? ORDER BY rowid",
                                         (e["event_id"],))]
        events.append(dict(id=e["event_id"], type=e["event_type"], date=e["event_date"], hour=e["event_hour"],
                           comune=e["comune"] or "", province=e["province"] or "", address=e["address"] or "",
                           lat=e["lat"], lon=e["lon"], precision=e["precision"], title=e["title"] or "",
                           sources=sources))
    conn.close()
    return events


def build_map(db_path=DB, out=OUT, days=None):
    """Render the template with the events; returns the number of events written."""
    events = load_events(db_path, days)
    data = json.dumps(events, ensure_ascii=False).replace("</", "<\\/")     # safe inside <script>
    html = (TEMPLATE.read_text(encoding="utf-8")
            .replace("__EVENTS__", data)
            .replace("__TODAY__", date.today().isoformat())
            .replace("__BUILT__", datetime.now().strftime("%Y-%m-%d %H:%M")))
    Path(out).write_text(html, encoding="utf-8")
    return len(events)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the protest map")
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--days", type=int, default=None, help="only events within +-N days of today")
    a = ap.parse_args()
    n = build_map(Path(a.db), Path(a.out), a.days)
    print(f"{n} events -> {a.out}")
