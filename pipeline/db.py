"""SQLite storage for the daily run: one file, created on first use (data/osint.db).

Tables
  seen      short fingerprints of every RSS item already handled (URL and normalized title), with the day
            first seen. Rows older than SEEN_DAYS are deleted each run: items leave the feeds within days,
            so this stays a few thousand rows.
  titles    every new headline the run scored, kept or not: link, title, source, BERT score, and the protest
            type where the type step ran (score >= threshold). Lets the headline filter be checked later.
  articles  protest articles only: title, source, text, extracted fields, and the event they belong to.
  events    one row per protest. Articles from several outlets about the same protest share one event.
  runs      one row per run: counts per step, errors, models used.

    conn = connect()
    new  = filter_unseen(conn, titles)        # drop items handled before
    ...
    mark_seen(conn, rows)                      # after they are handled
    event_id, merged = save_article(conn, row, run_id)
"""
import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta

from .config import ROOT
from .text_utils import norm_key

DB_PATH = ROOT / "data" / "osint.db"
SEEN_DAYS = 14
MATCH_DAYS = 1           # same event if the dates differ by at most this
MATCH_SIM_SAME = 0.15    # ... and the titles share at least this much (word overlap), same type
MATCH_SIM_OTHER = 0.30   # ... or this much when the types differ
# (chosen on the first full run: true merges had 0.15-0.27, wrong ones 0.00-0.09 or a fallback date)

SCHEMA = """
CREATE TABLE IF NOT EXISTS seen (
    key        TEXT PRIMARY KEY,          -- 'u:' + hash(url) or 't:' + hash(normalized title)
    first_seen TEXT NOT NULL              -- YYYY-MM-DD
);
CREATE TABLE IF NOT EXISTS events (
    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type  TEXT,
    event_date  TEXT,
    event_hour  TEXT,
    comune      TEXT,
    province    TEXT,
    region      TEXT,
    address     TEXT,
    lat         REAL,
    lon         REAL,
    precision   TEXT,                     -- 'address' | 'city' | NULL
    title       TEXT,                     -- title of the first article
    n_sources   INTEGER NOT NULL DEFAULT 1,
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_place_date ON events (comune, event_date);
CREATE TABLE IF NOT EXISTS articles (
    url          TEXT PRIMARY KEY,
    title        TEXT,
    source       TEXT,
    published    TEXT,
    first_seen   TEXT NOT NULL,
    run_id       INTEGER,
    protest_score REAL,
    event_type   TEXT,
    text         TEXT,
    full_words   INTEGER,
    candidates   TEXT,                    -- JSON list of city candidates (s4)
    city         TEXT,                    -- the city used for geocoding
    event_date   TEXT,
    date_from    TEXT,
    event_hour   TEXT,
    address      TEXT,
    lat          REAL,
    lon          REAL,
    precision    TEXT,
    comune       TEXT,
    province     TEXT,
    region       TEXT,
    event_id     INTEGER REFERENCES events (event_id)
);
CREATE TABLE IF NOT EXISTS titles (
    link        TEXT PRIMARY KEY,
    title       TEXT,
    source      TEXT,
    published   TEXT,
    run_id      INTEGER,
    first_seen  TEXT NOT NULL,            -- YYYY-MM-DD
    bert_score  REAL,                     -- s2: P(protest) from the headline
    event_type  TEXT                      -- s2b prediction; NULL when s2b did not run (score below threshold)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    started   TEXT NOT NULL,
    finished  TEXT,
    status    TEXT,                       -- running | ok | failed
    counts    TEXT,                       -- JSON: items per step, "seconds" per stage
    error     TEXT,
    models    TEXT                        -- JSON: which models / settings were used
);
"""


def connect(path=DB_PATH):
    """Open (and create if needed) the database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def today():
    return date.today().isoformat()


def _h(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def item_keys(link, title):
    """Fingerprints of one RSS item: its URL and its normalized title (syndicated copies share titles)."""
    keys = []
    if link:
        keys.append("u:" + _h(link.strip()))
    if title and norm_key(title):
        keys.append("t:" + _h(norm_key(title)))
    return keys


# ---------------------------------------------------------------- seen items
def filter_unseen(conn, df):
    """Rows whose URL and title were not seen before."""
    seen = {r[0] for r in conn.execute("SELECT key FROM seen")}
    keep = [not any(k in seen for k in item_keys(l, t)) for l, t in zip(df["link"], df["title"])]
    return df[keep].reset_index(drop=True)


def mark_seen(conn, df):
    day = today()
    rows = [(k, day) for l, t in zip(df["link"], df["title"]) for k in item_keys(l, t)]
    conn.executemany("INSERT OR IGNORE INTO seen (key, first_seen) VALUES (?, ?)", rows)
    conn.commit()


# ---------------------------------------------------------------- scored headlines
def save_titles(conn, df, run_id):
    """Store every scored headline (link, title, source, published, score). Existing links are left alone."""
    day = today()
    rows = [(l, t, s, p if isinstance(p, str) else None, run_id, day, float(sc))
            for l, t, s, p, sc in zip(df["link"], df["title"], df["source"], df["published"], df["score"]) if l]
    conn.executemany("INSERT OR IGNORE INTO titles (link, title, source, published, run_id, first_seen, bert_score)"
                     " VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    return len(rows)


def set_title_types(conn, df):
    """Add the s2b protest type to headlines already in `titles`."""
    conn.executemany("UPDATE titles SET event_type = ? WHERE link = ?", list(zip(df["event_type"], df["link"])))
    conn.commit()


def prune_seen(conn, days=SEEN_DAYS):
    """Forget fingerprints older than `days` (the items have left the feeds by then)."""
    cut = (date.today() - timedelta(days=days)).isoformat()
    n = conn.execute("DELETE FROM seen WHERE first_seen < ?", (cut,)).rowcount
    conn.commit()
    return n


# ---------------------------------------------------------------- runs
def start_run(conn, models=None):
    # a run still 'running' when the next one starts was cut off (PC off, killed): record it as interrupted
    conn.execute("UPDATE runs SET status = 'interrupted' WHERE status = 'running'")
    cur = conn.execute("INSERT INTO runs (started, status, models) VALUES (?, 'running', ?)",
                       (datetime.now().isoformat(timespec="seconds"), json.dumps(models or {})))
    conn.commit()
    return cur.lastrowid


def finish_run(conn, run_id, counts, status="ok", error=None):
    conn.execute("UPDATE runs SET finished = ?, status = ?, counts = ?, error = ? WHERE run_id = ?",
                 (datetime.now().isoformat(timespec="seconds"), status, json.dumps(counts), error, run_id))
    conn.commit()


# ---------------------------------------------------------------- events
def _words(title):
    return set(norm_key(title or "").split()) - {"a", "di", "il", "la", "in", "e", "per", "contro", "del", "della"}


def title_similarity(a, b):
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def find_event(conn, row):
    """Existing event for this article, or None.
    Merged only when: same comune, dates within MATCH_DAYS, both dates written in the articles (not the
    publication-date fallback), and titles sharing words (MATCH_SIM_SAME, or MATCH_SIM_OTHER across types).
    Articles without a comune or date are never merged."""
    if not row.get("comune") or not row.get("event_date") or row.get("date_from") != "mention":
        return None
    d = date.fromisoformat(row["event_date"])
    lo, hi = (d - timedelta(days=MATCH_DAYS)).isoformat(), (d + timedelta(days=MATCH_DAYS)).isoformat()
    best, best_score = None, -1.0
    for ev in conn.execute("SELECT * FROM events WHERE comune = ? AND event_date BETWEEN ? AND ?",
                           (row["comune"], lo, hi)):
        titles = [t for (t, f) in conn.execute("SELECT title, date_from FROM articles WHERE event_id = ?",
                                               (ev["event_id"],)) if f == "mention"]
        if not titles:
            continue
        sim = max(title_similarity(row.get("title"), t) for t in titles)
        need = MATCH_SIM_SAME if ev["event_type"] == row.get("event_type") else MATCH_SIM_OTHER
        if sim < need:
            continue
        score = sim + (ev["event_type"] == row.get("event_type")) + (ev["event_date"] == row["event_date"])
        if score > best_score:
            best, best_score = ev, score
    return best


def _clean(v):
    """pandas NaN / numpy types -> plain Python for sqlite."""
    if v is None:
        return None
    try:
        if v != v:                                   # NaN
            return None
    except Exception:
        pass
    return v.item() if hasattr(v, "item") else v


def _attach(conn, row, day):
    """Find or create the event for an article row; returns (event_id, merged)."""
    ev = find_event(conn, row)
    if ev is None:
        cur = conn.execute(
            "INSERT INTO events (event_type, event_date, event_hour, comune, province, region, address, lat, lon,"
            " precision, title, n_sources, first_seen, last_seen) VALUES (?,?,?,?,?,?,?,?,?,?,?,1,?,?)",
            (row.get("event_type"), row.get("event_date"), row.get("event_hour"), row.get("comune"),
             row.get("province"), row.get("region"), row.get("event_address"), row.get("lat"), row.get("lon"),
             row.get("precision"), row.get("title"), day, day))
        event_id, merged = cur.lastrowid, False
    else:
        event_id, merged = ev["event_id"], True
        upd = dict(n_sources=ev["n_sources"] + 1, last_seen=day)
        if not ev["event_hour"] and row.get("event_hour"):
            upd["event_hour"] = row["event_hour"]
        # a more precise pin from a new source replaces a city-level one
        if ev["precision"] != "address" and row.get("precision") == "address":
            upd.update(address=row.get("event_address"), lat=row.get("lat"), lon=row.get("lon"), precision="address")
        conn.execute(f"UPDATE events SET {', '.join(k + ' = ?' for k in upd)} WHERE event_id = ?",
                     (*upd.values(), event_id))
    return event_id, merged


def save_article(conn, row, run_id):
    """Store one processed protest article and attach it to an event (new or existing).
    Returns (event_id, merged: bool). An article already in the table is left alone."""
    row = {k: _clean(v) for k, v in row.items()}
    if conn.execute("SELECT 1 FROM articles WHERE url = ?", (row["link"],)).fetchone():
        return None, False
    day = today()
    event_id, merged = _attach(conn, row, day)
    conn.execute(
        "INSERT INTO articles (url, title, source, published, first_seen, run_id, protest_score, event_type, text,"
        " full_words, candidates, city, event_date, date_from, event_hour, address, lat, lon, precision, comune,"
        " province, region, event_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (row["link"], row.get("title"), row.get("source"), row.get("published"), day, run_id, row.get("score"),
         row.get("event_type"), row.get("text"), row.get("full_words"), json.dumps(row.get("candidates") or [],
         ensure_ascii=False), row.get("city"), row.get("event_date"), row.get("date_from"), row.get("event_hour"),
         row.get("event_address"), row.get("lat"), row.get("lon"), row.get("precision"), row.get("comune"),
         row.get("province"), row.get("region"), event_id))
    conn.commit()
    return event_id, merged


def rebuild_events(conn):
    """Regroup every stored article into events with the current matching rules (e.g. after changing them).
    Articles are replayed in the order they were saved; event first/last seen come from the articles."""
    conn.execute("UPDATE articles SET event_id = NULL")
    conn.execute("DELETE FROM events")
    conn.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
    rows = conn.execute("SELECT rowid, * FROM articles ORDER BY first_seen, rowid").fetchall()
    for r in rows:
        row = dict(r)
        row["event_address"] = row["address"]
        event_id, _ = _attach(conn, row, row["first_seen"])
        conn.execute("UPDATE articles SET event_id = ? WHERE rowid = ?", (event_id, r["rowid"]))
    conn.commit()
    n = conn.execute("SELECT COUNT(*), SUM(n_sources > 1) FROM events").fetchone()
    return dict(articles=len(rows), events=n[0], merged_events=n[1] or 0)
