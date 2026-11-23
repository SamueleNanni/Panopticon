"""The daily run: RSS -> new items only -> protest titles -> type -> text -> cities -> event city -> date/hour
-> coordinates -> events in SQLite (data/osint.db).

    python -m pipeline.daily                      # from the Osint V3 folder
    python -m pipeline.daily --feeds 20 --per-feed 20 --db data/test.db     # small test run
    python -m pipeline.daily --offline            # no Nominatim (city-level pins only)
    python -m pipeline.daily --city-method gazetteer   # city candidates from GeoNames instead of GLiNER
    python -m pipeline.daily --address-method classifier   # address picked by the logistic regression instead of BERTino
    python -m pipeline.daily --address-method rules        # address picked by the old scoring rules

Items already handled (same URL or same normalized title, last SEEN_DAYS days) are skipped before any scoring,
so no article is downloaded twice. Every scored headline, kept or not, is stored with its score in `titles`.
Articles whose download failed for a network reason are not marked seen, so the next run retries them.
Downloaded articles are marked seen only once saved: a run cut off half way is redone by the next run.
Models are loaded only when there is something new for them. Every run is logged in the `runs` table.
At the end the map is rebuilt: visualization/map.html (open it in a browser).
"""
import argparse
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from . import db
from .config import PER_FEED, TITLE_THRESH, MAX_WORDS, MIN_WORDS, CITY_METHOD, ADDRESS_METHOD, ADDRESS_METHODS, ADDRESS_LABELS

# download errors worth retrying next run (the others, e.g. 403 / paywall / no text, are permanent)
RETRY_ERRORS = ("Timeout", "ConnectionError", "ConnectTimeout", "ReadTimeout", "ChunkedEncodingError")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Timer:
    """with timer("stage"): ...  logs the stage's seconds and adds them to timer.seconds (saved in runs.counts)."""

    def __init__(self):
        self.seconds = {}

    @contextmanager
    def __call__(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.seconds[name] = round(self.seconds.get(name, 0) + dt, 1)
            log(f"  time {name}: {dt:.1f} s")


def run(db_path=db.DB_PATH, n_feeds=None, per_feed=PER_FEED, online=True, city_method=CITY_METHOD,
        address_method=ADDRESS_METHOD):
    conn = db.connect(Path(db_path))
    counts = {}
    run_id = db.start_run(conn, models=dict(title_thresh=TITLE_THRESH, type_model="TF-IDF + event-shape rules",
                                           date="regex rules", city=f"candidates: {city_method}; event city: title "
                                           "comune, else mention classifier", address=address_method, geocode="GeoNames offline + checked "
                                           "Nominatim addresses" if online else "GeoNames offline"))
    timer = Timer()
    counts["seconds"] = timer.seconds
    t_start = time.perf_counter()
    try:
        from .s1_feeds import load_feed_list, fetch_all_feeds, dedupe_titles
        with timer("feeds"):
            feeds = load_feed_list()
            if n_feeds:
                feeds = feeds.head(n_feeds)
            items = dedupe_titles(fetch_all_feeds(feeds, per_feed=per_feed))
            new = db.filter_unseen(conn, items)
        counts.update(feeds=len(feeds), items=len(items), new=len(new))
        log(f"{len(items)} items from {len(feeds)} feeds, {len(new)} not seen before")

        if len(new):
            from .s2_title_analysis import load_title_model, score_titles, keep_relevant
            with timer("title model load"):
                title_model = load_title_model()
            with timer("title scoring"):
                scored = score_titles(new, title_model)
                counts["titles_saved"] = db.save_titles(conn, scored, run_id)     # all of them, with their score
                pos = keep_relevant(scored)
            counts["protest_titles"] = len(pos)
            db.mark_seen(conn, new[~new["link"].isin(pos["link"])])          # rejected: fingerprint only
            log(f"{len(pos)} protest titles (BERT >= {TITLE_THRESH}) of {len(new)}")

            if len(pos):
                from .s2b_event_type import load_type_model, add_event_type, drop_non_protests
                with timer("protest type"):
                    typed = add_event_type(pos, load_type_model())
                    db.set_title_types(conn, typed)
                    kept = drop_non_protests(typed)
                db.mark_seen(conn, typed[~typed["link"].isin(kept["link"])])
                counts["typed_protests"] = len(kept)
                log(f"{len(kept)} with a protest type: {kept['event_type'].value_counts().to_dict()}")
                if len(kept):
                    _process(conn, kept, run_id, counts, online, city_method, address_method, timer)

        counts["seen_pruned"] = db.prune_seen(conn)
        with timer("map"):
            counts["map_events"] = _build_map(db_path)
        counts["db_events"] = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        counts["db_articles"] = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        timer.seconds["total"] = round(time.perf_counter() - t_start, 1)
        db.finish_run(conn, run_id, counts)
        log(f"done: {counts}")
    except Exception as ex:
        timer.seconds["total"] = round(time.perf_counter() - t_start, 1)
        db.finish_run(conn, run_id, counts, status="failed", error=traceback.format_exc()[-2000:])
        log(f"FAILED: {ex}")
        raise
    finally:
        conn.close()
    return counts


def _build_map(db_path):
    """Rewrite visualization/map.html from the database; a run on another --db writes <db name>_map.html next to
    that database instead. A map problem never fails the run (returns -1)."""
    try:
        import importlib.util
        from .config import ROOT
        spec = importlib.util.spec_from_file_location("build_map", ROOT / "visualization" / "build_map.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        db_path = Path(db_path)
        out = mod.OUT if db_path.resolve() == db.DB_PATH.resolve() else db_path.with_name(db_path.stem + "_map.html")
        n = mod.build_map(db_path, out)
        log(f"map: {n} events -> {out}")
        return n
    except Exception as ex:
        log(f"map not rebuilt: {type(ex).__name__}: {ex}")
        return -1


def _process(conn, kept, run_id, counts, online, city_method=CITY_METHOD, address_method=ADDRESS_METHOD, timer=None):
    from .s3_fetch_articles import fetch_articles
    from .s6_date_time import add_date_time
    from .s7_geocode import load_gazetteer, add_coordinates
    timer = timer or Timer()

    with timer("download"):
        arts = fetch_articles(kept, cache=None, max_words=MAX_WORDS)    # no file cache: the db is the memory
    retry = arts["error"].str.startswith(RETRY_ERRORS)
    ok = arts[arts["full_words"] >= MIN_WORDS].reset_index(drop=True)
    # Downloaded articles are marked seen only after they are saved (end of this function), so a run that stops
    # half way (PC off, crash) leaves them unseen and the next run processes them again. Network failures are
    # never marked: they are retried next run. Blocked / short pages are marked now: nothing more to do for them.
    dropped = arts[~retry & (arts["full_words"] < MIN_WORDS)]
    db.mark_seen(conn, dropped)
    counts.update(fetched=len(ok), fetch_retry_later=int(retry.sum()), fetch_dropped=len(dropped))
    log(f"{len(ok)} articles downloaded, {int(retry.sum())} to retry next run, "
        f"{counts['fetch_dropped']} blocked / paywalled / too short")
    if not len(ok):
        return
    with timer("gazetteer load"):
        gaz = load_gazetteer()
    if city_method == "gazetteer":
        from .s4_gazetteer import add_cities_gazetteer
        with timer("city candidates"):
            ok = add_cities_gazetteer(ok, gaz)
    else:
        from .s4_city_extractor import load_gliner, add_cities
        with timer("GLiNER load"):
            gliner = load_gliner()
        with timer("city candidates"):
            ok = add_cities(ok, gliner, place_labels=ADDRESS_LABELS if address_method != "rules" else ())
    log(f"city candidates: {city_method}")
    from .s5_event_city import load_city_model, add_event_city
    with timer("event city"):
        ok = add_event_city(ok, load_city_model(gaz=gaz), gaz)
    log(f"event city chosen by: {ok['city_rule'].fillna('none found, s4 candidates').value_counts().to_dict()}")
    with timer("date and time"):
        ok = add_date_time(ok)
    if address_method != "rules":
        from .s7_address_classifier import load_address_model, load_bert_address_model, add_address_choice
        with timer("address model load"):
            amodel = load_bert_address_model() if address_method == "bertino" else load_address_model()
        with timer("address model"):
            ok = add_address_choice(ok, amodel)
        log(f"address {address_method}:{int(ok['address_choice'].notna().sum())}/{len(ok)} articles given an address"
            + ("" if "place_spans" in ok else " (pattern candidates only: no GLiNER call with the gazetteer method)"))
    with timer("geocoding"):
        ok = add_coordinates(ok, gaz, online=online)
    new_ev = merged = 0
    with timer("save"):
        for row in ok.to_dict("records"):
            event_id, was_merged = db.save_article(conn, row, run_id)
            if event_id is not None:
                merged += was_merged
                new_ev += not was_merged
        db.mark_seen(conn, ok)                                          # saved: never fetched again
    counts.update(saved_articles=new_ev + merged, new_events=new_ev, merged_into_events=merged,
                  pins_address=int((ok["precision"] == "address").sum()), pins_city=int((ok["precision"] == "city").sum()),
                  no_pin=int(ok["precision"].isna().sum()))
    log(f"saved {new_ev + merged} articles: {new_ev} new events, {merged} added to existing events")


def main(argv=None):
    ap = argparse.ArgumentParser(description="OSINT V3 daily run")
    ap.add_argument("--db", default=str(db.DB_PATH), help="SQLite file (default data/osint.db)")
    ap.add_argument("--feeds", type=int, default=None, help="only the first N feeds (testing)")
    ap.add_argument("--per-feed", type=int, default=PER_FEED, help="items read per feed")
    ap.add_argument("--offline", action="store_true", help="no Nominatim: city-level pins only")
    ap.add_argument("--city-method", choices=("gliner", "gazetteer"), default=CITY_METHOD,
                    help=f"how city candidates are found (default {CITY_METHOD})")
    ap.add_argument("--address-method", choices=ADDRESS_METHODS, default=ADDRESS_METHOD,
                    help=f"how the address is picked (default {ADDRESS_METHOD})")
    a = ap.parse_args(argv)
    run(db_path=a.db, n_feeds=a.feeds, per_feed=a.per_feed, online=not a.offline, city_method=a.city_method,
        address_method=a.address_method)


if __name__ == "__main__":
    sys.exit(main())
