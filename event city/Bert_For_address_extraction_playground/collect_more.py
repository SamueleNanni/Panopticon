"""More real articles for labelling: new daily-run articles, and older articles from the pipeline's own outlets.

    python collect_more.py            # appends to labeled_locations/real_articles.jsonl

Sources added
  daily    articles stored by the daily run since the corpus was built (data/osint.db)
  search   30 of the 77 feed sites are WordPress and answer a search feed (<site>/?s=<word>&feed=rss2).
           Searched for protest words, 2 pages each; the titles go through the pipeline's own filters
           (BERT title score >= 0.7, protest type not "none"), then the text is downloaded (>= 60 words).
           At most PER_HOST articles per site, so a few big sites do not dominate.
Nothing is written to the database.
"""
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.config import HEADERS, MAX_WORDS, MIN_WORDS  # noqa: E402

OUT = HERE / "labeled_locations" / "real_articles.jsonl"
WORDS = ["presidio", "corteo", "manifestazione", "sciopero", "sit-in", "occupazione", "fiaccolata", "concentramento",
         "mobilitazione", "protesta"]
PAGES = 2
PER_HOST = 15


def search_items():
    import feedparser
    import requests
    from pipeline.s1_feeds import load_feed_list
    hosts = sorted({f"{urlparse(u).scheme}://{urlparse(u).netloc}" for u in load_feed_list().rss_feed_url})

    def one(job):
        h, w, p = job
        try:
            r = requests.get(f"{h}/?s={w}&feed=rss2&paged={p}", headers=HEADERS, timeout=15)
            return [dict(link=e.get("link"), title=e.get("title") or "", published=e.get("published"), host=h)
                    for e in feedparser.parse(r.content).entries]
        except Exception:
            return []

    jobs = [(h, w, p) for h in hosts for w in WORDS for p in range(1, PAGES + 1)]
    with ThreadPoolExecutor(8) as ex:
        items = [i for got in ex.map(one, jobs) for i in got if i["link"]]
    df = pd.DataFrame(items).drop_duplicates("link")
    print(f"search feeds: {len(df)} distinct items from {df.host.nunique()} sites", flush=True)
    return df


def main():
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    have = {r["url"] for r in rows}
    n0 = len(rows)

    db = sqlite3.connect(f"file:{ROOT / 'data' / 'osint.db'}?mode=ro", uri=True)
    for url, title, text, pub, comune in db.execute("SELECT url, title, text, published, comune FROM articles"):
        if url not in have and text:
            rows.append(dict(id=f"daily:{len(rows)}", source="daily", url=url, title=title or "", text=text,
                             published=pub, city=comune, gold_address=None))
            have.add(url)

    df = search_items()
    df = df[~df.link.isin(have)].reset_index(drop=True)
    from pipeline.s2_title_analysis import load_title_model, score_titles, keep_relevant
    from pipeline.s2b_event_type import load_type_model, add_event_type, drop_non_protests
    df = keep_relevant(score_titles(df, load_title_model()))
    df = drop_non_protests(add_event_type(df, load_type_model()))
    df = df.groupby("host", group_keys=False).head(PER_HOST).reset_index(drop=True)
    print(f"protest titles kept: {len(df)}", flush=True)
    from pipeline.s3_fetch_articles import fetch_articles
    got = fetch_articles(df, cache=None, max_words=MAX_WORDS)
    got = got[got["full_words"] >= MIN_WORDS]
    for r in got.to_dict("records"):
        rows.append(dict(id=f"search:{len(rows)}", source="search", url=r["link"], title=r["title"], text=r["text"],
                         published=r.get("published"), city=None, gold_address=None))
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"added {len(rows) - n0}: {pd.Series([r['source'] for r in rows[n0:]]).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
