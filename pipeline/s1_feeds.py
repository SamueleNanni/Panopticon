"""Stage 1: read the RSS feeds.

    feeds  = load_feed_list()
    titles = dedupe_titles(fetch_all_feeds(feeds))   # [source, title, link, published]
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import feedparser
import pandas as pd
import requests

from .config import RSS_DIR, HEADERS, TIMEOUT, PER_FEED, FEED_WORKERS
from .text_utils import norm_key


def load_feed_list(csv_path=None):
    """Feed CSV -> DataFrame [rss_feed_url, source], one row per feed.
    Default: newest RSS/*new_rss_sources*.csv. Sources sharing a feed are joined with ' / '."""
    if csv_path is None:
        # file names sort by date, so the last one is the newest
        found = sorted(RSS_DIR.glob("*new_rss_sources*.csv"))
        assert found, f"No *new_rss_sources*.csv in {RSS_DIR}"
        csv_path = found[-1]
    # keep only rows with a real feed URL (sources without a feed are left empty or marked)
    src = pd.read_csv(Path(csv_path)).dropna(subset=["rss_feed_url"])
    src = src[src["rss_feed_url"].str.startswith("http")]
    # several sources can share one feed: read it once, keep all the names
    return (src.groupby("rss_feed_url")["source"]
               .agg(lambda s: " / ".join(sorted(set(s)))).reset_index())


def fetch_feed(url, source, per_feed=PER_FEED):
    """One feed -> list of {source, title, link, published}. Returns [] on any error."""
    try:
        # download with requests (timeout + user agent), then let feedparser parse the bytes
        r = requests.get(url, timeout=TIMEOUT, headers=HEADERS)
        r.raise_for_status()
        entries = feedparser.parse(r.content).entries[:per_feed]
    except Exception:
        # a dead or slow feed must not stop the other feeds
        return []
    return [dict(source=source, title=(e.get("title") or "").strip(), link=e.get("link"),
                 published=e.get("published") or e.get("updated"))
            for e in entries if e.get("title")]


def fetch_all_feeds(feeds, per_feed=PER_FEED, workers=FEED_WORKERS):
    """Feed list DataFrame -> DataFrame [source, title, link, published] of every title read."""
    # feeds are network-bound, so read many at once in threads
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = ex.map(lambda row: fetch_feed(*row, per_feed=per_feed),
                         zip(feeds["rss_feed_url"], feeds["source"]))
        rows = [r for rs in results for r in rs]
    # explicit columns so an empty result still has the right shape
    return pd.DataFrame(rows, columns=["source", "title", "link", "published"])


def dedupe_titles(df):
    """Drop rows without a link, duplicate links, and near-identical titles (syndicated stories)."""
    df = df[df["link"].notna()].drop_duplicates("link")
    # the same story is often republished by several outlets with tiny differences in the title
    return df[~df["title"].map(norm_key).duplicated()].reset_index(drop=True)
