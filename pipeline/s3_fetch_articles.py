"""Stage 3: download article text, with a cache so source sites are hit only once.

    cache    = ArticleCache()
    articles = drop_short(fetch_articles(pos, cache))   # adds text, full_words, error
    cache.save()

The cache always keeps the full text; max_words only cuts what is returned (None = full text).
"""
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .config import (ARTICLE_CACHE, HEADERS, ARTICLE_TIMEOUT, ARTICLE_MAX_SECONDS, ARTICLE_WORKERS,
                     MIN_WORDS, MAX_WORDS)
from .text_utils import shorten


class ArticleCache:
    """link -> {link, text, full_words, error}, stored as JSONL. Only successful fetches are kept,
    so failed ones are retried next time."""

    def __init__(self, path=ARTICLE_CACHE):
        self.path = Path(path)
        self.data = {}
        # load what earlier runs already downloaded
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                rec = json.loads(line)
                self.data[rec["link"]] = rec

    def get(self, link):
        """Cached record for link, or None."""
        return self.data.get(link)

    def put(self, rec):
        """Add a record; records without text (errors, paywalls) are not kept."""
        if rec["text"]:
            self.data[rec["link"]] = rec

    def save(self):
        """Write every record (old and new) back to the JSONL file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for rec in self.data.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _abort(r):
    """Stop a download in progress. Shutting the socket down is what wakes up a blocked read;
    r.close() alone does not on Windows."""
    try:
        r.raw._fp.fp.raw._sock.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass
    r.close()


def download_page(link, timeout=ARTICLE_TIMEOUT, max_seconds=ARTICLE_MAX_SECONDS):
    """URL -> page bytes. Raises on HTTP errors, on `timeout` seconds without data,
    and when the whole download takes longer than max_seconds."""
    # requests' timeout only limits each wait, so a site sending a few bytes at a time
    # could run forever: a timer aborts the connection when max_seconds is up,
    # which makes the blocked read fail
    start = time.monotonic()
    with requests.get(link, timeout=timeout, headers=HEADERS, stream=True) as r:
        r.raise_for_status()
        timer = threading.Timer(max(0.0, max_seconds - (time.monotonic() - start)), _abort, args=(r,))
        timer.start()
        try:
            content = r.content
        except Exception:
            if time.monotonic() - start >= max_seconds:
                raise TimeoutError(f"download over {max_seconds}s") from None
            raise
        finally:
            timer.cancel()
    if time.monotonic() - start >= max_seconds:
        raise TimeoutError(f"download over {max_seconds}s")
    return content


def fetch_article(link):
    """URL -> {link, text, full_words, error} with the full extracted text. Never raises."""
    import trafilatura

    rec = dict(link=link, text="", full_words=0, error="")
    try:
        html = download_page(link)
        # trafilatura strips menus, ads and comments, leaving the article body (it detects the encoding)
        t = trafilatura.extract(html, include_comments=False, include_tables=False, favor_precision=True) or ""
        rec.update(text=t, full_words=len(t.split()), error="" if t else "no text extracted")
    except Exception as ex:
        # blocked / paywalled / timed out: keep a short reason instead of failing the batch
        rec["error"] = f"{type(ex).__name__}: {str(ex)[:60]}"
    return rec


def fetch_articles(df, cache=None, max_words=MAX_WORDS, workers=ARTICLE_WORKERS):
    """DataFrame with 'link' -> same DataFrame with text, full_words, error added.
    text is cut to about max_words (None = full text). New fetches are added to cache (call cache.save())."""
    links = df["link"].tolist()
    # download only links that are not cached yet (each link once, even if repeated)
    todo = [l for l in dict.fromkeys(links) if cache is None or cache.get(l) is None]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fetched = {rec["link"]: rec for rec in ex.map(fetch_article, todo)}
    if cache is not None:
        for rec in fetched.values():
            cache.put(rec)
    # one record per row: freshly fetched first, otherwise from the cache
    recs = [fetched.get(l) or cache.get(l) for l in links]
    return df.assign(text=[shorten(r["text"], max_words) for r in recs],
                     full_words=[r["full_words"] for r in recs],
                     error=[r["error"] for r in recs])


def drop_short(df, min_words=MIN_WORDS):
    """Drop rows whose full article is shorter than min_words (stubs, paywalls, failed fetches)."""
    # uses full_words, so a long article cut by max_words is never dropped
    return df[df["full_words"] >= min_words].reset_index(drop=True)
