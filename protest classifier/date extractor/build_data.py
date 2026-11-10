"""Builds data.csv: one row per seed article (Claude_Input/*.json) with its text and gold date/hour.

    python build_data.py        # fetches only articles not in cache/articles.jsonl yet

Columns: url, title, source, published (YYYY-MM-DD, or e.g. 2026-10-XX when unknown), city, text,
gold_date (YYYY-MM-DD or ""), gold_hour ("HH" or ""), fetch_error.
"""
import glob
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                       # Osint V3
sys.path.insert(0, str(ROOT))
from pipeline.s3_fetch_articles import ArticleCache, fetch_articles   # noqa: E402

# one record per URL (the first one seen). 1005, 1010, 1012 and 1103 were renamed to .json on 2026-11-10, so a
# rebuild now includes them (the reported results used the 286 articles without them)
recs = {}
for f in sorted(glob.glob(str(ROOT / "Claude_Input" / "*.json"))):
    for r in json.load(open(f, encoding="utf-8")):
        recs.setdefault(r["article_url"], r)


def hour(t):
    """'09' / '9' / '09:30' -> '09'; empty -> ''."""
    t = str(t or "").strip()
    return f"{int(t.split(':')[0].split('.')[0]):02d}" if t[:1].isdigit() else ""


df = pd.DataFrame([dict(url=u, title=r["title"], source=r.get("source", ""),
                        published=str(r.get("published_at", ""))[:10], city=r.get("city") or "",
                        gold_date=r.get("date") or "", gold_hour=hour(r.get("time")))
                   for u, r in recs.items()])

cache = ArticleCache(HERE / "cache" / "articles.jsonl")
df = fetch_articles(df.rename(columns={"url": "link"}), cache, max_words=None).rename(columns={"link": "url"})
cache.save()
df = df.drop(columns=["full_words"]).rename(columns={"error": "fetch_error"})
df.to_csv(HERE / "data.csv", index=False)
print(f"{len(df)} articles | text ok {(df.text.str.len() > 0).sum()} | "
      f"gold date {(df.gold_date != '').sum()} | gold hour {(df.gold_hour != '').sum()}")
