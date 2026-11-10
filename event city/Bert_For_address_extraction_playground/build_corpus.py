"""Phase 0, step 1: gather every real protest article we can label for the meeting address.

    python build_corpus.py        # writes labeled_locations/real_articles.jsonl (texts, NOT in git)

Sources
  seed       protest classifier/date extractor/data.csv: 286 seed-agent articles, text already fetched;
             gold address from the agent's record (Claude_Input/*.json)
  seed_new   seed-agent records added since (Claude_Input/*.json not in data.csv): text downloaded once here
  daily      articles stored by the daily run (data/osint.db): no gold address yet, labelled in phase 1
Texts are cut to 600 words, like the pipeline (pipeline/config.py MAX_WORDS).
"""
import glob
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.config import MAX_WORDS  # noqa: E402
from pipeline.text_utils import shorten  # noqa: E402

OUT = HERE / "labeled_locations" / "real_articles.jsonl"


def seed_records():
    recs = {}
    for f in sorted(glob.glob(str(ROOT / "Claude_Input" / "*.json"))):
        try:
            for r in json.load(open(f, encoding="utf-8")):
                recs.setdefault(r.get("article_url"), r)
        except Exception as ex:                                  # a malformed daily file must not stop the build
            print("skipped", f, ex)
    return recs


def main():
    recs = seed_records()
    rows = []
    seed = pd.read_csv(ROOT / "protest classifier" / "date extractor" / "data.csv", dtype=str, keep_default_na=False)
    for r in seed.itertuples():
        rec = recs.get(r.url, {})
        rows.append(dict(id=f"seed:{len(rows)}", source="seed", url=r.url, title=r.title, text=shorten(r.text, MAX_WORDS),
                         published=r.published, city=rec.get("city") or r.city, gold_address=rec.get("address")))

    new = [r for u, r in recs.items() if u and u not in set(seed.url)]
    if new:
        from pipeline.s3_fetch_articles import fetch_articles
        df = pd.DataFrame(dict(link=[r["article_url"] for r in new], title=[r.get("title") or "" for r in new]))
        got = fetch_articles(df, cache=None, max_words=MAX_WORDS)
        for rec, g in zip(new, got.itertuples()):
            if g.text and (g.full_words or 0) >= 60:
                rows.append(dict(id=f"seed_new:{len(rows)}", source="seed_new", url=rec["article_url"], title=rec.get("title") or "",
                                 text=g.text, published=rec.get("published_at"), city=rec.get("city"),
                                 gold_address=rec.get("address")))
        print(f"seed_new: {sum(r['source'] == 'seed_new' for r in rows)} of {len(new)} downloaded")

    db = sqlite3.connect(f"file:{ROOT / 'data' / 'osint.db'}?mode=ro", uri=True)
    have = {r["url"] for r in rows}
    for url, title, text, pub, comune in db.execute("SELECT url, title, text, published, comune FROM articles"):
        if url not in have and text:
            rows.append(dict(id=f"daily:{len(rows)}", source="daily", url=url, title=title or "", text=text,
                             published=pub, city=comune, gold_address=None))

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(pd.Series([r["source"] for r in rows]).value_counts().to_dict(), "->", OUT)


if __name__ == "__main__":
    main()
