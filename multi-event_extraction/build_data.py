"""Builds data.csv: every protest article we have text for, one row per URL.

    python build_data.py

Sources (read only): the seed articles (protest classifier/date extractor/data.csv, with the event records
Claude_Input lists for each URL in `seed_events`) and the articles saved by the daily run (data/osint.db).
Columns: aid, url, title, published (YYYY-MM-DD), source, text, origin (seed | daily), seed_events (JSON).
"""
import glob
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

seed_recs = defaultdict(list)
for f in sorted(glob.glob(str(ROOT / "Claude_Input" / "*.json"))):
    for r in json.load(open(f, encoding="utf-8")):
        rec = dict(city=r.get("city"), date=r.get("date"), time=r.get("time"), address=r.get("address"))
        if rec not in seed_recs[r["article_url"]]:
            seed_recs[r["article_url"]].append(rec)

seed = pd.read_csv(ROOT / "protest classifier" / "date extractor" / "data.csv").fillna("")
seed = seed[seed.text.str.len() > 200]
rows = [dict(url=r.url, title=r.title, published=str(r.published)[:10], source=r.source, text=r.text,
             origin="seed", seed_events=json.dumps(seed_recs.get(r.url, []), ensure_ascii=False))
        for r in seed.itertuples()]

con = sqlite3.connect(ROOT / "data" / "osint.db")
con.row_factory = sqlite3.Row
from datetime import date  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from pipeline.s6_date_time import parse_published  # noqa: E402

seen = {r["url"] for r in rows}
for a in con.execute("SELECT url, title, published, source, text FROM articles WHERE length(text) > 200"):
    if a["url"] in seen:
        continue
    pub = parse_published(a["published"])
    rows.append(dict(url=a["url"], title=a["title"] or "", published=pub.isoformat() if pub else "",
                     source=a["source"] or "", text=a["text"], origin="daily", seed_events="[]"))
    seen.add(a["url"])

df = pd.DataFrame(rows)
df.insert(0, "aid", range(len(df)))
df.to_csv(HERE / "data" / "data.csv", index=False)
print(f"{len(df)} articles: {df.origin.value_counts().to_dict()}")
