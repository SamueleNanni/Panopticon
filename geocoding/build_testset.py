"""Builds testset.csv: place names as the pipeline sees them, with the article they come from.

    python build_testset.py

Sources (column src):
  cand   every city candidate GLiNER found in 209 real articles (data/v2_labeled_articles.jsonl, copied from V2 labeled_articles/1.jsonl)
  seed   event cities of the Claude seed records (multi-city strings split), text from date extractor/data.csv
  synth  one row per synthetic (city, region, in Italy) of protest_locations_synth_v1.jsonl; gold region known
Columns: id, src, name, title, text, synth_region, synth_in_italy
The gold answer for each row lives in gold.json (see geolab.py), not here.
"""
import glob
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V2_LABELED = HERE / "data" / "v2_labeled_articles.jsonl"   # copied from OSINT V2 labeled_articles/1.jsonl

rows = []
# 1. GLiNER candidates in real articles
for line in open(V2_LABELED, encoding="utf-8"):
    r = json.loads(line)
    for c in dict.fromkeys(r["candidates"]):
        rows.append(dict(src="cand", name=c, title=r["title"], text=r["text"], art=r["id"]))

# 2. seed event cities ("Roma, Milano e altre città", "Firmo/Sibari", "Calabria - Rosarno" -> single names)
texts = pd.read_csv(ROOT / "protest classifier" / "date extractor" / "data.csv", keep_default_na=False, dtype=str)
text_of = dict(zip(texts.url, texts.text))
seen = set()
for f in sorted(glob.glob(str(ROOT / "Claude_Input" / "*.json"))):
    for r in json.load(open(f, encoding="utf-8")):
        for name in re.split(r",|/| - | e ", r.get("city") or ""):
            name = name.strip()
            if name and "altre citt" not in name and (name, r["article_url"]) not in seen:
                seen.add((name, r["article_url"]))
                rows.append(dict(src="seed", name=name, title=r["title"], text=text_of.get(r["article_url"], ""),
                                 art=r["article_url"]))

# 3. synthetic: one row per distinct (city, region, in_italy)
seen = set()
for line in open(ROOT / "synthetic data" / "protest_locations_synth_claude" / "protest_locations_synth_v1.jsonl",
                 encoding="utf-8"):
    r = json.loads(line)
    key = (r["event_city"], r["event_region"], r["in_italy"])
    if r["event_city"] and key not in seen:
        seen.add(key)
        rows.append(dict(src="synth", name=r["event_city"], title=r["title"], text=r["text"], art=r["id"],
                         synth_region=r["event_region"] or "", synth_in_italy=bool(r["in_italy"])))

df = pd.DataFrame(rows)
df.insert(0, "id", [f"{s}_{i:04d}" for i, s in enumerate(df.src)])
df.to_csv(HERE / "testset.csv", index=False)
print(df.groupby("src").agg(rows=("name", "size"), names=("name", "nunique")))
