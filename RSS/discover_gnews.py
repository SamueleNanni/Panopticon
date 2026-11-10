"""Find more outlets through Google News: which sites publish protest news that our feeds do not cover?

    python RSS/discover_gnews.py          (from the Osint V3 folder; ~5 min, network + 1 CPU thread)

1. Google News RSS search (news.google.com/rss/search, Italian edition, last 30 days) for protest words, alone
   and with each region name. Every result names its outlet and domain (<source url=...>).
2. Domains not already in the feed lists, seen in 2+ results, are counted.
3. For each, discover_feeds.find_feed looks for its own RSS feed, and the pipeline's headline classifier rates it
   (same columns as candidate_feeds.csv).
Output: RSS/candidate_feeds_gnews.csv (domains, Google News hits, feed if found, rating). Nothing is added here.
"""
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlparse

import feedparser
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "RSS"))
from pipeline.config import HEADERS                                          # noqa: E402
from discover_feeds import check                                             # noqa: E402

WORDS = ["corteo", "presidio", "sciopero", "manifestazione", "sit-in", "occupazione", "picchetto", "flash mob",
         '"in piazza"', '"No Tav"', "antifascista corteo", "Palestina corteo", "studenti protesta",
         "lavoratori presidio", "sciopero generale", "comitato protesta", "No Ponte", "sfratto presidio"]
REGIONS = ["Piemonte", "Valle d'Aosta", "Lombardia", "Trentino", "Veneto", "Friuli", "Liguria", "Emilia",
           "Romagna", "Toscana", "Umbria", "Marche", "Lazio", "Abruzzo", "Molise", "Campania", "Puglia",
           "Basilicata", "Calabria", "Sicilia", "Sardegna"]
REGION_WORDS = ["corteo", "presidio", "sciopero"]


def gnews(q):
    url = f"https://news.google.com/rss/search?q={quote(q + ' when:30d')}&hl=it&gl=IT&ceid=IT:it"
    try:
        f = feedparser.parse(requests.get(url, headers=HEADERS, timeout=20).content)
    except Exception:
        return []
    out = []
    for e in f.entries:
        src = e.get("source") or {}
        if src.get("href"):
            out.append((urlparse(src["href"]).netloc.lower().removeprefix("www."), src.get("title", "")))
    return out


def known_domains():
    doms = set()
    for f in ("new_rss_sources.csv", "sources_rss_feeds.csv", "candidate_feeds.csv"):
        d = pd.read_csv(ROOT / "RSS" / f)
        for col in ("domain(s)", "domain", "rss_feed_url"):
            if col in d:
                for v in d[col].dropna().astype(str):
                    for part in v.replace(";", " ").split():
                        doms.add((urlparse(part).netloc or part).lower().removeprefix("www.").strip("/"))
    return doms


def main():
    queries = WORDS + [f"{w} {r}" for r in REGIONS for w in REGION_WORDS]
    hits, names = Counter(), {}
    for k, q in enumerate(queries):
        for dom, name in gnews(q):
            hits[dom] += 1
            names.setdefault(dom, name)
        time.sleep(1.0)                                     # gentle: one query a second
        if k % 10 == 0:
            print(f"query {k + 1}/{len(queries)}: {len(hits)} domains so far", flush=True)
    known = known_domains()
    new = [(d, n) for d, n in hits.items() if n >= 2 and d not in known and not any(d.endswith("." + k) for k in known)]
    print(f"{len(hits)} domains in results, {len(new)} new with 2+ results", flush=True)
    rows_in = [(names[d], f"https://{d}", "gnews", None) for d, _ in sorted(new, key=lambda x: -x[1])]
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(check, rows_in))
    import torch
    torch.set_num_threads(1)
    from pipeline.s2_title_analysis import load_title_model
    from pipeline.config import TITLE_THRESH
    model = load_title_model()
    for r in rows:
        r["gnews_hits"] = hits[r["domain"]] if r["domain"] in hits else hits.get("www." + r["domain"], 0)
        t = r.pop("titles", None)
        if t:
            s = model.score(t)
            r["protest"] = int((s >= TITLE_THRESH).sum())
            r["protest_share"] = round(float((s >= TITLE_THRESH).mean()), 3)
            r["protest_per_week"] = round(r["protest_share"] * (r.get("per_day") or 0) * 7, 1)
            r["example"] = t[int(s.argmax())][:120]
    df = pd.DataFrame(rows).sort_values(["status", "gnews_hits"], ascending=[True, False])
    df.to_csv(ROOT / "RSS" / "candidate_feeds_gnews.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        cols = [c for c in ["source", "domain", "gnews_hits", "status", "n_items", "newest", "per_day", "protest",
                            "protest_per_week"] if c in df]
        print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
