"""S5 event city: benchmark of the rules, the mention classifier and the E1 ensemble.

    python "event city/evaluate_event_city.py"          (from the Osint V3 folder, ~10 s, CPU only)

Data
  multi-event_extraction/data/data.csv + gold.txt   articles with gold event comuni (training + 5-fold CV)
  event city/gold_fresh.txt + data/osint.db         34 fresh daily-run articles (held-out check)
Scores: accuracy (picked comune is a gold comune; for multi-event articles any gold comune counts), share within
25 km of a gold comune, mean km error (no pick = 500 km), paired bootstrap of the gain over a reference rule.
"""
import math
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.s4_gazetteer import find_place_spans                                   # noqa: E402
from pipeline.s5_event_city import mentions, _gold_codes, CityModel                  # noqa: E402
from pipeline.s7_geocode import load_gazetteer                                       # noqa: E402

GAZ = load_gazetteer()
SEED = 0


# ------------------------------------------------------------------ data
def gold_articles():
    texts = pd.read_csv(ROOT / "multi-event_extraction" / "data" / "data.csv").fillna("").set_index("aid")
    out = []
    for line in open(ROOT / "multi-event_extraction" / "data" / "gold.txt", encoding="utf-8"):
        if not line[:1].isdigit():
            continue
        aid, cls, ev = line.rstrip("\n").split("|")
        gold = set().union(*[_gold_codes(e.split("@")[0], GAZ) for e in ev.split(";") if e]) if ev else set()
        if gold:
            out.append(dict(title=texts.title[int(aid)], text=texts.text[int(aid)], gold=gold, single=cls == "1"))
    return out


def fresh_articles():
    conn = sqlite3.connect(f"file:{ROOT / 'data' / 'osint.db'}?mode=ro", uri=True)
    out = []
    for line in open(Path(__file__).parent / "gold_fresh.txt", encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        url, gold, _ = (x.strip() for x in line.split(" | ", 2))
        row = conn.execute("SELECT title, text FROM articles WHERE url = ?", (url,)).fetchone()
        if row:
            out.append(dict(title=row[0], text=row[1] or "", gold=_gold_codes(gold, GAZ), single="/" not in gold))
    return out


# ------------------------------------------------------------------ methods: (model, article, mentions) -> code
def first_body(m, a, ms):
    return ms[0]["code"] if ms else None


def title_else_first(m, a, ms):
    tc = [c for _, _, c in find_place_spans(a["title"], GAZ)]
    return tc[0] if tc else first_body(m, a, ms)


def most_mentioned(m, a, ms):
    if not ms:
        return None
    c, order = Counter(x["code"] for x in ms), [x["code"] for x in ms]
    return max(c, key=lambda k: (c[k], -order.index(k)))


def most_populous(m, a, ms):
    return max({x["code"] for x in ms}, key=lambda k: GAZ.comuni[k]["pop"]) if ms else None


def classifier(m, a, ms):
    return m.best_code(ms) if ms else None


def e1(m, a, ms):
    return m.pick(a["title"], a["text"], GAZ)[0]


METHODS = {"first body comune (old rule)": first_body, "title comune, else first": title_else_first,
           "most mentioned": most_mentioned, "most populous": most_populous,
           "classifier (window + features)": classifier, "E1: title comune, else classifier": e1}


def fit(articles):
    from scipy.sparse import hstack, csr_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    W, F, y = [], [], []
    for a in articles:
        for x in a["ms"]:
            W.append(x["window"]); F.append(x["f"]); y.append(int(x["code"] in a["gold"]))
    F = np.array(F)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(W)
    mu, sd = F.mean(0), F.std(0) + 1e-9
    lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=SEED).fit(
        hstack([vec.transform(W), csr_matrix((F - mu) / sd)]).tocsr(), y)
    return CityModel(vec, mu, sd, lr)


# ------------------------------------------------------------------ scoring
def km(a, b):
    pa, pb = GAZ.comuni[a], GAZ.comuni[b]
    la1, lo1, la2, lo2 = map(math.radians, (pa["lat"], pa["lon"], pb["lat"], pb["lon"]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def report(title, picks, articles, ref="first body comune (old rule)"):
    print(f"\n{title}  (n={len(articles)})")
    rng = np.random.default_rng(SEED)
    B = rng.integers(0, len(articles), (2000, len(articles)))
    base = np.array([p in a["gold"] for p, a in zip(picks[ref], articles)])
    for name, ps in picks.items():
        ok = np.array([p in a["gold"] for p, a in zip(ps, articles)])
        err = np.array([min(km(p, g) for g in a["gold"]) if p else 500.0 for p, a in zip(ps, articles)])
        d = ok[B].mean(1) - base[B].mean(1)
        gain = "" if name == ref else f"   vs old rule {d.mean():+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
        print(f"  {name:36s} acc {ok.mean():.3f}  <=25 km {np.mean(err <= 25):.3f}  mean km {err.mean():6.1f}{gain}")


def main():
    gold = gold_articles()
    for a in gold:
        a["ms"] = mentions(a["title"], a["text"], GAZ)
    hard = [i for i, a in enumerate(gold) if len({x["code"] for x in a["ms"]}) >= 2]
    fold = np.random.default_rng(SEED).integers(0, 5, len(gold))
    picks = {n: [None] * len(gold) for n in METHODS}
    for k in range(5):
        model = fit([a for a, f in zip(gold, fold) if f != k])
        for i in np.where(fold == k)[0]:
            for n, fn in METHODS.items():
                picks[n][i] = fn(model, gold[i], gold[i]["ms"])
    sub = lambda idx: ({n: [p[i] for i in idx] for n, p in picks.items()}, [gold[i] for i in idx])
    print(f"gold articles with an event comune: {len(gold)}, with 2+ comuni in the body: {len(hard)}")
    report("5-fold CV, articles with 2+ comuni in the body", *sub(hard))
    report("5-fold CV, single-event articles with 2+ comuni", *sub([i for i in hard if gold[i]["single"]]))

    fresh = fresh_articles()
    model = fit(gold)
    for a in fresh:
        a["ms"] = mentions(a["title"], a["text"], GAZ)
    report("fresh daily-run articles (gold_fresh.txt), model trained on all gold articles",
           {n: [fn(model, a, a["ms"]) for a in fresh] for n, fn in METHODS.items()}, fresh)


if __name__ == "__main__":
    main()
