"""GLiNER playground: shared data, a cached GLiNER runner, and scoring for towns and addresses.

    from glab import *
    spans = load_spans("it_base")                       # cached GLiNER output (run run_gliner.py first)
    city_scores(spans, CONFIGS["it_base"], thr=0.3)     # town metrics on DEV or TEST
    address_scores(fn)                                  # address metrics; fn(article) -> address or None

DATA   286 seed articles (Claude_Input, texts in protest classifier/date extractor/data.csv) with a gold town
       and a gold meeting address (196 have one). Texts cut to 600 words, like the pipeline.
SPLIT  the address lab's split (geocoding/addrlab.py): DEV 35% to choose settings, TEST 65% to report,
       grouped by event so one protest never sits on both sides.
GLiNER every configuration runs once over all articles with threshold 0.1; the spans are cached in cache/,
       so thresholds and post-processing can be swept without running the model again.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "geocoding"))
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)

import addrlab                                                         # noqa: E402  (data, split, string match)
from pipeline.s7_geocode import load_gazetteer, extract_address, address_candidates  # noqa: E402
from pipeline.s4_city_extractor import clean_city_spans                # noqa: E402
from pipeline.s4_gazetteer import find_place_spans                     # noqa: E402

GAZ = load_gazetteer()
MAX_WORDS = 600
MIN_THR = 0.1                    # spans kept in the cache; every threshold above this can be tested offline


def _cut(text, n=MAX_WORDS):
    w = (text or "").split()
    return " ".join(w[:n])


ARTICLES = [dict(url=r.url, title=r.title or "", text=_cut(r.text), city=r.city or "", address=r.gold_address or "",
                 split=r.split) for r in addrlab.ROWS]
DEV = [a for a in ARTICLES if a["split"] == "dev"]
TEST = [a for a in ARTICLES if a["split"] == "test"]

# ------------------------------------------------------------------ configurations
# city / person / address: which labels count as what when scoring
IT_CITY, EN_CITY = ["città"], ["city"]
CONFIGS = {
    "it_base":      dict(model="gliner_multi", chunk=900, labels=["città", "persona"],
                         city=["città"], person=["persona"], address=[],
                         note="the pipeline today"),
    "it_chunk400":  dict(model="gliner_multi", chunk=400, labels=["città", "persona"],
                         city=["città"], person=["persona"], address=[], note="shorter pieces"),
    "it_chunk1500": dict(model="gliner_multi", chunk=1500, labels=["città", "persona"],
                         city=["città"], person=["persona"], address=[], note="longer pieces (may be cut at 384 tokens)"),
    "it_rich":      dict(model="gliner_multi", chunk=900,
                         labels=["città", "persona", "indirizzo", "piazza", "edificio", "organizzazione"],
                         city=["città"], person=["persona"], address=["indirizzo", "piazza", "edificio"],
                         note="more Italian labels, addresses too"),
    "en_rich":      dict(model="gliner_multi", chunk=900,
                         labels=["city", "person", "street address", "square", "building", "organization"],
                         city=["city"], person=["person"], address=["street address", "square", "building"],
                         note="same labels in English"),
    "it_event":     dict(model="gliner_multi", chunk=900,
                         labels=["luogo della manifestazione", "città", "persona", "luogo di ritrovo"],
                         city=["luogo della manifestazione", "città"], person=["persona"], address=["luogo di ritrovo"],
                         event_city=["luogo della manifestazione"], note="asks for the protest's place directly"),
    "g2_rich":      dict(model="gliner2", chunk=900,
                         labels=["city", "person", "street address", "square", "building", "organization"],
                         city=["city"], person=["person"], address=["street address", "square", "building"],
                         note="GLiNER2 (DeBERTa base), English labels"),
    "g2_desc":      dict(model="gliner2", chunk=900,
                         labels={"protest town": "Italian town or city where the protest, strike or demonstration "
                                                 "takes place",
                                 "other town": "any other town or city that is mentioned",
                                 "meeting point": "street, square or building where the protesters gather or march",
                                 "person": "name of a person"},
                         city=["protest town", "other town"], person=["person"], address=["meeting point"],
                         event_city=["protest town"], note="GLiNER2 with label descriptions"),
}

_MODELS = {}


def _model(kind):
    if kind not in _MODELS:
        if kind == "gliner_multi":
            from gliner import GLiNER
            _MODELS[kind] = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
        else:
            from gliner2 import GLiNER2
            _MODELS[kind] = GLiNER2.from_pretrained("fastino/gliner2-base-v1")
    return _MODELS[kind]


def _chunks(text, size):
    """Pieces of about `size` characters, cut after a sentence when possible (as pipeline/s4)."""
    pos, n = 0, len(text)
    while pos < n:
        end = min(n, pos + size)
        if end < n:
            cut = max(text.rfind(". ", pos, end), text.rfind("\n", pos, end))
            end = cut + 1 if cut > pos + size // 2 else end
        yield pos, text[pos:end]
        pos = end


def _predict(cfg, piece):
    m = _model(cfg["model"])
    if cfg["model"] == "gliner_multi":
        return [dict(start=e["start"], end=e["end"], text=e["text"], label=e["label"], score=float(e["score"]))
                for e in m.predict_entities(piece, list(cfg["labels"]), threshold=MIN_THR)]
    r = m.extract_entities(piece, cfg["labels"], threshold=MIN_THR, include_confidence=True, include_spans=True)
    out = []
    for label, items in r.get("entities", {}).items():
        for e in items:
            out.append(dict(start=e["start"], end=e["end"], text=e["text"], label=label, score=float(e["confidence"])))
    return out


def run_config(name, articles=ARTICLES, log=print):
    """Run one configuration on every article (title + text) and cache the spans. Returns the cache dict."""
    path = CACHE / f"{name}.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cfg = CONFIGS[name]
    t0, n = time.time(), 0
    for a in articles:
        if a["url"] in done:
            continue
        t = time.perf_counter()
        out = {"title": _predict(cfg, a["title"]) if a["title"] else [], "text": []}
        for off, piece in _chunks(a["text"], cfg["chunk"]):
            for e in _predict(cfg, piece):
                e["start"] += off; e["end"] += off
                out["text"].append(e)
        out["ms"] = (time.perf_counter() - t) * 1000
        done[a["url"]] = out
        n += 1
        if n % 25 == 0:
            path.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            log(f"{name}: {len(done)}/{len(articles)} ({(time.time() - t0) / n:.1f} s/article)")
    path.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    return done


def load_spans(name):
    return json.loads((CACHE / f"{name}.json").read_text(encoding="utf-8"))


def ms_per_article(spans):
    return float(np.mean([v["ms"] for v in spans.values()]))


# ------------------------------------------------------------------ towns
def comune(name, ctx=""):
    c = GAZ.comune_of(GAZ.find_city(name, ctx)) if name else None
    return c["a3"] if c else None


_GOLD_CITY = {}


def gold_city(a):
    if a["url"] not in _GOLD_CITY:
        codes = {comune(n.strip(), a["title"] + " " + a["text"][:3000]) for n in re.split(r"[/,;]", a["city"]) if n.strip()}
        _GOLD_CITY[a["url"]] = {c for c in codes if c}
    return _GOLD_CITY[a["url"]]


def town_mentions(a, spans, cfg, thr, field, labels=None):
    """GLiNER spans of the town labels above thr, cleaned like pipeline/s4 (person overlap, street before,
    lowercase), resolved to comuni. -> list of (comune code or None, text, score, position)."""
    labels = labels or cfg["city"]
    raw = [dict(e, label="città" if e["label"] in labels else "persona")
           for e in spans[a["url"]][field] if e["score"] >= thr and (e["label"] in labels or e["label"] in cfg["person"])]
    s = a[field]
    ctx = a["title"] + " " + a["text"][:3000]
    out = []
    for m in clean_city_spans(s, raw):
        if m["type"] == "NER_LOC":
            out.append((comune(m["canonical"], ctx), m["text"], m["score"], m["start"]))
    return out


def town_pick_rules(a, spans, cfg, thr):
    """Candidate list and the town each simple rule would choose."""
    body = town_mentions(a, spans, cfg, thr, "text")
    title = town_mentions(a, spans, cfg, thr, "title")
    body_ok = [m for m in body if m[0]]
    title_ok = [m for m in title if m[0]]
    cands = list(dict.fromkeys([m[0] for m in title_ok + body_ok]))
    first = body_ok[0][0] if body_ok else None
    picks = dict(first_body=first,
                 title_then_first=title_ok[0][0] if title_ok else first,
                 top_score=max(title_ok + body_ok, key=lambda m: m[2])[0] if title_ok + body_ok else None)
    if cfg.get("event_city"):
        ev = [m for m in town_mentions(a, spans, cfg, thr, "title", cfg["event_city"]) +
              town_mentions(a, spans, cfg, thr, "text", cfg["event_city"]) if m[0]]
        picks["asked_directly"] = max(ev, key=lambda m: m[2])[0] if ev else first
    junk = sum(1 for m in title + body if not m[0])
    return cands, picks, junk, len(title + body)


def gazetteer_picks(a):
    body = [c for _, _, c in find_place_spans(a["text"], GAZ)]
    title = [c for _, _, c in find_place_spans(a["title"], GAZ)]
    cands = list(dict.fromkeys(title + body))
    return cands, dict(first_body=body[0] if body else None, title_then_first=(title or body or [None])[0])


def city_scores(spans, cfg, thr, rows=None):
    """Town metrics on rows (default DEV) with a gold town.
    recall = gold among the candidates; first_body / title_then_first / top_score / asked_directly = share right;
    junk = share of town spans that are not an Italian place; cands = candidates per article."""
    rows = [a for a in (rows or DEV) if gold_city(a)]
    rec, junk, tot, ncand, right = 0, 0, 0, 0, {}
    for a in rows:
        g = gold_city(a)
        cands, picks, j, n = town_pick_rules(a, spans, cfg, thr)
        rec += bool(g & set(cands)); junk += j; tot += n; ncand += len(cands)
        for k, v in picks.items():
            right[k] = right.get(k, 0) + (v in g)
    out = dict(recall=rec / len(rows), **{k: v / len(rows) for k, v in right.items()},
               junk=junk / max(1, tot), cands=ncand / len(rows), n=len(rows))
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}


def gazetteer_scores(rows=None):
    rows = [a for a in (rows or DEV) if gold_city(a)]
    rec, right = 0, {}
    for a in rows:
        g = gold_city(a)
        cands, picks = gazetteer_picks(a)
        rec += bool(g & set(cands))
        for k, v in picks.items():
            right[k] = right.get(k, 0) + (v in g)
    return dict(recall=round(rec / len(rows), 3), **{k: round(v / len(rows), 3) for k, v in right.items()}, n=len(rows))


# ------------------------------------------------------------------ addresses
def address_spans(a, spans, cfg, thr):
    """GLiNER address-label spans above thr, title first then by position: list of (text, score, field, start)."""
    out = []
    for field in ("title", "text"):
        for e in spans[a["url"]][field]:
            if e["label"] in cfg["address"] and e["score"] >= thr:
                out.append((e["text"].strip(" ,.;:'’\""), e["score"], field, e["start"]))
    return out


def address_scores(fn, rows=None):
    """fn(article) -> address string or None.  acc = right answer (an address matching the gold one, or None when
    the article has no gold address; the address lab's rule); found = share of gold addresses matched;
    false = share of articles without a gold address that still got one."""
    rows = rows or TEST
    t = time.perf_counter()
    preds = [fn(a) for a in rows]
    ms = (time.perf_counter() - t) * 1000 / len(rows)
    ok = [addrlab.string_match(a["address"], p) for a, p in zip(rows, preds)]
    with_gold = [o for a, o in zip(rows, ok) if a["address"]]
    without = [p is not None for a, p in zip(rows, preds) if not a["address"]]
    return dict(acc=round(float(np.mean(ok)), 3), found=round(float(np.mean(with_gold)), 3),
                false=round(float(np.mean(without)), 3), n=len(rows), ms_extra=round(ms, 2))


def regex_address(a):
    """The pipeline's method (s7): scored street / square / building patterns, abstains when weak."""
    return extract_address(a["title"], a["text"], city=a["city"].split("/")[0] or None)
