"""Address lab: candidate addresses for each article, and how often the true one is among them.

    from alab import *
    arts = load_real()                       # labeled_locations/real_articles.jsonl
    cands = candidates(a)                    # regex + GLiNER candidates of one article, with offsets
    ceiling()                                # share of gold addresses found among the candidates

A candidate is a street, square or building mention: dict(field, start, end, text, src) where src is
'regex' (the pipeline's patterns, pipeline/s7_geocode.py), 'gliner' (GLiNER multi, labels indirizzo / piazza /
edificio, confidence >= GLINER_THR) or 'both' when the two overlap.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "geocoding"))
LABELS = HERE / "labeled_locations"
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)

from pipeline.s7_geocode import RE_STREET, RE_VENUE, BAD_NAMES  # noqa: E402

GLINER_LABELS = ["città", "persona", "indirizzo", "piazza", "edificio", "organizzazione"]
GLINER_ADDR = {"indirizzo", "piazza", "edificio"}
GLINER_THR = 0.3
GLINER_CACHE = CACHE / "gliner_spans.json"


def load_real():
    return [json.loads(l) for l in open(LABELS / "real_articles.jsonl", encoding="utf-8")]


def string_match(gold, pred):
    """The address lab's rule (geocoding/addrlab.py): one contains the other, or enough shared words."""
    import addrlab
    return addrlab.string_match(gold, pred)


# ------------------------------------------------------------------ regex candidates
def regex_candidates(a):
    out = []
    for field in ("title", "text"):
        s = a[field] or ""
        taken = []
        for m in RE_STREET.finditer(s):
            t = m.group(0).strip(" ,.'’")
            if BAD_NAMES.match(t):
                continue
            st = m.start() + m.group(0).find(t)
            out.append(dict(field=field, start=st, end=st + len(t), text=t, kind="street"))
            taken.append((m.start(), m.end()))
        for m in RE_VENUE.finditer(s):
            if any(not (m.end() <= x or m.start() >= y) for x, y in taken):
                continue
            t = m.group(0).strip(" ,.'’")
            out.append(dict(field=field, start=m.start(), end=m.start() + len(t), text=t, kind="venue"))
    return out


# ------------------------------------------------------------------ GLiNER candidates (cached)
def run_gliner(arts, threads=3, log=print):
    """GLiNER multi over title + text of every article (900-char pieces, as the pipeline). Cached, resumable."""
    os.environ.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), TOKENIZERS_PARALLELISM="false")
    import torch
    torch.set_num_threads(threads)
    from gliner import GLiNER
    from pipeline.s4_city_extractor import _chunks
    done = json.loads(GLINER_CACHE.read_text(encoding="utf-8")) if GLINER_CACHE.exists() else {}
    model = None
    for i, a in enumerate(arts):
        if a["id"] in done:
            continue
        model = model or GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
        out = {}
        for field in ("title", "text"):
            spans = []
            for off, piece in (_chunks(a[field]) if field == "text" else [(0, a[field])]):
                if piece:
                    for e in model.predict_entities(piece, GLINER_LABELS, threshold=0.1):
                        spans.append(dict(start=off + e["start"], end=off + e["end"], text=e["text"], label=e["label"],
                                          score=round(float(e["score"]), 3)))
            out[field] = spans
        done[a["id"]] = out
        if len(done) % 25 == 0:
            GLINER_CACHE.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            log(f"GLiNER {len(done)}/{len(arts)}")
    GLINER_CACHE.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    return done


_G = {}


def gliner_spans(a):
    if not _G:
        _G.update(json.loads(GLINER_CACHE.read_text(encoding="utf-8")))
    return _G.get(a["id"], {"title": [], "text": []})


def gliner_candidates(a, thr=GLINER_THR):
    return [dict(field=f, start=e["start"], end=e["end"], text=e["text"].strip(" ,.;:'’\""), kind=e["label"],
                 score=e["score"])
            for f in ("title", "text") for e in gliner_spans(a)[f] if e["label"] in GLINER_ADDR and e["score"] >= thr]


def candidates(a, thr=GLINER_THR, use_gliner=True):
    """Regex and GLiNER candidates merged: overlapping spans in the same field become one (src='both', regex text)."""
    out = [dict(c, src="regex", gliner=None) for c in regex_candidates(a)]
    if use_gliner:
        for g in gliner_candidates(a, thr):
            hit = next((c for c in out if c["field"] == g["field"] and c["start"] < g["end"] and g["start"] < c["end"]), None)
            if hit:
                hit["src"] = "both"; hit["gliner"] = max(hit["gliner"] or 0, g["score"])
            else:
                out.append(dict(g, src="gliner", gliner=g["score"]))
    out.sort(key=lambda c: (c["field"] != "title", c["start"]))
    return out


# ------------------------------------------------------------------ ceiling
def gold_list(a):
    """Gold address variants: the agent wrote e.g. 'Piazzale Ostiense - Parco Schuster'; each part counts."""
    g = a.get("gold_address")
    if not g:
        return []
    import re
    parts = [g] + [p.strip(" ()") for p in re.split(r"\s[-–]\s|\(|\)|;|/", g) if len(p.strip(" ()")) > 3]
    return list(dict.fromkeys(parts))


def found(a, cands):
    return any(string_match(g, c["text"]) for g in gold_list(a) for c in cands)


def ceiling(arts=None, thr=GLINER_THR):
    """Among articles with a gold address: share whose address is among regex / GLiNER / either candidates."""
    arts = [a for a in (arts or load_real()) if gold_list(a)]
    r = g = u = 0
    for a in arts:
        rc = [c for c in candidates(a, thr) if c["src"] in ("regex", "both")]
        gc = [c for c in candidates(a, thr) if c["src"] in ("gliner", "both")]
        r += found(a, rc); g += found(a, gc); u += found(a, rc + gc)
    n = len(arts)
    return dict(regex=round(r / n, 3), gliner=round(g / n, 3), either=round(u / n, 3), n=n)
