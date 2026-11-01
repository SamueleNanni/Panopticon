"""Geocoding lab: GeoNames index, test set + gold, scoring, results, leaderboard.

    from geolab import *
    evaluate("G1 exact comune name", lambda row: lookup_exact(row.name))

A method is a function row -> (lat, lon) or None. row has .name .title .text .src (cand / seed / synth).
Only places in Italy are mapped: foreign cities and non-places must give None.

GOLD (gold.json, by name; "rows" overrides by row id when the name is ambiguous)
  "IT:<istat>"     the comune (districts and hamlets count as their comune)
  "REGION:<name>"  a region / valley / area: right if None, or a point inside that region
  "FOREIGN" | "NONE"  right only if None
  synth rows: gold comes from the synthetic record (in_italy False -> FOREIGN; else the comune of that name
  in that region)
A point is right for IT:<istat> if it is within 15 km of that comune's GeoNames point.
"""
import csv
import json
import math
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GEONAMES = HERE / "geonames" / "IT.txt"
COMUNI_ISTAT = HERE / "geonames" / "comuni_istat.json"
GOLD_PATH = HERE / "gold.json"
RESULTS = HERE / "results.json"
NOMINATIM_CACHE = HERE / "cache" / "nominatim.json"
TOL_KM = 15

REGIONS = {"01": "Abruzzo", "02": "Basilicata", "03": "Calabria", "04": "Campania", "05": "Emilia-Romagna",
           "06": "Friuli-Venezia Giulia", "07": "Lazio", "08": "Liguria", "09": "Lombardia", "10": "Marche",
           "11": "Molise", "12": "Piemonte", "13": "Puglia", "14": "Sardegna", "15": "Sicilia", "16": "Toscana",
           "17": "Trentino-Alto Adige", "18": "Umbria", "19": "Valle d'Aosta", "20": "Veneto"}


def norm(s):
    """Lowercase, no accents, apostrophes/hyphens/dots -> space."""
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


def norm_region(s):
    return norm(s).replace(" ", "")


# ---------------------------------------------------------------- GeoNames
_COLS = "gid name ascii alt lat lon fclass fcode cc cc2 a1 a2 a3 a4 pop elev dem tz mod".split()


def _load_geonames():
    places = []
    for r in csv.reader(open(GEONAMES, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        d = dict(zip(_COLS, r))
        if d["fclass"] == "P" or (d["fclass"] == "A" and d["fcode"] in ("ADM1", "ADM2", "ADM3")):
            d["lat"], d["lon"], d["pop"] = float(d["lat"]), float(d["lon"]), int(d["pop"] or 0)
            places.append(d)
    return places


PLACES = _load_geonames()
COMUNI = {p["a3"]: p for p in PLACES if p["fcode"] == "ADM3" and p["a3"]}      # istat code -> comune record
_REGION_OF_A1 = REGIONS

# name index: normalized name or alternate name -> records
NAME_INDEX = defaultdict(list)
for p in PLACES:
    names = {p["name"], p["ascii"]} | ({a for a in p["alt"].split(",") if a} if p["fclass"] == "A" or p["pop"] > 0 else set())
    for n in names:
        NAME_INDEX[norm(n)].append(p)

_C_CODES = list(COMUNI)
_C_LAT = np.radians([COMUNI[c]["lat"] for c in _C_CODES])
_C_LON = np.radians([COMUNI[c]["lon"] for c in _C_CODES])


def haversine_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def nearest_comune(lat, lon):
    """Istat code of the comune whose point is nearest to (lat, lon)."""
    la, lo = math.radians(lat), math.radians(lon)
    d = np.sin((_C_LAT - la) / 2) ** 2 + np.cos(la) * np.cos(_C_LAT) * np.sin((_C_LON - lo) / 2) ** 2
    return _C_CODES[int(np.argmin(d))]


def comune_of(p):
    """The comune record a GeoNames place belongs to (itself for a comune)."""
    return COMUNI.get(p["a3"]) if p["a3"] else None


def describe(code):
    c = COMUNI[code]
    return f"{c['name']} ({c['a2']}, {REGIONS.get(c['a1'], '?')})"


# ---------------------------------------------------------------- Nominatim (online, cached, 1 request/s)
_NOM = json.loads(NOMINATIM_CACHE.read_text(encoding="utf-8")) if NOMINATIM_CACHE.exists() else {}
_last = [0.0]


def nominatim(query, italy_only=True, save=True):
    """Nominatim search -> [lat, lon] or None. italy_only adds countrycodes=it (V2 did not: it sent "X, Italia").
    Cached on disk; uncached calls wait 1.1 s (Nominatim usage policy)."""
    key = ("it|" if italy_only else "any|") + query
    if key not in _NOM:
        import requests
        wait = 1.1 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = requests.get("https://nominatim.openstreetmap.org/search",
                             params=dict(q=query, format="json", limit=1, **({"countrycodes": "it"} if italy_only else {})),
                             headers={"User-Agent": "osint-v3-protest-mapper (research)"}, timeout=15)
            hits = r.json() if r.ok else None
        except Exception:
            hits = None
        if hits is None:
            return None                      # network error: not cached, retried next time
        _NOM[key] = [float(hits[0]["lat"]), float(hits[0]["lon"])] if hits else None
        if save:
            save_nominatim()
    return _NOM[key]


def save_nominatim():
    NOMINATIM_CACHE.parent.mkdir(exist_ok=True)
    NOMINATIM_CACHE.write_text(json.dumps(_NOM, ensure_ascii=False, indent=0), encoding="utf-8")


# ---------------------------------------------------------------- test set + gold
TESTSET = pd.read_csv(HERE / "testset.csv", keep_default_na=False, dtype=str)
GOLD = json.loads(GOLD_PATH.read_text(encoding="utf-8")) if GOLD_PATH.exists() else {"names": {}, "rows": {}}


def _synth_gold(r):
    if r.synth_in_italy == "False":
        return "FOREIGN"
    recs = NAME_INDEX.get(norm(r["name"]), [])
    # the comune whose own name matches; other records only when there is none (alternate names can
    # point inside another comune, e.g. a "Teramo" record in Milano)
    own = [p for p in recs if p["fcode"] == "ADM3" and norm(p["name"]) == norm(r["name"])]
    hits = [comune_of(p) for p in (own or recs) if comune_of(p) and p["fcode"] != "ADM2"]
    if r.synth_region:
        hits = [c for c in hits if norm_region(REGIONS.get(c["a1"], "")) == norm_region(r.synth_region)] or hits
    if not hits:
        return None
    return "IT:" + max(hits, key=lambda c: c["pop"])["a3"]


def gold_of(r):
    if r["id"] in GOLD["rows"]:
        return GOLD["rows"][r["id"]]
    if r.src == "synth" and r["name"] not in GOLD["names"]:
        return _synth_gold(r)
    return GOLD["names"].get(r["name"])


TESTSET["gold"] = [gold_of(r) for _, r in TESTSET.iterrows()]
ROWS = [r for r in TESTSET.itertuples(index=False) if r.gold]


def summary():
    df = TESTSET[TESTSET.gold.notna()]
    kind = df.gold.str.split(":").str[0]
    print(pd.crosstab(df.src, kind, margins=True))
    if TESTSET.gold.isna().any():
        print("rows without gold:", TESTSET.gold.isna().sum())


# ---------------------------------------------------------------- scoring
def is_right(gold, pred):
    if gold.startswith("IT:"):
        return pred is not None and haversine_km(pred, (COMUNI[gold[3:]]["lat"], COMUNI[gold[3:]]["lon"])) <= TOL_KM
    if gold.startswith("REGION:"):
        return pred is None or norm_region(REGIONS.get(COMUNI[nearest_comune(*pred)]["a1"], "")) == norm_region(gold[7:])
    return pred is None


def score(rows, preds):
    right = np.array([is_right(r.gold, p) for r, p in zip(rows, preds)])
    it = np.array([r.gold.startswith("IT:") for r in rows])
    has = np.array([p is not None for p in preds])
    out = dict(acc=right.mean(), n=len(rows),
               wrong_point=(has & ~right).mean(),            # a pin on the wrong place: the harmful error
               missed=(it & ~has).mean())                    # an Italian place left unmapped
    for s in ("cand", "seed", "synth"):
        m = np.array([r.src == s for r in rows])
        out["acc_" + s] = right[m].mean() if m.any() else float("nan")
    return out, right


def _boot(right, n=1000):
    rng = np.random.default_rng(0)
    return np.percentile([right[rng.integers(0, len(right), len(right))].mean() for _ in range(n)], [2.5, 97.5])


def evaluate(name, fn, ideas="", note=""):
    """Run fn on every test row, print and save the scores."""
    fn(ROWS[0])
    _CTX_CACHE.clear()                                # time real context extraction, not cache hits
    t0 = time.perf_counter()
    preds = [fn(r) for r in ROWS]
    ms = (time.perf_counter() - t0) / len(ROWS) * 1000
    sc, right = score(ROWS, preds)
    lo, hi = _boot(right)
    print(f"{name}\n  ACC {sc['acc']:.3f} [{lo:.3f}-{hi:.3f}]  cand {sc['acc_cand']:.3f}  seed {sc['acc_seed']:.3f}  "
          f"synth {sc['acc_synth']:.3f} | wrong pin {sc['wrong_point']:.3f}  missed {sc['missed']:.3f} | {ms:.2f} ms/name")
    res = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    res[name] = dict(name=name, ideas=ideas, note=note, ci=[round(lo, 3), round(hi, 3)], ms=round(ms, 3),
                     **{k: round(float(v), 4) for k, v in sc.items()})
    RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return preds


def errors(fn, src=None, n=30):
    """Rows the method gets wrong: name, gold, prediction (as nearest comune)."""
    k = 0
    for r in ROWS:
        if src and r.src != src:
            continue
        p = fn(r)
        if is_right(r.gold, p):
            continue
        g = describe(r.gold[3:]) if r.gold.startswith("IT:") else r.gold
        q = describe(nearest_comune(*p)) if p else "-"
        print(f"{r.src:<5} {r.name[:28]:<28} gold {g[:40]:<40} pred {q[:40]:<40} | {r.title[:50]}")
        k += 1
        if k >= n:
            break


def leaderboard():
    res = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    if not res:
        print("no results"); return
    df = pd.DataFrame(res.values()).sort_values("acc", ascending=False)
    cols = ["name", "acc", "ci", "acc_cand", "acc_seed", "acc_synth", "wrong_point", "missed", "ms"]
    with pd.option_context("display.width", 220, "display.max_colwidth", 50):
        print(df[cols].to_string(index=False))
    return df


def forget(*names):
    res = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    for n in names:
        res.pop(n, None)
    RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- shared helpers for the methods
SEATS = ("PPLC", "PPLA", "PPLA2", "PPLA3")       # capital / regional / provincial / comune seat
_REGION_BY_NORM = {norm(v): k for k, v in REGIONS.items()} | {"emilia romagna": "05", "friuli": "06",
                  "trentino": "17", "alto adige": "17", "valle d aosta": "19", "sudtirol": "17"}

# comune names (and seat names, e.g. "Reggio Emilia") -> comune records, for spotting mentions in text
_COMUNE_NAMES = defaultdict(set)
for _p in PLACES:
    if _p["fcode"] in ("ADM3",) + SEATS and _p["a3"] in COMUNI:
        for _n in {_p["name"], _p["ascii"]} | set(_p["name"].split("/")):
            if len(norm(_n)) >= 4:
                _COMUNE_NAMES[norm(_n)].add(_p["a3"])
_MAX_NGRAM = 5
_CTX_CACHE = {}


def point(p):
    return (p["lat"], p["lon"])


def mentioned_comuni(text, min_pop=5000):
    """Istat codes of comuni (population >= min_pop) whose name appears in text."""
    toks = norm(text).split()
    found = set()
    for n in range(1, _MAX_NGRAM + 1):
        for i in range(len(toks) - n + 1):
            for code in _COMUNE_NAMES.get(" ".join(toks[i:i + n]), ()):
                if COMUNI[code]["pop"] >= min_pop:
                    found.add(code)
    return found


def context(row):
    """What the article says about where it is: provinces and regions mentioned (title + text)."""
    key = (row.title, row.text[:3000])
    if key not in _CTX_CACHE:
        txt = row.title + " " + row.text[:3000]
        codes = mentioned_comuni(txt)
        provs = {COMUNI[c]["a2"] for c in codes}
        provs |= {COMUNI[c]["a2"] for m in re.finditer(r"provincia di ([A-Z][\w']+(?: [A-Z][\w']+)?)", txt)
                  for c in _COMUNE_NAMES.get(norm(m[1]), ())}
        nt = " " + norm(txt) + " "
        regions = {code for name, code in _REGION_BY_NORM.items() if f" {name} " in nt}
        regions |= {COMUNI[c]["a1"] for c in codes if COMUNI[c]["pop"] >= 50000}
        _CTX_CACHE[key] = dict(comuni=codes, provinces=provs, regions=regions)
    return _CTX_CACHE[key]


def candidates(name):
    """GeoNames places (no provinces/regions) whose name or alternate name is `name`."""
    return [p for p in NAME_INDEX.get(norm(name), []) if p["fcode"] not in ("ADM1", "ADM2")]


def is_region(name):
    return any(p["fcode"] == "ADM1" for p in NAME_INDEX.get(norm(name), [])) or norm(name) in _REGION_BY_NORM


def rank(p):
    """Place kind priority: comune > seat > district (PPLX) > town (pop >= 1000) > hamlet."""
    if p["fcode"] == "ADM3":
        return 5
    if p["fcode"] in SEATS:
        return 4
    if p["fcode"] == "PPLX":
        return 3
    return 2 if p["pop"] >= 1000 else 1


# ---------------------------------------------------------------- best offline method (G6), shared by later cells
FOREIGN_CUES = re.compile(
    r"\b(francia|francese|parigi|spagna|spagnol|germania|tedesc|berlino|grecia|grec[oi]|belgio|olanda|paesi bassi|"
    r"regno unito|inghilterra|londra|stati uniti|usa|americ|cile|argentin|brasil|messico|tunisia|turchia|polonia|"
    r"svizzera|albania|portogallo|austria|serbia|ucraina|russia|mosca|cina|india|mauritius|marocco|egitto)\w*", re.I)
_PREFIX = sorted(_COMUNE_NAMES)


def g6(r):
    """G5 + foreign guard: in an article about another country, a comune under 50,000 people needs its
    province or region mentioned too (Saint-Denis in a Paris story is not Saint-Denis, Aosta)."""
    if is_region(r.name):
        return None
    ctx = context(r)
    cs = candidates(r.name)
    if cs:
        cs = [p for p in cs if rank(p) >= 4 or p["pop"] >= 20000 or p["a2"] in ctx["provinces"]]
    else:
        n = norm(r.name) + " "
        cs = [COMUNI[c] for k in _PREFIX if k.startswith(n) for c in _COMUNE_NAMES[k]
              if COMUNI[c]["a2"] in ctx["provinces"]]
    if cs and FOREIGN_CUES.search(r.title + " " + r.text[:3000]):
        cs = [p for p in cs if p["pop"] >= 50000 or p["a2"] in ctx["provinces"] or p["a1"] in ctx["regions"]]
    key = lambda p: (rank(p), p["a2"] in ctx["provinces"] or p["a1"] in ctx["regions"], p["pop"])
    return point(max(cs, key=key)) if cs else None
