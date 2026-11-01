"""Address lab: extract the event address (street, square, building) from an article, geocode it, score it.

    from addrlab import *
    evaluate("A1 first street", a1)          # a method: row -> address string or None

DATA   seed articles (Claude_Input) with text (date extractor/data.csv) and gold address + city.
       196 of 286 have a gold address; the rest should give None.
SPLIT  DEV 35% (look at errors, tune rules) / TEST 65% (score), grouped by event (date + city).
SCORES (on TEST)
  match      the predicted string matches the gold address (normalized: one contains the other,
             or word overlap >= 0.5). None counts as right when there is no gold address.
  geo@1km    the FINAL pin (verified address point, else the city point) is within 1 km of the gold
             address point. Only rows whose gold address geocodes inside its comune. Needs Nominatim.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results_addresses.json"
PLACE_CACHE = HERE / "cache" / "nominatim_places.json"

import geolab as G   # noqa: E402  (GeoNames index, norm, haversine, g6)


# ---------------------------------------------------------------- data
def _load():
    import glob
    recs = {}
    for f in sorted(glob.glob(str(ROOT / "Claude_Input" / "*.json"))):
        for r in json.load(open(f, encoding="utf-8")):
            recs.setdefault(r["article_url"], r)
    d = pd.read_csv(ROOT / "protest classifier" / "date extractor" / "data.csv", keep_default_na=False, dtype=str)
    d["gold_address"] = [recs[u].get("address") or "" for u in d.url]
    d["city"] = [(recs[u].get("city") or "") for u in d.url]
    return d


DATA = _load()
_groups = (DATA.gold_date + "|" + DATA.city.str.lower()).where(DATA.gold_date != "", DATA.url)
_dev, _test = next(GroupShuffleSplit(1, test_size=0.65, random_state=0).split(DATA, groups=_groups))
DATA["split"] = "test"
DATA.loc[DATA.index[_dev], "split"] = "dev"
ROWS = list(DATA.itertuples(index=False))
DEV = [r for r in ROWS if r.split == "dev"]
TEST = [r for r in ROWS if r.split == "test"]


def summary():
    for n, rows in (("DEV", DEV), ("TEST", TEST)):
        print(f"{n:<5}{len(rows):>4} articles | gold address {sum(bool(r.gold_address) for r in rows)}")


# ---------------------------------------------------------------- candidate extraction (shared)
STREET_TYPES = (r"via|viale|v\.le|piazza|p\.za|piazzale|piazzetta|corso|c\.so|largo|lungomare|lungotevere|lungarno|"
                r"lungolago|lungo\s?po|vicolo|strada(?: statale| provinciale)?|statale|contrada|località|loc\.|"
                r"borgo|porta|ponte|rotonda|galleria|parco|giardini|calata|banchina|molo|riva|campo|salita|scalinata")
# Capitalised word (no dots: "Vittorio. Alla" is two sentences), roman numeral, number ("XX Settembre"), "S."
_CAP = r"(?-i:(?:[A-ZÀ-Ý][\wà-ÿ'’-]*|[IVXLC]+\b|\d{1,2}\b|S\.))"
_ART = r"(?:di|del|della|dei|degli|delle|dello|d['’]|de|da|al|alla|e)"
_LINK = rf"(?:[ ]+{_ART})*"
# optional leading article ("Piazza del Carmine"), then Capitalised words joined by spaces / articles, same line
NAME = rf"(?:{_ART}[ ]*)?{_CAP}(?:{_LINK}[ ]*{_CAP}){{0,5}}"
# street type in any case ("Piazza", "piazza"); the name must be Capitalised (case-sensitive)
RE_STREET = re.compile(rf"\b(?P<type>(?i:{STREET_TYPES}))\s+(?P<name>{NAME})(?:,?\s*(?P<num>\d{{1,4}}[a-zA-Z]?)\b)?")
VENUES = (r"Prefettura|Questura|Municipio|Palazzo\s+(?:di\s+Città|Chigi|Madama|Marino|Vecchio|Reale|della\s+Regione|"
          rf"{_CAP}(?:\s+{_CAP})?)|Tribunale|Ministero\s+(?:del|della|dell['’]|degli|delle)\s*[\wà-ÿ]+|"
          r"Montecitorio|Campidoglio|Cittadella\s+Regionale|Consiglio\s+regionale|sede\s+della\s+Regione|"
          r"Consolato(?:\s+(?:generale\s+)?(?:degli|del|della|di)\s+[\wà-ÿ ]{3,25}?)?(?=[,.;\s])|"
          r"Ambasciata(?:\s+(?:degli|del|della|di)\s+[\wà-ÿ]+)?|Stazione\s+(?:Centrale|Termini|Marittima|di\s+[A-Z][\w]+|"
          rf"{_CAP})|stazione\s+ferroviaria|Università|Rettorato|ospedale\s+{_CAP}(?:\s+{_CAP})?|"
          r"casello(?:\s+(?:autostradale|di)\s*[\w ]{0,20}?)?(?=[,.;])|svincolo\s+[\w ]{3,30}?(?=[,.;])|"
          r"porto\s+di\s+[A-Z]\w+|aeroporto\s+(?:di\s+)?[A-Z][\w ]+?(?=[,.;\s])|Comune\s+di\s+[A-Z]\w+|sede\s+del\s+Comune")
# fixed words in any case ("Cittadella regionale"); Capitalised name parts stay case-sensitive (_CAP)
RE_VENUE = re.compile(rf"\b(?P<venue>{VENUES})", re.I)
# words around a mention that say "this is where the event is"
CUES = re.compile(r"(in|a|da|davanti\s+(?:a|al|alla|all['’]|ai)|sotto\s+(?:il|la|al|alla)|presso|di\s+fronte\s+a(?:l|lla)?|"
                  r"concentramento|ritrovo|appuntamento|partenza|raduno|presidio|sit-?in|corteo|fiaccolata|"
                  r"manifestazione|flash.?mob|si\s+(?:terrà|svolgerà|ritroveranno|riuniranno)|alle\s+(?:ore\s+)?\d)\W*$",
                  re.I)
ENDING = re.compile(r"^\W*(?:alle|dalle|ore|\d{1,2}[.:]\d\d|per|contro|con|organizzat|promoss)", re.I)
BAD_NAMES = re.compile(r"^(?:via\s+(?:libera|social|web|email|mail|whatsapp|telegram|facebook|instagram|crucis)|"
                       r"porta\s+a\s+porta|corso\s+(?:di|d['’]|del|della|delle)\s|campo\s+(?:largo|profughi)|"
                       r"ponte\s+(?:sullo|tra)|largo\s+(?:anticipo|consenso)|parco\s+(?:auto|mezzi))", re.I)


def address_candidates(row, fields=("title", "text")):
    """Every street / square / building mention: list of dict(text, kind, field, start, end)."""
    out = []
    for field in fields:
        s = getattr(row, field) or ""
        taken = []
        for m in RE_STREET.finditer(s):
            t = m.group(0).strip(" ,.'’")
            if BAD_NAMES.match(t):
                continue
            out.append(dict(text=t, kind="street", field=field, start=m.start(), end=m.end()))
            taken.append((m.start(), m.end()))
        for m in RE_VENUE.finditer(s):
            if any(not (m.end() <= a or m.start() >= b) for a, b in taken):
                continue
            out.append(dict(text=m.group(0).strip(" ,.'’"), kind="venue", field=field, start=m.start(), end=m.end()))
    out.sort(key=lambda c: (c["field"] != "title", c["start"]))
    return out


def cue_before(row, c, width=45):
    s = getattr(row, c["field"])
    return bool(CUES.search(s[max(0, c["start"] - width):c["start"]]))


# ---------------------------------------------------------------- string match
_STOP = {"di", "del", "della", "dei", "degli", "delle", "dello", "d", "de", "da", "a", "al", "alla", "e", "il", "la",
         "lo", "le", "i", "gli", "in", "ex", "sede"}


def _words(s):
    return {w for w in G.norm(s).split() if w not in _STOP}


def string_match(gold, pred):
    if not gold:
        return pred is None
    if pred is None:
        return False
    g, p = G.norm(gold), G.norm(pred)
    if p in g or g in p:
        return True
    gw, pw = _words(gold), _words(pred)
    return bool(gw and pw) and len(gw & pw) / len(pw) >= 0.5 and len(gw & pw) >= 1 and len(pw) >= 1 \
        and len(gw & pw) / max(1, min(len(gw), len(pw))) >= 0.5


# ---------------------------------------------------------------- Nominatim with address details (cached, 1 req/s)
_PC = json.loads(PLACE_CACHE.read_text(encoding="utf-8")) if PLACE_CACHE.exists() else {}
_last = [0.0]


def nominatim_place(query):
    """'Piazza Capranica, Roma' -> dict(lat, lon, comune) or None. comune = municipality Nominatim reports."""
    if query not in _PC:
        import requests
        wait = 1.1 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = requests.get("https://nominatim.openstreetmap.org/search",
                             params=dict(q=query, format="json", limit=1, countrycodes="it", addressdetails=1),
                             headers={"User-Agent": "osint-v3-protest-mapper (research)"}, timeout=15)
            hits = r.json() if r.ok else None
        except Exception:
            hits = None
        if hits is None:
            return None
        if hits:
            a = hits[0].get("address", {})
            com = a.get("city") or a.get("town") or a.get("village") or a.get("municipality") or ""
            _PC[query] = dict(lat=float(hits[0]["lat"]), lon=float(hits[0]["lon"]), comune=com)
        else:
            _PC[query] = None
        PLACE_CACHE.parent.mkdir(exist_ok=True)
        PLACE_CACHE.write_text(json.dumps(_PC, ensure_ascii=False, indent=0), encoding="utf-8")
    return _PC[query]


def first_city(city):
    return re.split(r",|/| - | e ", city or "")[0].strip()


def city_row(r):
    """A geolab-style row for the article's (first) gold city, to place the city point with G6."""
    from collections import namedtuple
    R = namedtuple("R", "name title text src")
    return R(first_city(r.city), r.title, r.text, "seed")


def same_comune(hit, city):
    """Does the Nominatim hit fall in the named comune? (Nominatim's municipality vs GeoNames names.)"""
    if not hit or not city:
        return False
    a, b = G.norm(hit["comune"]), G.norm(city)
    return bool(a) and (a == b or a.startswith(b) or b.startswith(a) or
                        any(G.norm(c["name"]) == a for c in G.COMUNI.values() if G.norm(c["name"]).startswith(b)))


def geocode_address(addr, city):
    """Verified address point or None: the hit must lie in that comune."""
    if not addr or not city:
        return None
    clean = re.split(r"\s*[\(\[]", addr)[0]
    hit = nominatim_place(f"{clean}, {city}")
    return (hit["lat"], hit["lon"]) if same_comune(hit, city) else None


def gold_point(r):
    """Gold address point: the first part of the gold address, geocoded and verified."""
    if not r.gold_address:
        return None
    first = re.split(r"\s*(?:,|\(| - |;| e | a | da )\s*", r.gold_address)[0]
    return geocode_address(first, first_city(r.city)) or geocode_address(r.gold_address, first_city(r.city))


# ---------------------------------------------------------------- evaluate
def evaluate(name, fn, ideas="", on="test", geo=True, note=""):
    rows = TEST if on == "test" else DEV
    fn(rows[0])
    t0 = time.perf_counter()
    preds = [fn(r) for r in rows]
    ms = (time.perf_counter() - t0) / len(rows) * 1000
    m = np.array([string_match(r.gold_address, p) for r, p in zip(rows, preds)])
    has_gold = np.array([bool(r.gold_address) for r in rows])
    res = dict(name=name, ideas=ideas, note=note, on=on, ms=round(ms, 3), match=round(float(m.mean()), 4),
               match_gold=round(float(m[has_gold].mean()), 4),
               abstain_ok=round(float(m[~has_gold].mean()), 4))
    line = (f"{name}  [{on.upper()}]\n  match {m.mean():.3f}  (gold rows {m[has_gold].mean():.3f}, "
            f"no-gold rows {m[~has_gold].mean():.3f})  | {ms:.2f} ms/article")
    if geo:
        ok, addr_lvl, wrong_addr, n = 0, 0, 0, 0
        for r, p in zip(rows, preds):
            gp = gold_point(r)
            if gp is None:
                continue
            n += 1
            ap = geocode_address(p, first_city(r.city))
            final = ap or G.g6(city_row(r))
            addr_lvl += ap is not None
            hit = final is not None and G.haversine_km(final, gp) <= 1.0
            ok += hit
            wrong_addr += ap is not None and not hit
        res.update(geo_1km=round(ok / n, 4), address_level=round(addr_lvl / n, 4),
                   wrong_address_pin=round(wrong_addr / n, 4), n_geo=n)
        line += f"\n  geo@1km {ok / n:.3f}  address-level pins {addr_lvl / n:.3f}  wrong address pins {wrong_addr / n:.3f}  (n={n})"
    print(line)
    if on == "test":
        allres = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
        allres[name] = res
        RESULTS.write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")
    return preds


def errors(fn, on="dev", n=25):
    rows = DEV if on == "dev" else TEST
    k = 0
    for r in rows:
        p = fn(r)
        if string_match(r.gold_address, p):
            continue
        print(f"gold {r.gold_address[:45] or '-':<45} pred {str(p)[:40]:<40} | {r.title[:45]}")
        k += 1
        if k >= n:
            break


def leaderboard():
    allres = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    if not allres:
        print("no results"); return
    df = pd.DataFrame(allres.values()).sort_values("geo_1km" if any("geo_1km" in v for v in allres.values())
                                                   else "match", ascending=False)
    cols = [c for c in ["name", "geo_1km", "address_level", "wrong_address_pin", "match", "match_gold",
                        "abstain_ok", "ms"] if c in df]
    with pd.option_context("display.width", 200):
        print(df[cols].to_string(index=False))
    return df


# ---------------------------------------------------------------- shared scorer (A4/A5)
from collections import Counter  # noqa: E402

HOUR = re.compile(r"\b(?:ore|alle|dalle)\s*\d{1,2}(?:[.:]\d\d)?|\b\d{1,2}[.:]\d\d\b", re.I)
EVENT = re.compile(r"cort[eo]|manifestazion|presidi|sit-?in|flash.?mob|concentramento|ritrovo|appuntamento|"
                   r"partenza|raduno|fiaccolat|mobilitazion|protest|sciopero", re.I)
# weights and threshold chosen on DEV (string match), see evaluate_addresses.ipynb
W_DEV = dict(title=1, cue=3, hour=1, event=1, freq=1, street=0.5, pos=0.5)
THR_DEV = 4


def ranked(r, w=W_DEV):
    """Address candidates with a score, best first (one entry per distinct address)."""
    c = address_candidates(r)
    n = Counter(G.norm(x["text"]) for x in c)
    best = {}
    for x in c:
        s = getattr(r, x["field"])
        win = s[max(0, x["start"] - 120):x["end"] + 120]
        sc = (w["title"] * (x["field"] == "title") + w["cue"] * cue_before(r, x) + w["hour"] * bool(HOUR.search(win))
              + w["event"] * bool(EVENT.search(win)) + w["freq"] * (n[G.norm(x["text"])] - 1)
              + w["street"] * (x["kind"] == "street") - w["pos"] * min(x["start"] / 1000, 5))
        k = G.norm(x["text"])
        if k not in best or sc > best[k][1]:
            best[k] = (x["text"], sc)
    return sorted(best.values(), key=lambda t: -t[1])
