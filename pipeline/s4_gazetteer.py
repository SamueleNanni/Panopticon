"""Stage 4, alternative method: find Italian comuni in text with the GeoNames gazetteer (no neural model).

    from .s7_geocode import load_gazetteer
    gaz      = load_gazetteer()
    articles = add_cities_gazetteer(articles, gaz)   # same columns as s4_city_extractor.add_cities

Rules: a name must start with a capital letter; the longest name wins ("San Giuliano Milanese" before "San");
common words that are also places are skipped ("Italia", "Centro", "Monte"); a street or building word just
before means a street name, not a city ("via Roma", "stazione di Bologna"); a comune under SMALL people needs a
locative word just before it ("a Airola", "di Pisogne"); a name shared by several comuni goes to the biggest.
Foreign cities and people are not found. About 10 ms per article, against ~1.2 s for GLiNER.
"""
import re
from collections import defaultdict

from .s7_geocode import norm

STREET_BEFORE = re.compile(r"(?:via|viale|piazza|piazzale|corso|largo|lungomare|stazione|ospedale|liceo|istituto|"
                           r"teatro|stadio|porta|ponte|vicolo|strada|galleria|parco|hotel|banca|cassa|universit[aà]|"
                           r"di\s+via|ss|statale|(?:via|viale|piazza|piazzale|corso|largo)\s+(?:di|del|della|dei|de))\s*$", re.I)
NOT_PLACES = {"italia", "nazionale", "regione", "provincia", "centro", "campo", "comune", "ponte", "porto",
              "marina", "monte", "santa", "san", "valle", "lago", "piano", "mare", "paese"}
STREET_WORDS = {"via", "viale", "piazza", "piazzale", "corso", "largo", "vicolo", "strada", "lungomare", "porta",
                "ponte", "parco", "stazione", "palazzo", "teatro", "liceo", "istituto"}
LOCATIVE = re.compile(r"(?:\b(?:a|ad|in|di|da|presso|tra|fra|verso|per|su|sul|nel|nella)|^|[–—|:(])\s*$", re.I)
SMALL = 20000        # smaller comuni count only after a locative word or at the start of the text
ALIASES = {"reggio emilia": "reggio nell emilia", "reggio calabria": "reggio di calabria",
           "pesaro urbino": "pesaro", "massa carrara": "massa", "bolzano": "bolzano"}
MAX_WORDS_IN_NAME = 5

_INDEX = {}          # id(gazetteer) -> {normalised name: {comune codes}}


def place_index(gaz):
    """Names of comuni, seats and big localities (Mestre, Ostia...) -> comune codes. Built once per gazetteer."""
    if id(gaz) not in _INDEX:
        idx = defaultdict(set)
        for p in gaz.places:
            if not p["a3"] or p["a3"] not in gaz.comuni:
                continue
            if p["fcode"] in ("ADM3", "PPLC", "PPLA", "PPLA2", "PPLA3") or (p["fclass"] == "P" and p["pop"] >= 20000):
                for n in {p["name"], p["ascii"]} | set(p["name"].split("/")):
                    if len(norm(n)) >= 4:
                        idx[norm(n)].add(p["a3"])
        for alias, official in ALIASES.items():
            if official in idx:
                idx[alias] |= idx[official]
        _INDEX[id(gaz)] = idx
    return _INDEX[id(gaz)]


def find_place_spans(text, gaz):
    """Comuni mentioned in text: list of (start, end, comune code), left to right."""
    index = place_index(gaz)
    out = []
    toks = [(m.start(), m.group()) for m in re.finditer(r"[\wÀ-ÿ']+", text)]
    i = 0
    while i < len(toks):
        hit = None
        for n in range(min(MAX_WORDS_IN_NAME, len(toks) - i), 0, -1):
            words = [w for _, w in toks[i:i + n]]
            key = norm(" ".join(words))
            if (key in index and key not in NOT_PLACES and words[0][:1].isupper()
                    and words[0].lower() not in STREET_WORDS):
                hit = (n, key)
                break
        if hit:
            start = toks[i][0]
            last_pos, last_word = toks[i + hit[0] - 1]
            code = max(index[hit[1]], key=lambda c: gaz.comuni[c]["pop"])
            before = text[max(0, start - 25):start]
            if not STREET_BEFORE.search(before) and (gaz.comuni[code]["pop"] >= SMALL or LOCATIVE.search(before)):
                out.append((start, last_pos + len(last_word), code))
            i += hit[0]
        else:
            i += 1
    return out


def find_places(text, gaz):
    """Comuni mentioned in text: list of (char position, comune code)."""
    return [(s, c) for s, _, c in find_place_spans(text, gaz)]


def city_mentions(text, gaz):
    """Mentions in the same format as s4_city_extractor.clean_city_spans (type NER_LOC, score 1.0)."""
    return [dict(start=s, end=e, text=text[s:e], type="NER_LOC", canonical=gaz.comuni[c]["name"], score=1.0)
            for s, e, c in find_place_spans(text, gaz)]


def add_cities_gazetteer(df, gaz):
    """DataFrame with title and text -> same DataFrame with mentions, title_mentions, candidates added."""
    from .s4_city_extractor import candidate_cities
    mentions = [city_mentions(t, gaz) for t in df["text"]]
    title_mentions = [city_mentions(t, gaz) for t in df["title"]]
    return df.assign(mentions=mentions, title_mentions=title_mentions,
                     candidates=[candidate_cities(m) for m in mentions])
