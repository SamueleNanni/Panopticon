"""Stage 7: coordinates for each event, from its city and (when found) its address.

    gaz = load_gazetteer()                          # GeoNames Italy, ~2 s
    articles = add_coordinates(articles, gaz)       # adds city, event_address, lat, lon, precision, comune, province, region

City   offline, GeoNames (geocoding/geonames/IT.txt): comune > seat > district > hamlet; a district or hamlet
       only if big or its province is mentioned in the article; regions give no point; in an article about
       another country a small comune needs its province/region mentioned. (Chosen in geocoding/: 0.980
       accuracy, 0.7% wrong pins, <1 ms per name.)
Address  regex candidates (street type + Capitalised name, public buildings), scored: location cue before
       it, title, clock time / event word nearby, repeats. None when the best score is weak.
Pin    the address geocoded online with Nominatim ("address, city"), kept only if Nominatim puts it in the
       same comune; otherwise the city point. precision = "address" | "city" | None (no point).
       online=False skips Nominatim (city pins only). Nominatim answers are cached on disk; uncached
       lookups wait 1.1 s (Nominatim usage policy: max 1 request per second).
City input: city_col if present (the event city from stage 5); otherwise the first of s4's `candidates` that is a real
       Italian place. An address in the text is used only if the city's name is within 400 chars of it.
"""
import csv
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict

from .config import ROOT

GEONAMES = ROOT / "geocoding" / "geonames" / "IT.txt"
NOMINATIM_CACHE = ROOT / "geocoding" / "cache" / "nominatim_pipeline.json"
USER_AGENT = "osint-v3-protest-mapper (research)"

REGIONS = {"01": "Abruzzo", "02": "Basilicata", "03": "Calabria", "04": "Campania", "05": "Emilia-Romagna",
           "06": "Friuli-Venezia Giulia", "07": "Lazio", "08": "Liguria", "09": "Lombardia", "10": "Marche",
           "11": "Molise", "12": "Piemonte", "13": "Puglia", "14": "Sardegna", "15": "Sicilia", "16": "Toscana",
           "17": "Trentino-Alto Adige", "18": "Umbria", "19": "Valle d'Aosta", "20": "Veneto"}
SEATS = ("PPLC", "PPLA", "PPLA2", "PPLA3")
FOREIGN_CUES = re.compile(
    r"\b(francia|francese|parigi|spagna|spagnol|germania|tedesc|berlino|grecia|grec[oi]|belgio|olanda|paesi bassi|"
    r"regno unito|inghilterra|londra|stati uniti|usa|americ|cile|argentin|brasil|messico|tunisia|turchia|polonia|"
    r"svizzera|albania|portogallo|austria|serbia|ucraina|russia|mosca|cina|india|mauritius|marocco|egitto)\w*", re.I)


def norm(s):
    """Lowercase, no accents, punctuation -> space."""
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


# ================================================================ gazetteer + city lookup
class Gazetteer:
    """GeoNames Italy: name index, comuni, and a finder for comuni mentioned in a text."""

    def __init__(self, path=GEONAMES):
        cols = "gid name ascii alt lat lon fclass fcode cc cc2 a1 a2 a3 a4 pop elev dem tz mod".split()
        self.places = []
        for r in csv.reader(open(path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
            d = dict(zip(cols, r))
            if d["fclass"] == "P" or (d["fclass"] == "A" and d["fcode"] in ("ADM1", "ADM2", "ADM3")):
                d["lat"], d["lon"], d["pop"] = float(d["lat"]), float(d["lon"]), int(d["pop"] or 0)
                self.places.append(d)
        self.comuni = {p["a3"]: p for p in self.places if p["fcode"] == "ADM3" and p["a3"]}
        self.index = defaultdict(list)
        for p in self.places:
            names = {p["name"], p["ascii"]}
            if p["fclass"] == "A" or p["pop"] > 0:
                names |= {a for a in p["alt"].split(",") if a}
            for n in names:
                self.index[norm(n)].append(p)
        self.comune_names = defaultdict(set)          # for spotting comuni in text
        for p in self.places:
            if p["fcode"] in ("ADM3",) + SEATS and p["a3"] in self.comuni:
                for n in {p["name"], p["ascii"]} | set(p["name"].split("/")):
                    if len(norm(n)) >= 4:
                        self.comune_names[norm(n)].add(p["a3"])
        self.prefix = sorted(self.comune_names)
        self.region_names = {norm(v): k for k, v in REGIONS.items()} | {
            "emilia romagna": "05", "friuli": "06", "trentino": "17", "alto adige": "17", "valle d aosta": "19"}

    def context(self, text):
        """Provinces and regions an article mentions (comuni >= 5,000 people, 'provincia di X', region names)."""
        toks = norm(text).split()
        codes = set()
        for n in range(1, 6):
            for i in range(len(toks) - n + 1):
                for c in self.comune_names.get(" ".join(toks[i:i + n]), ()):
                    if self.comuni[c]["pop"] >= 5000:
                        codes.add(c)
        provs = {self.comuni[c]["a2"] for c in codes}
        provs |= {self.comuni[c]["a2"] for m in re.finditer(r"provincia di ([A-Z][\w']+(?: [A-Z][\w']+)?)", text)
                  for c in self.comune_names.get(norm(m[1]), ())}
        nt = " " + " ".join(toks) + " "
        regions = {code for name, code in self.region_names.items() if f" {name} " in nt}
        regions |= {self.comuni[c]["a1"] for c in codes if self.comuni[c]["pop"] >= 50000}
        return provs, regions

    def is_region(self, name):
        return any(p["fcode"] == "ADM1" for p in self.index.get(norm(name), [])) or norm(name) in self.region_names

    def find_city(self, name, text=""):
        """Place name (+ article title and first ~3000 chars of text, for context) -> GeoNames record, or None."""
        if not name or self.is_region(name):
            return None
        provs, regions = self.context(text)

        def rank(p):
            return 5 if p["fcode"] == "ADM3" else 4 if p["fcode"] in SEATS else 3 if p["fcode"] == "PPLX" \
                else 2 if p["pop"] >= 1000 else 1

        cs = [p for p in self.index.get(norm(name), []) if p["fcode"] not in ("ADM1", "ADM2")]
        if cs:      # districts / hamlets need size or their province in the article
            cs = [p for p in cs if rank(p) >= 4 or p["pop"] >= 20000 or p["a2"] in provs]
        else:       # "Albano" -> "Albano Laziale", only in a province the article mentions
            n = norm(name) + " "
            cs = [self.comuni[c] for k in self.prefix if k.startswith(n) for c in self.comune_names[k]
                  if self.comuni[c]["a2"] in provs]
        if cs and FOREIGN_CUES.search(text):   # Saint-Denis in a Paris story is not in Aosta
            cs = [p for p in cs if p["pop"] >= 50000 or p["a2"] in provs or p["a1"] in regions]
        if not cs:
            return None
        return max(cs, key=lambda p: (rank(p), p["a2"] in provs or p["a1"] in regions, p["pop"]))

    def comune_of(self, p):
        return self.comuni.get(p["a3"]) if p and p["a3"] else None


def load_gazetteer(path=GEONAMES):
    return Gazetteer(path)


# ================================================================ address extraction
STREET_TYPES = (r"via|viale|v\.le|piazza|p\.za|piazzale|piazzetta|corso|c\.so|largo|lungomare|lungotevere|lungarno|"
                r"lungolago|lungo\s?po|vicolo|strada(?: statale| provinciale)?|statale|contrada|località|loc\.|"
                r"borgo|porta|ponte|rotonda|galleria|parco|giardini|calata|banchina|molo|riva|campo|salita|scalinata")
_CAP = r"(?-i:(?:[A-ZÀ-Ý][\wà-ÿ'’-]*|[IVXLC]+\b|\d{1,2}\b|S\.))"
_ART = r"(?:di|del|della|dei|degli|delle|dello|d['’]|de|da|al|alla|e)"
NAME = rf"(?:{_ART}[ ]*)?{_CAP}(?:(?:[ ]+{_ART})*[ ]*{_CAP}){{0,5}}"
RE_STREET = re.compile(rf"\b(?P<type>(?i:{STREET_TYPES}))\s+(?P<name>{NAME})(?:,?\s*(?P<num>\d{{1,4}}[a-zA-Z]?)\b)?")
VENUES = (r"Prefettura|Questura|Municipio|Palazzo\s+(?:di\s+Città|Chigi|Madama|Marino|Vecchio|Reale|della\s+Regione|"
          rf"{_CAP}(?:\s+{_CAP})?)|Tribunale|Ministero\s+(?:del|della|dell['’]|degli|delle)\s*[\wà-ÿ]+|"
          r"Montecitorio|Campidoglio|Cittadella\s+Regionale|Consiglio\s+regionale|sede\s+della\s+Regione|"
          r"Consolato(?:\s+(?:generale\s+)?(?:degli|del|della|di)\s+[\wà-ÿ ]{3,25}?)?(?=[,.;\s])|"
          r"Ambasciata(?:\s+(?:degli|del|della|di)\s+[\wà-ÿ]+)?|Stazione\s+(?:Centrale|Termini|Marittima|di\s+[A-Z][\w]+|"
          rf"{_CAP})|stazione\s+ferroviaria|Università|Rettorato|ospedale\s+{_CAP}(?:\s+{_CAP})?|"
          r"casello(?:\s+(?:autostradale|di)\s*[\w ]{0,20}?)?(?=[,.;])|svincolo\s+[\w ]{3,30}?(?=[,.;])|"
          r"porto\s+di\s+[A-Z]\w+|aeroporto\s+(?:di\s+)?[A-Z][\w ]+?(?=[,.;\s])|Comune\s+di\s+[A-Z]\w+|sede\s+del\s+Comune")
RE_VENUE = re.compile(rf"\b(?P<venue>{VENUES})", re.I)
CUES = re.compile(r"(in|a|da|davanti\s+(?:a|al|alla|all['’]|ai)|sotto\s+(?:il|la|al|alla)|presso|di\s+fronte\s+a(?:l|lla)?|"
                  r"concentramento|ritrovo|appuntamento|partenza|raduno|presidio|sit-?in|corteo|fiaccolata|"
                  r"manifestazione|flash.?mob|si\s+(?:terrà|svolgerà|ritroveranno|riuniranno)|alle\s+(?:ore\s+)?\d)\W*$",
                  re.I)
BAD_NAMES = re.compile(r"^(?:via\s+(?:libera|social|web|email|mail|whatsapp|telegram|facebook|instagram|crucis)|"
                       r"porta\s+a\s+porta|corso\s+(?:di|d['’]|del|della|delle)\s|campo\s+(?:largo|profughi)|"
                       r"ponte\s+(?:sullo|tra)|largo\s+(?:anticipo|consenso)|parco\s+(?:auto|mezzi))", re.I)
HOUR = re.compile(r"\b(?:ore|alle|dalle)\s*\d{1,2}(?:[.:]\d\d)?|\b\d{1,2}[.:]\d\d\b", re.I)
EVENT = re.compile(r"cort[eo]|manifestazion|presidi|sit-?in|flash.?mob|concentramento|ritrovo|appuntamento|"
                   r"partenza|raduno|fiaccolat|mobilitazion|protest|sciopero", re.I)
WEIGHTS = dict(title=1, cue=3, hour=1, event=1, freq=1, street=0.5, pos=0.5)   # chosen on DEV (geocoding/)
MIN_SCORE = 4


NEAR_CITY = 400          # chars: an address in the text must have the city's name this close


def address_candidates(title, text, city=None):
    """(text, score) for every distinct street / square / building mention, best first.
    city: keep only mentions in the title or with the city's name within NEAR_CITY chars (multi-city
    articles: "Piazza Maggiore" next to "Bologna" is not an address in Roma)."""
    found = []
    cn = norm(city.split("/")[0]) if city else None
    for field, s in (("title", title or ""), ("text", text or "")):
        taken = []
        for m in RE_STREET.finditer(s):
            t = m.group(0).strip(" ,.'’")
            if not BAD_NAMES.match(t):
                found.append((t, "street", field, s, m.start(), m.end()))
                taken.append((m.start(), m.end()))
        for m in RE_VENUE.finditer(s):
            if all(m.end() <= a or m.start() >= b for a, b in taken):
                found.append((m.group(0).strip(" ,.'’"), "venue", field, s, m.start(), m.end()))
    if cn:
        found = [f for f in found if f[2] == "title" or
                 f" {cn} " in " " + norm(f[3][max(0, f[4] - NEAR_CITY):f[5] + NEAR_CITY]) + " "]
    counts = Counter(norm(f[0]) for f in found)
    best = {}
    w = WEIGHTS
    for t, kind, field, s, a, b in found:
        win = s[max(0, a - 120):b + 120]
        sc = (w["title"] * (field == "title") + w["cue"] * bool(CUES.search(s[max(0, a - 45):a]))
              + w["hour"] * bool(HOUR.search(win)) + w["event"] * bool(EVENT.search(win))
              + w["freq"] * (counts[norm(t)] - 1) + w["street"] * (kind == "street") - w["pos"] * min(a / 1000, 5))
        if norm(t) not in best or sc > best[norm(t)][1]:
            best[norm(t)] = (t, sc)
    return sorted(best.values(), key=lambda x: -x[1])


def extract_address(title, text, city=None, min_score=MIN_SCORE):
    """Best address mention, or None when the best score is below min_score."""
    c = address_candidates(title, text, city)
    return c[0][0] if c and c[0][1] >= min_score else None


# ================================================================ Nominatim (address level)
class Nominatim:
    """Cached Nominatim search with address details. At most 1 request per second."""

    def __init__(self, path=NOMINATIM_CACHE):
        self.path = path
        self.cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self._last = 0.0

    def search(self, query):
        if query not in self.cache:
            import requests
            wait = 1.1 - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = requests.get("https://nominatim.openstreetmap.org/search",
                                 params=dict(q=query, format="json", limit=1, countrycodes="it", addressdetails=1),
                                 headers={"User-Agent": USER_AGENT}, timeout=15)
                hits = r.json() if r.ok else None
            except Exception:
                hits = None
            if hits is None:
                return None                              # network error: not cached, retried next time
            a = hits[0].get("address", {}) if hits else {}
            self.cache[query] = dict(lat=float(hits[0]["lat"]), lon=float(hits[0]["lon"]),
                                     comune=a.get("city") or a.get("town") or a.get("village")
                                     or a.get("municipality") or "") if hits else None
        return self.cache[query]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=0), encoding="utf-8")


def geocode_address(address, comune_name, nom):
    """(lat, lon) of 'address, comune' if Nominatim places it inside that comune, else None."""
    if not address or not comune_name:
        return None
    hit = nom.search(f"{re.split(r'\s*[\(\[]', address)[0]}, {comune_name}")
    if not hit:
        return None
    a, b = norm(hit["comune"]), norm(comune_name.split("/")[0])
    return (hit["lat"], hit["lon"]) if a and (a == b or a.startswith(b) or b.startswith(a)) else None


# ================================================================ stage
def _city_names(row, city_col):
    """The event city (S5) if given; otherwise s4's candidates in order."""
    v = row.get(city_col) if city_col else None
    if isinstance(v, str) and v.strip():
        return [v.strip()]
    cands = row.get("candidates")
    return list(cands) if isinstance(cands, (list, tuple)) else []


def add_coordinates(df, gaz, city_col="event_city", online=True, nominatim=None):
    """Articles -> same DataFrame with event_address, lat, lon, precision, comune, province, region added."""
    nom = nominatim or (Nominatim() if online else None)
    out = []
    for _, row in df.iterrows():
        title, text = row.get("title") or "", row.get("text") or ""
        # first name that is a real Italian place (junk like "Le Nostre Città" or foreign cities are skipped)
        name, place = None, None
        for n in _city_names(row, city_col):
            place = gaz.find_city(n, title + " " + text[:3000])
            if place:
                name = n
                break
        com = gaz.comune_of(place)
        if not place:
            addr = None
        elif "address_choice" in row.index:      # address model ran before (ADDRESS_METHOD "bertino" / "classifier")
            addr = row["address_choice"] if isinstance(row["address_choice"], str) else None
        else:
            addr = extract_address(title, text, city=com["name"] if com else None)
        pin, precision = None, None
        if place:
            pin, precision = (place["lat"], place["lon"]), "city"
            if addr and nom is not None and com:
                ap = geocode_address(addr, com["name"], nom)
                if ap:
                    pin, precision = ap, "address"
        out.append(dict(city=name, event_address=addr, lat=pin[0] if pin else None, lon=pin[1] if pin else None,
                        precision=precision, comune=com["name"] if com else None,
                        province=com["a2"] if com else None, region=REGIONS.get(com["a1"]) if com else None))
    if nom is not None:
        nom.save()
    import pandas as pd
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)
