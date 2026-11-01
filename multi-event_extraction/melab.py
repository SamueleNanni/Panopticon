"""Multi-event lab: data, gold, DEV/TEST split, scoring, and the shared candidate generator.

    from melab import *
    evaluate("B0 one event per article", b0)            # fn(row) -> list of (comune_code or "-", "YYYY-MM-DD" or None)
    leaderboard()

Gold (gold.txt, labelled by Claude from each article's protest sentences): per article a class
(0 none, 1 single, M multi, C calendar / round-up) and its events as Comune@date ("-" = no comune, e.g. a
national strike; "?" = unknown). An event = one protest action in one comune on one day.

Scores
  routing   classes none / single / multi (C counts as multi): macro-F1, and F1 of "multi" alone
  events    on classes 0 / 1 / M (calendars excluded: their gold lists are not complete). Predicted and gold
            events are matched one to one; a match needs the same comune and the same date ("?" matches
            anything). P / R / F1 over events, plus F1 on events that have a comune (the ones that get a pin).
  count     share of articles where the number of predicted events is exactly right.
"""
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from pipeline.s6_date_time import date_mentions, extract_date, parse_published      # noqa: E402
from pipeline.s7_geocode import load_gazetteer, norm                                # noqa: E402

RESULTS = HERE / "results" / "results.json"
GAZ = load_gazetteer()

# ------------------------------------------------------------------ places in text
# comuni + seats + big localities (Mestre, Ostia...) -> comune code (a3)
_PLACE = defaultdict(set)
for _p in GAZ.places:
    if not _p["a3"] or _p["a3"] not in GAZ.comuni:
        continue
    if _p["fcode"] in ("ADM3", "PPLC", "PPLA", "PPLA2", "PPLA3") or (_p["fclass"] == "P" and _p["pop"] >= 20000):
        for _n in {_p["name"], _p["ascii"]} | set(_p["name"].split("/")):
            if len(norm(_n)) >= 4:
                _PLACE[norm(_n)].add(_p["a3"])
for _alias, _official in {"reggio emilia": "reggio nell emilia", "reggio calabria": "reggio di calabria",
                          "pesaro urbino": "pesaro", "massa carrara": "massa", "bolzano": "bolzano"}.items():
    if _official in _PLACE:
        _PLACE[_alias] |= _PLACE[_official]
_MAXN = 5
STREET_BEFORE = re.compile(r"(?:via|viale|piazza|piazzale|corso|largo|lungomare|stazione|ospedale|liceo|istituto|"
                           r"teatro|stadio|porta|ponte|vicolo|strada|galleria|parco|hotel|banca|cassa|universit[aà]|"
                           r"di\s+via|ss|statale|(?:via|viale|piazza|piazzale|corso|largo)\s+(?:di|del|della|dei|de))\s*$", re.I)
NOT_PLACES = {"italia", "nazionale", "regione", "provincia", "centro", "campo", "comune", "ponte", "porto",
              "marina", "monte", "santa", "san", "valle", "lago", "piano", "mare", "paese"}
STREET_WORDS = {"via", "viale", "piazza", "piazzale", "corso", "largo", "vicolo", "strada", "lungomare", "porta",
                "ponte", "parco", "stazione", "palazzo", "teatro", "liceo", "istituto"}
LOCATIVE = re.compile(r"(?:\b(?:a|ad|in|di|da|presso|tra|fra|verso|per|su|sul|nel|nella)|^|[–—|:(])\s*$", re.I)
PREV_CAP = False
SMALL = 20000        # smaller comuni count only after a locative word ("a Airola", "di Pisogne") or at the start


def comune_name(code):
    return GAZ.comuni[code]["name"] if code in GAZ.comuni else code


def find_places(text):
    """Comuni mentioned in text: list of (char position, code). Needs a capital letter, skips street names
    ('via Roma', 'Piazza Mercato'); a comune under SMALL people needs a locative word before it ('a Pisogne');
    an ambiguous name goes to its biggest comune."""
    out = []
    toks = [(m.start(), m.group()) for m in re.finditer(r"[\wÀ-ÿ']+", text)]
    i = 0
    while i < len(toks):
        hit = None
        for n in range(min(_MAXN, len(toks) - i), 0, -1):
            words = [w for _, w in toks[i:i + n]]
            key = norm(" ".join(words))
            if (key in _PLACE and key not in NOT_PLACES and words[0][:1].isupper()
                    and words[0].lower() not in STREET_WORDS):
                hit = (n, key)
                break
        if hit:
            pos = toks[i][0]
            before = text[max(0, pos - 25):pos]
            code = max(_PLACE[hit[1]], key=lambda c: GAZ.comuni[c]["pop"])
            # "Massimiliano Bevilacqua", "Fonte Nuova"-like: a capitalised word right before (not a sentence
            # start) means a person or a longer name, not the comune
            # (tested: it removed more right places, "Presidio Palermo", than wrong ones, so it is off; PREV_CAP)
            prev_cap = PREV_CAP and i > 0 and toks[i - 1][1][:1].isupper() and toks[i - 1][1].lower() not in ("a", "ad", "in", "di") \
                and not re.search(r"[.!?:;|–—\-\"«“(]\s*$", text[toks[i - 1][0] + len(toks[i - 1][1]):pos]) \
                and not (toks[i - 1][1].isupper() and words[0].isupper())
            if (not STREET_BEFORE.search(before) and not prev_cap
                    and (GAZ.comuni[code]["pop"] >= SMALL or LOCATIVE.search(before))):
                out.append((pos, code))
            i += hit[0]
        else:
            i += 1
    return out


def gold_code(name):
    """Gold place name -> set of acceptable comune codes ('-' and '?' kept as is)."""
    if name in ("-", "?"):
        return {name}
    codes = set()
    for alt in name.split("/"):
        p = GAZ.find_city(alt.strip())
        c = GAZ.comune_of(p) if p else None
        if c:
            codes.add(c["a3"])
    if not codes:
        raise ValueError(f"gold place not found: {name}")
    return codes


# ------------------------------------------------------------------ data
def _load():
    df = pd.read_csv(HERE / "data" / "data.csv").fillna("")
    gold = {}
    for line in open(HERE / "data" / "gold.txt", encoding="utf-8"):
        if not line[:1].isdigit():
            continue
        aid, cls, evs = line.rstrip("\n").split("|")
        events = []
        for e in filter(None, evs.split(";")):
            place, d = e.split("@")
            events.append((frozenset(gold_code(place)), d))
        gold[int(aid)] = dict(cls=cls, events=events)
    rows = []
    for r in df.itertuples():
        pub = parse_published(r.published) if r.published and "X" not in r.published else None
        rows.append(Row(aid=r.aid, title=r.title, text=r.text, pub=pub, origin=r.origin, **gold[r.aid]))
    return rows


class Row:
    def __init__(self, **kw):
        self.__dict__.update(kw)
        self._cache = {}

    @property
    def route(self):            # none / single / multi
        return {"0": "none", "1": "single", "M": "multi", "C": "multi"}[self.cls]


ROWS = _load()
# DEV / TEST: fixed split, stratified by class (every 5th article of each class -> 2 of 5 to TEST)
_by = defaultdict(list)
for _r in ROWS:
    _by[_r.cls].append(_r)
DEV, TEST = [], []
for _c, _rs in _by.items():
    for _i, _r in enumerate(sorted(_rs, key=lambda r: r.aid)):
        (TEST if _i % 5 in (1, 3) else DEV).append(_r)


def summary():
    for name, rs in (("DEV", DEV), ("TEST", TEST)):
        c = Counter(r.cls for r in rs)
        ev = sum(len(r.events) for r in rs if r.cls in "01M")
        print(f"{name}: {len(rs)} articles  none {c['0']}  single {c['1']}  multi {c['M']}  calendar {c['C']}"
              f"  | {ev} gold events in scored articles")


# ------------------------------------------------------------------ scoring
def _match(gold, pred):
    """One-to-one matching; returns number of matched pairs. gold: [(codes, date)], pred: [(code, date)]."""
    used = [False] * len(pred)
    tp = 0
    # exact gold first, wildcards last, so a wildcard does not steal a precise match
    for codes, d in sorted(gold, key=lambda g: ("?" in g[0]) + (g[1] == "?")):
        for j, (pc, pd_) in enumerate(pred):
            if used[j]:
                continue
            if ("?" in codes or pc in codes) and (d == "?" or d == pd_):
                used[j] = True
                tp += 1
                break
    return tp


def score(rows, preds):
    """preds: list of event lists, aligned with rows."""
    ev = [(r, p) for r, p in zip(rows, preds) if r.cls in "01M"]
    tp = sum(_match(r.events, p) for r, p in ev)
    n_pred = sum(len(p) for _, p in ev)
    n_gold = sum(len(r.events) for r, _ in ev)
    P = tp / n_pred if n_pred else 0
    R = tp / n_gold if n_gold else 0
    # pinnable events only (gold / pred with a comune)
    tp2 = sum(_match([g for g in r.events if "-" not in g[0]], [x for x in p if x[0] != "-"]) for r, p in ev)
    np2 = sum(sum(x[0] != "-" for x in p) for _, p in ev)
    ng2 = sum(sum("-" not in g[0] for g in r.events) for r, _ in ev)
    P2, R2 = (tp2 / np2 if np2 else 0), (tp2 / ng2 if ng2 else 0)
    count = np.mean([len(p) == len(r.events) for r, p in ev])
    # routing
    def route(p):
        return "none" if not p else "single" if len(p) == 1 else "multi"
    y = [r.route for r in rows]
    yh = [route(p) for p in preds]
    f1s = {}
    for c in ("none", "single", "multi"):
        tpc = sum(a == c and b == c for a, b in zip(y, yh))
        pc, gc = sum(b == c for b in yh), sum(a == c for a in y)
        f1s[c] = 2 * tpc / (pc + gc) if pc + gc else 0
    return dict(event_P=P, event_R=R, event_F1=2 * P * R / (P + R) if P + R else 0,
                pin_F1=2 * P2 * R2 / (P2 + R2) if P2 + R2 else 0, count_acc=float(count),
                route_macroF1=float(np.mean(list(f1s.values()))), multi_F1=f1s["multi"])


def _boot(rows, preds, key="event_F1", n=500, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        vals.append(score([rows[i] for i in s], [preds[i] for i in s])[key])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def predict_all(fn, rows):
    t = time.perf_counter()
    preds = [list(fn(r)) for r in rows]
    return preds, (time.perf_counter() - t) * 1000 / max(1, len(rows))


def evaluate(name, fn, ideas="", on="test", note="", preds=None, ms=None):
    """Score fn on TEST (default) or DEV, print, save to results.json."""
    rows = TEST if on == "test" else DEV
    if preds is None:
        preds, ms = predict_all(fn, rows)
    s = score(rows, preds)
    s["event_F1_CI"] = _boot(rows, preds)
    s.update(ms_per_article=round(ms, 2) if ms is not None else None, ideas=ideas, note=note, on=on)
    res = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    res[name] = s
    RESULTS.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    ci = s["event_F1_CI"]
    print(f"{name:42s} event F1 {s['event_F1']:.3f} [{ci[0]:.2f}-{ci[1]:.2f}] P {s['event_P']:.2f} R {s['event_R']:.2f}"
          f" | pin F1 {s['pin_F1']:.3f} | count {s['count_acc']:.2f} | route mF1 {s['route_macroF1']:.3f}"
          f" multi F1 {s['multi_F1']:.3f} | {s['ms_per_article']} ms")
    return s


def leaderboard(on="test"):
    res = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    rows = [(k, v) for k, v in res.items() if v.get("on", "test") == on]
    df = pd.DataFrame([dict(method=k, event_F1=v["event_F1"], P=v["event_P"], R=v["event_R"], pin_F1=v["pin_F1"],
                            count=v["count_acc"], route_mF1=v["route_macroF1"], multi_F1=v["multi_F1"],
                            ms=v["ms_per_article"]) for k, v in rows])
    return df.sort_values("event_F1", ascending=False).round(3).reset_index(drop=True) if len(df) else df


def forget(*names):
    res = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    for n in names:
        res.pop(n, None)
    RESULTS.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def errors(fn, rows=None, n=15, only_wrong=True):
    rows = rows or DEV
    k = 0
    for r in rows:
        if r.cls == "C":
            continue
        p = list(fn(r))
        if only_wrong and _match(r.events, p) == len(r.events) == len(p):
            continue
        g = ["/".join(sorted(comune_name(c) for c in codes)) + "@" + d for codes, d in r.events]
        print(f"#{r.aid} [{r.cls}] {r.title[:90]}\n   gold {g}\n   pred {[comune_name(c) + '@' + str(d) for c, d in p]}")
        k += 1
        if k >= n:
            break


# ------------------------------------------------------------------ shared article analysis
TRIGGER = re.compile(r"scioper|\bcorte[oi]\b|manifestazion|manifestant|presidi[oa]?\b|presìdi|sit-?in|flash.?mob|"
                     r"fiaccolat|mobilitazion|protest|picchett|occupat[oai]|occupazion|blocc(?:o|hi|ano|ato)\b|"
                     r"\bmarcia\b|in piazza|scend\w+ in piazza|concentramento|ritrovo|appuntamento|"
                     r"si fermeranno|incroci\w+ le braccia|astensione", re.I)
NATIONAL = re.compile(r"sciopero (?:\w+ )?(?:generale|nazionale)|sciopero\s+di\s+\d+\s+ore\s+nazionale|"
                      r"mobilitazione nazionale|in tutta italia|in tutt[ae] (?:le )?(?:piazze|città)|"
                      r"a livello nazionale|intero territorio nazionale", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý\"«“])|\n+")
WINDOW = (-10, 60)


def units(row):
    """Title + sentences with their places, dates and flags (cached on the row)."""
    if "units" in row._cache:
        return row._cache["units"]
    out = []
    for k, s in enumerate([row.title] + [x for x in SENT_SPLIT.split(row.text) if x.strip()]):
        s = s.strip()
        dpos = date_mentions(s, row.pub)
        if row.pub:
            dpos = [(p, d) for p, d in dpos if WINDOW[0] <= (d - row.pub).days <= WINDOW[1]]
        dates = [d for _, d in dpos]
        ppos = find_places(s)
        out.append(dict(k=k, s=s, places=[c for _, c in ppos], dates=dates, ppos=ppos, dpos=dpos,
                        trig=bool(TRIGGER.search(s)), nat=bool(NATIONAL.search(s)), title=k == 0))
    row._cache["units"] = out
    return out


def doc_date(row):
    if "date" not in row._cache:
        d, how = extract_date(row.title, row.text, row.pub)
        row._cache["date"] = (d, how)
    return row._cache["date"]


PAIR_NEAREST = True     # several places and dates in one sentence: each place takes its nearest date


def _pairs(u, places, dates):
    """(place, date) pairs of one sentence. With PAIR_NEAREST, a named place gets the closest date mention
    before it in the sentence (else the first one after it), instead of every date."""
    if not (PAIR_NEAREST and len(set(u["dates"])) > 1 and u["places"]):
        return [(p, d) for p in places for d in dates]
    out = []
    for p in places:
        pos = [x for x, c in u["ppos"] if c == p]
        if not pos:                                   # carried place or "-": every date
            out += [(p, d) for d in dates]
            continue
        before = [(x, d) for x, d in u["dpos"] if x <= pos[0]]
        after = [(x, d) for x, d in u["dpos"] if x > pos[0]]
        out.append((p, max(before)[1] if before else min(after)[1]))
    return out


def candidates(row, carry_place=True, carry_date=True):
    """Every (comune or '-', date) pair a protest sentence points to, with evidence. A protest sentence without
    a place / date takes the last one seen before it (title counts), else the article's D3 date."""
    if ("cands", carry_place, carry_date, PAIR_NEAREST) in row._cache:
        return row._cache[("cands", carry_place, carry_date, PAIR_NEAREST)]
    us = units(row)
    ddate, how = doc_date(row)
    cands = {}
    last_place, last_date = None, None
    n_trig = sum(u["trig"] for u in us)
    for u in us:
        if u["trig"]:
            places = u["places"] or ([last_place] if carry_place and last_place else [])
            if u["nat"] and not u["places"]:
                places = ["-"] + places
            dates = u["dates"] or ([last_date] if carry_date and last_date else []) or [date.fromisoformat(ddate) if ddate else None]
            for p, d in _pairs(u, places, dates):
                if True:
                    key = (p, d.isoformat() if d else None)
                    c = cands.setdefault(key, dict(n=0, explicit_place=0, explicit_date=0, title=0, first=u["k"],
                                                   nat=0, both=0, sents=[]))
                    c["n"] += 1
                    c["explicit_place"] += p in u["places"]
                    c["explicit_date"] += bool(u["dates"]) and d in u["dates"]
                    c["both"] += (p in u["places"]) and bool(u["dates"]) and d in u["dates"]
                    c["title"] |= u["title"]
                    c["nat"] += u["nat"]
                    c["sents"].append(u["k"])
        if u["places"]:
            last_place = u["places"][-1]
        if u["dates"]:
            last_date = u["dates"][-1]
    for key, c in cands.items():
        c["n_trig"] = n_trig
        c["n_cands"] = len(cands)
        c["doc_date"] = key[1] == ddate
        c["date_from"] = how
    row._cache[("cands", carry_place, carry_date, PAIR_NEAREST)] = cands
    return cands


__all__ = ["ROWS", "DEV", "TEST", "GAZ", "summary", "score", "evaluate", "leaderboard", "forget", "errors",
           "predict_all", "units", "candidates", "doc_date", "find_places", "comune_name", "TRIGGER", "NATIONAL",
           "Counter", "defaultdict", "np", "pd", "date", "timedelta", "re", "time", "json"]
