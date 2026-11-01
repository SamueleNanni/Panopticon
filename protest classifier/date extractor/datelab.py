"""Date / hour extraction lab: data, splits, a shared candidate parser, scoring and a leaderboard.

    from datelab import *
    evaluate("B0 published date", lambda r: r.published_iso, task="date")

DATA    data.csv (build_data.py): real seed articles, gold = what Claude extracted from the article
DEV     35% of events (grouped by date + city): look at errors, tune rules, train rankers
TEST    65% of events: scoring only
A method is a function row -> value. row has .title .text .published (date or None) .published_iso.
  task="date": value 'YYYY-MM-DD' or None, scored on rows with a gold date (exact match).
  task="hour": value 'HH' or None, scored on all rows. Precision = right / predicted,
               recall = right / gold hours, F1 is the main score (a wrong hour is worse than none).
"""
import json
import re
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
SEED = 0

# ---------------------------------------------------------------- data
DATA = pd.read_csv(HERE / "data.csv", keep_default_na=False, dtype=str)


def _pub(s):
    try:
        return date.fromisoformat(s)
    except ValueError:              # e.g. 2026-10-XX
        return None


@dataclass
class Row:
    title: str
    text: str
    published: date | None
    gold_date: str
    gold_hour: str
    url: str = ""

    @property
    def published_iso(self):
        return self.published.isoformat() if self.published else None


ROWS = [Row(r.title, r.text, _pub(r.published), r.gold_date, r.gold_hour, r.url) for r in DATA.itertuples()]
_groups = (DATA.gold_date + "|" + DATA.city.str.lower()).where(DATA.gold_date != "", DATA.url)
_dev_idx, _test_idx = next(GroupShuffleSplit(1, test_size=0.65, random_state=SEED).split(DATA, groups=_groups))
DEV = [ROWS[i] for i in sorted(_dev_idx)]
TEST = [ROWS[i] for i in sorted(_test_idx)]


def summary():
    for name, rows in (("ALL", ROWS), ("DEV", DEV), ("TEST", TEST)):
        print(f"{name:<5}{len(rows):>4} articles | gold date {sum(bool(r.gold_date) for r in rows):>3} | "
              f"gold hour {sum(bool(r.gold_hour) for r in rows):>3} | no text {sum(not r.text for r in rows):>2}")


# ---------------------------------------------------------------- shared parser
MONTHS = {"gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5, "giugno": 6, "luglio": 7,
          "agosto": 8, "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
          "gen": 1, "feb": 2, "mar": 3, "apr": 4, "mag": 5, "giu": 6, "lug": 7, "ago": 8,
          "set": 9, "sett": 9, "ott": 10, "nov": 11, "dic": 12}
WEEKDAYS = {"lunedi": 0, "martedi": 1, "mercoledi": 2, "giovedi": 3, "venerdi": 4, "sabato": 5, "domenica": 6}
_MON = "|".join(sorted(MONTHS, key=len, reverse=True))
_WD = r"(?:luned[iì]|marted[iì]|mercoled[iì]|gioved[iì]|venerd[iì]|sabato|domenica)"
RELATIVE = {"oggi": 0, "stamattina": 0, "stamani": 0, "stasera": 0, "stanotte": 0, "questa mattina": 0,
            "questa sera": 0, "questo pomeriggio": 0, "in serata": 0, "in mattinata": 0,
            "domani": 1, "dopodomani": 2, "ieri": -1, "l'altro ieri": -2}
_REL = "|".join(sorted(map(re.escape, RELATIVE), key=len, reverse=True))

RE_DM = re.compile(rf"\b(?:(?P<wd>{_WD})\s+)?(?P<d1>\d{{1,2}})\s*[°º]?"
                   rf"(?:\s*(?:,|e|-|–|/|al|e il)\s*(?P<d2>\d{{1,2}})\s*[°º]?)?\s*(?P<mon>{_MON})\b\.?"
                   rf"(?:\s+(?P<y>20\d\d))?", re.I)
RE_NUM = re.compile(r"(?<![\d.:/])(?P<d>\d{1,2})(?P<sep>[/.-])(?P<m>\d{1,2})(?:(?P=sep)(?P<y>\d{4}|\d{2}))?(?![\d:]|\.\d)")
RE_WDDAY = re.compile(rf"\b(?P<wd>{_WD})\s+(?P<d>\d{{1,2}})\b(?!\s*(?:[°º]|[/.:]\d|{_MON}))", re.I)
RE_WD = re.compile(rf"\b(?P<wd>{_WD})(?:\s+(?P<mod>prossim[oa]|scors[oa]))?\b(?!\s+\d)", re.I)
RE_REL = re.compile(rf"(?<![\w'])(?P<rel>{_REL})\b", re.I)
EVENT_WORDS = re.compile(r"cort[eo]|manifestazion|scioper|presidi|sit-?in|flash.?mob|mobilitazion|protest|"
                         r"occupazion|in piazza|appuntamento|concentramento|ritrovo|raduno|fiaccolat|marcia", re.I)


@dataclass
class Cand:
    value: str          # 'YYYY-MM-DD' or 'HH'
    kind: str           # date: dm num wdday wd rel | hour: cue colon
    field: str          # title | text
    start: int          # char position in that field
    end: int
    extra: dict


def _strip_accents(s):
    return s.lower().replace("ì", "i").replace("í", "i")


def _year_for(day, month, pub):
    """Pick the year that puts day/month closest to the publication date."""
    if pub is None:
        return 2026
    best = None
    for y in (pub.year - 1, pub.year, pub.year + 1):
        try:
            d = date(y, month, day)
        except ValueError:
            continue
        if best is None or abs((d - pub).days) < abs((best - pub).days):
            best = d
    return best.year if best else pub.year


def _mk(y, m, d):
    try:
        return date(y, m, d)
    except ValueError:
        return None


def date_candidates(row, fields=("title", "text")):
    """Every date mention in title and text, resolved to a calendar date (relative ones need .published)."""
    pub, out = row.published, []
    for field in fields:
        s = getattr(row, field)
        taken = []                                    # spans already used by a stronger pattern

        def free(a, b):
            return all(b <= x or a >= y for x, y in taken)

        for m in RE_DM.finditer(s):
            day, mon = int(m["d1"]), MONTHS[m["mon"].lower().rstrip(".")]
            y = int(m["y"]) if m["y"] else _year_for(day, mon, pub)
            d = _mk(y, mon, day)
            if d:
                wd = m["wd"]
                out.append(Cand(d.isoformat(), "dm", field, m.start(), m.end(),
                                dict(year=bool(m["y"]), wd=bool(wd), range=bool(m["d2"]),
                                     wd_ok=(WEEKDAYS[_strip_accents(wd)] == d.weekday()) if wd else None)))
                taken.append((m.start(), m.end()))
        for m in RE_NUM.finditer(s):
            if not free(m.start(), m.end()):
                continue
            day, mon = int(m["d"]), int(m["m"])
            if m["sep"] == "." and not m["y"]:        # 17.30 is a time, 6.9 is ambiguous
                continue
            if not (1 <= mon <= 12):
                continue
            y = (int(m["y"]) + (2000 if len(m["y"]) == 2 else 0)) if m["y"] else _year_for(day, mon, pub)
            d = _mk(y, mon, day)
            if d:
                out.append(Cand(d.isoformat(), "num", field, m.start(), m.end(), dict(year=bool(m["y"]), wd=False)))
                taken.append((m.start(), m.end()))
        for m in RE_WDDAY.finditer(s):                # "sabato 10" without a month
            if not free(m.start(), m.end()) or pub is None:
                continue
            day, wd = int(m["d"]), WEEKDAYS[_strip_accents(m["wd"])]
            for k in range(-3, 40):                   # first day near/after publication with that weekday + day
                d = pub + timedelta(days=k)
                if d.day == day and d.weekday() == wd:
                    out.append(Cand(d.isoformat(), "wdday", field, m.start(), m.end(), dict(wd=True, wd_ok=True)))
                    taken.append((m.start(), m.end()))
                    break
        if pub is None:
            continue
        for m in RE_WD.finditer(s):                   # "sabato", "domenica prossima", "sabato scorso"
            if not free(m.start(), m.end()):
                continue
            wd, mod = WEEKDAYS[_strip_accents(m["wd"])], (m["mod"] or "").lower()
            k = (wd - pub.weekday()) % 7
            if mod.startswith("scors"):
                k = k - 7 if k else -7
            elif mod.startswith("prossim") and k == 0:
                k = 7
            out.append(Cand((pub + timedelta(days=k)).isoformat(), "wd", field, m.start(), m.end(),
                            dict(wd=True, mod=mod)))
        for m in RE_REL.finditer(s):
            out.append(Cand((pub + timedelta(days=RELATIVE[m["rel"].lower()])).isoformat(), "rel", field,
                            m.start(), m.end(), dict(rel=m["rel"].lower())))
    out.sort(key=lambda c: (c.field != "title", c.start))
    return out


RE_HOUR_CUE = re.compile(r"\b(?P<cue>ore|alle|dalle|dall'|a partire dalle|fino alle|entro le|tra le|h\.?|"
                         r"le(?=\s*\d{1,2}\s*[:.]\s*\d{2}))\s*"
                         r"(?P<h>\d{1,2})(?:\s*[:.,]\s*(?P<min>\d{2}))?(?!\s*(?:[/-]\d|%|euro|anni|giorni|km))\b", re.I)
RE_HOUR_CLOCK = re.compile(r"(?<![\d/.:])(?P<h>\d{1,2})[:.](?P<min>[0-5]\d)(?![\d/]|\.\d)")
RE_HOUR_WORD = re.compile(r"\b(?P<w>mezzogiorno|mezzanotte)\b", re.I)


def hour_candidates(row, fields=("title", "text")):
    """Every clock-time mention, as an hour 'HH'. extra: cue word, minutes, end-of-range flag."""
    out = []
    for field in fields:
        s, taken = getattr(row, field), []
        for m in RE_HOUR_CUE.finditer(s):
            h = int(m["h"])
            if h <= 24 and (m["min"] is None or int(m["min"]) < 60):
                cue = m["cue"].lower()
                out.append(Cand(f"{h % 24:02d}", "cue", field, m.start(), m.end(),
                                dict(cue=cue, minutes=m["min"], end=cue in ("fino alle", "entro le"))))
                taken.append((m.start(), m.end()))
        for m in RE_HOUR_CLOCK.finditer(s):
            if any(not (m.end() <= x or m.start() >= y) for x, y in taken):
                continue
            h = int(m["h"])
            if h < 24:
                out.append(Cand(f"{h:02d}", "clock", field, m.start(), m.end(), dict(cue="", minutes=m["min"], end=False)))
        for m in RE_HOUR_WORD.finditer(s):
            out.append(Cand("12" if m["w"].lower() == "mezzogiorno" else "00", "word", field, m.start(), m.end(),
                            dict(cue="", minutes=None, end=False)))
    out.sort(key=lambda c: (c.field != "title", c.start))
    return out


def event_distance(row, c, window=None):
    """Chars from the candidate to the nearest event word in the same field (big number if none)."""
    s = getattr(row, c.field)
    pos = [m.start() for m in EVENT_WORDS.finditer(s)]
    return min((abs(p - c.start) for p in pos), default=10_000)


# ---------------------------------------------------------------- scoring
def _score(rows, preds, task):
    if task == "date":
        pairs = [(r.gold_date, p) for r, p in zip(rows, preds) if r.gold_date]
        right = np.array([g == p for g, p in pairs])
        near = np.array([p is not None and abs((date.fromisoformat(p) - date.fromisoformat(g)).days) <= 1
                         for g, p in pairs])
        return dict(acc=right.mean(), acc_pm1=near.mean(), coverage=np.mean([p is not None for _, p in pairs]),
                    n=len(pairs)), right
    gold = np.array([bool(r.gold_hour) for r in rows])
    pred = np.array([p is not None for p in preds])
    right = np.array([bool(r.gold_hour) and p == r.gold_hour for r, p in zip(rows, preds)])
    prec = right.sum() / max(pred.sum(), 1)
    rec = right.sum() / max(gold.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    acc = np.mean([(p or "") == r.gold_hour for r, p in zip(rows, preds)])
    return dict(f1=f1, precision=prec, recall=rec, acc=acc, n=len(rows)), (right, pred, gold)


def _boot(rows, preds, task, n=1000):
    rng = np.random.default_rng(SEED)
    _, parts = _score(rows, preds, task)
    vals = []
    for _ in range(n):
        if task == "date":
            idx = rng.integers(0, len(parts), len(parts))
            vals.append(parts[idx].mean())
        else:
            right, pred, gold = parts
            idx = rng.integers(0, len(right), len(right))
            p = right[idx].sum() / max(pred[idx].sum(), 1)
            r = right[idx].sum() / max(gold[idx].sum(), 1)
            vals.append(2 * p * r / max(p + r, 1e-9))
    return np.percentile(vals, [2.5, 97.5])


def score_preds(rows, preds, task="date"):
    """Scores dict for a list of predictions (no printing, nothing saved)."""
    return _score(rows, preds, task)[0]


def predict_all(fn, rows):
    return [fn(r) for r in rows]


def evaluate(name, fn, task="date", ideas="", on="test", note="", ms=None):
    """Run fn on TEST (or DEV), print and save the scores. Returns the predictions.
    ms: pass a measured time per article when fn is only a lookup of precomputed predictions."""
    rows = TEST if on == "test" else DEV
    fn(rows[0])                                       # warm-up (model loads etc. are not timed)
    t0 = time.perf_counter()
    preds = predict_all(fn, rows)
    if ms is None:
        ms = (time.perf_counter() - t0) / len(rows) * 1000
    sc, _ = _score(rows, preds, task)
    lo, hi = _boot(rows, preds, task)
    main = "acc" if task == "date" else "f1"
    res = dict(name=name, task=task, on=on, ideas=ideas, note=note, main=round(float(sc[main]), 4),
               ci=[round(float(lo), 3), round(float(hi), 3)], ms=round(ms, 3),
               **{k: round(float(v), 4) for k, v in sc.items() if k != main})
    extra = "  ".join(f"{k} {v:.3f}" for k, v in sc.items() if k not in (main, "n"))
    print(f"{name}  [{task} on {on.upper()}, n={sc['n']}]\n  {main.upper()} {sc[main]:.3f} "
          f"[{lo:.3f}-{hi:.3f}]  {extra}  |  {ms:.2f} ms/article")
    if on == "test":
        allres = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
        allres[f"{task}:{name}"] = res
        RESULTS.write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")
    return preds


def errors(fn, task="date", on="dev", n=12, width=110):
    """Show rows the method gets wrong, with the gold value and a snippet around the gold mention."""
    rows = DEV if on == "dev" else TEST
    shown = 0
    for r in rows:
        p = fn(r)
        g = r.gold_date if task == "date" else r.gold_hour
        if (task == "date" and not g) or p == (g or None):
            continue
        print(f"gold {g or '-':<10} pred {p or '-':<10} pub {r.published_iso}  | {r.title[:width]}")
        shown += 1
        if shown >= n:
            break


def leaderboard(task="date"):
    allres = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    rows = [v for v in allres.values() if v["task"] == task]
    if not rows:
        print("no results"); return
    df = pd.DataFrame(rows).sort_values("main", ascending=False)
    main = "ACC" if task == "date" else "F1"
    cols = ["name", "main", "ci", "acc_pm1", "coverage", "ms"] if task == "date" else \
           ["name", "main", "ci", "precision", "recall", "acc", "ms"]
    df = df[[c for c in cols if c in df]].rename(columns={"main": main, "ms": "ms/art"})
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(df.to_string(index=False))
    return df


def forget(*names):
    allres = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    for n in names:
        for k in [k for k in allres if k.split(":", 1)[1] == n or k == n]:
            del allres[k]
    RESULTS.write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- shared members (used by several cells)
def in_window(c, pub, lo=-1, hi=60):
    """Is the candidate date between pub+lo and pub+hi days? (always True when pub is unknown)"""
    if pub is None:
        return True
    return lo <= (date.fromisoformat(c.value) - pub).days <= hi


def rule_date_scores(row, cands=None, w=None):
    """Hand-weighted score per date candidate (idea D4). Higher = more likely the event date."""
    w = w or dict(title=3, wd_ok=2, event=2, window=2, past=-2, year=0.5, ieri=-2, pos=-0.5, freq=1, wd_bad=-2)
    cands = date_candidates(row) if cands is None else cands
    counts = pd.Series([c.value for c in cands]).value_counts() if cands else {}
    scores = []
    for i, c in enumerate(cands):
        s = w["title"] * (c.field == "title") + w["window"] * in_window(c, row.published)
        s += w["event"] * (event_distance(row, c) < 80)
        s += w["wd_ok"] * (c.extra.get("wd_ok") is True) + w["wd_bad"] * (c.extra.get("wd_ok") is False)
        s += w["year"] * bool(c.extra.get("year"))
        s += w["ieri"] * (c.extra.get("rel", "").endswith("ieri"))
        if row.published and date.fromisoformat(c.value) < row.published - timedelta(days=1):
            s += w["past"]
        s += w["pos"] * min(c.start / 1000, 3) + w["freq"] * (counts[c.value] - 1)
        scores.append(s)
    return cands, scores


def rule_date(row):
    cands, scores = rule_date_scores(row)
    return cands[int(np.argmax(scores))].value if cands else row.published_iso


DATE_KINDS = ("dm", "num", "wdday", "wd", "rel", "pub")
HOUR_CUES = ("ore", "alle", "dalle", "dall'", "a partire dalle", "fino alle", "entro le", "tra le", "h", "h.", "le", "")


def date_feats(row, cands):
    """One feature row per candidate (+ a 'pub' candidate = the publication date, so the ranker can fall back)."""
    pub = row.published
    if pub is not None:
        cands = cands + [Cand(pub.isoformat(), "pub", "none", 0, 0, {})]
    vals = [c.value for c in cands]
    feats = []
    for i, c in enumerate(cands):
        delta = (date.fromisoformat(c.value) - pub).days if pub else 0
        f = [c.kind == k for k in DATE_KINDS]
        f += [c.field == "title", min(i, 10), min(c.start / 1000, 5), np.clip(delta, -30, 90), delta < -1, delta == 0,
              in_window(c, pub), bool(c.extra.get("wd")), c.extra.get("wd_ok") is True, c.extra.get("wd_ok") is False,
              bool(c.extra.get("year")), bool(c.extra.get("range")), vals.count(c.value),
              np.log1p(event_distance(row, c)) if c.kind != "pub" else 10, c.extra.get("rel", "") in ("domani", "dopodomani"),
              c.extra.get("rel", "").endswith("ieri"), len(cands)]
        feats.append(np.array(f, dtype=float))
    return cands, np.array(feats)


def hour_feats(row, cands, date_pos=None):
    """One feature row per hour candidate. date_pos = (field, start) of the chosen date mention, if any."""
    vals = [c.value for c in cands]
    feats = []
    for i, c in enumerate(cands):
        h = int(c.value)
        dd = abs(c.start - date_pos[1]) if date_pos and date_pos[0] == c.field else 10_000
        f = [c.kind == k for k in ("cue", "clock", "word")] + [c.extra.get("cue", "") == q for q in HOUR_CUES]
        f += [c.field == "title", min(i, 10), min(c.start / 1000, 5), h < 7, 7 <= h < 12, 12 <= h < 18, h >= 18,
              c.extra.get("minutes") not in (None, "00"), bool(c.extra.get("end")), vals.count(c.value),
              np.log1p(event_distance(row, c)), np.log1p(dd), len(cands)]
        feats.append(np.array(f, dtype=float))
    return np.array(feats)


def fit_ranker(model, rows, make, task="date"):
    """make(row) -> (values, X). Trains a pointwise model: is this candidate the gold value?"""
    Xs, ys = [], []
    for r in rows:
        vals, X = make(r)
        gold = r.gold_date if task == "date" else r.gold_hour
        if len(vals):
            Xs.append(X)
            ys.append([v == gold for v in vals])
    model.fit(np.vstack(Xs), np.concatenate(ys).astype(int))
    return model


def ranker_predict(model, make, row, thr=None):
    """Best candidate by model probability; None when there is none (or its probability < thr)."""
    vals, X = make(row)
    if not len(vals):
        return None
    p = model.predict_proba(X)[:, 1]
    i = int(np.argmax(p))
    return None if thr is not None and p[i] < thr else vals[i]


def make_date(row):
    cands, X = date_feats(row, date_candidates(row))
    return [c.value for c in cands], X


def make_hour(row):
    """Hour candidates, with distance to the date mention picked by the D4 rules."""
    dc, ds = rule_date_scores(row)
    pos = (dc[int(np.argmax(ds))].field, dc[int(np.argmax(ds))].start) if dc else None
    hc = hour_candidates(row)
    return [c.value for c in hc], (hour_feats(row, hc, pos) if hc else np.zeros((0, 1)))


# ================================================================ ROUND 2: richer features, CV, ensembles
import bisect
import unicodedata

from scipy import sparse
from sklearn.base import clone
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

TEST_GROUPS = [_groups.iloc[i] for i in sorted(_test_idx)]


def cv_predict(fit, k=5):
    """fit(train_rows) -> predict(row). Each TEST article is predicted by a model trained on
    DEV + the other TEST folds (grouped by event), so no article is scored by a model that saw it.
    Returns ({url: prediction}, ms per article measured on the last fold)."""
    preds, ms = {}, 0.0
    for tr, va in GroupKFold(k).split(TEST, groups=TEST_GROUPS):
        f = fit(DEV + [TEST[i] for i in tr])
        va_rows = [TEST[i] for i in va]
        f(va_rows[0])
        urls = {r.url for r in va_rows}               # time real feature extraction, not cache hits
        for key in [key for key in _FEAT_CACHE if key[-1] in urls]:
            del _FEAT_CACHE[key]
        _SENT_CACHE.clear()
        t0 = time.perf_counter()
        for r in va_rows:
            preds[r.url] = f(r)
        ms = (time.perf_counter() - t0) / len(va_rows) * 1000
    return preds, ms


def evaluate_cv(name, fit, task="date", ideas="", note="5-fold CV on TEST, trained on DEV + other folds"):
    preds, ms = cv_predict(fit)
    return evaluate(name, lambda r: preds[r.url], task=task, ideas=ideas, note=note, ms=ms)


def _norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


_SENT = re.compile(r"[.!?;]+\s+(?=[A-Z\"«“(0-9])|\n+")
_SENT_CACHE = {}


def sentence_of(row, field, pos):
    """(sentence index, sentence text) holding char position pos of row.<field>."""
    s = getattr(row, field)
    key = (row.url, field, len(s))
    b = _SENT_CACHE.get(key)
    if b is None:
        b = _SENT_CACHE[key] = [0] + [m.end() for m in _SENT.finditer(s)] + [len(s) + 1]
    i = max(0, bisect.bisect_right(b, pos) - 1)
    return i, s[b[i]:b[min(i + 1, len(b) - 1)]]


PAST = re.compile(r"si [eè] svolt|ha sfilat|hanno sfilat|si [eè] tenut|scors|\bieri\b|hanno partecipat|"
                  r"si sono ritrovat|edizione|anno scorso|nel 20(?:1\d|2[0-5])|era stat|avevano|aveva", re.I)
FUTURE = re.compile(r"si terr[aà]|si svolger[aà]|[eè] previst|appuntamento|sar[aà]|partir[aà]|scender|"
                    r"in programma|annunciat|proclamat|indett|convocat|si fermer|incrocer|prossim|torner", re.I)
SERVICE = re.compile(r"servizio|fasc[ei]a? garantit|\btren|\bvol[io]\b|\bbus\b|metro|lezion|assemblea|consiglio|"
                     r"riunione|incontro|tavolo|conferenza|udienza|vertice", re.I)
START = re.compile(r"concentramento|ritrovo|appuntamento|partenza|\bparte\b|partir|raduno|inizio|"
                   r"presidio|corteo|sit-?in|flash|fiaccolat|manifestazione", re.I)
MONTH_NAMES = [m for m in MONTHS if len(m) > 4]


def ctx_tokens(row, c, n=6):
    """Hashed-feature tokens: n words left/right of the mention + kind + field."""
    if c.kind == "pub":
        return ["K:pub"]
    s = getattr(row, c.field)
    left = re.findall(r"[a-z]+", _norm(s[max(0, c.start - 80):c.start]))[-n:]
    right = re.findall(r"[a-z]+", _norm(s[c.end:c.end + 80]))[:n]
    near = left[-2:] + right[:2]
    return (["L:" + w for w in left] + ["R:" + w for w in right] + ["N:" + w for w in near]
            + ["K:" + c.kind, "F:" + c.field])


def _sent_flags(row, c):
    if c.kind == "pub":
        return [0, 0, 0, 0, 0, 0]
    i, sent = sentence_of(row, c.field, c.start)
    return [min(i, 10), bool(EVENT_WORDS.search(sent)), bool(PAST.search(sent)), bool(FUTURE.search(sent)),
            bool(SERVICE.search(sent)), bool(START.search(sent))]


def _url_has(row, value):
    d = date.fromisoformat(value)
    u = _norm(row.url)
    return bool(re.search(rf"(?<!\d){d.day}-?(?:{list(MONTHS)[d.month - 1]})", u))


def date_rich(row):
    """values, numeric X, token lists for every date candidate (+ the publication date)."""
    raw = date_candidates(row)
    cands, X = date_feats(row, raw)
    pub = row.published
    rc, rs = rule_date_scores(row, raw)
    rmax = max(rs) if rs else 0.0
    rule = list(np.array(rs) - rmax) + ([(-5.0 if rs else 0.0)] if pub is not None else [])
    win = [c for c in raw if in_window(c, pub)]
    votes = Counter(c.value for c in win)
    distinct = sorted(votes)
    future = [v for v in distinct if pub is None or date.fromisoformat(v) >= pub]
    title_vals = {c.value for c in raw if c.field == "title"}
    picks = dict(b1=next((c.value for c in raw if c.kind in ("dm", "num")), None),
                 d2=win[0].value if win else None,
                 d3=max(win, key=lambda x: (votes[x.value], -win.index(x))).value if win else None,
                 d4=rc[int(np.argmax(rs))].value if rc else None)
    extra = []
    for c, r_s in zip(cands, rule):
        delta = (date.fromisoformat(c.value) - pub).days if pub else 0
        extra.append([r_s, votes.get(c.value, 0), len(distinct), distinct.index(c.value) if c.value in distinct else -1,
                      bool(future) and c.value == future[0], c.value in title_vals, _url_has(row, c.value),
                      *(c.value == p for p in picks.values()),
                      delta == 1, 2 <= delta <= 7, 8 <= delta <= 30, delta > 30,
                      *_sent_flags(row, c)])
    toks = [ctx_tokens(row, c) for c in cands]
    return [c.value for c in cands], np.hstack([X, np.array(extra, dtype=float)]), toks, cands


def _h1_pick(hc):
    c = [c for c in hc if c.kind == "cue" and not c.extra["end"] and int(c.value) >= 7]
    return c[0] if c else None


def hour_rich(row):
    """values, numeric X, token lists for every hour candidate."""
    hc = hour_candidates(row)
    if not hc:
        return [], np.zeros((0, 1)), [], []
    dc, ds = rule_date_scores(row)
    dpos = (dc[int(np.argmax(ds))].field, dc[int(np.argmax(ds))].start) if dc else None
    X = hour_feats(row, hc, dpos)
    h1 = _h1_pick(hc)
    starts = [c for c in hc if c.kind == "cue" and not c.extra["end"] and int(c.value) >= 7]
    same = [c for c in hc if dpos and c.field == dpos[0] and not c.extra["end"] and int(c.value) >= 7]
    h3 = min(same, key=lambda x: abs(x.start - dpos[1])) if same else h1
    n_dates = len({c.value for c in dc if in_window(c, row.published)})
    d_sent = sentence_of(row, *dpos)[0] if dpos else -99
    extra = []
    for c in hc:
        s = getattr(row, c.field)
        extra.append([c is h1, c is h3, starts.index(c) if c in starts else -1,
                      c.field == (dpos or ("", 0))[0] and sentence_of(row, c.field, c.start)[0] == d_sent,
                      n_dates, len({x.value for x in hc}),
                      c.extra.get("cue") == "dalle" and bool(re.match(r"\s*(?:alle|-|–)\s*\d", s[c.end:c.end + 12])),
                      c.extra.get("minutes") == "30", *_sent_flags(row, c)])
    toks = [ctx_tokens(row, c) for c in hc]
    return [c.value for c in hc], np.hstack([X, np.array(extra, dtype=float)]), toks, hc


_EMB = {}


def ctx_embed(row, cands, model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", w=120):
    """MiniLM embedding of the text window around each candidate (cached)."""
    from sentence_transformers import SentenceTransformer
    if model not in _EMB:
        _EMB[model] = SentenceTransformer(model, device="cpu")
    texts = [getattr(row, c.field)[max(0, c.start - w):c.end + w] if c.kind != "pub" else row.title for c in cands]
    return _EMB[model].encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)


_FEAT_CACHE = {}


class Ranker:
    """Candidate ranker. kind: 'lr' | 'lgbm' | 'lambdarank'. text: add hashed context words.
    emb: add context embeddings. agg: 'max' or 'sum' of candidate scores per value.
    For hours a probability threshold (abstain below it) is tuned by inner 4-fold CV on the training rows."""

    def __init__(self, task="date", kind="lr", text=False, emb=False, C=0.5, agg="max", rich=True, n_feats=2 ** 14):
        self.task, self.kind, self.text, self.emb, self.C, self.agg, self.rich = task, kind, text, emb, C, agg, rich
        self.hasher = FeatureHasher(n_features=n_feats, input_type="string", alternate_sign=False)
        self.thr = None

    def _make(self, row):
        key = (self.task, self.rich, self.emb, row.url)
        if key not in _FEAT_CACHE:
            if self.rich:
                vals, X, toks, cands = date_rich(row) if self.task == "date" else hour_rich(row)
            else:
                vals, X = make_date(row) if self.task == "date" else make_hour(row)
                toks, cands = [[] for _ in vals], None
            if self.emb and len(vals):
                if cands is None:
                    cands = date_feats(row, date_candidates(row))[0] if self.task == "date" else hour_candidates(row)
                X = np.hstack([X, ctx_embed(row, cands)])
            _FEAT_CACHE[key] = (vals, X, toks)
        return _FEAT_CACHE[key]

    def _matrix(self, Xs, toks, fit=False):
        X = np.vstack(Xs)
        if fit:
            self.scaler = StandardScaler().fit(X)
        X = sparse.csr_matrix(np.nan_to_num(self.scaler.transform(X)))
        if self.text:
            X = sparse.hstack([X, self.hasher.transform(toks)]).tocsr()
        return X

    def _model(self):
        if self.kind == "lr":
            return LogisticRegression(C=self.C, max_iter=3000)
        from lightgbm import LGBMClassifier, LGBMRanker
        args = dict(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=5,
                    colsample_bytree=0.8, verbose=-1)
        return LGBMRanker(**args) if self.kind == "lambdarank" else LGBMClassifier(**args)

    def _fit_core(self, rows):
        Xs, toks, ys, groups = [], [], [], []
        for r in rows:
            vals, X, tk = self._make(r)
            gold = r.gold_date if self.task == "date" else r.gold_hour
            if len(vals):
                Xs.append(X); toks += tk; ys += [v == gold for v in vals]; groups.append(len(vals))
        X = self._matrix(Xs, toks, fit=True)
        m = self._model()
        if self.kind == "lambdarank":
            m.fit(X, np.array(ys, int), group=groups)
        else:
            m.fit(X, np.array(ys, int))
        return m

    def fit(self, rows):
        if self.task == "hour":                       # abstention threshold from inner CV
            best = [None] * len(rows)
            for tr, va in KFold(4, shuffle=True, random_state=SEED).split(rows):
                self.model = self._fit_core([rows[i] for i in tr])
                for i in va:
                    v, s = self.value_scores(rows[i])
                    best[i] = max(zip(s, v)) if v else None
            grid = np.quantile([b[0] for b in best if b], np.linspace(0, 0.9, 19))
            f1 = [score_preds(rows, [b[1] if b and b[0] >= t else None for b in best], "hour")["f1"] for t in grid]
            self.thr = float(grid[int(np.argmax(f1))])
        self.model = self._fit_core(rows)
        return self

    def cand_scores(self, row):
        vals, X, tk = self._make(row)
        if not len(vals):
            return [], np.array([])
        Xm = self._matrix([X], tk)
        s = self.model.predict(Xm) if self.kind == "lambdarank" else self.model.predict_proba(Xm)[:, 1]
        return vals, s

    def value_scores(self, row):
        vals, s = self.cand_scores(row)
        agg = {}
        for v, x in zip(vals, s):
            agg[v] = agg.get(v, 0) + x if self.agg == "sum" else max(agg.get(v, -1e9), x)
        return list(agg), list(agg.values())

    def __call__(self, row):
        v, s = self.value_scores(row)
        if not v:
            return row.published_iso if self.task == "date" else None
        i = int(np.argmax(s))
        if self.thr is not None and s[i] < self.thr:
            return None
        return v[i]


def ranker_fit(**kw):
    """For cv_predict: train_rows -> fitted Ranker (which is callable on a row)."""
    return lambda rows: Ranker(**kw).fit(rows)


def _zs(d):
    """Per-article z-score of a {value: score} dict."""
    a = np.array(list(d.values()), float)
    sd = a.std() or 1.0
    return {k: (x - a.mean()) / sd for k, x in d.items()}


class Stack:
    """Stacked ensemble. Base rankers are scored out-of-fold on the training rows; a small logistic
    regression then learns how much to trust each base score (+ rule features) per candidate value."""

    def __init__(self, task, bases, k=4):
        self.task, self.bases, self.k = task, bases, k
        self.thr = None

    def _rule(self, row):
        """Rule features per value: date -> D4 score, D3 votes; hour -> is H1 pick, is first mention."""
        if self.task == "date":
            rc, rs = rule_date_scores(row)
            win = Counter(c.value for c in rc if in_window(c, row.published))
            d4 = {}
            for c, s in zip(rc, rs):
                d4[c.value] = max(d4.get(c.value, -1e9), s)
            return lambda v: [d4.get(v, -10) - max(d4.values(), default=0), win.get(v, 0)]
        hc = hour_candidates(row)
        h1 = _h1_pick(hc)
        return lambda v: [h1 is not None and v == h1.value, bool(hc) and v == hc[0].value]

    def _feats(self, row, models):
        per = [dict(zip(*m.value_scores(row))) for m in models]
        vals = list(dict.fromkeys(v for p in per for v in p))
        if self.task == "date" and row.published_iso and row.published_iso not in vals:
            vals.append(row.published_iso)
        rule = self._rule(row)
        X = []
        for v in vals:
            f = []
            for p in per:
                z = _zs(p) if p else {}
                f += [p.get(v, 0.0), z.get(v, -3.0), v == (max(p, key=p.get) if p else None)]
            X.append(f + rule(v))
        return vals, np.array(X, float)

    def fit(self, rows):
        meta_X, meta_y, meta_rows = [], [], []
        for tr, va in KFold(self.k, shuffle=True, random_state=SEED).split(rows):
            models = [b().fit([rows[i] for i in tr]) for b in self.bases]
            for i in va:
                vals, X = self._feats(rows[i], models)
                if len(vals):
                    gold = rows[i].gold_date if self.task == "date" else rows[i].gold_hour
                    meta_X.append(X); meta_y += [v == gold for v in vals]; meta_rows.append((i, vals))
        self.scaler = StandardScaler().fit(np.vstack(meta_X))
        self.meta = LogisticRegression(C=0.5, max_iter=3000).fit(self.scaler.transform(np.vstack(meta_X)), meta_y)
        if self.task == "hour":                       # threshold on the (slightly optimistic) meta OOF scores
            best = [None] * len(rows)
            for (i, vals), X in zip(meta_rows, meta_X):
                p = self.meta.predict_proba(self.scaler.transform(X))[:, 1]
                best[i] = (p.max(), vals[int(np.argmax(p))])
            grid = np.quantile([b[0] for b in best if b], np.linspace(0, 0.9, 19))
            f1 = [score_preds(rows, [b[1] if b and b[0] >= t else None for b in best], "hour")["f1"] for t in grid]
            self.thr = float(grid[int(np.argmax(f1))])
        self.models = [b().fit(rows) for b in self.bases]
        return self

    def __call__(self, row):
        vals, X = self._feats(row, self.models)
        if not len(vals):
            return row.published_iso if self.task == "date" else None
        p = self.meta.predict_proba(self.scaler.transform(X))[:, 1]
        i = int(np.argmax(p))
        if self.thr is not None and p[i] < self.thr:
            return None
        return vals[i]


from collections import Counter  # noqa: E402  (used above at call time)
