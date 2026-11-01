"""Stage 6: event date and start hour from title + article text, with regex rules (no model).

    articles = add_date_time(articles)   # adds event_date, date_from, event_hour

event_date  'YYYY-MM-DD': the date mentioned most often within [published - 1, published + 60] days
            (ties: the earliest mention, title first). If none, the publication date.
date_from   'mention' or 'published' (the fallback was used).
event_hour  'HH': the first "ore / alle / dalle / a partire dalle / h / le HH:MM" start time from 07,
            title first. Missing (NaN in the DataFrame) when there is none.
Chosen in protest classifier/date extractor (D3 and H1): date accuracy 0.84, hour F1 0.63 on real
seed articles, under 1 ms per article. Trained rankers and ensembles were at most 2 points better.
"""
import re
from collections import Counter
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

ROME = ZoneInfo("Europe/Rome")

MONTHS = {"gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5, "giugno": 6, "luglio": 7,
          "agosto": 8, "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
          "gen": 1, "feb": 2, "mar": 3, "apr": 4, "mag": 5, "giu": 6, "lug": 7, "ago": 8,
          "set": 9, "sett": 9, "ott": 10, "nov": 11, "dic": 12}
WEEKDAYS = {"lunedi": 0, "martedi": 1, "mercoledi": 2, "giovedi": 3, "venerdi": 4, "sabato": 5, "domenica": 6}
# days from the publication date
RELATIVE = {"oggi": 0, "stamattina": 0, "stamani": 0, "stasera": 0, "stanotte": 0, "questa mattina": 0,
            "questa sera": 0, "questo pomeriggio": 0, "in serata": 0, "in mattinata": 0,
            "domani": 1, "dopodomani": 2, "ieri": -1, "l'altro ieri": -2}
WINDOW = (-1, 60)          # event dates are expected between published-1 and published+60 days
MIN_HOUR = 7               # earlier hours are mostly service times ("dalle 5.30"), not event starts

_MON = "|".join(sorted(MONTHS, key=len, reverse=True))
_WD = r"(?:luned[iì]|marted[iì]|mercoled[iì]|gioved[iì]|venerd[iì]|sabato|domenica)"
_REL = "|".join(sorted(map(re.escape, RELATIVE), key=len, reverse=True))

# "sabato 6 settembre", "1° ottobre 2026", "6-7 settembre" (range -> first day)
RE_DM = re.compile(rf"\b(?:(?P<wd>{_WD})\s+)?(?P<d1>\d{{1,2}})\s*[°º]?"
                   rf"(?:\s*(?:,|e|-|–|/|al|e il)\s*(?P<d2>\d{{1,2}})\s*[°º]?)?\s*(?P<mon>{_MON})\b\.?"
                   rf"(?:\s+(?P<y>20\d\d))?", re.I)
# "06/09", "6.9.2026" (a dot without a year is a time: 17.30)
RE_NUM = re.compile(r"(?<![\d.:/])(?P<d>\d{1,2})(?P<sep>[/.-])(?P<m>\d{1,2})(?:(?P=sep)(?P<y>\d{4}|\d{2}))?(?![\d:]|\.\d)")
# "sabato 10" without a month
RE_WDDAY = re.compile(rf"\b(?P<wd>{_WD})\s+(?P<d>\d{{1,2}})\b(?!\s*(?:[°º]|[/.:]\d|{_MON}))", re.I)
# "domenica", "sabato prossimo", "sabato scorso"
RE_WD = re.compile(rf"\b(?P<wd>{_WD})(?:\s+(?P<mod>prossim[oa]|scors[oa]))?\b(?!\s+\d)", re.I)
RE_REL = re.compile(rf"(?<![\w'])(?P<rel>{_REL})\b", re.I)
# "ore 17", "alle 17.30", "dalle 9", "per le 17:30"; end times ("fino alle", "entro le") are skipped
RE_HOUR = re.compile(r"\b(?P<cue>ore|alle|dalle|dall'|a partire dalle|fino alle|entro le|tra le|h\.?|"
                     r"le(?=\s*\d{1,2}\s*[:.]\s*\d{2}))\s*"
                     r"(?P<h>\d{1,2})(?:\s*[:.,]\s*(?P<min>\d{2}))?(?!\s*(?:[/-]\d|%|euro|anni|giorni|km))\b", re.I)
END_CUES = ("fino alle", "entro le")


def parse_published(value):
    """RSS date ('Wed, 28 Oct 2026 13:41:28 +0000') or ISO ('2026-10-28...') -> date in Italian time, or None.
    Italian time matters: an article sent at 23:30 UTC is already 'oggi' = the next day in Rome."""
    if not value or not isinstance(value, str):
        return None
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            try:
                return date.fromisoformat(value[:10])
            except ValueError:
                return None
    return dt.astimezone(ROME).date() if dt.tzinfo else dt.date()


def _weekday(name):
    return WEEKDAYS[name.lower().replace("ì", "i")]


def _make_date(y, m, d):
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _year_for(day, month, pub):
    """The year that puts day/month closest to the publication date."""
    if pub is None:
        return date.today().year
    options = [d for y in (pub.year - 1, pub.year, pub.year + 1) if (d := _make_date(y, month, day))]
    return min(options, key=lambda d: abs((d - pub).days)).year if options else pub.year


def _overlaps(a, b, spans):
    return any(not (b <= x or a >= y) for x, y in spans)


def date_mentions(text, pub):
    """Every date mentioned in text, in order: list of (position, date). Relative ones need pub."""
    found, taken = [], []
    for m in RE_DM.finditer(text):
        day, mon = int(m["d1"]), MONTHS[m["mon"].lower().rstrip(".")]
        d = _make_date(int(m["y"]) if m["y"] else _year_for(day, mon, pub), mon, day)
        if d:
            found.append((m.start(), d)); taken.append(m.span())
    for m in RE_NUM.finditer(text):
        if _overlaps(*m.span(), taken) or (m["sep"] == "." and not m["y"]) or not 1 <= int(m["m"]) <= 12:
            continue
        day, mon = int(m["d"]), int(m["m"])
        y = (int(m["y"]) + (2000 if len(m["y"]) == 2 else 0)) if m["y"] else _year_for(day, mon, pub)
        d = _make_date(y, mon, day)
        if d:
            found.append((m.start(), d)); taken.append(m.span())
    if pub is None:
        return sorted(found, key=lambda x: x[0])
    for m in RE_WDDAY.finditer(text):
        if _overlaps(*m.span(), taken):
            continue
        day, wd = int(m["d"]), _weekday(m["wd"])
        # first day near/after publication with that weekday and day number
        d = next((pub + timedelta(k) for k in range(-3, 40)
                  if (pub + timedelta(k)).day == day and (pub + timedelta(k)).weekday() == wd), None)
        if d:
            found.append((m.start(), d)); taken.append(m.span())
    for m in RE_WD.finditer(text):
        if _overlaps(*m.span(), taken):
            continue
        k, mod = (_weekday(m["wd"]) - pub.weekday()) % 7, (m["mod"] or "").lower()
        if mod.startswith("scors"):
            k = k - 7 if k else -7
        elif mod.startswith("prossim") and k == 0:
            k = 7
        found.append((m.start(), pub + timedelta(k)))
    for m in RE_REL.finditer(text):
        found.append((m.start(), pub + timedelta(RELATIVE[m["rel"].lower()])))
    return sorted(found, key=lambda x: x[0])


def extract_date(title, text, published):
    """-> (event_date 'YYYY-MM-DD' or None, 'mention' | 'published')."""
    pub = published if isinstance(published, date) else parse_published(published)   # NaN/None -> None
    # title mentions first, then text, each in reading order
    dates = [d for _, d in date_mentions(title or "", pub)] + [d for _, d in date_mentions(text or "", pub)]
    if pub is not None:
        dates = [d for d in dates if WINDOW[0] <= (d - pub).days <= WINDOW[1]]
    if not dates:
        return (pub.isoformat() if pub else None), "published"
    votes = Counter(dates)
    # most mentioned; ties go to the earliest mention
    best = max(range(len(dates)), key=lambda i: (votes[dates[i]], -i))
    return dates[best].isoformat(), "mention"


def extract_hour(title, text):
    """-> first start hour 'HH' (>= MIN_HOUR) with a cue word, title first; or None."""
    for s in (title or "", text or ""):
        for m in RE_HOUR.finditer(s):
            h, mins = int(m["h"]), m["min"]
            if m["cue"].lower() in END_CUES or (mins is not None and int(mins) >= 60) or not MIN_HOUR <= h <= 23:
                continue
            return f"{h:02d}"
    return None


def add_date_time(df, title_col="title", text_col="text", published_col="published"):
    """Articles DataFrame -> same DataFrame with event_date, date_from, event_hour added."""
    titles = df[title_col].fillna("").tolist()
    texts = df[text_col].fillna("").tolist() if text_col in df else [""] * len(df)
    pubs = df[published_col].tolist() if published_col in df else [None] * len(df)
    dates = [extract_date(t, x, p) for t, x, p in zip(titles, texts, pubs)]
    return df.assign(event_date=[d for d, _ in dates], date_from=[f for _, f in dates],
                     event_hour=[extract_hour(t, x) for t, x in zip(titles, texts)])
