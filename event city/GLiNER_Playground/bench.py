"""Benchmarks built on glab: tables for towns and addresses (used by gliner_benchmark.ipynb).

    import bench
    bench.speed()                   # ms per article per configuration
    bench.town_sweep("it_base")     # thresholds on DEV
    bench.town_table()              # every configuration at its best DEV threshold, scored on TEST
    bench.address_table()           # pipeline regex vs GLiNER vs hybrids, threshold chosen on DEV, TEST
"""
import pandas as pd

import glab
from glab import CONFIGS, DEV, TEST, address_candidates, address_scores, city_scores, gazetteer_scores, regex_address

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
ADDR_THRESHOLDS = [0.2, 0.4, 0.6, 0.7, 0.8, 0.9]
_SPANS = {}


def spans(name):
    if name not in _SPANS:
        _SPANS[name] = glab.load_spans(name)
    return _SPANS[name]


def available():
    return [n for n in CONFIGS if (glab.CACHE / f"{n}.json").exists() and len(spans(n)) == len(glab.ARTICLES)]


def speed():
    return pd.DataFrame([dict(config=n, model=CONFIGS[n]["model"], chunk=CONFIGS[n]["chunk"],
                              labels=len(CONFIGS[n]["labels"]), ms_per_article=round(glab.ms_per_article(spans(n))),
                              note=CONFIGS[n]["note"]) for n in available()])


# ------------------------------------------------------------------ towns
def town_sweep(name, rows=None):
    return pd.DataFrame([dict(thr=t, **city_scores(spans(name), CONFIGS[name], t, rows)) for t in THRESHOLDS])


def best_thr(name, key="title_then_first"):
    sw = town_sweep(name, DEV)
    return float(sw.sort_values([key, "recall"], ascending=False).iloc[0]["thr"])


def town_table(key="title_then_first"):
    """Each configuration at the DEV threshold that maximises `key`, scored on TEST; gazetteer for reference."""
    rows = []
    for n in available():
        t = best_thr(n, key)
        rows.append(dict(config=n, thr=t, **city_scores(spans(n), CONFIGS[n], t, TEST)))
    rows.append(dict(config="gazetteer (no model)", thr=None, **gazetteer_scores(TEST)))
    return pd.DataFrame(rows)


def union_recall(name, thr, rows=None):
    """Gold town among GLiNER candidates, gazetteer candidates, or either."""
    rows = [a for a in (rows or TEST) if glab.gold_city(a)]
    g = n = u = 0
    for a in rows:
        gold = glab.gold_city(a)
        gl = set(glab.town_pick_rules(a, spans(name), CONFIGS[name], thr)[0])
        gz = set(glab.gazetteer_picks(a)[0])
        g += bool(gold & gl); n += bool(gold & gz); u += bool(gold & (gl | gz))
    k = len(rows)
    return dict(gliner=round(g / k, 3), gazetteer=round(n / k, 3), either=round(u / k, 3), n=k)


# ------------------------------------------------------------------ addresses
def gliner_best(name, thr):
    cfg = CONFIGS[name]

    def f(a):
        c = glab.address_spans(a, spans(name), cfg, thr)
        return max(c, key=lambda x: x[1])[0] if c else None
    return f


def gliner_first(name, thr):
    cfg = CONFIGS[name]

    def f(a):
        c = glab.address_spans(a, spans(name), cfg, thr)
        return c[0][0] if c else None
    return f


def regex_else_gliner(name, thr):
    g = gliner_best(name, thr)
    return lambda a: regex_address(a) or g(a)


def regex_boosted(name, thr, bonus, min_score=4):
    """The pipeline's scored candidates, + bonus x GLiNER score when GLiNER marks the same words as an address."""
    cfg = CONFIGS[name]

    def f(a):
        gl = glab.address_spans(a, spans(name), cfg, thr)
        best = None
        for text, sc in address_candidates(a["title"], a["text"], a["city"].split("/")[0] or None):
            hit = max([s for t, s, _, _ in gl if glab.addrlab.string_match(t, text)] or [0])
            total = sc + bonus * hit
            if best is None or total > best[1]:
                best = (text, total)
        return best[0] if best and best[1] >= min_score else None
    return f


def gliner_cued(name, thr):
    """GLiNER's best address span, but only among spans with a meeting cue just before them ('in', 'davanti a',
    'concentramento'...) or a protest word / clock time within 120 characters (the regex method's own signals)."""
    from pipeline.s7_geocode import CUES, EVENT, HOUR
    cfg = CONFIGS[name]

    def f(a):
        ok = []
        for text, sc, field, start in glab.address_spans(a, spans(name), cfg, thr):
            s = a[field]
            win = s[max(0, start - 120):start + len(text) + 120]
            if field == "title" or CUES.search(s[max(0, start - 45):start]) or EVENT.search(win) or HOUR.search(win):
                ok.append((text, sc))
        return max(ok, key=lambda x: x[1])[0] if ok else None
    return f


def gliner_shaped(name, thr, regex_first=True):
    """GLiNER spans that look like an address (start with a street word or a known building, the pipeline's own
    patterns); with regex_first the pipeline's choice wins when it has one."""
    from pipeline.s7_geocode import RE_STREET, RE_VENUE
    cfg = CONFIGS[name]

    def f(a):
        c = [(t, s) for t, s, _, _ in glab.address_spans(a, spans(name), cfg, thr) if RE_STREET.match(t) or RE_VENUE.match(t)]
        g = max(c, key=lambda x: x[1])[0] if c else None
        return (regex_address(a) or g) if regex_first else g
    return f


def regex_confirmed(name, thr):
    """The pipeline's choice, kept only if GLiNER also marks it as an address (precision first)."""
    cfg = CONFIGS[name]

    def f(a):
        r = regex_address(a)
        if r is None:
            return None
        gl = glab.address_spans(a, spans(name), cfg, thr)
        return r if any(glab.addrlab.string_match(t, r) for t, _, _, _ in gl) else None
    return f


def _pick(make, rows=DEV, grid=ADDR_THRESHOLDS):
    """Best parameter on DEV by acc."""
    res = [(address_scores(make(t), rows)["acc"], t) for t in grid]
    return max(res)[1]


def address_table():
    rows = [dict(method="pipeline regex (scored patterns, abstains)", config="-", param="-", **address_scores(regex_address))]
    for n in available():
        if not CONFIGS[n]["address"]:
            continue
        for label, make in (("GLiNER best span", lambda t, n=n: gliner_best(n, t)),
                            ("GLiNER first span", lambda t, n=n: gliner_first(n, t)),
                            ("GLiNER best span near a meeting cue", lambda t, n=n: gliner_cued(n, t)),
                            ("regex, else GLiNER", lambda t, n=n: regex_else_gliner(n, t)),
                            ("regex only if GLiNER agrees", lambda t, n=n: regex_confirmed(n, t)),
                            ("regex, else address-shaped GLiNER span", lambda t, n=n: gliner_shaped(n, t))):
            t = _pick(make)
            rows.append(dict(method=label, config=n, param=f"thr {t}", **address_scores(make(t))))
        grid = [(t, b) for t in (0.2, 0.4, 0.6) for b in (1, 2, 3, 4)]
        t, b = max((address_scores(regex_boosted(n, t, b), DEV)["acc"], (t, b)) for t, b in grid)[1]
        rows.append(dict(method="regex score + GLiNER bonus", config=n, param=f"thr {t}, bonus {b}",
                         **address_scores(regex_boosted(n, t, b))))
    return pd.DataFrame(rows)


def address_examples(f, rows=TEST, n=12, only_wrong=True):
    out = []
    for a in rows:
        p = f(a)
        ok = glab.addrlab.string_match(a["address"], p)
        if only_wrong and ok:
            continue
        out.append(dict(gold=a["address"] or "(none)", predicted=p, title=a["title"][:70]))
        if len(out) >= n:
            break
    return pd.DataFrame(out)
