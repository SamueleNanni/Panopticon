"""The multi-event splitter (L2 in evaluate_multi_event.ipynb), packaged for the showcase notebook.

    from splitter import Splitter, make_row
    sp = Splitter.train()                           # trains on DEV (gold.txt), ~2 s
    sp.split(make_row(title, text, "2026-10-30"))   # -> list of events (dicts)

How it works
  1 candidates  every (comune, date) that a protest sentence points to (melab.candidates)
  2 router      LightGBM on document features: none / single / multi
  3 filter      logistic regression on candidate features: is this (comune, date) a real event?
  4 per event   its own sentences -> its own start hour (the H1 rule of pipeline/s6)
"""
import math
import re
from collections import Counter
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import melab
from melab import DEV, GAZ, Row, candidates, comune_name, doc_date, units
from pipeline.s6_date_time import MONTHS, extract_hour, parse_published

STRONG = re.compile(r"\bcorte[oi]\b|presidi[oa]?\b|presìdi|sit-?in|flash.?mob|fiaccolat|manifestazion|sciopero|"
                    r"concentramento|ritrovo|\bmarcia\b", re.I)
HOUR = re.compile(r"\b(?:ore|alle|dalle)\s*\d{1,2}(?:[.:]\d\d)?", re.I)
PAST_BG = re.compile(r"\b(?:anno scorso|l'anno|nel 20[0-2]\d|anni fa|mesi fa|lo scorso anno)\b", re.I)
CAL = re.compile(r"scioperi\b|calendario|tutte le date|le date|settimana dal|città coinvolte|mese|elenco|"
                 r"in diverse città|in tutta italia|piazze|mappa|cortei in|proteste in italia|dove e quando", re.I)
# every month and abbreviation the date parser knows (the list once had only Sep-Nov, the months of the gold data)
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
LISTLINE = re.compile(r"^\s*(?:[-•–]\s|\d{1,2}\s+(?:" + _MONTH + r")\b|"
                      r"(?:luned|marted|mercoled|gioved|venerd|sabato|domenica))", re.I | re.M)


def make_row(title, text, published):
    """Any article -> a Row the splitter can read (published: 'YYYY-MM-DD' or an RSS date)."""
    return Row(aid=-1, title=title, text=text, pub=parse_published(published), origin="user", cls="1", events=[])


def first_place(r):
    for u in units(r):
        if u["places"]:
            return u["places"][0]
    return None


def cand_feats(r, key, c):
    us = units(r)
    place, d = key
    pc = Counter(p for u in us for p in u["places"])
    sents = [us[k]["s"] for k in c["sents"]]
    dd, how = doc_date(r)
    days = (date.fromisoformat(d) - r.pub).days if d and r.pub else 0
    cands = candidates(r)
    votes = Counter(x for u in us for x in u["dates"])
    return dict(
        n=c["n"], log_n=math.log1p(c["n"]), explicit_place=c["explicit_place"], explicit_date=c["explicit_date"],
        both=c["both"], title=int(c["title"]), first=min(c["first"], 30), first_rel=c["first"] / max(1, len(us)),
        nat=c["nat"], is_dash=int(place == "-"), n_cands=c["n_cands"], n_trig=c["n_trig"],
        n_places=len({k[0] for k in cands}), n_dates=len({k[1] for k in cands}),
        place_mentions=pc.get(place, 0), place_share=pc.get(place, 0) / max(1, sum(pc.values())),
        place_is_first=int(place == first_place(r)), place_in_title=int(place in us[0]["places"]),
        log_pop=math.log10(GAZ.comuni[place]["pop"] + 1) if place in GAZ.comuni else 0,
        date_is_doc=int(d == dd), date_mentioned=int(how == "mention"), days=days, past=int(days < 0),
        date_votes=votes.get(date.fromisoformat(d), 0) if d else 0,
        date_in_title=int(bool(d) and any(x.isoformat() == d for x in us[0]["dates"])),
        strong=sum(bool(STRONG.search(s)) for s in sents), hour=sum(bool(HOUR.search(s)) for s in sents),
        past_bg=sum(bool(PAST_BG.search(s)) for s in sents),
        rank_n=sorted([v["n"] for v in cands.values()], reverse=True).index(c["n"]))


def doc_feats(r):
    us = units(r)
    cands = candidates(r)
    exp = [k for k, c in cands.items() if c["explicit_place"] and k[0] != "-"]
    return dict(
        n_cands=len(cands), n_places=len({k[0] for k in cands}), n_dates=len({k[1] for k in cands}),
        n_exp=len(exp), n_exp_places=len({k[0] for k in exp}), n_exp_dates=len({k[1] for k in exp}),
        n_trig=sum(u["trig"] for u in us), n_sent=len(us), trig_share=sum(u["trig"] for u in us) / len(us),
        n_nat=sum(u["nat"] for u in us), title_cal=int(bool(CAL.search(r.title))),
        text_cal=len(CAL.findall(r.text[:3000])), list_lines=len(LISTLINE.findall(r.text)),
        title_places=len(set(us[0]["places"])), title_dates=len(set(us[0]["dates"])),
        all_dates=len({d for u in us for d in u["dates"]}), all_places=len({p for u in us for p in u["places"]}),
        log_len=math.log1p(len(r.text)), nodate=int(doc_date(r)[1] == "published"))


def label(r, key):
    return int(any(("?" in codes or key[0] in codes) and (gd == "?" or gd == key[1]) for codes, gd in r.events))


class Splitter:
    def __init__(self, filt, cols, router, thr_multi=0.4, none_floor=0.7):
        self.filt, self.cols, self.router = filt, cols, router
        self.thr_multi, self.none_floor = thr_multi, none_floor

    @classmethod
    def train(cls, rows=DEV):
        X, y = [], []
        for r in rows:
            if r.cls == "C":           # calendar gold lists are incomplete
                continue
            for k, c in candidates(r).items():
                X.append(cand_feats(r, k, c))
                y.append(label(r, k))
        X = pd.DataFrame(X)
        filt = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(X, np.array(y))
        router = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=8, min_child_samples=8,
                                    class_weight="balanced", random_state=0, verbose=-1)
        router.fit(pd.DataFrame([doc_feats(r) for r in rows]).values, np.array([r.route for r in rows]))
        return cls(filt, list(X.columns), router)

    def route(self, r):
        p = self.router.predict_proba(pd.DataFrame([doc_feats(r)]).values)[0]
        return {str(c): round(float(x), 2) for c, x in zip(self.router.classes_, p)}

    def scored(self, r):
        """All candidates with the filter's probability, best first (a DataFrame)."""
        cands = candidates(r)
        if not cands:
            return pd.DataFrame(columns=["comune", "date", "p_event", "sentences", "named_here"])
        keys = list(cands)
        p = self.filt.predict_proba(pd.DataFrame([cand_feats(r, k, cands[k]) for k in keys])[self.cols])[:, 1]
        df = pd.DataFrame(dict(key=keys, comune=[comune_name(k[0]) if k[0] != "-" else "- (national)" for k in keys],
                               date=[k[1] for k in keys], p_event=p.round(2),
                               sentences=[cands[k]["n"] for k in keys], named_here=[cands[k]["explicit_place"] for k in keys]))
        return df.sort_values("p_event", ascending=False).reset_index(drop=True)

    def split(self, r):
        """-> list of events: comune, date, start hour, province, the sentences that describe it."""
        probs = self.route(r)
        route = max(probs, key=probs.get)
        df = self.scored(r)
        if df.empty:
            p, d = first_place(r), doc_date(r)[0]
            keys = [(p, d)] if p and route != "none" else []
        elif route == "none":
            keys = list(df.key[:1]) if df.p_event[0] >= self.none_floor else []
        elif route == "single":
            keys = list(df.key[:1])
        else:
            keys = list(df.key[df.p_event >= self.thr_multi]) or list(df.key[:1])
        us = units(r)
        cands = candidates(r)
        events = []
        for k in keys:
            sents = [us[i]["s"] for i in cands[k]["sents"]] if k in cands else [r.title]
            events.append(dict(comune=comune_name(k[0]) if k[0] != "-" else "-",
                               province=GAZ.comuni[k[0]]["a2"] if k[0] in GAZ.comuni else "",
                               date=k[1], hour=own_hour(k[0], sents), route=route, sentences=sents))
        return events


def own_hour(code, sents):
    """Start hour of one event: in a sentence naming several places, only the stretch from this place's name to
    the next place's name counts ('Roma, dalle 10 ...; Napoli, dalle 11.30' -> Roma 10, Napoli 11)."""
    for s in sents:
        spots = melab.find_places(s)
        mine = [i for i, (_, c) in enumerate(spots) if c == code]
        if len({c for _, c in spots}) <= 1:              # one place (or none): the whole sentence is this event's
            h = extract_hour("", s)
        elif mine:
            start = spots[mine[0]][0]
            end = spots[mine[0] + 1][0] if mine[0] + 1 < len(spots) else len(s)
            h = extract_hour("", s[start:end])
        else:
            h = None
        if h:
            return h
    return None
