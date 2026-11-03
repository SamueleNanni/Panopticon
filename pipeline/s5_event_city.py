"""Stage 5: which of the comuni named in an article is the place of the protest.

    city_model = load_city_model()                    # trains once (seconds) and saves, then loads
    articles   = add_event_city(articles, city_model, gaz)   # adds event_city, city_rule

Rule, per article:
  1. a comune named in the title wins (first one in the title);
  2. otherwise each comune mention in the body is scored by a logistic regression and the best comune wins;
  3. no Italian comune found at all -> event_city stays empty and s7 falls back to s4's candidates.
Comuni are found with the gazetteer finder (s4_gazetteer.py), whatever s4 method made the candidates.

The classifier follows Tanev & De Longueville (CASE 2023): the +-10 tokens around the masked mention (TF-IDF),
plus 12 features: position, first sentence, sentence index, comune also in title, repeats, first mention of the
comune, order of first appearance, population, metonymy / origin cues (Gritta et al.), street-like context.
Trained on the articles of multi-event_extraction/data/gold.txt that have an event comune (1,212 mentions,
827 of them event places). Evaluation (event city/README.txt): articles with 2+ comuni, 5-fold CV 0.856 vs
0.728 for the old first-body-comune rule; 34 fresh daily-run articles 0.912 vs 0.765. About 6 ms per article
(mostly finding the comuni; the classifier itself < 1 ms).
Known risk: the gazetteer finder can take a surname or phrase for a comune ("Pablo Iglesias", "America Latina"),
and an article about a foreign protest that names an Italian comune in passing gets pinned there. Accepted:
the feeds are Italian and such articles are rare.
"""
import math
import pickle
import re
from collections import Counter

import numpy as np

from .config import ROOT, RUNS_DIR
from .s4_gazetteer import find_place_spans

MODEL_PATH = RUNS_DIR / "event_city_model.pkl"
GOLD_DIR = ROOT / "multi-event_extraction" / "data"        # data.csv (texts) + gold.txt (event comuni)
SEED = 0

TOK = re.compile(r"[\wÀ-ÿ']+|[^\w\s]")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý\"«“])|\n+")
# metonymy / associative cues: the place stands for an institution ("governo di Roma"), or reacts ("Roma risponde")
METO_BEFORE = re.compile(r"(governo|ministero|ministr[oa]|palazzo chigi|viminale|parlamento|senato|procura|tribunale|"
                         r"universit[aà]|sindaco|prefett[oa]|questore|vescovo|giunta|regione|comune|squadra|calcio)\s+"
                         r"(?:\w+\s+){0,2}(?:di|del|della|da)?\s*$", re.I)
METO_AFTER = re.compile(r"^\s*(risponde|replica|decide|annuncia|ha deciso|chiede|vieta|approva|attacca|tace)", re.I)
ORIGIN = re.compile(r"\b(partit[ioe]|arrivat[ioe]|provenient[ie]|giunt[ie]|venut[ie]|anche)\s+(?:da|di)\s*$", re.I)
STREET = re.compile(r"(?:via|piazza|corso|viale)\s+\w*\s*$", re.I)
FEATURES = ["pos_rel", "first_sent", "sent_idx", "in_title", "n_mentions", "first_of_code", "code_rank", "log_pop",
            "meto_before", "meto_after", "origin", "street_like"]


def mentions(title, text, gaz):
    """Comune mentions in the body: list of {code, window, f} (f = the FEATURES values)."""
    text = text or ""
    sent_ends = [m.end() for m in SENT.finditer(text)]
    spans = find_place_spans(text, gaz)
    title_codes = {c for _, _, c in find_place_spans(title or "", gaz)}
    count = Counter(c for _, _, c in spans)
    order = list(dict.fromkeys(c for _, _, c in spans))
    out, seen = [], set()
    for s, e, c in spans:
        left = TOK.findall(text[max(0, s - 120):s])[-10:]
        right = TOK.findall(text[e:e + 120])[:10]
        before, after = text[max(0, s - 40):s], text[e:e + 30]
        f = [s / max(1, len(text)), float(not sent_ends or s < sent_ends[0]), math.log1p(sum(x <= s for x in sent_ends)),
             float(c in title_codes), math.log1p(count[c]), float(c not in seen), math.log1p(order.index(c)),
             math.log10(1 + gaz.comuni[c]["pop"]),
             float(bool(METO_BEFORE.search(before))), float(bool(METO_AFTER.search(after))),
             float(bool(ORIGIN.search(before))), float(bool(STREET.search(before)))]
        seen.add(c)
        out.append(dict(code=c, window=" ".join(left + ["LOC"] + right).lower(), f=f))
    return out


class CityModel:
    """TF-IDF of the mention window + standardised features -> logistic regression P(event city)."""

    def __init__(self, vec, mu, sd, lr):
        self.vec, self.mu, self.sd, self.lr = vec, mu, sd, lr

    def _X(self, ms):
        from scipy.sparse import hstack, csr_matrix
        F = (np.array([m["f"] for m in ms]) - self.mu) / self.sd
        return hstack([self.vec.transform([m["window"] for m in ms]), csr_matrix(F)]).tocsr()

    def best_code(self, ms):
        """Mentions -> comune code with the highest mention score."""
        if len({m["code"] for m in ms}) == 1:
            return ms[0]["code"]
        best = {}
        for m, p in zip(ms, self.lr.predict_proba(self._X(ms))[:, 1]):
            best[m["code"]] = max(best.get(m["code"], 0.0), p)
        return max(best, key=best.get)

    def pick(self, title, text, gaz):
        """Title comune, else classifier -> (comune code or None, rule used: 'title' | 'classifier' | None)."""
        in_title = [c for _, _, c in find_place_spans(title or "", gaz)]
        if in_title:
            return in_title[0], "title"
        ms = mentions(title, text, gaz)
        return (self.best_code(ms), "classifier") if ms else (None, None)


def _gold_codes(name, gaz):
    """Gold place name(s) 'A/B' -> comune codes; '-' and '?' (no comune) -> empty set."""
    codes = set()
    for alt in name.split("/"):
        com = gaz.comune_of(gaz.find_city(alt.strip())) if alt.strip() not in ("-", "?") else None
        if com:
            codes.add(com["a3"])
    return codes


def training_data(gaz):
    """Mentions and labels (1 = the mention's comune is a gold event comune) from multi-event_extraction/data."""
    import pandas as pd
    texts = pd.read_csv(GOLD_DIR / "data.csv").fillna("").set_index("aid")
    W, F, y = [], [], []
    for line in open(GOLD_DIR / "gold.txt", encoding="utf-8"):
        if not line[:1].isdigit():
            continue
        aid, _, events = line.rstrip("\n").split("|")
        gold = set().union(*[_gold_codes(e.split("@")[0], gaz) for e in events.split(";") if e]) if events else set()
        if not gold:
            continue
        row = texts.loc[int(aid)]
        for m in mentions(row["title"], row["text"], gaz):
            W.append(m["window"]); F.append(m["f"]); y.append(int(m["code"] in gold))
    return W, np.array(F), np.array(y)


def train_city_model(gaz, path=MODEL_PATH):
    """Fit the mention classifier on the multi-event gold and save it."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import hstack, csr_matrix
    W, F, y = training_data(gaz)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(W)
    mu, sd = F.mean(0), F.std(0) + 1e-9
    X = hstack([vec.transform(W), csr_matrix((F - mu) / sd)]).tocsr()
    lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=SEED).fit(X, y)
    model = CityModel(vec, mu, sd, lr)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return model


def load_city_model(path=MODEL_PATH, gaz=None):
    """Load the saved classifier; train it first if the file is missing (needs the gazetteer)."""
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    if gaz is None:
        from .s7_geocode import load_gazetteer
        gaz = load_gazetteer()
    return train_city_model(gaz, path)


def add_event_city(df, model, gaz):
    """DataFrame with title and text -> same DataFrame with event_city (comune name or None) and city_rule."""
    picks = [model.pick(t, x, gaz) for t, x in zip(df["title"], df["text"])]
    return df.assign(event_city=[gaz.comuni[c]["name"] if c else None for c, _ in picks],
                     city_rule=[r for _, r in picks])
