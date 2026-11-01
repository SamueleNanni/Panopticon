"""Shared toolkit for evaluate_ideas.ipynb.

Data and splits, cached text features (spaCy, sentence embeddings), common models,
and one evaluation routine so every idea is scored the same way.

  TRAIN / TEST          train.csv (synthetic) and test.csv (real)
  FIT / DEV             TRAIN split 85/15: fit on FIT, tune thresholds/biases on DEV, never on TEST
  RVAL / RTEST          TEST split 30/70 (real): tune on RVAL, score on RTEST (evaluate(..., on="rtest"))
  evaluate(name, predict)              predict: list of titles -> list of labels
  evaluate_scores(name, score_fn)      score_fn: list of titles -> (n, 4) scores in LABELS order;
                                       per-class biases are tuned on DEV, then TEST is scored
  leaderboard()                        every saved result, best first
"""
import contextlib
import json
import pickle
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # Osint V3
sys.path.insert(0, str(ROOT))
from pipeline.text_utils import norm_key             # noqa: E402

CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
RESULTS = HERE / "results.json"
REAL_UNLABELED = HERE / "real_unlabeled.csv"
SEED = 0

LABELS = ["none", "manifestazione_corteo", "sciopero", "sitin_presidio_occupazione"]
SHORT = ["none", "manif", "sciop", "sitin"]
L2I = {l: i for i, l in enumerate(LABELS)}


# =============================================================================
# data
# =============================================================================
def _load(name):
    df = pd.read_csv(HERE / name, encoding="utf-8-sig")
    df["title"] = df["title"].astype(str).str.strip()
    return df


TRAIN = _load("train.csv")
TEST = _load("test.csv")
FIT, DEV = (d.reset_index(drop=True) for d in
            train_test_split(TRAIN, test_size=0.15, stratify=TRAIN["label"], random_state=SEED))
# real split of TEST for tuning: tune on RVAL (30%), report on RTEST (70%). Scores on RTEST are not comparable with TEST.
RVAL, RTEST = (d.reset_index(drop=True) for d in
               train_test_split(TEST, test_size=0.7, stratify=TEST["label"], random_state=SEED))
SPLITS = {"test": TEST, "rtest": RTEST}


def y_int(labels):
    """Labels -> class indices in LABELS order."""
    return np.array([L2I[l] for l in labels])


def summary():
    """One-screen overview of the data."""
    lines = []
    for name, df in [("FIT", FIT), ("DEV", DEV), ("TEST", TEST), (" RVAL", RVAL), (" RTEST", RTEST)]:
        c = df["label"].value_counts()
        lines.append(f"{name:5}{len(df):6,}   " + "  ".join(f"{s} {c.get(l, 0):>5,}" for s, l in zip(SHORT, LABELS)))
    real = f"{len(pd.read_csv(REAL_UNLABELED)):,} headlines" if REAL_UNLABELED.exists() else "not collected yet"
    lines.append(f"real unlabeled: {real}")
    return "\n".join(lines)


def collect_real_unlabeled(per_feed=200):
    """Read today's RSS feeds with pipeline S1 and keep headlines not in TRAIN or TEST.
    Unlabeled: mostly ordinary news, some protests. Used by the 'synthetic to real' ideas."""
    from pipeline.s1_feeds import load_feed_list, fetch_all_feeds, dedupe_titles
    df = dedupe_titles(fetch_all_feeds(load_feed_list(), per_feed=per_feed))
    seen = set(TRAIN["title"].map(norm_key)) | set(TEST["title"].map(norm_key))
    df = df[~df["title"].map(norm_key).isin(seen)].reset_index(drop=True)
    df.to_csv(REAL_UNLABELED, index=False, encoding="utf-8-sig")
    return df


def real_unlabeled():
    """Titles of the real unlabeled headlines (run collect_real_unlabeled() once first)."""
    if not REAL_UNLABELED.exists():
        raise FileNotFoundError("No real_unlabeled.csv: run the 'Real unlabeled headlines' cell once.")
    return pd.read_csv(REAL_UNLABELED, encoding="utf-8-sig")["title"].astype(str).tolist()


# =============================================================================
# caches: features are computed once per text; timing runs switch them off
# =============================================================================
_CACHE_ON = True


@contextlib.contextmanager
def no_cache():
    """Inside this block every TextCache recomputes, so speed measurements are honest."""
    global _CACHE_ON
    old, _CACHE_ON = _CACHE_ON, False
    try:
        yield
    finally:
        _CACHE_ON = old


class TextCache:
    """text -> value. compute(list of texts) -> list of values, called only for missing texts.
    disk=True keeps the values in cache/<name>.pkl between sessions."""

    def __init__(self, name, compute, disk=False):
        self.compute = compute
        self.path = CACHE / f"{name}.pkl" if disk else None
        self.data = pickle.loads(self.path.read_bytes()) if self.path and self.path.exists() else {}

    def __call__(self, texts):
        texts = list(texts)
        if not _CACHE_ON:
            return list(self.compute(texts))
        todo = list(dict.fromkeys(t for t in texts if t not in self.data))
        if todo:
            self.data.update(zip(todo, self.compute(todo)))
            if self.path:
                self.path.write_bytes(pickle.dumps(self.data))
        return [self.data[t] for t in texts]


# =============================================================================
# text features
# =============================================================================
WORD_RE = re.compile(r"\w+(?:[-']\w+)*")
# word stems of the protest vocabulary, all classes together
TRIGGER_RE = re.compile(r"manifest|corte[oi]$|protest|flash|fiaccolat|sfil[aeio]|marci[ae]|mobilitaz|scioper|"
                        r"presidi|sit-in|occup|picchett|accampa|blocc", re.I)
NEGATIONS = {"no", "non", "niente", "stop", "scongiurato", "scongiurata", "revocato", "revocata", "sospeso",
             "sospesa", "annullato", "annullata", "rinviato", "rinviata", "differito", "differita"}


def words(text):
    """Lowercase word tokens (keeps 'sit-in', "dell'")."""
    return WORD_RE.findall(text.lower())


_NLP = None


def nlp():
    """spaCy Italian pipeline, loaded once."""
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("it_core_news_md")
    return _NLP


docs = TextCache("spacy_docs", lambda texts: list(nlp().pipe(texts, batch_size=256)))   # memory only


def _is_word(tok):
    return re.search(r"[^\W\d_]", tok.text) is not None


def word_lemmas(texts):
    """Per text: [(word, lemma), ...] lowercase, words only."""
    return [[(t.text.lower(), t.lemma_.lower()) for t in d if _is_word(t)] for d in docs(texts)]


def lemmas(texts, content=False):
    """Per text: lowercase lemmas; content=True drops stop words."""
    return [[t.lemma_.lower() for t in d if _is_word(t) and not (content and t.is_stop)] for d in docs(texts)]


EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_ST, _EMB = {}, {}


def embed(texts, model=EMB_MODEL):
    """Sentence embeddings, L2-normalised, cached on disk."""
    if model not in _EMB:
        def compute(ts, model=model):
            if model not in _ST:
                from sentence_transformers import SentenceTransformer
                _ST[model] = SentenceTransformer(model, device="cpu")
            return list(_ST[model].encode(ts, batch_size=64, normalize_embeddings=True, show_progress_bar=False))
        _EMB[model] = TextCache("emb_" + model.split("/")[-1], compute, disk=True)
    return np.vstack(_EMB[model](texts)).astype(np.float32)


# keyword rules of 0_Input_Aggregator (first match wins): the baseline every idea must beat
KEYWORDS = [("flash mob", "manifestazione_corteo"), ("flashmob", "manifestazione_corteo"),
            ("sit-in", "sitin_presidio_occupazione"), ("sit in", "sitin_presidio_occupazione"),
            ("sciopero", "sciopero"), ("corteo", "manifestazione_corteo"),
            ("presidio", "sitin_presidio_occupazione"), ("manifestazione", "manifestazione_corteo"),
            ("occupazione", "sitin_presidio_occupazione"), ("protesta", "manifestazione_corteo")]


def keyword_label(title):
    t = title.lower()
    return next((c for k, c in KEYWORDS if k in t), "none")


# =============================================================================
# common models and score helpers
# =============================================================================
def text_lr(C=4.0):
    """The known reference: TF-IDF word 1-2 grams + char 3-5 grams, logistic regression."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    return make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        LogisticRegression(max_iter=3000, C=C))


def proba(model, X):
    """predict_proba with columns in LABELS order (sklearn sorts classes alphabetically)."""
    P = model.predict_proba(X)
    return P[:, [list(model.classes_).index(l) for l in LABELS]]


def log_proba(model, X):
    return np.log(np.clip(proba(model, X), 1e-12, 1.0))


def to_labels(S):
    """(n, 4) scores -> labels (argmax)."""
    return np.array(LABELS)[np.asarray(S).argmax(1)]


def knn_votes(sim, y_train, k=15):
    """Similarity matrix (queries x train) -> (n, 4) votes: sum of the top-k similarities per class."""
    sim = sim.toarray() if hasattr(sim, "toarray") else np.asarray(sim)
    k = min(k, sim.shape[1])
    yi = y_int(y_train)
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    top = np.maximum(np.take_along_axis(sim, idx, 1), 0)
    V = np.zeros((sim.shape[0], 4))
    for c in range(4):
        V[:, c] = np.where(yi[idx] == c, top, 0).sum(1)
    return V


def saerens_em(P, prior_train, iters=200, tol=1e-6):
    """Estimate class priors of an unlabeled set from model probabilities P (Saerens et al. 2002)."""
    prior_train = np.asarray(prior_train, float)
    prior = prior_train.copy()
    for _ in range(iters):
        Q = P * (prior / prior_train)
        Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        if np.abs(new - prior).max() < tol:
            break
        prior = new
    return prior


def _mf1_int(yi, pi):
    cm = np.bincount(yi * 4 + pi, minlength=16).reshape(4, 4)
    tp = np.diag(cm)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.divide(2 * tp, den, out=np.zeros(4), where=den > 0).mean()


def macro_f1(y, p):
    return float(_mf1_int(y_int(y), y_int(p)))


def tune_bias(S, y, rounds=3, steps=41):
    """Per-class additive biases (none fixed at 0) that maximise macro-F1 on (S, y)."""
    S = np.clip(np.nan_to_num(np.asarray(S, float), nan=0, neginf=-1e6, posinf=1e6), -1e6, 1e6)
    yi = y_int(y)
    finite = S[np.abs(S) < 1e5]
    grid = np.linspace(-3, 3, steps) * (finite.std() if finite.size and finite.std() > 0 else 1.0)
    b = np.zeros(4)
    best = _mf1_int(yi, S.argmax(1))
    for _ in range(rounds):
        for c in range(1, 4):
            for g in grid:
                bb = b.copy()
                bb[c] = g
                f = _mf1_int(yi, (S + bb).argmax(1))
                if f > best + 1e-9:
                    best, b = f, bb
    return b


# =============================================================================
# evaluation
# =============================================================================
def _bootstrap(yi, pi, n=1000):
    rng = np.random.default_rng(SEED)
    vals = [_mf1_int(yi[i], pi[i]) for i in (rng.integers(0, len(yi), len(yi)) for _ in range(n))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _per_class(yi, pi):
    cm = np.bincount(yi * 4 + pi, minlength=16).reshape(4, 4)
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(4), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(4), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(4), where=(prec + rec) > 0)
    return cm, prec, rec, f1


def _load_results():
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}


def evaluate(name, predict, dev_pred=None, dev=True, notes="", timing_n=50, show_confusion=True, extra=None, on="test"):
    """Score predict (titles -> labels) on TEST, save the result, print a compact report.
    dev_pred: DEV predictions if already computed; dev=False skips DEV (for slow models).
    on="rtest": score on the real hold-out RTEST instead (for models tuned on RVAL)."""
    titles, y = SPLITS[on]["title"].tolist(), SPLITS[on]["label"].values
    p = np.asarray(predict(titles))
    bad = set(p) - set(LABELS)
    assert not bad, f"unknown labels: {bad}"
    # speed: a spread sample (protests and none), caches off
    sample = titles[:: max(1, len(titles) // timing_n)][:timing_n]
    with no_cache():
        predict(sample[:2])                    # warm-up: one-time model loading is not per-headline cost
        t0 = time.perf_counter()
        predict(sample)
        ms = (time.perf_counter() - t0) / len(sample) * 1000
    if dev_pred is None and dev:
        dev_pred = predict(DEV["title"].tolist())
    yi, pi = y_int(y), y_int(p)
    cm, prec, rec, f1 = _per_class(yi, pi)
    lo, hi = _bootstrap(yi, pi)
    res = dict(name=name, on=on, macro_f1=round(float(f1.mean()), 4), ci=[round(lo, 4), round(hi, 4)],
               dev_macro_f1=None if dev_pred is None else round(macro_f1(DEV["label"].values, np.asarray(dev_pred)), 4),
               ms_per_headline=round(ms, 3), f1=dict(zip(LABELS, f1.round(4).tolist())),
               recall=dict(zip(LABELS, rec.round(4).tolist())), precision=dict(zip(LABELS, prec.round(4).tolist())),
               confusion=cm.tolist(), notes=notes, extra=extra or {}, saved=datetime.now().isoformat(timespec="seconds"))
    allres = _load_results()
    allres[name] = res
    RESULTS.write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")
    _print(res, show_confusion)
    return res


def evaluate_scores(name, score_fn, tune=True, tune_on="dev", **kw):
    """score_fn: titles -> (n, 4) scores. Biases are tuned on DEV (synthetic), then TEST is scored.
    tune_on="rval": tune the biases on the real RVAL instead and score on RTEST."""
    S_dev = np.asarray(score_fn(DEV["title"].tolist()), float)
    if tune_on == "rval":
        kw.setdefault("on", "rtest")
        b = tune_bias(np.asarray(score_fn(RVAL["title"].tolist()), float), RVAL["label"].values) if tune else np.zeros(4)
    else:
        b = tune_bias(S_dev, DEV["label"].values) if tune else np.zeros(4)

    def predict(titles):
        return to_labels(np.asarray(score_fn(titles), float) + b)

    extra = dict(kw.pop("extra", {}) or {}, bias=b.round(4).tolist())
    return evaluate(name, predict, dev_pred=to_labels(S_dev + b), extra=extra, **kw)


def _print(r, show_confusion=True):
    dev = "  –  " if r["dev_macro_f1"] is None else f"{r['dev_macro_f1']:.3f}"
    head = r["name"] + ("  [on RTEST]" if r.get("on") == "rtest" else "")
    print(f"━━ {head} " + "━" * max(3, 70 - len(head)))
    print(f"macro-F1 {r['macro_f1']:.3f}  [{r['ci'][0]:.3f}–{r['ci'][1]:.3f}]   dev {dev}   "
          f"{r['ms_per_headline']:.2f} ms/headline")
    print("            " + "".join(f"{s:>8}" for s in SHORT))
    for k in ("f1", "precision", "recall"):
        print(f"{k:12}" + "".join(f"{r[k][l]:8.2f}" for l in LABELS))
    if show_confusion:
        print("confusion (rows = true, cols = predicted)")
        print("            " + "".join(f"{s:>8}" for s in SHORT))
        for s, row in zip(SHORT, r["confusion"]):
            print(f"{s:12}" + "".join(f"{v:8d}" for v in row))
    if r["notes"]:
        print("note:", r["notes"])


def rval_f1(score_fn, S=None):
    """Tuning objective: macro-F1 on the real RVAL after tuning per-class biases on it. Pass S to skip scoring."""
    S = np.asarray(score_fn(RVAL["title"].tolist()) if S is None else S, float)
    y = RVAL["label"].values
    return macro_f1(y, to_labels(S + tune_bias(S, y, rounds=2, steps=31)))


def leaderboard():
    """Every saved result, best macro-F1 first."""
    rows = []
    for r in _load_results().values():
        rows.append({"approach": r["name"], "scored on": r.get("on", "test"), "macro-F1": r["macro_f1"], "95% CI": f"{r['ci'][0]:.3f}–{r['ci'][1]:.3f}",
                     "dev F1": r["dev_macro_f1"], "ms/headline": r["ms_per_headline"],
                     **{f"F1 {s}": r["f1"][l] for s, l in zip(SHORT, LABELS)}})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("macro-F1", ascending=False).reset_index(drop=True)


def details(name):
    """Print a saved result again."""
    _print(_load_results()[name])


def forget(name):
    """Remove a saved result."""
    r = _load_results()
    r.pop(name, None)
    RESULTS.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")


# =============================================================================
# ensemble members: fit(titles, labels) -> score_fn(titles) -> (n, 4) log-probs
# =============================================================================
SHAPE_DETECT = {k: re.compile(v, re.I) for k, v in {           # the C3 detectors
    "span":       r"\b\d+\s?ore\b|intera giornata|mezza giornata|dalle (ore )?\d+[.:]?\d* alle|\bturno\b|fino a (mezzanotte|sera)",
    "route":      r"\bda piazza\b.*\ba\b|\bfino a\b|\bsfil\w+ per\b|\bpercorso\b|\bpartenza da\b|\bcorteo da\b",
    "fixed":      r"davanti a(l|lla|i|gli|lle|ll')?\b|\bsotto (il|la|al|alla|palazzo)\b|di fronte a|\bpresso\b|ai cancelli|\bin piazza\b",
    "days":       r"da \d+ giorni|da giorni|\bnotte\b|\btende\b|accampa|ad oltranza|a oltranza",
    "occupied":   r"\boccupat\w*|\boccupazion\w*",
    "actor":      r"lavorator|student|sindacat|operai|dipendent|comitat|cittadin|genitor|docent|insegnant|medic|infermier|tassist|"
                  r"attivist|manifestant|resident|collettiv|agricoltor|pension|precari|rider|cobas|cgil|cisl|uil|usb",
    "claim":      r"\bcontro\b|per chiedere|chiedono|in difesa|\bno a(l|lla|i)?\b|per la palestina|per gaza|solidariet|\bstop a\b|per il clima",
    "sector":     r"trasport|\btren|ferrovi|\bbus\b|metro|\btpl\b|\bvol[oi]\b|aere|aeroport|sanit|ospedal|scuol|metalmeccanic|\bport[oi]\b|"
                  r"logistic|commerci|pubblico impiego|statali|benzinai|\btaxi\b",
    "strike_w":   r"scioper|astension|braccia incrociate|incroci\w* le braccia",
    "march_w":    r"corte[oi]|manifestazion|sfil|marcia|fiaccolat|flash ?mob|protest|mobilitaz",
    "sit_w":      r"presidi|sit-? ?in|picchett|occup",
    "negation":   r"revocat|sospes|scongiurat|annullat|rinviat|differit",
    "question":   r"\?\s*$",
    "future_day": r"\b(lunedì|martedì|mercoledì|giovedì|venerdì|sabato|domenica|domani|oggi)\b",
}.items()}


def shape_features(titles):
    """(n, 14) 0/1 matrix: which C3 event-shape detectors fire."""
    return np.array([[int(bool(rx.search(t))) for rx in SHAPE_DETECT.values()] for t in titles], float)


def fit_tfidf(titles, labels):
    m = text_lr().fit(list(titles), list(labels))
    return lambda T: log_proba(m, list(T))


def fit_shape(titles, labels):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                           verbose=-1, random_state=SEED).fit(shape_features(titles), list(labels))
    return lambda T: log_proba(m, shape_features(T))


def fit_embed_lr(titles, labels):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(max_iter=3000, C=4.0).fit(embed(list(titles)), list(labels))
    return lambda T: log_proba(m, embed(list(T)))


def fit_keyword(titles, labels):
    """Not trained: the keyword rules as one-hot log scores."""
    def score(T):
        S = np.full((len(T), 4), np.log(1e-3))
        S[np.arange(len(T)), y_int([keyword_label(t) for t in T])] = 0.0
        return S
    return score


MEMBERS = {"tfidf": fit_tfidf, "shape": fit_shape, "emb": fit_embed_lr, "kw": fit_keyword}


def oof_scores(fit, titles, labels, k=5):
    """Out-of-fold scores on the training titles (for stacking): each row is scored by a model that never saw it."""
    from sklearn.model_selection import StratifiedKFold
    titles, labels = np.asarray(list(titles), object), np.asarray(list(labels), object)
    S = np.zeros((len(titles), 4))
    for tr, va in StratifiedKFold(k, shuffle=True, random_state=SEED).split(titles, labels):
        S[va] = fit(titles[tr], labels[tr])(list(titles[va]))
    return S
