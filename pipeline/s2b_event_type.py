"""Stage 2b: protest type from the title, and drop non-protests before downloading anything.

    type_model = load_type_model()                  # trains once (seconds) and saves, then loads
    pos = add_event_type(pos, type_model)           # adds event_type
    pos = drop_non_protests(pos)                    # keeps event_type != "none"

Classes: none | manifestazione_corteo (incl. protesta, flash mob) | sciopero | sitin_presidio_occupazione.
Model (chosen in protest classifier/): TF-IDF logistic regression + LightGBM on 14 event-shape detectors,
log-probabilities added, per-class biases tuned on the synthetic DEV split.
Real test titles: macro-F1 0.901, about 0.3 ms per title. Trained on synthetic titles only.
"""
import pickle
import re

import numpy as np
import pandas as pd

from .config import ROOT, RUNS_DIR

LABELS = ["none", "manifestazione_corteo", "sciopero", "sitin_presidio_occupazione"]
TRAIN_CSV = ROOT / "protest classifier" / "train.csv"
MODEL_PATH = RUNS_DIR / "event_type_g1b.pkl"
SEED = 0

# event-shape detectors: how the event is described (duration, route, fixed place...), not just its keyword
SHAPE_DETECT = {k: re.compile(v, re.I) for k, v in {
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
    """(n, 14) 0/1 matrix: which detectors fire."""
    return np.array([[int(bool(rx.search(t))) for rx in SHAPE_DETECT.values()] for t in titles], float)


def _log_proba(model, X):
    """Log-probabilities with columns in LABELS order (sklearn sorts classes alphabetically)."""
    P = model.predict_proba(X)[:, [list(model.classes_).index(l) for l in LABELS]]
    return np.log(np.clip(P, 1e-12, 1.0))


def _macro_f1(yi, pi):
    cm = np.bincount(yi * 4 + pi, minlength=16).reshape(4, 4)
    tp = np.diag(cm)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.divide(2 * tp, den, out=np.zeros(4), where=den > 0).mean()


def _tune_bias(S, yi, rounds=3, steps=41):
    """Per-class additive biases (none fixed at 0) that maximise macro-F1 on (S, yi)."""
    grid = np.linspace(-3, 3, steps) * S[np.abs(S) < 1e5].std()
    b, best = np.zeros(4), _macro_f1(yi, S.argmax(1))
    for _ in range(rounds):
        for c in range(1, 4):
            for g in grid:
                bb = b.copy()
                bb[c] = g
                f = _macro_f1(yi, (S + bb).argmax(1))
                if f > best + 1e-9:
                    best, b = f, bb
    return b


class TypeModel:
    """TF-IDF LR + shape LightGBM, scores added, plus per-class biases."""

    def __init__(self, tfidf, shape, bias):
        self.tfidf, self.shape, self.bias = tfidf, shape, np.asarray(bias, float)

    def scores(self, titles):
        titles = [str(t).strip() for t in titles]
        return _log_proba(self.tfidf, titles) + _log_proba(self.shape, shape_features(titles)) + self.bias

    def predict(self, titles):
        return np.array(LABELS)[self.scores(titles).argmax(1)] if len(titles) else np.array([], dtype=object)


def train_type_model(path=MODEL_PATH):
    """Fit the type model on the synthetic titles (85% fit, 15% to tune the biases) and save it."""
    import lightgbm as lgb
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline, make_union

    df = pd.read_csv(TRAIN_CSV, encoding="utf-8-sig")
    df["title"] = df["title"].astype(str).str.strip()
    fit, dev = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=SEED)
    tfidf = make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        LogisticRegression(max_iter=3000, C=4.0)).fit(fit["title"].tolist(), fit["label"].tolist())
    shape = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                               verbose=-1, random_state=SEED).fit(shape_features(fit["title"]), fit["label"].tolist())
    model = TypeModel(tfidf, shape, np.zeros(4))
    yi = np.array([LABELS.index(l) for l in dev["label"]])
    model.bias = _tune_bias(model.scores(dev["title"].tolist()), yi)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return model


def load_type_model(path=MODEL_PATH):
    """Load the saved model; train and save it first if there is none (only our own file is unpickled)."""
    if not path.exists():
        return train_type_model(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def add_event_type(df, model, title_col="title"):
    """Titles DataFrame -> same DataFrame with event_type added."""
    return df.assign(event_type=model.predict(df[title_col].fillna("").tolist()))


def drop_non_protests(df):
    """Keep rows whose event_type is a protest type (not 'none')."""
    return df[df["event_type"] != "none"].reset_index(drop=True)
