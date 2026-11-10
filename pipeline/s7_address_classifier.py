"""Stage 7, alternative address methods: a model picks the meeting place among the candidate places.

    model    = load_address_model()                 # logistic regression: trains once (under a second), then loads
    model    = load_bert_address_model()            # or the fine-tuned BERTino (model finetuning/runs/address_bertino)
    articles = add_address_choice(articles, model)  # adds address_choice, address_score

ADDRESS_METHOD (config.py): "bertino" (default), "classifier" (logistic regression) or "rules" (the scoring rules in
s7_geocode.extract_address, the old default).

Candidates, per article (title and text):
  - street / square / building mentions found by s7_geocode's patterns (RE_STREET, RE_VENUE);
  - GLiNER spans labelled indirizzo / piazza / edificio (score >= 0.3), which s4 finds in the same call as the
    cities when ADDRESS_METHOD is not "rules" (about +3% GLiNER time). Overlapping spans are merged.
    With the gazetteer city method there is no GLiNER call, and only the pattern candidates are used.
Each candidate is scored by a logistic regression: TF-IDF of the 8 words before and after it, its own words, and
9 position features (in title, position in the text, rank among candidates, repeats, first mention, street word,
house number, length, number of candidates). The best candidate is the address if its score >= ADDRESS_THRESH.

Trained on 649 real articles labelled by hand (event city/Bert_For_address_extraction_playground/labeled_locations:
real_labels.jsonl, texts in real_articles.jsonl). Label 2 = meeting place (gathering point, venue, start of a
march, occupied building); 1 = route / end / nearby landmark; 0 = anything else. The model learns 2 vs the rest.
Evaluation (playground baseline.py): best candidate is the meeting place in 0.91 of articles that name one
(5-fold CV; 0.85 when trained on older articles and tested on newer daily ones), vs 0.71 for the first street
mention. About 1 ms per article.

BERTino ("bertino"): same candidates; each one is marked [[ like this ]] in a window of 30 words each side and
paired with the title (or, for title candidates, the first 40 words of the text); a fine-tuned indigo-ai/BERTino
gives the probability of "meeting place". Trained (playground bert_cands.py --syn 2000) on the 321 older real
articles plus 2,000 synthetic ones. On 331 newer articles with a meeting place: best candidate right 0.92 vs 0.86
for the regression (95% CI of the gap +0.03..+0.10). About 50 ms per candidate on 2 CPU threads (~0.2 s per article).
"""
import json
import math
import pickle
import re
from collections import Counter

import numpy as np

from .config import (ROOT, RUNS_DIR, ADDRESS_THRESH, ADDRESS_LABELS, GLINER_THRESH, ADDRESS_BERT_THRESH,
                     ADDRESS_BERT_THREADS)
from .s7_geocode import RE_STREET, RE_VENUE, BAD_NAMES

MODEL_PATH = RUNS_DIR / "address_model.pkl"
BERT_DIR = RUNS_DIR / "address_bertino"
BERT_CTX_WORDS = 30
BERT_MAX_LEN = 160
DATA_DIR = ROOT / "event city" / "Bert_For_address_extraction_playground" / "labeled_locations"
WIN = 8
TOK = re.compile(r"\w+|[^\w\s]", re.U)
STREET_WORD = re.compile(r"^(via|viale|piazza|piazzale|largo|corso|vicolo|lungomare|lungo\w+|strada|borgo|porta|ponte|"
                         r"salita|riviera|contrada|località|rotonda|galleria)\b", re.I)
FEATURES = ["in_title", "pos_in_text", "cand_rank", "log_repeats", "first_mention", "street_word", "has_number",
            "log_len", "log_n_cands"]


# ------------------------------------------------------------------ candidates
def regex_candidates(title, text):
    out = []
    for field, s in (("title", title or ""), ("text", text or "")):
        taken = []
        for m in RE_STREET.finditer(s):
            t = m.group(0).strip(" ,.'’")
            if BAD_NAMES.match(t):
                continue
            st = m.start() + m.group(0).find(t)
            out.append(dict(field=field, start=st, end=st + len(t), text=t))
            taken.append((m.start(), m.end()))
        for m in RE_VENUE.finditer(s):
            if any(not (m.end() <= x or m.start() >= y) for x, y in taken):
                continue
            t = m.group(0).strip(" ,.'’")
            out.append(dict(field=field, start=m.start(), end=m.start() + len(t), text=t))
    return out


def candidates(title, text, place_spans=None, thr=GLINER_THRESH):
    """Pattern candidates plus GLiNER place spans ({'title': [...], 'text': [...]}); overlaps merged."""
    out = regex_candidates(title, text)
    for field in ("title", "text"):
        for e in (place_spans or {}).get(field, []):
            if e["label"] not in ADDRESS_LABELS or e["score"] < thr:
                continue
            if not any(c["field"] == field and c["start"] < e["end"] and e["start"] < c["end"] for c in out):
                out.append(dict(field=field, start=e["start"], end=e["end"], text=e["text"].strip(" ,.;:'’\"")))
    out.sort(key=lambda c: (c["field"] != "title", c["start"]))
    return out


# ------------------------------------------------------------------ features
def _words(s):
    return [t.lower() for t in TOK.findall(s)]


def features(title, text, cands):
    """Candidates of one article -> (context strings for TF-IDF, numeric feature rows)."""
    src = {"title": title or "", "text": text or ""}
    reps = Counter(c["text"].lower() for c in cands)
    seen, ctx, num, n = set(), [], [], len(cands)
    for k, c in enumerate(cands):
        s = src[c["field"]]
        left, right = _words(s[:c["start"]])[-WIN:], _words(s[c["end"]:])[:WIN]
        ctx.append(" ".join([f"L_{w}" for w in left] + [f"R_{w}" for w in right] + [f"C_{w}" for w in _words(c["text"])]
                            + [f"L1_{left[-1]}" if left else "L1_^", f"R1_{right[0]}" if right else "R1_$",
                               f"L2_{'_'.join(left[-2:])}"]))
        low = c["text"].lower()
        first = low not in seen
        seen.add(low)
        in_title = c["field"] == "title"
        num.append([in_title, 0.0 if in_title else c["start"] / max(len(s), 1), k / max(n - 1, 1),
                    math.log1p(reps[low]), first, bool(STREET_WORD.match(c["text"])), bool(re.search(r"\d", c["text"])),
                    math.log1p(len(c["text"])), math.log1p(n)])
    return ctx, np.array(num, float).reshape(-1, len(FEATURES))


class AddressModel:
    def __init__(self, C=1.0, thresh=ADDRESS_THRESH):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = TfidfVectorizer(token_pattern=r"\S+", min_df=2, sublinear_tf=True, lowercase=False)
        self.lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        self.thresh = thresh

    def _x(self, ctx, num, fit=False):
        from scipy.sparse import csr_matrix, hstack
        t = self.vec.fit_transform(ctx) if fit else self.vec.transform(ctx)
        if fit:
            self.mu, self.sd = num.mean(0), num.std(0) + 1e-6
        return hstack([t, csr_matrix((num - self.mu) / self.sd)]).tocsr()

    def fit(self, ctx, num, y, w=None):
        """y: candidate labels 2 / 1 / 0; the model learns 2 (meeting place) vs the rest."""
        self.lr.fit(self._x(ctx, num, fit=True), (np.asarray(y) == 2).astype(int), sample_weight=w)
        return self

    def score(self, ctx, num):
        return self.lr.predict_proba(self._x(ctx, num))[:, 1] if len(ctx) else np.zeros(0)

    def pick(self, title, text, place_spans=None):
        """(address text, score) of the best candidate, or (None, best score) when below the threshold."""
        cands = candidates(title, text, place_spans)
        if not cands:
            return None, None
        p = self.score(*features(title, text, cands))
        i = int(np.argmax(p))
        return (cands[i]["text"] if p[i] >= self.thresh else None), round(float(p[i]), 3)


class BertAddressModel:
    """Fine-tuned BERTino scoring each candidate marked in its context. Same pick() as AddressModel."""

    def __init__(self, path=BERT_DIR, thresh=ADDRESS_BERT_THRESH, threads=ADDRESS_BERT_THREADS):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.thresh = thresh

    @staticmethod
    def marked(title, text, c):
        s = title if c["field"] == "title" else text
        left = s[:c["start"]].split()[-BERT_CTX_WORDS:]
        right = s[c["end"]:].split()[:BERT_CTX_WORDS]
        window = " ".join(left + ["[[", s[c["start"]:c["end"]], "]]"] + right)
        other = title if c["field"] == "text" else " ".join(text.split()[:40])
        return window, other

    def score(self, title, text, cands):
        pairs = [self.marked(title, text, c) for c in cands]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), 32):
                b = pairs[i:i + 32]
                enc = self.tok([x[0] for x in b], [x[1] for x in b], truncation="longest_first",
                               max_length=BERT_MAX_LEN, padding=True, return_tensors="pt")
                out.append(self.torch.softmax(self.model(**enc).logits, -1)[:, 1].numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def pick(self, title, text, place_spans=None):
        title, text = title or "", text or ""
        cands = candidates(title, text, place_spans)
        if not cands:
            return None, None
        p = self.score(title, text, cands)
        i = int(np.argmax(p))
        return (cands[i]["text"] if p[i] >= self.thresh else None), round(float(p[i]), 3)


# ------------------------------------------------------------------ training / loading
def training_data(data_dir=DATA_DIR):
    """Hand-labelled real articles -> (ctx, num, y). Uses the stored candidates and labels as they were read."""
    texts = {}
    for line in open(data_dir / "real_articles.jsonl", encoding="utf-8"):
        a = json.loads(line)
        texts[a["id"]] = a
    ctx, num, y = [], [], []
    for line in open(data_dir / "real_labels.jsonl", encoding="utf-8"):
        r = json.loads(line)
        a = texts[r["id"]]
        if not r["candidates"]:
            continue
        c, n = features(a["title"], a["text"], r["candidates"])
        ctx += c
        num.append(n)
        y += [k["label"] for k in r["candidates"]]
    return ctx, np.vstack(num), np.array(y)


def train_address_model(path=MODEL_PATH):
    model = AddressModel().fit(*training_data())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return model


def load_address_model(path=MODEL_PATH):
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return train_address_model(path)


def load_bert_address_model(path=BERT_DIR):
    if not (path / "model.safetensors").exists():
        raise FileNotFoundError(f"{path} missing: train it with the playground bert_cands.py --syn 2000 and copy "
                                "cache/bert_BERTino_mix2000/ there")
    return BertAddressModel(path)


def add_address_choice(df, model):
    """Articles (title, text, optional place_spans from s4) -> same DataFrame with address_choice, address_score."""
    rows = df.to_dict("records")
    picks = [model.pick(r.get("title") or "", r.get("text") or "",
                        r.get("place_spans") if isinstance(r.get("place_spans"), dict) else None) for r in rows]
    return df.assign(address_choice=[p[0] for p in picks], address_score=[p[1] for p in picks])
