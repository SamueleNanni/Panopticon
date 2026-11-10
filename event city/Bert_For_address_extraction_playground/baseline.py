"""Phase 2 baseline: logistic regression over the words around each candidate plus a few position features.

    python baseline.py            # all experiments, prints a table, saves cache/baseline_results.json

Task: for every candidate place in an article, score "is this the meeting place" (label 2 vs 1/0).
Article answer = the top-scoring candidate, or no answer when its score is below a threshold.

Experiments
  rule_first_street   first street/square candidate (what a regex-only pipeline would do)
  syn -> real         trained on the synthetic sets, tested on all 649 real articles
  real CV             5-fold cross-validation on the real articles (folds by article)
  syn + real CV       synthetic sets added to the training part of every fold
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
LAB = HERE / "labeled_locations"
WIN = 8
STREET = re.compile(r"^(via|viale|piazza|piazzale|largo|corso|vicolo|lungomare|lungo\w+|strada|borgo|porta|ponte|"
                    r"salita|riviera|contrada|località|rotonda|galleria)\b", re.I)
TOK = re.compile(r"\w+|[^\w\s]", re.U)


# ------------------------------------------------------------------ data
def load(name):
    return [json.loads(l) for l in open(LAB / name, encoding="utf-8")]


def real_articles():
    text = {a["id"]: a for a in load("real_articles.jsonl")}
    out = []
    for r in load("real_labels.jsonl"):
        a = text[r["id"]]
        out.append(dict(r, title=a["title"] or "", text=a["text"] or ""))
    return out


def synthetic():
    return load("synthetic_llm.jsonl") + load("synthetic_hard.jsonl")


# ------------------------------------------------------------------ features
def words(s):
    return [t.lower() for t in TOK.findall(s)]


def rows(arts):
    """One row per candidate: context string for TF-IDF, numeric features, label, article index."""
    ctx, num, y, grp = [], [], [], []
    for ai, a in enumerate(arts):
        cs = a["candidates"]
        texts = Counter(c["text"].lower() for c in cs)
        seen = set()
        n = len(cs)
        for k, c in enumerate(cs):
            s = a[c["field"]] or ""
            left = words(s[:c["start"]])[-WIN:]
            right = words(s[c["end"]:])[:WIN]
            cand = words(c["text"])
            toks = ([f"L_{w}" for w in left] + [f"R_{w}" for w in right] + [f"C_{w}" for w in cand]
                    + [f"L1_{left[-1]}" if left else "L1_^", f"R1_{right[0]}" if right else "R1_$"]
                    + [f"L2_{'_'.join(left[-2:])}"])
            ctx.append(" ".join(toks))
            low = c["text"].lower()
            first = low not in seen
            seen.add(low)
            in_title = c["field"] == "title"
            num.append([
                in_title,
                0.0 if in_title else c["start"] / max(len(s), 1),
                k / max(n - 1, 1),
                math.log1p(texts[low]),
                first,
                bool(STREET.match(c["text"])),
                bool(re.search(r"\d", c["text"])),
                math.log1p(len(c["text"])),
                math.log1p(n),
            ])
            y.append(c["label"])
            grp.append(ai)
    return ctx, np.array(num, float), np.array(y), np.array(grp)


class Model:
    def __init__(self, C=1.0):
        self.vec = TfidfVectorizer(token_pattern=r"\S+", min_df=2, sublinear_tf=True, lowercase=False)
        self.lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")

    def _x(self, ctx, num, fit=False):
        t = self.vec.fit_transform(ctx) if fit else self.vec.transform(ctx)
        if fit:
            self.mu, self.sd = num.mean(0), num.std(0) + 1e-6
        return hstack([t, csr_matrix((num - self.mu) / self.sd)]).tocsr()

    def fit(self, ctx, num, y, w=None):
        self.lr.fit(self._x(ctx, num, fit=True), (y == 2).astype(int), sample_weight=w)
        return self

    def score(self, ctx, num):
        return self.lr.predict_proba(self._x(ctx, num))[:, 1]


# ------------------------------------------------------------------ evaluation
def evaluate(y, grp, p):
    """Candidate-level ranking scores and article-level answers."""
    pos = (y == 2).astype(int)
    out = dict(cand_auc=roc_auc_score(pos, p), cand_ap=average_precision_score(pos, p))
    arts = {}
    for g in np.unique(grp):
        m = grp == g
        i = np.argmax(p[m])
        arts[g] = (p[m][i], y[m][i], (y[m] == 2).any())
    has = [v for v in arts.values() if v[2]]
    out["top1_acc"] = np.mean([v[1] == 2 for v in has])                 # articles with a meeting place among candidates
    out["top1_place"] = np.mean([v[1] >= 1 for v in has])               # top pick is at least a protest place
    # with abstention: answer only when top score >= t; precision of answers, share of meeting-place articles answered right
    curve = []
    for t in np.linspace(0.05, 0.95, 19):
        ans = [v for v in arts.values() if v[0] >= t]
        right = sum(v[1] == 2 for v in ans)
        curve.append(dict(t=round(t, 2), answered=len(ans), precision=right / max(len(ans), 1), recall=right / max(len(has), 1)))
    out["curve"] = curve
    best = max(curve, key=lambda c: 2 * c["precision"] * c["recall"] / max(c["precision"] + c["recall"], 1e-9))
    out["best_t"] = best
    out["n_articles"], out["n_with_place"] = len(arts), len(has)
    return out


def rule_first_street(arts):
    """Baseline rule: first regex street/square candidate (title first), never abstains when one exists."""
    ctx, num, y, grp = rows(arts)
    p = np.zeros(len(y))
    for g in np.unique(grp):
        idx = np.where(grp == g)[0]
        street = [i for i in idx if num[i, 5] > 0]
        if street:
            p[street[0]] = 1.0
    return evaluate(y, grp, p)


def run():
    real, syn = real_articles(), synthetic()
    R, S = rows(real), rows(syn)
    res = {"rule_first_street": rule_first_street(real)}

    m = Model().fit(*S[:2], S[2])
    res["syn -> real"] = evaluate(R[2], R[3], m.score(*R[:2]))
    syn_dev = [a for a in syn if a.get("split") == "dev"]
    D = rows(syn_dev)
    res["syn -> syn dev (train incl. dev, sanity)"] = evaluate(D[2], D[3], m.score(*D[:2]))

    for name, extra, sw in (("real CV", None, 1), ("syn + real CV", S, 1), ("syn x0.1 + real CV", S, 0.1)):
        p = np.zeros(len(R[2]))
        for tr, te in GroupKFold(5).split(R[0], R[2], R[3]):
            ctx = [R[0][i] for i in tr]
            num, y = R[1][tr], R[2][tr]
            w = np.ones(len(y))
            if extra:
                ctx, num, y = ctx + extra[0], np.vstack([num, extra[1]]), np.concatenate([y, extra[2]])
                w = np.concatenate([w, np.full(len(extra[2]), sw)])
            mm = Model().fit(ctx, num, y, w)
            p[te] = mm.score([R[0][i] for i in te], R[1][te])
        res[name] = evaluate(R[2], R[3], p)
        if name == "real CV":
            res["_real_cv_scores"] = p.tolist()

    # stricter: train on the older test sets, test on the new daily articles (different weeks, no shared stories)
    src = np.array([real[g]["source"] for g in R[3]])
    tr, te = np.where(src != "daily")[0], np.where(src == "daily")[0]
    mm = Model().fit([R[0][i] for i in tr], R[1][tr], R[2][tr])
    res["real older -> daily"] = evaluate(R[2][te], R[3][te], mm.score([R[0][i] for i in te], R[1][te]))
    tr_ctx = [R[0][i] for i in tr] + S[0]
    w = np.concatenate([np.ones(len(tr)), np.full(len(S[2]), 0.1)])
    mm = Model().fit(tr_ctx, np.vstack([R[1][tr], S[1]]), np.concatenate([R[2][tr], S[2]]), w)
    res["real older + syn x0.1 -> daily"] = evaluate(R[2][te], R[3][te], mm.score([R[0][i] for i in te], R[1][te]))
    res["rule_first_street on daily"] = rule_first_street([a for a in real if a["source"] == "daily"])

    # top features of the real-CV model trained on all real data
    mm = Model().fit(*R[:2], R[2])
    names = list(mm.vec.get_feature_names_out()) + ["in_title", "pos_in_text", "cand_rank", "log_repeats", "first_mention",
                                                    "street_word", "has_number", "log_len", "log_n_cands"]
    w = mm.lr.coef_[0]
    order = np.argsort(w)
    res["top_features"] = dict(meeting=[(names[i], round(w[i], 2)) for i in order[::-1][:25]],
                               not_meeting=[(names[i], round(w[i], 2)) for i in order[:25]])

    print(f"{'experiment':42s} {'AUC':>5s} {'AP':>5s} {'top1':>5s} {'place':>5s}  best threshold (t, precision, recall)")
    for k, v in res.items():
        if k.startswith("_") or k == "top_features":
            continue
        b = v["best_t"]
        print(f"{k:42s} {v['cand_auc']:.3f} {v['cand_ap']:.3f} {v['top1_acc']:.3f} {v['top1_place']:.3f}  "
              f"t={b['t']:.2f} P={b['precision']:.3f} R={b['recall']:.3f}  ({v['n_with_place']}/{v['n_articles']} with place)")
    print("\nmeeting-place cues:", ", ".join(f"{n} {w}" for n, w in res["top_features"]["meeting"]))
    print("\nnot-meeting cues:", ", ".join(f"{n} {w}" for n, w in res["top_features"]["not_meeting"]))
    (HERE / "cache" / "baseline_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                                                          encoding="utf-8")


if __name__ == "__main__":
    run()
