"""Step 3b: what does the fine-tuned model look at, and does it matter?

    python attention.py          (default: the pipeline's BERTino, model finetuning/runs/address_bertino)

1. Attention: for each test candidate, the attention paid by [CLS] (last layer, mean over heads) and by the
   marked candidate's tokens (mean over layers and heads) to every other word. Words are ranked by their average
   attention across all meeting-place candidates the model got right, and against the other candidates.
2. Blanking tests: the same candidates with words removed, and the change in score / top-1 accuracy:
     cue words (da, presso, davanti, ritrovo, appuntamento, presidio, ore, alle, partenza, concentramento ...)
     time expressions (ore 10, alle 9.30)
     the candidate's own name (replaced by "luogo")
     the title
   Attention shows where the model looks; blanking shows whether it needs it. Both are reported.
Writes cache/attention_<name>.json. 2 CPU threads, low priority.
"""
import argparse
import json
import os
import re
from collections import defaultdict

os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from baseline import HERE, real_articles, evaluate  # noqa: E402
from bert_cands import CTX_WORDS  # noqa: E402

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
torch.set_num_threads(2)

CUES = re.compile(r"\b(da|dal|dalla|dall'|presso|davanti|sotto|ritrovo|appuntamento|presidio|partenza|concentramento|"
                  r"raduno|sit-in|corteo|fiaccolata|manifestazione|occupat\w*|occupazione)\b", re.I)
TIME = re.compile(r"\b(ore|alle|dalle)\s*\d{1,2}(?:[.:]\d\d)?|\b\d{1,2}[.:]\d\d\b", re.I)


def build(a, c, blank=None):
    s = a[c["field"]] or ""
    left = " ".join(s[:c["start"]].split()[-CTX_WORDS:])
    right = " ".join(s[c["end"]:].split()[:CTX_WORDS])
    name = s[c["start"]:c["end"]]
    other = a["title"] if c["field"] == "text" else " ".join((a["text"] or "").split()[:40])
    if blank == "cues":
        left, right = CUES.sub(" ", left), CUES.sub(" ", right)
    elif blank == "time":
        left, right = TIME.sub(" ", left), TIME.sub(" ", right)
    elif blank == "name":
        name = "luogo"
    elif blank == "title":
        other = ""
    return f"{left} [[ {name} ]] {right}", other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE.parent.parent / "model finetuning" / "runs" / "address_bertino"))
    ap.add_argument("--max_len", type=int, default=160)
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, attn_implementation="eager").eval()

    test = [r for r in real_articles() if r["source"] not in ("seed", "seed_new")]
    items = [(ai, art, c) for ai, art in enumerate(test) for c in art["candidates"]]
    y = np.array([c["label"] for _, _, c in items])
    g = np.array([ai for ai, _, _ in items])

    def scores(blank=None, attn=False):
        out, att = [], []
        for i in range(0, len(items), 16):
            X = [build(art, c, blank) for _, art, c in items[i:i + 16]]
            enc = tok([x[0] for x in X], [x[1] for x in X], truncation="longest_first", max_length=a.max_len,
                      padding=True, return_tensors="pt")
            with torch.no_grad():
                o = model(**enc, output_attentions=attn)
            out.append(torch.softmax(o.logits, -1)[:, 1].numpy())
            if attn:
                A = torch.stack(o.attentions)             # layers, batch, heads, q, k
                for b in range(len(X)):
                    ids = enc["input_ids"][b].tolist()
                    toks = tok.convert_ids_to_tokens(ids)
                    n = int(enc["attention_mask"][b].sum())
                    # candidate span = tokens between the [[ and ]] markers
                    joined = toks[:n]
                    try:
                        o1 = next(k for k in range(n - 1) if joined[k] == "[" and joined[k + 1] == "[")
                        o2 = next(k for k in range(o1 + 2, n - 1) if joined[k] == "]" and joined[k + 1] == "]")
                        span = list(range(o1 + 2, o2))
                    except StopIteration:
                        span = []
                    cls = A[-1, b, :, 0, :n].mean(0).numpy()
                    cand = A[:, b, :, span, :n].mean((0, 1, 2)).numpy() if span else np.zeros(n)
                    att.append((joined, cls, cand, set(span)))
        return np.concatenate(out), att

    base, att = scores(attn=True)
    res = {"full": evaluate(y, g, base)}
    for blank in ("cues", "time", "name", "title"):
        p, _ = scores(blank)
        r = evaluate(y, g, p)
        res[f"blank {blank}"] = r
        pos = y == 2
        res[f"blank {blank}"]["mean_score_change_meeting"] = float((p[pos] - base[pos]).mean())
        res[f"blank {blank}"]["mean_score_change_other"] = float((p[~pos] - base[~pos]).mean())

    # word-level attention ranking (sub-word tokens merged into words)
    def words(toks, w, skip):
        out, cur, val = [], "", 0.0
        for k, (t, v) in enumerate(zip(toks, w)):
            if k in skip or t in ("[CLS]", "[SEP]", "[", "]"):
                continue
            if t.startswith("##"):
                cur += t[2:]; val += v
            else:
                if cur:
                    out.append((cur.lower(), val))
                cur, val = t, v
        if cur:
            out.append((cur.lower(), val))
        return out

    agg = {k: defaultdict(list) for k in ("cls_meeting", "cls_other", "cand_meeting", "cand_other")}
    for (joined, cls, cand, span), yy, pp in zip(att, y, base):
        grp = "meeting" if (yy == 2 and pp >= 0.5) else ("other" if yy != 2 else None)
        if not grp:
            continue
        for w, v in words(joined, cls, span):
            agg[f"cls_{grp}"][w].append(v)
        for w, v in words(joined, cand, span):
            agg[f"cand_{grp}"][w].append(v)
    top = {}
    for k, d in agg.items():
        ranked = sorted(((w, float(np.mean(v)), len(v)) for w, v in d.items() if len(v) >= 8), key=lambda x: -x[1])
        top[k] = ranked[:30]
    res["attention_top_words"] = top

    print(f"{'test':16s} {'top1':>6s} {'place':>6s} {'AUC':>6s}  score change (meeting / other)")
    for k, v in res.items():
        if k == "attention_top_words":
            continue
        ch = (f"{v['mean_score_change_meeting']:+.3f} / {v['mean_score_change_other']:+.3f}"
              if "mean_score_change_meeting" in v else "")
        print(f"{k:16s} {v['top1_acc']:.3f} {v['top1_place']:.3f} {v['cand_auc']:.3f}  {ch}")
    for k in ("cls_meeting", "cls_other", "cand_meeting", "cand_other"):
        print(f"\n{k}: " + ", ".join(f"{w} {s:.3f}" for w, s, _ in top[k][:20]))
    name = os.path.basename(a.model.rstrip("/\\"))
    (HERE / "cache" / f"attention_{name}.json").write_text(json.dumps(res, default=float, indent=1, ensure_ascii=False),
                                                          encoding="utf-8")


if __name__ == "__main__":
    main()
