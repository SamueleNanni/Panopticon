"""Step 3: fine-tune a BERT to say whether a marked candidate is the meeting place.

    python bert_cands.py --model indigo-ai/BERTino            # train on older articles, test on daily ones
    python bert_cands.py --model dbmdz/bert-base-italian-xxl-cased --epochs 3

Input per candidate: the ~30 words each side with the candidate marked [[ like this ]], paired with the title
(or, for a title candidate, with the start of the text). Label: 2 (meeting place) vs the rest.
Split: train on the older test sets (seed + seed_new), test on everything newer (daily runs + site searches).
--syn N mixes N synthetic articles (half LLM-written, half template, train split) into the training data.
Writes cache/bert_<name>_scores.json (test scores + metrics) and saves the model in cache/bert_<name>/.
2 CPU threads, low priority.
"""
import argparse
import json
import os
import random
import time

os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from baseline import HERE, real_articles, synthetic, evaluate, rows, Model  # noqa: E402

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
torch.set_num_threads(2)
CTX_WORDS = 30


def marked(a, c, ctx_words=CTX_WORDS):
    s = a[c["field"]] or ""
    left = s[:c["start"]].split()[-ctx_words:]
    right = s[c["end"]:].split()[:ctx_words]
    window = " ".join(left + ["[[", s[c["start"]:c["end"]], "]]"] + right)
    other = a["title"] if c["field"] == "text" else " ".join((a["text"] or "").split()[:40])
    return window, other


def examples(arts):
    X, y, g = [], [], []
    for ai, a in enumerate(arts):
        for c in a["candidates"]:
            X.append(marked(a, c))
            y.append(c["label"])
            g.append(ai)
    return X, np.array(y), np.array(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="indigo-ai/BERTino")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--syn", type=int, default=0, help="synthetic articles mixed into training")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    random.seed(0); np.random.seed(0); torch.manual_seed(0)

    real = real_articles()
    OLD = ("seed", "seed_new")
    train = [r for r in real if r["source"] in OLD]
    test = [r for r in real if r["source"] not in OLD]
    if a.syn:
        rng = random.Random(0)
        llm = [r for r in synthetic() if r.get("split") == "train" and r["source"] == "synthetic_llm"]
        hard = [r for r in synthetic() if r.get("split") == "train" and r["source"] == "synthetic_hard"]
        train = train + rng.sample(llm, a.syn // 2) + rng.sample(hard, a.syn - a.syn // 2)
    Xtr, ytr, _ = examples(train)
    Xte, yte, gte = examples(test)
    print(f"train {len(Xtr)} candidates ({(ytr == 2).sum()} meeting), test {len(Xte)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2)
    enc = lambda X: tok([x[0] for x in X], [x[1] for x in X], truncation="longest_first", max_length=a.max_len,
                        padding=True, return_tensors="pt")
    pos = (ytr == 2).mean()
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.5 / (1 - pos), 0.5 / pos], dtype=torch.float))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(Xtr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / (0.1 * steps)) * max(0.0, (steps - s) / (0.9 * steps)))

    def predict(X):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 32):
                out.append(torch.softmax(model(**enc(X[i:i + 32])).logits, -1)[:, 1].numpy())
        model.train()
        return np.concatenate(out)

    t0, step = time.time(), 0
    log = []
    for ep in range(a.epochs):
        order = np.random.permutation(len(Xtr))
        for i in range(0, len(order), a.bs):
            idx = order[i:i + a.bs]
            b = enc([Xtr[j] for j in idx])
            loss = lossf(model(**b).logits, torch.tensor((ytr[idx] == 2).astype(int)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"epoch {ep + 1} step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        t1 = time.time()
        p = predict(Xte)
        r = evaluate(yte, gte, p)
        ms = (time.time() - t1) / len(Xte) * 1000
        log.append(dict(epoch=ep + 1, top1=r["top1_acc"], place=r["top1_place"], auc=r["cand_auc"], ap=r["cand_ap"],
                        best=r["best_t"], ms_per_candidate=ms))
        print(f"== epoch {ep + 1}: top1 {r['top1_acc']:.3f} place {r['top1_place']:.3f} AUC {r['cand_auc']:.3f} "
              f"AP {r['cand_ap']:.3f} best {r['best_t']}  ({ms:.0f} ms/candidate)", flush=True)

    # same split, logistic regression, and the average of both
    R = rows(real)
    src = np.array([real[g]["source"] for g in R[3]])
    tr, te = np.where(np.isin(src, OLD))[0], np.where(~np.isin(src, OLD))[0]
    lr = Model().fit([R[0][i] for i in tr], R[1][tr], R[2][tr]).score([R[0][i] for i in te], R[1][te])
    ens = evaluate(yte, gte, (p + lr) / 2)
    lr_only = evaluate(yte, gte, lr)
    print(f"== logistic regression, same split: top1 {lr_only['top1_acc']:.3f} place {lr_only['top1_place']:.3f} "
          f"AUC {lr_only['cand_auc']:.3f} AP {lr_only['cand_ap']:.3f} best {lr_only['best_t']}", flush=True)
    tsrc = np.array([test[k]["source"] for k in gte])
    for s_ in np.unique(tsrc):
        m = tsrc == s_
        rb, rl = evaluate(yte[m], gte[m], p[m]), evaluate(yte[m], gte[m], lr[m])
        print(f"== {s_}: BERT top1 {rb['top1_acc']:.3f} / regression {rl['top1_acc']:.3f}  ({rb['n_with_place']} articles "
              f"with a meeting place)", flush=True)
    print(f"== BERT + logistic regression average: top1 {ens['top1_acc']:.3f} place {ens['top1_place']:.3f} "
          f"AUC {ens['cand_auc']:.3f} AP {ens['cand_ap']:.3f} best {ens['best_t']}", flush=True)

    name = a.model.split("/")[-1] + a.tag
    out = HERE / "cache" / f"bert_{name}"
    model.save_pretrained(out); tok.save_pretrained(out)
    (HERE / "cache" / f"bert_{name}_scores.json").write_text(json.dumps(dict(
        args=vars(a), log=log, scores=p.tolist(), lr_scores=lr.tolist(), y=yte.tolist(), groups=gte.tolist(),
        test_ids=[test[k]["id"] for k in gte],
        ensemble=dict(top1=ens["top1_acc"], place=ens["top1_place"], auc=ens["cand_auc"], ap=ens["cand_ap"],
                      best=ens["best_t"])), default=float, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
