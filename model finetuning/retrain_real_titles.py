"""Continue training the deployed headline BERT on real, labelled headlines (plus synthetic replay).

    python "model finetuning/retrain_real_titles.py" eval     # train on older days, test on the newest day
    python "model finetuning/retrain_real_titles.py" final    # train on all labelled days, save a candidate
    python "model finetuning/retrain_real_titles.py" final 0.15   # same, synthetic headlines added until 15% protest

Data: model finetuning/real_titles/real_titles_labelled.csv (headlines the daily runs stored in osint.db `titles`,
labelled by headline only, rules in real_titles/LABELLING_RULES.txt), plus as many synthetic headlines from
synthetic data/outputs/LLM_Generated/merged_2.json, so the model keeps what it learned there ("replay").
Start point: the deployed run (newest folder in model finetuning/runs/ with model/config.json).

eval:  train = days before TEST_DAY, test = TEST_DAY. The deployed model's scores are the ones stored in `titles`
       (it scored them in the daily run). Prints precision / recall / F1 at the pipeline threshold, average
       precision, and a bootstrap 95% interval of the F1 difference. Results: real_titles/eval_<day>.json
final: train on every labelled day; saves to model finetuning/candidates/ (created on demand; not in git)<timestamp>_bert_protest_real/ (same
       layout as a run). It is NOT used by the pipeline until the folder is moved into model finetuning/runs/.
CPU: THREADS threads; run it at low priority.
"""
import json
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.config import RUNS_DIR, TITLE_THRESH                    # noqa: E402
from pipeline.s2_title_analysis import TitleModel, load_title_model   # noqa: E402

HERE = Path(__file__).resolve().parent
LABELS = HERE / "real_titles" / "real_titles_labelled.csv"
SYNTH = ROOT / "synthetic data" / "outputs" / "LLM_Generated" / "merged_2.json"
CANDIDATES = HERE / "candidates"
TEST_DAY = "2026-11-11"
# later labelled sets (never used for training before 2026-11-12); `final` trains on all of them
EXTRA_LABELS = [HERE / "real_titles" / "real_titles_test_2026-11-11b.csv",
                HERE / "real_titles" / "real_titles_test_2026-11-12.csv"]
# 34,629 headlines of 12-23 Nov labelled with LABELLING_GUIDE.md (by an AI labeller, Haiku); `final` trains on the
# days before HOLDOUT_FROM and keeps the rest out as a test set for comparing the models
HAIKU = HERE / "real_titles" / "real_titles_haiku_2026-11-12_to_23.csv"
HOLDOUT_FROM = "2026-11-22"
THREADS, EPOCHS, LR, BATCH, SEED = 2, 2, 2e-5, 16, 42


def metrics(y, s, thr=TITLE_THRESH):
    from sklearn.metrics import average_precision_score
    p = s >= thr
    tp, fp, fn = int((p & (y == 1)).sum()), int((p & (y == 0)).sum()), int((~p & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(precision=round(prec, 3), recall=round(rec, 3), f1=round(f1, 3), tp=tp, fp=fp, fn=fn,
                ap=round(float(average_precision_score(y, s)), 3))


def f1_at(y, s, thr=TITLE_THRESH):
    p = s >= thr
    tp, fp, fn = (p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def bootstrap_diff(y, s_new, s_old, n=2000):
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(f1_at(y[i], s_new[i]) - f1_at(y[i], s_old[i]))
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


def train(base: TitleModel, texts, labels):
    """Continue training base.bert on (texts, labels); returns the trained model (in place)."""
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(SEED)
    model, tok = base.bert, base.tok
    model.train()
    idx = list(range(len(texts)))
    steps = EPOCHS * ((len(idx) + BATCH - 1) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    step, t0 = 0, time.time()
    for ep in range(EPOCHS):
        random.Random(SEED + ep).shuffle(idx)
        for b in range(0, len(idx), BATCH):
            bi = idx[b:b + BATCH]
            enc = tok([texts[i] for i in bi], truncation=True, max_length=base.max_len, padding=True,
                      return_tensors="pt")
            out = model(**enc, labels=torch.tensor([labels[i] for i in bi]))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0 or step == steps:
                el = time.time() - t0
                print(f"epoch {ep + 1} step {step}/{steps} loss {out.loss.item():.3f} "
                      f"{el / 60:.1f} min, ~{el / step * (steps - step) / 60:.0f} min left", flush=True)
    model.eval()
    return model


def synth_count(n_real, pos_real, synth, share):
    """How many synthetic headlines to add so that the training mix is `share` protest (None: as many as real)."""
    if not share:
        return min(n_real, len(synth))
    p = sum(int(r["label"]) for r in synth) / len(synth)          # protest share of the synthetic file
    return int(max(0, min(len(synth), round((share * n_real - pos_real) / (p - share)))))


def main(mode, share=None):
    torch.set_num_threads(THREADS)
    random.seed(SEED)
    lab = pd.read_csv(LABELS)
    if mode == "final":                                  # all labelled headlines, duplicates (same title) removed
        from pipeline.text_utils import norm_key
        hk = pd.read_csv(HAIKU)
        hk = hk[hk.first_seen.astype(str).str[:10] < HOLDOUT_FROM]
        lab = pd.concat([lab[["title", "label"]]] + [pd.read_csv(f)[["title", "label"]] for f in EXTRA_LABELS]
                        + [hk[["title", "label"]]], ignore_index=True)
        lab = lab[~lab.title.map(lambda t: norm_key(str(t))).duplicated()].reset_index(drop=True)
        lab["first_seen"] = ""
    base = load_title_model()
    print(f"start point: {base.run_dir.name}; {len(lab)} labelled headlines, {int(lab.label.sum())} protest", flush=True)
    if mode == "eval":
        tr, te = lab[lab.first_seen < TEST_DAY], lab[lab.first_seen == TEST_DAY]
    else:
        tr, te = lab, lab.iloc[0:0]
    synth = json.loads(SYNTH.read_text(encoding="utf-8"))
    random.Random(SEED).shuffle(synth)
    synth = synth[:synth_count(len(tr), int(tr.label.sum()), synth, share)]
    texts = [base.prep(t) for t in tr.title] + [base.prep(r["title"]) for r in synth]
    labels = [int(v) for v in tr.label] + [int(r["label"]) for r in synth]
    n_pos = int(tr.label.sum()) + sum(int(r["label"]) for r in synth)
    print(f"train: {len(tr)} real ({int(tr.label.sum())} protest) + {len(synth)} synthetic = {len(texts)} headlines, "
          f"{n_pos} protest ({n_pos / len(texts):.1%}); test: {len(te)} real ({int(te.label.sum())} protest)", flush=True)
    t0 = time.time()
    train(base, texts, labels)
    minutes = round((time.time() - t0) / 60, 1)

    if mode == "eval":
        y = te.label.to_numpy()
        s_old = te.bert_score.to_numpy()
        s_new = base.score(te.title.tolist())
        res = dict(test_day=TEST_DAY, n_test=len(te), n_test_protest=int(y.sum()), n_train_real=len(tr),
                   n_train_synthetic=len(synth), train_minutes=minutes, threshold=TITLE_THRESH,
                   deployed=metrics(y, s_old), retrained=metrics(y, s_new),
                   f1_diff_ci95=bootstrap_diff(y, s_new, s_old),
                   retrained_by_threshold={t: metrics(y, s_new, t) for t in (0.3, 0.5, 0.7, 0.9)})
        out = HERE / "real_titles" / f"eval_{TEST_DAY}.json"
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        te.assign(new_score=np.round(s_new, 4)).to_csv(HERE / "real_titles" / f"eval_{TEST_DAY}_scores.csv",
                                                       index=False, encoding="utf-8")
        print(json.dumps(res, indent=1))
    else:
        name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_bert_protest_real"
        out = CANDIDATES / name
        (out / "model").mkdir(parents=True)
        base.bert.save_pretrained(out / "model")
        base.tok.save_pretrained(out / "model")
        shutil.copy(base.run_dir / "mask_dates_patterns.json", out)
        cfg = json.loads((base.run_dir / "run_config.json").read_text(encoding="utf-8"))
        cfg.update(run_name=name, saved_at=datetime.now().isoformat(timespec="seconds"),
                   task="binary headline classifier, label 1 = protest; continued training on real headlines",
                   continued_from=base.run_dir.name)
        cfg["hyperparameters"].update(epochs=EPOCHS, learning_rate=LR, batch_size=BATCH, seed=SEED)
        cfg["data"] = dict(real_labels=[str(f.relative_to(ROOT)) for f in [LABELS] + EXTRA_LABELS + [HAIKU]],
                           holdout_from=HOLDOUT_FROM, real_train=len(tr),
                           real_train_pos=int(tr.label.sum()), synthetic_replay=len(synth),
                           protest_share_of_mix=round(n_pos / len(texts), 3),
                           synthetic_file=SYNTH.name, labelling_rules="model finetuning/real_titles/LABELLING_RULES.txt")
        cfg["metrics"] = dict(see="model finetuning/real_titles/eval_*.json (trained on older days, tested on newest)")
        cfg["train_minutes"] = minutes
        (out / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"saved candidate {out} ({minutes} min). Not active until moved into {RUNS_DIR}", flush=True)


if __name__ == "__main__":
    # python retrain_real_titles.py final 0.15   -> synthetic headlines added until the mix is 15% protest
    main(sys.argv[1] if len(sys.argv) > 1 else "eval", float(sys.argv[2]) if len(sys.argv) > 2 else None)
