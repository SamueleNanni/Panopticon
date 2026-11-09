"""Stage 2: score titles with the fine-tuned BERT and keep the protest ones.

    model = load_title_model()
    pos   = filter_relevant(titles, model)    # adds 'score', keeps score >= thresh
"""
import json
import re

import numpy as np

from .config import RUNS_DIR, TITLE_THRESH


class TitleModel:
    """Tokenizer, BERT and the date masking used in training, kept together."""

    def __init__(self, run_dir):
        # heavy imports here, so importing this module stays fast
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        self.run_dir = run_dir
        # settings saved at training time: input length and whether dates were masked
        cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        self.max_len = cfg["hyperparameters"]["max_len"]
        self.mask = cfg["hyperparameters"]["mask_dates"]
        self.date_patterns = [re.compile(p, re.I) for p in
                              json.loads((run_dir / "mask_dates_patterns.json").read_text(encoding="utf-8"))]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(run_dir / "model")
        self.bert = AutoModelForSequenceClassification.from_pretrained(run_dir / "model").to(self.device).eval()

    def prep(self, title):
        """Same date masking as in training."""
        if not self.mask:
            return title
        # the model never saw real dates in training ("ottobre" must not mean "protest")
        for pat in self.date_patterns:
            title = pat.sub("[DATA]", title)
        # "[DATA] [DATA], [DATA]" -> one "[DATA]"
        return re.sub(r"(?:\[DATA\][\s,;:.-]*){2,}", "[DATA] ", title).strip()

    def score(self, titles, batch_size=128):
        """List of titles -> numpy array of P(protest)."""
        import torch

        texts = [self.prep(t) for t in titles]
        if not texts:
            return np.empty(0)
        # batch titles of similar length together: less padding, faster on CPU
        order, out = np.argsort([len(t) for t in texts]), []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                idx = order[i:i + batch_size]
                enc = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt").to(self.device)
                # column 1 = probability of the "protest" class
                out.append(torch.softmax(self.bert(**enc).logits.float(), dim=-1)[:, 1].cpu().numpy())
        # put the scores back in the original title order
        scores = np.empty(len(texts))
        scores[order] = np.concatenate(out)
        return scores


def load_title_model(run_dir=None):
    """Load a saved run. Default: newest folder in RUNS_DIR that has model/config.json."""
    if run_dir is None:
        # run folders start with a timestamp, so the last one is the newest
        runs = sorted(p for p in RUNS_DIR.iterdir() if (p / "model" / "config.json").exists())
        assert runs, f"No saved run in {RUNS_DIR}"
        run_dir = runs[-1]
    return TitleModel(run_dir)


def score_titles(df, model):
    """Titles DataFrame -> same rows with 'score' (P(protest)) added. Nothing is dropped."""
    return df.assign(score=model.score(df["title"].tolist()))


def keep_relevant(df, thresh=TITLE_THRESH):
    """Scored titles -> rows with score >= thresh, highest first."""
    return df[df["score"] >= thresh].sort_values("score", ascending=False).reset_index(drop=True)


def filter_relevant(df, model, thresh=TITLE_THRESH):
    """Titles DataFrame -> rows with score >= thresh, 'score' column added, highest first."""
    return keep_relevant(score_titles(df, model), thresh)


def cap_per_source(df, n):
    """At most n rows per source (keeps the first n, so sort first). For building labeling sets."""
    # stops one very active site from filling the whole sample
    return df.groupby("source", group_keys=False).head(n).reset_index(drop=True)
