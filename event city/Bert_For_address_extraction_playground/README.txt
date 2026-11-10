ADDRESS CLASSIFIER PLAYGROUND
=============================

Question: given the street / square / building mentions in a protest article, which one is where people meet
(gathering point, venue, start of a march)? The pipeline first used hand-set scoring rules (s7_geocode.py);
here a trained classifier was tried, first a simple one, then a fine-tuned BERT. Outcome: BERTino (real +
2,000 synthetic) is the pipeline default since 2026-11-10 (model finetuning/runs/address_bertino).

Steps
  0. Candidates: can the true place be found at all?            alab.py
       street patterns 0.67, GLiNER places 0.77, both 0.81 of 229 articles with a known address
  1. Labelled data                                             labeled_locations/ (see its README.txt)
       649 real articles read by hand + 11,000 synthetic ones
  2. Simple classifier (logistic regression)                   baseline.py
       best candidate is the meeting place: 0.91 (5-fold CV), 0.85 trained on older articles and tested on
       newer daily ones; first street mention: 0.71. Synthetic data lowers the score (too clean)
       -> now an option in the pipeline: python -m pipeline.daily --address-method classifier
  3. Fine-tuned BERT on the candidates                          bert_cands.py, attention.py
       BERTino (Italian DistilBERT), candidate marked [[ ]] in a 30+30-word window, paired with the title.
       Older articles -> daily ones (122 with a meeting place): best candidate right 0.90 vs 0.85 for the
       logistic regression (+0.05, 95% CI -0.01..+0.11: not yet conclusive); with abstention precision 0.80 /
       recall 0.78 vs 0.65 / 0.70. 25 min training on 2 threads; ~50 ms per candidate (~0.2 s per article).
       Attention: [CLS] looks most at "partito/partenza", "da", "concentramento", "ritrovo", "appuntamento",
       "sotto", "davanti", "occupato" and hour numbers - the same cues as the logistic regression.
       Blanking tests (top-1): cue words removed 0.86, place name removed 0.89, title removed 0.88, times
       removed 0.89. The cue words carry most of the decision; the place's own words (liceo, piazza) help too.
       Re-test with 443 more labelled articles (1,092 real; collect_more.py adds older articles of the same outlets
       through their WordPress search feeds). Train on older seed articles, test on daily + search (331 with a
       meeting place), best candidate right:
         logistic regression 0.858 | BERTino real only 0.894 | BERTino real + 2,000 synthetic 0.921 (epoch 2: 0.924)
         mix vs regression +0.063 (95% CI +0.030..+0.100, 28 wins / 7 losses)
         mix vs real only  +0.027 (CI +0.000..+0.054, 15 / 6)
         daily 0.929 / search 0.917 for the mix; regression 0.857 / 0.859
       With abstention, the mix gets precision 0.78 / recall 0.84 (regression 0.65 / 0.75). Averaging BERT with the
       regression adds nothing (0.903). Synthetic data hurts the regression but helps BERTino. Mix training
       88 min on 2 CPU threads (real only 29 min).

Files
  alab.py               candidates (patterns + GLiNER, cached in cache/), coverage check
  build_corpus.py       collects the real articles
  convert_synthetic.py  LLM-written synthetic articles -> labelled candidates
  make_hard_synthetic.py template articles with hard negatives (institutions acting, past events, other towns)
  labeling.py           label sheets for reading by hand, applies them, counts
  baseline.py           step 2 experiments, results in cache/baseline_results.json
  bert_cands.py         step 3 BERTino training (--syn N mixes synthetic), cache/bert_<model><tag>_scores.json
  attention.py          attention and blanking tests
  collect_more.py       appends new daily and search-feed articles to the real corpus

Trained weights: only the deployed model is kept (model finetuning/runs/address_bertino). The other runs
(bert_BERTino, bert_BERTino_v2, and the playground copy of the mix) were deleted on 2026-11-10; their scores
stay in cache/bert_*_scores.json, and bert_cands.py retrains them.
Neural nets trained from scratch (MLP, GRU, LSTM) were also compared: ../Tests_on_Neural_Nets/README.txt.

Heavy jobs: 2-3 CPU threads, low priority.
