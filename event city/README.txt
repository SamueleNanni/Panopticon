EVENT CITY (S5) - which comune is the protest's place
=====================================================
Last updated: 2026-11-10

The problem
-----------
s4 lists every city an article names. Many protest articles name several: the event city, the city of a
union or a minister, the town where the workers come from, other cities of a national strike. Until now the
pipeline used the first Italian candidate in the body. On articles with 2+ comuni that is right 73% of the time.

Retained method: E1  (pipeline/s5_event_city.py, model in model finetuning/runs/event_city_model.pkl)
------------------------------------------------------------------------------------------------------
  1. A comune named in the title wins (first one in the title).
  2. Otherwise every comune mention in the body is scored by a logistic regression; the best comune wins.
  3. No Italian comune found -> event_city stays empty; s7 falls back to s4's candidates (as before).
Comuni are found with the gazetteer finder (pipeline/s4_gazetteer.py), whatever method s4 used.
Cost: about 6 ms per article, mostly the finder; the classifier itself is under 1 ms. No GPU, no network.

The classifier (from the literature)
  Tanev & De Longueville, "Where 'where' matters: event location disambiguation with a BERT language model",
  CASE 2023 (aclanthology.org/2023.case-1.2): each location mention is labelled main / secondary from the
  +-10 tokens around a placeholder; an SVM on word counts came within 2 F1 points of BERT.
  Here: TF-IDF (1-2 grams) of the +-10 tokens around the masked mention ("LOC") + 12 features: relative
  position, in first sentence, sentence index, comune also in the title, number of mentions, first mention of
  that comune, order of first appearance, log population, metonymy cue before ("governo di Roma") and after
  ("Roma risponde"), origin cue ("partiti da"), street-like context. Logistic regression, C=1, balanced classes,
  random_state 0. Metonymy cues follow Gritta et al., "A pragmatic guide to geoparsing evaluation"
  (arXiv:1810.12368).
  Training data: multi-event_extraction/data/gold.txt (event comuni per article) + data.csv (texts):
  1,212 mentions, 827 of them event places. Retrain: python -c "from pipeline.s5_event_city import *;
  from pipeline.s7_geocode import load_gazetteer; train_city_model(load_gazetteer())"

Results  (python "event city/evaluate_event_city.py", ~10 s)
-------------------------------------------------------------
Accuracy = the chosen comune is a gold event comune (multi-event articles: any of them).
Mean km = distance from the chosen comune to the nearest gold comune (no pick = 500 km).

5-fold CV, gold articles with 2+ comuni in the body (n=125)        acc    <=25 km   mean km
  first body comune (old rule)                                     0.728   0.760      97
  title comune, else first                                         0.816   0.840      62
  most mentioned                                                   0.768   0.816      75
  most populous (Gritta's baseline)                                0.592   0.704     114
  classifier (window + features)                                   0.840   0.864      49
  E1: title comune, else classifier                                0.856   0.880      45   +0.128 [+0.06, +0.20]

Same, single-event articles only (n=72): old rule 0.708, title rule 0.847, E1 0.875 (+0.168 [+0.07, +0.28]).

Fresh check: 34 daily-run articles (30 Oct - 2 Nov) not in the training set, labelled before scoring (gold_fresh.txt)
  first body comune (old rule)                                     0.765   0.765      76
  title comune, else first                                         0.824   0.824      45
  classifier                                                       0.882   0.882      21
  E1                                                               0.912   0.912      13   +0.146 [+0.03, +0.27]

Neural nets instead of the logistic regression (2026-11-10, Tests_on_Neural_Nets/README.txt): best GRU 0.864
vs 0.848 in tuning (2 articles of 125), MLPs no better. Not adopted.

Sub-folders
  Bert_For_address_extraction_playground/  the address (meeting place) classifier, now pipeline s7 default
  GLiNER_Playground/                        GLiNER labels and thresholds for s4
  Tests_on_Neural_Nets/                     MLP / GRU / LSTM vs logistic regression (summary only)

Ideas tried and dropped (scratch runs, 2026-11-03)
  Window text only (Tanev's exact setup)    0.69 in CV: the window words alone are weak on Italian news; the
                                            useful signals are title, repeats and sentence position.
  Features only (no window)                 0.86 CV, 0.88 fresh: as good as with the window, kept the window anyway.
  Ensembles: vote of title rule / most mentioned / classifier 0.83; average of two classifiers 0.86;
  classifier + title bonus 0.84; title rule only when the title comune is also in the body 0.83 (worse:
  sometimes the body never names the place, e.g. a junk page under a "Trieste: ..." title).
  Metonymy cue: fires on 4.5% of mentions, weight ~0. Kept as a feature, no measurable effect.
  GLiNER agreement guard (accept a comune only if GLiNER also found it): not run to the end; the risk below
  was accepted instead.

Known limits
------------
  - Gazetteer false hits now reach the map: a surname or phrase read as a comune ("Pablo Iglesias" -> Iglesias,
    "America Latina" -> Latina, "San Siro" stadium -> San Siro (CO)); a foreign protest article that names
    an Italian comune in passing gets pinned there. Accepted: feeds are Italian, such articles are rare.
  - On the 264 stored articles, S5 changes the city of 26 and pins 11 that had none. Spot-checked: most are
    fixes (Messina, Taranto, Arienzo, Trieste, Perugia...), some are new errors (an Ostia article Roma -> Varese,
    a Calabria round-up -> Cittadella, "Luci a San Siro" -> San Siro).
  - The event city is sometimes not in the text at all (Sampdoria fans in Genova, Genova never named).
  - Small test sets (125 CV, 34 fresh); one annotator (Claude). Re-check on newly labelled multi-city articles.
  - Multi-event articles still give one city per article (see multi-event_extraction/).

Files
-----
  README.txt                this file
  evaluate_event_city.py    the benchmark above (reads multi-event_extraction/data and data/osint.db, read only)
  gold_fresh.txt            event comune of 34 fresh daily-run articles (+ 11 read and left out, with reason)
