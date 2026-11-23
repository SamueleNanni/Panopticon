REAL HEADLINES FOR THE HEADLINE FILTER (pipeline step s2)
========================================================

real_titles_labelled.csv   all 8,939 headlines stored by the daily runs of 9-11 Nov 2026 (osint.db `titles`), with the
                           deployed model's score (bert_score) and a label: 1 = about a protest action, 0 = not.
                           359 protest (4%). Rules: LABELLING_RULES.txt. Labelled 2026-11-11 by Claude (AI), headline
                           only, in 8 batches; then checked by hand where label and model disagreed: 1 error in 70
                           checked zeros (fixed: id 1325), the protest labels looked right.
retrain_real_titles.py     (one folder up) continues training the deployed model on these + equal synthetic replay.

Test: train on 9-10 Nov (5,282 real, 279 protest, + 5,282 synthetic), test on 11 Nov (3,657 real, 80 protest), threshold 0.7
                           precision  recall   F1     false alarms  misses   avg precision
  deployed model (Oct)       0.38      0.85   0.52       112          12         0.69
  retrained                  0.73      0.81   0.77        24          15         0.79
  F1 difference +0.25, bootstrap 95% interval +0.19..+0.31. Threshold 0.3-0.9 changes little (F1 0.75-0.77).
  Training time 53 min on 2 CPU threads. Details: eval_2026-11-11.json, per-headline scores eval_2026-11-11_scores.csv

What the deployed model got wrong: many non-protest headlines with conflict words (committees "chiedono", unions
"criticano", "scontro" in politics, crime, accidents), and protest headlines in capital letters
("SCIOPERO NAZIONALE E PRESIDIO A MATERA" 0.00) or without the usual words.
Caveat: one labeller, strict rules (statements, petitions, "pronti a scendere in piazza" = 0). The labels define
what "protest headline" means here; the old model was trained on a looser idea, which explains part of its false alarms.

Fresh test (2026-11-11 evening): 4,393 feed items not in osint.db, unseen by both models, labelled with the same
rules (222 protest). File: real_titles_test_2026-11-11b.csv (both models' scores + label), eval_fresh_2026-11-11b.json
                           precision  recall   F1     false alarms  misses   avg precision
  October model              0.54      0.82   0.65       157          39         0.67
  retrained (deployed)       0.84      0.79   0.81        34          47         0.87
  F1 difference +0.16, bootstrap 95% interval +0.12..+0.20.
Remaining misses: short all-caps headlines from union and movement sites ("4 DICEMBRE SCIOPERO GENERALE SINDACATI
DI BASE" 0.00), dated slogans ("15 novembre/ Per la Palestina"), court hearings of activists, protests abroad.
Remaining false alarms: union statements and "stato di agitazione" without action, commuter/resident complaints,
charity walks and food drives using "mobilita", "marcia".

Second fresh test (2026-11-12): 2,758 headlines (1,771 stored by the 12 Nov 10:45 run + 987 feed items not yet stored),
unseen by both models, same rules (74 protest, 2.7%). File: real_titles_test_2026-11-12.csv, eval_fresh_2026-11-12.json
                           precision  recall   F1     false alarms  misses   avg precision
  October model              0.41      0.89   0.56        94           8         0.70
  retrained (deployed)       0.78      0.85   0.81        18          11         0.85
  F1 difference +0.25, 95% interval +0.18..+0.32. Same picture as 11 Nov: about 5 times fewer false alarms.

Labelled headlines so far (all with the same rules, labeller Claude):
  real_titles_labelled.csv          8,939  (359 protest)   9-11 Nov, used for the deployed model's training
  real_titles_test_2026-11-11b.csv  4,393  (222 protest)   test only so far
  real_titles_test_2026-11-12.csv   2,758  ( 74 protest)   test only so far
  total 16,090 (655 protest)

---- 2026-11-23: 34,629 more headlines, Haiku labels, model retrained on all data ----

LABELLING_GUIDE.md   detailed guide with ~80 example headlines (written 2026-11-23 from the labels above). A model (Haiku)
                     labelled with it. Test first: 1,488 headlines (170 protest by the first labeller), none in the guide:
                     agreement 99.1%, kappa 0.96, protest F1 0.96 (13 disagreements, 7 where the guide is stricter than
                     the first labels on union threats: "pronti allo sciopero", "stato di agitazione").
real_titles_haiku_2026-11-12_to_23.csv   every unlabelled headline the daily runs stored 12-23 Nov (34,629 unique,
                     1,562 protest, 4.5%), with the model score at that time and label_by = haiku+guide.
real_titles_test_2026-11-12b.csv         888 fresh headlines (20 protest), scores of the October, deployed and 15% models.
Caveats: one labeller per set; the two label sets differ a little on union threats; 20 Nov (general strike) has 10%
protest, other days 2-5%.

Scores on the 34,629 (none seen in training), threshold 0.7
                           precision recall  F1    false alarms  misses  avg precision
  deployed 11 Nov model       0.84     0.83  0.837      244       262       0.87
  15%-protest candidate       0.89     0.83  0.855      165       272       0.88
  XGBoost real+synthetic      0.86     0.76  0.803      194       383       0.84
  XGBoost real only           0.92     0.64  0.755       91       560       0.83
  Candidate minus deployed F1 +0.018 (95% interval +0.010..+0.027), ahead on all 9 days. XGBoost (TF-IDF words + characters)
  is 3-8 points behind BERT, mostly recall: not adopted.

Final model (deployed 2026-11-23): run 20261123_152040_bert_protest_real. Continued from the 11 Nov model on all 16,051
earlier labelled headlines + the Haiku-labelled ones of 12-21 Nov (50,680 real, 2,215 protest) + all 7,090 synthetic
= 57,770 headlines, 13.5% protest, 2 epochs, 223 min on 2 CPU threads. 22-23 Nov (5,350 headlines, 149 protest) were
held out. Results on them, threshold 0.7:
                           precision recall  F1    false alarms  misses  avg precision
  deployed 11 Nov model       0.77     0.77  0.772       34        34       0.83
  15% candidate               0.84     0.77  0.800       22        35       0.86
  final model                 0.82     0.80  0.811       27        29       0.875
  Final minus deployed F1 +0.039 (95% interval +0.003..+0.080); final minus 15% candidate +0.011 (-0.020..+0.045: not
  separable). Only 149 protest headlines in the hold-out, so differences of a few points are within noise.
The 15% candidate was deleted on 2026-11-23 (superseded; retrain with `final 0.15` on the earlier labels if needed). The 11 Nov and October runs stay in runs/ as fallback:
delete the 20261123 folder to go back (the pipeline loads the newest folder).
Training command: python "model finetuning/retrain_real_titles.py" final 0.15   (reads the Haiku file, holds out HOLDOUT_FROM)

