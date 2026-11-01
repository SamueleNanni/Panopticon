DATE / HOUR EXTRACTOR

OBJECTIVE
For each protest article find the event date (YYYY-MM-DD) and start hour (HH).
Fast on CPU; simpler wins ties.

DATA
data.csv   286 real seed articles (Claude_Input/*.json) + text fetched with pipeline/s3 (cache/articles.jsonl)
           gold = date/time Claude extracted. 275 with a gold date, 155 with a gold hour, 18 title only.
Split by event (date + city): DEV 78 articles (rules, training), TEST 208 (scoring).
Rebuild: python build_data.py

FILES
datelab.py            data, split, shared candidate parser, scoring, results.json, leaderboard()
evaluate_dates.ipynb  every idea as one cell
build_data.py         builds data.csv

SCORES
date: exact-day accuracy (articles with a gold date).
hour: F1 (precision = right/predicted, recall = right/gold); abstaining is allowed.

RESULTS (TEST)  round 1 = rules / models trained on DEV; round 2 (CV) = trained on DEV + other TEST folds
date                                     acc     ms/art
  E3 stack X2+X4+X5 (CV)                 0.856   36
  X2 LR rich features + context (CV)     0.851   13
  E1 blend X2+X5+D4 (CV)                 0.851   31
  X0 round-1 LR ranker (CV)              0.851   6
  D3 most-mentioned date in window       0.836   <1
  D4 hand-weighted rules                 0.836   5
  B1 first explicit date                 0.761   <2
  B2 dateparser                          0.632   16
  B0 publication date                    0.308   0
  (ceiling: gold among candidates or = publication date: 0.97)
hour                                     F1
  EH2 stack Y2+Y3+Y4 (CV)                0.640   17
  Y3 LGBM rich + context (CV)            0.636   14
  H1 first cued start time               0.627   <1
  H3 nearest the event date              0.613   6
  T1 first hour mention                  0.597   <1
  T2 dateparser                          0.293   16
GLiNER (V2 method) was dropped: date 0.761 / hour 0.424 at ~1 s per article.

TAKEAWAYS
- Regex candidates + a simple pick beat GLiNER and dateparser, and are ~1000x faster.
- Round 2 (rich features, LambdaRank, embeddings, blends, votes, stacking) adds at most +2 points on
  date and +1 on hour, inside the confidence intervals. Most of that comes from more training data
  (X0 = old features under CV already reaches 0.851).
- Recommended: date D3 (simplest, <1 ms) or X2 if +1.5 points is worth a small trained model;
  hour H1.
- Remaining date errors: about half are strike-calendar articles listing 5-16 events (no single
  event date; better handled by emitting one event per date), the rest mostly off by one day.
  On single-event articles accuracy is ~0.91.
- Hour gold is noisy: many articles with a clear start time have no gold hour.