LABELED LOCATIONS
=================

Training and test data for the address classifier: for each article, a list of
candidate places (found by the street regex and by GLiNER) with a label saying
whether the candidate is where the protest happened.

Labels
------
  2  meeting place: where people gather, the venue, the start of a march,
     an occupied building
  1  another place of the protest: route, end point, a landmark next to it,
     a second building visited (police HQ, prefecture)
  0  anything else: institutions acting ("la Questura ha..."), past events,
     events in other towns, offices, traffic notices, topics ("la scuola")

"none" means the article names no meeting place. "miss=<text>" records a
meeting place that no candidate caught (the candidate generator's misses).

Files
-----
  real_articles.jsonl   1,092 real articles (title, text, town, link). Not in git.
                        seed 286 + seed_new 35 (older test sets) + daily 338 (daily runs)
                        + search 433 (older articles from 30 of the pipeline's own outlets, found through
                        their WordPress search feeds and the pipeline's title filters: collect_more.py)
  real_labels.jsonl     labels for all 1,092, read by hand from the sheets
  label_sheets/         the hand-written label sheets (sheet_00 .. sheet_18),
                        one line per article:  id | 2=.. | 1=.. | miss=.. | none | note=..
                        Candidate numbers refer to the sheets made by
                        `python labeling.py sheets` (cache/sheet_*.txt).
  synthetic_llm.jsonl   8,000 LLM-written articles with annotated places,
                        19,178 candidates (2: 8,790 / 1: 1,328 / 0: 9,060). Not in git.
  synthetic_hard.jsonl  3,000 template articles built to be hard: police HQ,
                        city hall and courts as actors, past events, other towns.
                        9,953 candidates (2: 2,562 / 1: 770 / 0: 6,621)

Real set counts
---------------
  meeting place named: 555 articles   none: 464   missed by candidates: 9
  candidates 4,689:  label 2: 1,446   label 1: 1,012   label 0: 2,231
  articles with a meeting place among the candidates: seed 197, seed_new 27, daily 126, search 205

Rebuild
-------
  Article ids are positions in real_articles.jsonl and the labels refer to them: do not rebuild it from
  scratch (search results change over time). Only append with collect_more.py.
  python build_corpus.py          real_articles.jsonl (seed, seed_new, daily) - first build only
  python collect_more.py          appends new daily-run articles and the search articles
  python labeling.py new_sheets   label sheets for articles not labelled yet
  python convert_synthetic.py     synthetic_llm.jsonl
  python make_hard_synthetic.py   synthetic_hard.jsonl
  python labeling.py apply labeled_locations/label_sheets/sheet_XX.txt
  python labeling.py stats

Use the real set only for testing (or a held-out split of it); the synthetic
sets are for training.
