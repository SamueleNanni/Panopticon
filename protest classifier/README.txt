PROTEST CLASSIFIER

OBJECTIVE
Give each article one protest type. Classes:
  none | manifestazione_corteo | sciopero | sitin_presidio_occupazione
Success: beat the baselines (majority class, then keyword rules) on macro-F1,
fast on CPU. Simpler model wins ties.

DATA
train.csv  6,082 synthetic titles   (none 1,477 | manifestazione_corteo 2,718 | sitin_presidio_occupazione 1,085 | sciopero 802)
test.csv     992 real titles        (none 754 | manifestazione_corteo 139 | sitin_presidio_occupazione 52 | sciopero 47)

Columns: title, url, source, label.
Test "none" = ordinary RSS headlines. Other test rows = Claude's seed articles (url given, to fetch text later).
Test rows: no repeated URL or title, exactly one class, no untyped records.
No title is in both files.

Mapping: protesta + flash_mob -> manifestazione_corteo.
Dropped: articles with several classes (e.g. sciopero + corteo).
Note: test has few real examples per class (47-139), so scores are uncertain by a few points.
