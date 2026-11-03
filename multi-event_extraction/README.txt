MULTI-EVENT EXTRACTION - one article, several protests
=======================================================
Last updated: 2026-10-30

The problem
-----------
The pipeline makes one record per article. Some articles report several protests: a national strike with
local marches, the same mobilisation in six cities, a presidio plus its counter-demo, a protest yesterday and
one announced for next week, or a whole calendar of strikes. Today we keep one of them and lose the rest.
Literature names: document-level multi-event extraction, event coreference, event sentence coreference
identification (ESCI, the protest-news name).

Constraints (from the brief): reproducible, fast, reliable, trainable, works on Italian. No LLM calls.

Files
-----
  splitter.py                the retained method: router + filter + per-event hour (Splitter.train / .split)
  melab.py                   data, DEV/TEST split, scoring, place finder, candidate generator
  showcase_multi_event.ipynb the splitter step by step on real articles
  evaluate_multi_event.ipynb benchmark, one idea per cell, with saved outputs
  build_data.py              builds data/data.csv (sources read only)
  data/data.csv              410 protest articles (268 seed + 142 from the daily run)
  data/gold.txt              gold events per article (format in its header); also the training data of
                             the S5 event-city classifier (pipeline/s5_event_city.py, see event city/README.txt)
  results/results.json       scores of every method; results/setfit_router.txt = SetFit run
  slides/multi_event.pptx    technical note (14 slides)


1. WHAT THE THREE DOCUMENTS ARE, AND WHETHER THEY FIT
-----------------------------------------------------
Checked against the papers themselves (PDF text for DEEIA and GRIT, full text of the PeerJ paper).

DEEIA, "Beyond Single-Event Extraction" (Liu et al., Findings of ACL 2024)       -> does not fit
  What it does   Argument extraction for all events of a document at once (multi-event prompts), instead of
                 one pass per event. State of the art on RAMS, WikiEvents, MLEE, ACE05.
  Inputs         The triggers and event types must be GIVEN. It does not find events or decide how many there
                 are; it fills the roles of events someone already found.
  Cost           RoBERTa-large, 388M parameters, timings on an A100 GPU. Long documents need a sliding window
                 (their own limitations section). Code: github.com/LWL-cpu/DEEIA.
  Language       English datasets only. No Italian training data exists for its roles.
  Verdict        Solves the step after ours. To use it we would first need Italian triggers + role
                 annotations and a GPU. Our split problem stays unsolved.

"Cornell Event Extractor"                                                         -> does not fit
  Two candidates:
  a) Bishan Yang's event extractor (cs.cornell.edu/~bishan): extracts event mentions, participants, time,
     place; trained on ECB+ (English news, few annotated sentences per document); 2016-era research code.
     English only, not maintained (its site did not even answer over TLS).
  b) GRIT (Du, Rush, Cardie, EACL 2021, Cornell): BERT encoder-decoder for role fillers on MUC-4. Its task
     definition says: "for documents that recount more than one event, the extracted role-filler entities for
     each are merged into a single event template". That is exactly the error we are trying to remove.

Closed-domain main event extraction for hard news (Dukic et al., PeerJ CS 2024)  -> useful design, not a fix
  What it does   Detects the type of an article's MAIN event, then extracts its arguments with extractive QA.
                 A multi-event article is labelled with its predominant event (main event only, by design).
  Data/models    English. ASHNEE: 2,279 articles, 26 hard-news types (DocEE also used). RoBERTa / DeBERTa
                 classifiers, DeBERTa QA for 5W1H arguments. Distilled models lose ~0.5 F1.
  Speed          Event type on CPU: at most ~8 articles/s; QA arguments on CPU: ~1 argument/s.
  Verdict        Same architecture as ours (filter -> type -> extract) and confirms it; it keeps one event per
                 article on purpose, so it does not address splitting. Its CPU numbers show why a QA model per
                 argument would be too slow for us.

Other entries of the catalog that matter
  CASE 2021/2022 ESCI (protest news, EN/ES/PT): best systems = sentence-pair classifier + clustering
     (NUS-IDS, 81-93 CoNLL F1). Data only through an application form (not open), no Italian.
  EventNet-ITA (Italian frame parser): AGPL-3.0, MaChAmp, gated dataset; finds frames, not event instances.
  SetFit, sentence-embedding clustering: tested below.


2. EXPERIMENT
-------------
Gold   410 articles, events labelled by Claude from each article's protest sentences (one annotator; check
       gold.txt before trusting single numbers). Classes: none 51, single 185, multi 103, calendar/round-up 71.
       An event = one protest action in one comune on one day. "-" = no comune (national strike, region).
       A national strike plus the local march of a city = 2 events (only the march gets a pin).
Split  DEV 247 / TEST 163, stratified by class, fixed. Tuning = 5-fold CV on DEV; TEST once, trained on DEV.
Score  event F1: predicted vs gold events matched one to one on comune + exact date (calendars excluded);
       pin F1: only events with a comune; count: right number of events; routing: none/single/multi.

Shared steps (all methods)
  places   GeoNames comuni in each sentence (capitalised, not after via/piazza, small comuni only after
           "a / di / in ...", aliases like Reggio Emilia)
  dates    the date parser of pipeline/s6_date_time.py, kept within [published-10, published+60]
  candidates  every (comune, date) a protest sentence points to; a sentence without a place/date takes the
           last one seen before it (title counts), else the article date

TEST results (trained on DEV; 95% bootstrap interval for event F1 is about +-0.07)
  method                                         event F1   P     R     pin F1  count  ms/article*
  L2 router + candidate filter                    0.673    0.79  0.58   0.679   0.59    ~7
  L1 candidate filter, LightGBM                   0.674    0.71  0.64   0.678   0.59    ~4
  L1 candidate filter, logistic regression        0.634    0.75  0.55   0.635   0.60    ~3
  S1 rules: comune named in a protest sentence    0.641    0.62  0.66   0.637   0.51    <0.1
  S1 rules: every candidate (generator recall)    0.572    0.45  0.77   0.561   0.35    <0.1
  B0 today: one event per article                 0.535    0.69  0.44   0.593   0.56    -
  S6 MiniLM clustering + place/date penalty       0.519    0.60  0.46   0.570   0.47    ~170
  S4 MiniLM clustering of protest sentences       0.497    0.63  0.41   0.549   0.49    ~170
  * on top of the shared parsing, ~20-30 ms per article (place finder over all sentences).
  Pairing: when one sentence names several places and several days ("venerdì a Milano e Bologna, sabato a
  Torino"), each place takes its nearest date, not every date. Neutral on the scores (+-0.006), but it removes
  cross pairs like Torino-venerdì.

Routing only (TEST, trained on DEV)               macro-F1   multi F1
  R document features + LightGBM                   0.704      0.782
  R frozen MiniLM embeddings + LR                  0.551      0.653
  R SetFit (MiniLM fine-tuned, 2-fold CV on DEV)   0.567      0.709    (~8 min training per fold on CPU;
                                                                        setfit_router.txt)
  always "single"                                  0.208      0
Document features = number of places / dates / protest sentences, national-strike words, calendar words in the
title ("scioperi", "calendario", "le date"...), list-like lines, length.

What the numbers say
  * Splitting pays: every key-based method beats one-event-per-article (0.54). Recall goes from 0.44 to 0.60+
    with precision kept at 0.70-0.80 by the trained filter.
  * The trained filter + router (L1/L2) is the best family; L1 LightGBM and L2 are within noise of each other.
    L2 is the most precise (0.79): it adds fewer wrong pins.
  * Showcase: showcase_multi_event.ipynb (step by step on real articles + your own text), code in splitter.py.
  * Plain rules (S1) are a good no-training fallback (0.64) and the best at saying "this article is multi".
  * Embedding clustering (catalog S4/S6) is worse than the rules and 20-40x slower: in news, the events of
    one article share vocabulary; what separates them is the place and the day, which the keys use directly.
  * Generator recall is the ceiling: 77% of gold events appear among the candidates. Misses = places not named
    in a protest sentence, squares without the city ("piazza del Popolo"), hamlets, dates the parser cannot read.
  * Remaining errors: background cities ("in contemporanea con Roma, Milano..."), same place but a side date
    (press conference, the day an article was updated), people named like comuni.


3. RECOMMENDATION
-----------------
Use a "split" stage built from what was tested here, not one of the three documents:
  1. candidates (rules above, no model)                       ~20-30 ms, Italian-specific, no GPU
  2. router (LightGBM on document features): none / single / multi / calendar
  3. filter (LightGBM or LR on candidate features) keeps the real (comune, date) pairs
  4. each kept event goes through s7 geocoding (city pin, then address near that city's sentences)
It meets the constraints: CPU, ~10 ms + parsing per article, seeded models, trainable from gold.txt (more
labels = better), all rules in Italian, no external service.

Pipeline changes it needs (not done yet)
  * db: one article can feed several events (an article_events link table instead of articles.event_id)
  * s6/s7 run per event instead of per article (the hour and the address from that event's sentences)
  * calendars: route them apart (one event per listed date/place, or skip them for the map)
  * more gold: label the daily run's new multi-event articles; re-train; the filter features are cheap
Options not taken, and why: DEEIA / GRIT / X-GEAR / OneIE need GPU-sized English models and Italian role
annotations we do not have; CASE ESCI models need gated data; GLiNER-style zero-shot NER was already dropped
for speed (~1 s per article).
