# WRITING PLAN — pseudo-academic article on OSINT V3

Planner output, 2026-11-11. The writer drafts `draft/article.md` from this file alone; the reviser checks the
draft against it. All numbers come from the FACT SHEET (section D); each has a fact ID (`[F-xx]`) and a source file. Use no
number that is not in the fact sheet. Text marked **[verify]** is not supported by the project files. Either
keep the [verify] tag in the draft or leave the claim out.

---

## A. Working title and thesis

**Working title:** *A Protest Monitor on One PC: Building a Daily Protest-Event Map from Local News, Starting
from Zero Labelled Data — with Italy as a Case Study*

(Alternatives: "Cheapest First: A Low-Cost Method for Mapping Protest Events from Online News" ·
"From Headlines to Map Pins: A Reproducible, Country-Agnostic Protest-Event Pipeline, Tested on Italy")

**Thesis (one paragraph):**
A country's daily protest activity (marches, strikes, sit-ins, occupations) can be mapped from its public
online news with a small system. The system runs unattended on one ordinary computer, uses no GPU and no paid
service, and starts with no labelled data. The method is a chain of steps ordered cheapest first. Feeds are read,
headlines already seen are skipped, and a headline filter and a type classifier decide what is worth
downloading. Only then are the text-level steps run: which towns are named, which one is the protest's town,
when the protest happens, where people meet, and the coordinates. Each step follows the same pattern: generate
candidates with a cheap, high-recall method, then let a rule or a small model pick one, and give no answer when
unsure (a wrong pin is worse than no pin). Each method is compared with simpler options on real articles before
it is adopted. Training data comes from a bootstrapping loop. An AI agent writes seed records from daily web searches.
The outlets it cites become the first feed list. LLM-written synthetic headlines and articles train the first
models. Daily-run output is then labelled to test and retrain those models. Italy is the case study. Every
country-specific part (language models, municipality lists, outlet networks, date words, street words,
same-name towns, metonymy such as "Roma risponde") sits in a swappable layer. Over two weeks of daily runs the
Italian build stored 605 protest articles as 558 events from 257 feeds. Most stages beat their baselines by
8–40 points, at a few minutes of CPU time per day.

---

## B. Target

- **Language / format:** English, Markdown, one file `draft/article.md`. Use Markdown headings (`#`, `##`, `###`),
  Markdown tables and one mermaid block. No HTML.
- **Length:** 6,000–8,000 words of body text (tables, code blocks and appendix not counted). Aim for about 7,300.
- **Audience:** technically literate readers: computational social scientists, protest-event-data researchers,
  OSINT and civic-tech practitioners. They know what a classifier, F1 and a gazetteer are. They do not know this
  project.
- **Tone:** academic but readable. Use the first person plural ("we built", "we compared"). Prefer short
  sentences and concrete examples, Italian ones in *italics* with an English gloss.
- **Names:** plain-language names only. **Never** use the internal codes in the text (G1b, G6, E1, A6, S5, s7,
  D3, H1, R1, L2, X2, BASE, etc.). Use these names:
  - s1 → "feed reader"; s2 → "headline filter"; s2b → "protest-type classifier"; s3 → "article downloader";
    s4 → "place-name finder"; s5 → "event-town selector"; s6 → "date and time extractor";
    s7 → "meeting-place selector" + "geocoder"
  - G1b → "word statistics combined with event-shape detectors"; E1 → "headline town first, then a
    mention classifier"; G6 → "offline gazetteer with context checks"; D3 → "most-mentioned date rule"; H1 →
    "first cued start time"; R1 → "the headline filter retrained on real headlines"
  - Model names may be given once each with a short gloss: Italian BERT (dbmdz bert-base-italian-xxl),
    BERTino (small Italian DistilBERT), GLiNER (multilingual zero-shot name finder), GeoNames, ISTAT, Nominatim
    (OpenStreetMap search).
- **No hyperparameters** (no learning rates, epochs, batch sizes, C values, thresholds beyond "a score cut-off").
  One exception: the headline cut-off "0.7 on a 0–1 score" may be mentioned once, because it explains the filter.
- **Citations:** author–year in the text, a short reference list at the end (section E lists the allowed ones).
- **Author guidance (2026-11-11, overrides the numbers rule below):** do not focus on hyper-specific numbers.
  Each stage/section reads as: the problem (with a concrete example), why it is hard, the approach chosen and the
  reasoning, alternatives considered and why they were dropped, the lesson. Keep only a few headline numbers
  where they carry the story, rounded and in words where possible ("about one headline in eight", "roughly 9
  times in 10"). No confidence intervals, sample sizes, win/loss counts, per-second timings or three-decimal
  scores in the body; exact figures may stay in `<!-- source -->` comments for the author. Section 6 is a short
  qualitative summary with at most one compact table of rounded results.
- **Numbers (superseded where it conflicts with the guidance above):** two or three decimals as in the sources. Accuracy can be written as 0.856 or 85.6%, but use one
  style throughout. Give the test-set size wherever a score appears ("on 125 articles").

---

## C. Detailed outline

Word counts are targets. "Facts" refer to fact IDs in section D.

### Abstract (≈180 words)
- Purpose: the whole paper in one paragraph.
- Points: problem (protest news scattered across hundreds of local outlets). Constraint (one PC, CPU, no paid
  services, no labelled data). Method (cheapest-first chain, candidate-then-choose, abstain when unsure,
  bootstrapping from an AI seed agent and synthetic data). Case study Italy (257 feeds, daily since 29 Oct
  2026). Key results: three or four headline numbers. Contribution: a reproducible recipe and a list of what
  to swap per country.
- Facts: F-01, F-04, F-40, F-50, F-61, F-70, F-80, F-110.

### 1 Introduction (≈550 words)
- **1.1 The problem** (≈200): who needs to know where and when people protest today (researchers, journalists,
  civic groups, local administrations). Protest news is scattered and mixed with everything else. Only about
  one headline in eight is about a protest [F-111]. Name the obstacles with Italian examples: several towns per
  article, *sabato*/*domani* instead of dates, ten outlets covering one protest, towns sharing names. Use the
  example "Workers from Valdagno protest at the Valentino shop in Venice" [F-62].
- **1.2 Why news, and why a cheap local system** (≈200): news is public, timely and local, and announcements
  come before the event. Large event databases are general-purpose, coded with a delay and/or costly
  [verify, keep it general]. A system one person can run on one PC with free data can be rebuilt in any
  country. State the ground rules [F-03]: one ordinary PC, runs unattended, a wrong pin is worse than no pin,
  never download the same article twice, every method tested on real articles before use.
- **1.3 Contributions** (≈150): bullet list:
  (1) a country-agnostic pipeline design;
  (2) a bootstrapping procedure from zero labels;
  (3) a full Italian case study with per-stage comparisons against baselines;
  (4) a reproduction guide with a per-country swap list;
  (5) an honest list of limits and ethical risks.

### 2 Related work (≈500 words)
- Purpose: place the work. Cite only what the project files cite. Keep it short.
- **2.1 Protest event data** (≈120): ACLED, GDELT, PolDem and similar databases as general context only.
  Mark every specific claim about them **[verify]**. Do not give their sizes or coverage. Say that they exist,
  that some are human-coded and some machine-coded, and that our aim is a small, local, daily system rather than a
  global database.
- **2.2 Event extraction from news** (≈180): the CASE workshop shared tasks on protest news (2021/2022 event
  sentence coreference, data in English, Spanish and Portuguese, gated access, no Italian) [F-130]. Document-level
  multi-event argument extraction (DEEIA, Liu et al., Findings of ACL 2024) needs given triggers and GPU-sized
  English models. GRIT (Du, Rush & Cardie, EACL 2021) merges all events of a document into one template. Dukic
  et al. (PeerJ CS 2024) use the same filter → type → extract architecture as ours, keep only the main event and
  report slow CPU speeds [F-130]. Lesson: the published systems assume English, GPUs or given triggers.
- **2.3 Event location and geoparsing** (≈150): Tanev & De Longueville (CASE 2023) classify each location
  mention as main or secondary from its ±10-token window. A simple word model comes within 2 F1 points of BERT.
  Gritta et al. ("A pragmatic guide to geoparsing evaluation", arXiv 1810.12368) on metonymy ("Rome" = the
  government), the distance-based error measure, and the most-populous baseline. Say that we use both
  [F-60, F-62].
- **2.4 Tools** (≈50): GLiNER (zero-shot name finding), SetFit and Model2Vec (cheap text classifiers we compared),
  GeoNames, Nominatim. One line each, no claims beyond what the project used.

### 3 The general method (≈1,100 words)
- Purpose: the core contribution. It must read as **country-agnostic**: no Italian words except in clearly
  marked examples.
- **3.1 Task definition** (≈150): input = the day's items from a list of news feeds. Output = one record per
  protest event: type (from a small typology), date, start hour, municipality, meeting place, coordinates with
  a precision flag (street / town / none), and the list of source articles. One event = one protest action in
  one municipality on one day [F-95].
- **3.2 The chain, cheapest first** (≈300): the mermaid diagram (Figure 1, section F). The funnel: each step
  sees only what the previous step let through, so the expensive steps (download, name finding, transformer
  scoring) run on hundreds of items, not thousands. Use the 10 Nov funnel as the example: 6,364 → 4,667 →
  389 → 264 → 252 → 226 [F-111]. Also: fingerprints of seen items (URL and normalized title, kept 14 days)
  [F-114]; models load only when an earlier step left them work; nothing is downloaded twice; failed downloads
  for network reasons are retried the next run; blocked or paywalled pages are dropped [F-115].
- **3.3 Design principles** (≈450, one short paragraph each):
  1. *Candidates, then choice.* Each location and time question is split into (a) a cheap, high-recall
     candidate generator and (b) a chooser. The candidate set caps the achievable accuracy: dates 97%
     [F-71], meeting places 81% [F-82], multi-event 77% [F-96]. Measure that ceiling first.
  2. *Abstain rather than guess.* A town pin is better than a wrong street pin. No pin is better than a wrong
     town. Street pins are checked against the chosen town [F-83].
  3. *Offline first, online only to verify.* The place lookup is an offline gazetteer. The online map search is
     used only to place a street, under a 1 request/second policy, with a cache [F-81, F-85].
  4. *Simplest method that ties wins.* Every stage was a bake-off of several methods on real, held-out
     articles. A more complex model was adopted only when it clearly won (meeting place) and not when it was
     within noise (dates, neural nets) [F-72, F-90].
  5. *Synthetic data to train, real data to test.* Never score on synthetic data. Where possible, train on
     older articles and test on newer ones [F-84].
  6. *Keep everything for re-running.* Every scored headline is stored with its score. Protest articles keep their
     text. Events can be regrouped after rule changes [F-116].
  7. *Fit the machine.* CPU only, 2–3 threads, low priority (6 threads crashed the PC) [F-02].
- **3.4 Storage and de-duplication of events** (≈150): one SQLite file, five tables (seen, titles, articles,
  events, runs). Rule for merging events from several outlets: same municipality, dates at most one day apart,
  titles sharing enough words (a stricter overlap when the types differ). The first, looser rule merged
  unrelated Milan and Rome protests and was tightened [F-117]. Keep it qualitative (no thresholds).
- **3.5 Output** (≈50): a single self-contained HTML map, rebuilt after each run, with filters by date and type
  [F-118].

### 4 Bootstrapping from zero labelled data (≈900 words)
- Purpose: the second contribution. How a monitor gets started when there are no labelled examples, no source
  list and no model. Present it as general, with the Italian numbers as the example. Use the bootstrapping
  timeline table (Table 2, section F).
- **4.1 Seed records from an AI agent** (≈250): an AI agent (Claude) searched the web each day for protest
  news and wrote one structured record per article: source, link, title, publication time, relevance,
  protest types, date, start hour, town, meeting address. Give the record format as a short JSON example
  (use the Airola record, section D). Numbers: 58 daily files, 5 Sep – 9 Nov 2026, 628 records, 354 distinct
  article links, 615 marked relevant [F-20]. An aggregation step validates the records, fills missing types
  from title keywords, splits multi-town strings and merges records into events on (date, towns, types,
  address): 558 records → 499 events in the 9 Nov run [F-21]. Say plainly that these records are the
  agent's reading and were not checked by a second person. They served as the first answer key [F-22].
- **4.2 From outlets to feeds** (≈150): the outlets in the seed records are, by construction, outlets that
  cover protests. A script mapped each source to its domain and probed common feed paths (WordPress, `/rss`,
  etc.): on the 26 Sep snapshot, 91 sources, feeds found for 68 [F-23]. After a manual check this gave the
  first list of 77 feeds [F-24].
- **4.3 Synthetic training data** (≈250): a few hundred real positives are too few to train on. A local LLM
  (gemma4:e4b via Ollama) wrote headlines from event specifications sampled in Python (type, topic, actor,
  place, status, date hint, outlet register), so the label is known by construction. Few-shot examples come
  from the seed headlines. Output: 7,090 headlines in the training file (5,612 protest, 1,478 not)
  [F-25]. Dates were masked so the model cannot learn "October means protest" [F-26]. For the location tasks:
  8,000 LLM-written articles with every place mention tagged with a role (event venue, route start, origin of
  participants, institution, …) and 3,000 template-built "hard" articles (police HQ acting, past events, other
  towns) [F-27]. Point to make: labels come from the specification, never from the model's own reading.
- **4.4 Closing the loop with real daily data** (≈200): once the pipeline ran, its output became new real data.
  1,773 daily-run headlines labelled for the headline filter. Daily-run and outlet-search articles extended the
  meeting-place set to 1,092 real articles. 142 daily-run articles were added to the multi-event set. 34 fresh
  articles were used for the event-town check [F-28]. The first real test showed that synthetic data had
  overstated performance (headline filter: 97% recall on the seed test vs F1 0.82 on real daily headlines)
  [F-40, F-41]. Retraining on real headlines helped (+0.047) [F-42]. Note who labelled: the same AI
  assistant, one annotator [F-29].
- **4.5 Expanding the sources** (≈150): the 77 first feeds were mostly national and large regional papers.
  Two searches added more: (a) a hand-made list of movement sites (radios, unions, anarchist, communist,
  anti-high-speed-rail, antimilitarist) and local outlets, each probed for a feed; (b) 81 Google News searches
  (protest words, alone and with each region name, last 30 days): 788 outlets, 290 new, 171 with a feed. Each
  candidate feed was rated with the headline filter (protest headlines per week). Result: +82 + 101 = 257 feeds
  [F-30, F-31]. Mention the sites without a feed and the ones that refused requests [F-32].
- Also mention briefly (one or two sentences, in 4.3 or 5.2) how classifier ideas were found. An LLM was prompted
  with panels of random personas (editor, linguist, librarian, …) to propose classifiers. About 60 ideas came
  out, 20 were vetted and about 40 runs were scored, baselines and controls included [F-51].

### 5 Case study: Italy (≈1,700 words)
- Purpose: show how each general step was adapted to Italy and what it achieved. Per subsection: the Italian
  problem (with an example), the method kept, the result against the baseline, and one sentence on what failed or
  was dropped. Keep each subsection short. The full numbers go to Table 1 (section 6).
- **5.0 Setting** (≈120): Italian online news. 7,904 municipalities (*comuni*) [F-131]. A large network of
  city-level outlets (e.g. the Citynews "<City>Today" sites, which show up in the feed lists and as false town
  hits such as "TrentoToday") [F-32, F-63]. Movement blogs, radios and union sites. A protest repertoire of
  *corteo/manifestazione* (march/demonstration), *sciopero* (strike), *presidio/sit-in/occupazione*
  (sit-in, picket, occupation) [F-50].
- **5.1 Headline filter** (≈220): an Italian BERT fine-tuned on the synthetic headlines. It scores every
  headline, about 25 ms each on CPU. Seed test: 96–97% of protest headlines caught, 1.2% of ordinary headlines
  flagged. On 1,773 real daily headlines: F1 0.824. Cheaper models are worse (SetFit 0.779, TF-IDF + logistic
  regression 0.752, Model2Vec 0.742). Italian traps: *occupazione* also means employment, *presidio* also a
  hospital/garrison. Opinion pieces and slogans in real feeds never appeared in the synthetic data
  [F-40–F-43].
- **5.2 Protest-type classifier** (≈220): four classes (none, march, strike, sit-in/picket/occupation),
  decided from the headline before download. The winner combines word statistics with 14 "event-shape"
  detectors: duration, route, fixed place, several days or camping, occupied, actor, claim, sector, strike /
  march / sit-in words, negation (revoked, suspended), question, upcoming weekday. Macro-F1 0.901 on 992 real
  headlines vs 0.795 for keyword rules. A fine-tuned BERT gave 0.849 at about 100× the cost. Effect: on the
  first run, 216 protest headlines → 143 typed protests [F-50–F-53].
- **5.3 Place-name finder** (≈180): GLiNER (multilingual) asked for *città* and *persona*. Persons are kept so
  that surnames that look like towns can be removed. Alternative: a lookup in the ISTAT/GeoNames list with
  Italian rules. Capital letter required. Longest name wins ("San Giuliano Milanese" before "San"). Skip common
  words that are places ("Italia", "Centro", "Monte"). A street or building word just before means a street
  ("via Roma", "stazione di Bologna"). Small comuni need a locative word before them ("a Airola"). Both find
  the true town about 85–90% of the time; the lookup is about 100× faster. GLiNER stays the default until a
  week-long comparison is done [F-63, F-64].
- **5.4 Event-town selector** (≈280): the Italian example (Valdagno/Venice). Method: a comune in the headline
  wins. Otherwise each mention in the body is scored by a logistic regression on the ±10-word window (after
  Tanev & De Longueville) plus position, repetition, title overlap, population and Italian metonymy/origin cues
  ("governo di Roma", "Roma risponde", "partiti da") after Gritta et al. Results: 0.856 vs 0.728 (old
  first-town rule) on 125 multi-town articles, mean error 45 km vs 97 km. On 34 fresh daily articles: 0.912 vs
  0.765. The most-populous baseline fails (0.592) because many protests happen in small towns. The window
  words alone score only 0.69, and the metonymy cue fires on 4.5% of mentions with no measurable effect.
  [F-60–F-62, F-65]
- **5.5 Date and time extractor** (≈250): Italian date expressions (*sabato 6 settembre*, *06/09*, *sabato
  prossimo*, *domani*, *ieri sera*). Feed times are in UTC and are converted to Italian time first, or *oggi*
  in a late-evening article points to the wrong day. Method: text patterns list every date; relative words are
  resolved from the publication date; the most-mentioned date in a window from one day before publication to
  60 days after wins. Start hour: the first time after *ore / alle / dalle* from 07:00, headline first.
  Results: date 0.836, hour F1 0.627. Trained rankers reach at most 0.856 / 0.640 at 30–50× the cost.
  A date-parsing library got 0.632 and the previous neural approach 0.761 at about 1 s per article. Half of
  the date errors are strike calendars; on single-event articles about 0.91 [F-70–F-73].
- **5.6 Geocoding the town** (≈200): offline GeoNames + ISTAT, with a ladder of municipality > provincial
  seat > district > hamlet. Districts and hamlets only with evidence; a province or region named in the article
  breaks ties; a guard for foreign articles. Traps: "Brescia" is also a province; Italy has hamlets called
  Parigi and Calabria. 0.980 on 1,095 names with 0.7% wrong pins, vs 0.586 (16.1% wrong) for the earlier online
  "name, Italia" search [F-80, F-81].
- **5.7 Meeting place and street pin** (≈280): a town pin is within 1 km of the meeting point only about a third
  of the time (0.337) [F-83]. Candidates come from street patterns (*via / piazza / corso* + name; public
  buildings: *prefettura, questura, stazione, tribunale*) plus GLiNER places: the true place is among them in
  81% of articles. Hand-set rules first, then a logistic regression, then BERTino (Italian DistilBERT). BERTino
  reads each candidate in a 30-word window together with the headline. It was trained on older real
  articles plus 2,000 synthetic ones and tested on 331 newer ones: 0.921 vs 0.858 for the regression (+0.063,
  CI +0.03 to +0.10, 28 wins / 7 losses). Synthetic data helped BERTino but hurt the regression. The model
  relies on Italian cue words (*partenza, concentramento, ritrovo, appuntamento, davanti, sotto*, and the hour).
  The street is looked up online and kept only if it falls inside the chosen comune. On the first 257-feed
  run 74 of 252 articles got a street pin, against 38 of 338 under the rules [F-82–F-87].
- **5.8 What was tried and not adopted** (≈150, a short paragraph or a bullet list): neural nets from scratch
  (MLP, GRU, LSTM) vs the regressions: no real gain [F-90]. GLiNER asked directly for "the protest's place":
  worse [F-64]. GLiNER2: misses towns [F-64]. Embedding clustering for multi-event articles: worse than rules
  [F-96]. Cheaper headline models [F-43].

### 6 Evaluation summary (≈350 words + Table 1)
- Purpose: one table that a reader can quote. Then a short discussion.
- Table 1 (section F) lists the stage, the test set and its size, the baseline, the method kept, the score, the
  speed and the source.
- Discussion points:
  (a) most gains come from structure (candidates + choice, headline first), not from model size;
  (b) a pretrained transformer paid off where context words matter (headline relevance, meeting place) and did
  not where rules capture the signal (dates, type);
  (c) synthetic-only evaluation was misleading;
  (d) test sets are small (34–331 items), so differences under about 0.05 are noise [F-64, F-96];
  (e) no end-to-end accuracy of finished map records was measured. Say this explicitly.

### 7 Operating it daily (≈450 words + Table 3)
- Purpose: show that it runs and what it costs.
- Points: Windows scheduled task at 08:00 that runs late if the PC was off [F-119]. A log file plus a `runs`
  table with per-step counts and timings [F-116]. Run history table (Table 3): 14 runs, 29 Oct – 11 Nov 2026,
  no runs 4–8 Nov (PC off) [F-100, F-101]. Typical runs take 1–4 minutes. The first 257-feed run took 12.5 min,
  of which place-name finding 285 s, headline scoring 124 s, geocoding 116 s and meeting-place model 102 s
  [F-102]. A normal 257-feed day afterwards took 92 s [F-103]. Database totals: 605 articles, 558 events
  (105 street pins, 305 town pins, 148 without a pin); 346 marches, 136 strikes, 76 sit-ins; 30 events
  reported by 2+ outlets [F-104–F-106]. Share of protest headlines per run [F-111]. An interrupted run on
  11 Nov shows a weakness [F-107]: describe it carefully as an observed failure mode, marked [verify].
- Cost: a few minutes of CPU a day. Downloads only for protest articles. Free data sources. One online
  service (Nominatim) at 1 request/second, cached [F-85].

### 8 Reproducing it in another country (≈850 words + Table 4)
- Purpose: a practical recipe. Numbered steps, each with what to build, how long the Italian version took
  (calendar dates only, from section D), and what to check.
- Steps:
  1. **Define the typology and the event unit** (what counts as one event; local protest repertoire).
  2. **Seed records**: run an AI agent (or human coders) on daily web searches for 4–8 weeks with a fixed JSON
     schema. Validate and aggregate into events. (Italy: 5 Sep – 9 Nov, 58 daily files [F-20].)
  3. **Feeds**: map seed outlets to feeds; then a site list of movement and local outlets; then news-search
     discovery by region; rate each feed by protest headlines per week; drop dead feeds after a week [F-23,
     F-30, F-31].
  4. **Synthetic data**: generate headlines from sampled specifications (label by construction, few-shot from seed
     headlines, mask dates). Generate articles with role-tagged places and template-built hard negatives
     [F-25–F-27].
  5. **Headline filter**: fine-tune a monolingual BERT for the language (or a multilingual one). Check it at once on
     real feed headlines, not only on the seed test.
  6. **Type classifier**: translate the event-shape detectors (duration, route, fixed place, …) into the
     language. Combine them with word statistics.
  7. **Gazetteer and geocoder**: national municipality list from the statistics office + the GeoNames
     country extract; define the admin ladder (municipality > seat > district > hamlet); add context guards
     (province/region named, foreign-article guard).
  8. **Town selection**: headline town first, then the mention classifier. Rewrite the metonymy and origin cue
     lists. Train on a few hundred labelled articles.
  9. **Dates**: rewrite weekday, month, relative-day and time-cue patterns. Set the local time zone. Pick the
     most-mentioned date.
  10. **Meeting place**: street-type words, public-building list, meeting cue words. A small pretrained model in
      the local language if one exists. An online street check limited to the chosen town.
  11. **Run daily, label, retrain**: store everything, label a sample of daily output, retrain, re-run on the
      stored history.
- Table 4 "What to swap per country" (section F).
- **Effort:** the Italian build took about ten weeks of calendar time, from the first seed file (5 Sep) to the
  meeting-place model going live (10 Nov) [F-10]. Do **not** give person-hours (not recorded). Say what
  carries over unchanged: the chain, storage, de-duplication, evaluation harness, map, and probably GLiNER
  (multilingual).
- Warn: the language-specific rules are the bulk of the work. Expect to redo the date rules, gazetteer rules and
  cue lists.

### 9 Limitations (≈450 words)
- Bullet or short paragraphs:
  - small test sets (34–331 per question), differences under ~0.05 are noise [F-64, F-96];
  - one annotator for almost all labels, an AI assistant (Claude); no inter-annotator agreement measured [F-29];
  - no end-to-end evaluation of finished records; no measure of coverage (share of all Italian protests found);
  - one record per article: multi-event articles and strike calendars lose events (studied, not deployed:
    event F1 0.67 vs 0.54) [F-95, F-96];
  - gazetteer false hits ("Pablo Iglesias" → Iglesias, "America Latina" → Latina, "San Siro") and foreign
    articles pinned on a comune named in passing [F-65];
  - past weekdays resolve forward ("il corteo di sabato" in a Tuesday article) [F-73];
  - gold start hours are incomplete, so the hour score is underestimated [F-73];
  - feed bias: what the outlets cover; blocked and paywalled pages are dropped; some movement sites have no feed
    [F-32, F-115];
  - 148 of 558 events have no pin (abroad, national, or no place) [F-104];
  - some stored event dates are far from the run dates (earliest 2020-05-14, latest 2027-01-03), which points to
    date-extraction errors or historical references [F-106] [verify individual cases];
  - single PC: the machine must be on; an interrupted run can lose the day's articles [F-107];
  - the retrained headline filter is not deployed [F-42].

### 10 Ethics (≈450 words)
- Points to make:
  - **Public sources only**: RSS feeds and public article pages. No social media, no logins, a polite
    user agent, and no paywall circumvention (paywalled pages are dropped) [F-115, F-132].
  - **Events, not people**: records hold type, date, hour, town, meeting place, sources. No names of
    participants or organisers are extracted into the database. GLiNER finds *person* names only to discard them
    as town candidates [F-63]. Article texts are stored locally for re-running, not published. Model weights,
    databases and article texts are kept out of version control [F-133].
  - **Dual use**: a map of where and when protests will happen helps researchers and journalists. It could
    also help those who want to police, disrupt or attack protests. Announced meeting points are already public,
    but aggregating them lowers the cost of surveillance. Mitigations to discuss: aggregate or delayed
    publication, town-level pins only for public versions, no actor or organiser field, access control
    [these are recommendations, not implemented features: say so].
  - **Labelling by one AI annotator**: biases of the annotator propagate. There is no human or second-annotator
    check. Labels are reproducible but not validated [F-29].
  - **Synthetic data**: LLM-written headlines and articles invent people and quotes. They stay internal
    training data and are never shown as news.
  - **Errors have consequences**: a wrong pin can attribute a protest to the wrong town. Hence the
    abstain-first design [F-03].
  - **Legal context**: data-protection law (GDPR in the EU) and press-reuse rules apply when adapting the method
    [verify; keep it general, no legal claims].

### 11 Conclusion and future work (≈250 words)
- Restate: a cheap, transparent chain, bootstrapped by an AI agent and synthetic data, then improved with real
  daily data, is enough for a usable national protest map. Italy shows that the country-specific layer is
  mostly rules and lists.
- Future work (all from the TODO file, presented as plans): deploy the retrained headline filter; retrain
  the meeting-place model on all 1,092 real articles; prune feeds with no protest headlines; split
  multi-event articles and calendars; a second annotator on a sample; compare the place finders on a week of
  articles; a kilometre-error column in the geocoding evaluation; possibly two runs a day [F-120].

### References (≈150 words, not counted)
- Only the works in section E. Mark [verify] on any detail (venue, year, pages) not given in the files.

### Appendix A: Repository map and commands (not counted, ≈300 words)
- A table: folder → role (section F, Table 5). Commands: `python -m pipeline.daily` (+ `--offline`,
  `--city-method gazetteer`, `--address-method classifier|rules`, test run with `--feeds 20 --per-feed 20 --db
  data/test.db`), `python visualization/build_map.py [--days 30]`, `python RSS/discover_feeds.py`,
  `python RSS/discover_gnews.py`, `python "event city/evaluate_event_city.py"` [F-134].
- State that model weights and databases are not in the repository and must be retrained or shared
  separately [F-133].

---

## D. FACT SHEET

Paths are relative to `C:\Users\86153\Desktop\PROJECTS\Osint V3\`. "deck" = `slides/build_pipeline_deck_reviewed.py`
(numbers typed by hand into the slide script; line numbers given). "db" = `data/osint.db`, queried read-only on
2026-11-11.

### D.1 Project, constraints, timeline
| ID | Fact | Source |
|---|---|---|
| F-01 | Reads 257 Italian news feeds daily; output per protest: type, date, hour, town, street, map pin, sources | deck l.113–118; `RSS/new_rss_sources.csv` (257 unique feed URLs, 260 rows) |
| F-02 | One ordinary PC, CPU only, no paid services; heavy jobs on 2–3 CPU threads at low priority ("6 threads crashed the PC"). An RTX 3060 is present but unused (CPU-only torch) | TODO.txt header and §5a; deck l.118 |
| F-03 | Ground rules: one PC, no GPU, no paid services; runs unattended; a wrong pin is worse than no pin; never download the same article twice; every method tested on real articles before use | deck l.136–138 |
| F-04 | Running daily since 29 Oct 2026 (first run 29 Oct 21:18) | db `runs` run 1; deck l.120 |
| F-10 | Timeline: seed files 5 Sep → 9 Nov 2026; feed extraction on the 26 Sep aggregate; synthetic headlines generated from 1 Oct; synthetic location articles file 21 Oct; headline BERT saved 21 Oct; type model 29 Oct; first daily run 29 Oct; event-town stage 3 Nov; titles table 9 Nov; BERTino + 257 feeds 10 Nov | `Claude_Input/` filenames; `0_RSS_extractor.ipynb` output; `synthetic data/outputs/synthetic_titles.jsonl` ts; file dates; `run_config.json`; TODO.txt; db `runs` |
| F-11 | An earlier version of the project (V2) existed; it used online Nominatim "name, Italia" for towns and GLiNER for dates. It is the "previous version" baseline | TODO.txt; `geocoding/results.json` "N0 … (V2)"; date README |

### D.2 Bootstrapping
| ID | Fact | Source |
|---|---|---|
| F-20 | Seed records: 58 daily JSON files (0905 … 1109), 628 records, 354 distinct article URLs, 615 relevant / 13 not, 259 distinct source names. Type tags: manifestazione 224, corteo 197, sciopero 178, presidio 135, protesta 84, sit-in 49, occupazione 40, flash_mob 33 | `Claude_Input/*.json` (counted 2026-11-11) |
| F-21 | Aggregator run of 9 Nov: 54 files, 558 records (535 valid, 23 with issues, mostly empty types), 9 types filled from title keywords, 15 multi-town records, 499 distinct events, 39 groups with 2+ sources | `0_Input_Aggregator.ipynb` outputs; `Claude_Input/aggregated/aggregated_20261109_185001.json` (499 events) |
| F-22 | The deck's earlier figure: "276 articles, merged into 235 distinct events" (older snapshot). The evaluation labs use **286 seed articles** with fetched text (275 with gold date, 155 with gold hour; 196 with gold address) | deck l.191; `protest classifier/date extractor/README.txt`; `geocoding/addrlab.py` docstring |
| F-23 | Feed extractor on the 26 Sep aggregate (105 events): 91 sources mapped to domains, feeds found for 68 by probing common paths | `0_RSS_extractor.ipynb` outputs |
| F-24 | First feed list: 77 feeds (75 working on one test fetch: 1,854 titles) | deck l.195; db `runs` 1–11 `feeds: 77`; `model finetuning/bert_finetune.ipynb` last cells |
| F-25 | Synthetic headlines: training file `merged_2.json` has 7,090 headlines (5,612 protest, 1,478 not); after de-duplication train 6,025 (4,769 pos) + validation 1,062 (841 pos). Generator: local LLM `gemma4:e4b` via Ollama, Python-sampled specs (type, topic, actor, place, status, date hint, register), 10 headlines per call, few-shot from seed headlines; `synthetic_titles.jsonl` holds 4,606 protest headlines from that model. Deck: "about 7,000 headlines … ordinary headlines from the feeds added negatives" | `synthetic data/outputs/LLM_Generated/merged_2.json`; `run_config.json`; `generate_synthetic_titles.py` docstring; deck l.197–199 |
| F-26 | Dates and times masked as [DATA] before training/scoring | `run_config.json` (mask_dates, note); deck l.199 |
| F-27 | Location synthetic data: 8,000 LLM-written articles with role-tagged place mentions (19,178 address candidates) + 3,000 template-built hard articles (9,953 candidates) = "11,000 synthetic". Which LLM wrote the 8,000 is not stated (folder named `protest_locations_synth_claude`) **[verify generator]** | `labeled_locations/README.txt`; `convert_synthetic.py`, `make_hard_synthetic.py` docstrings |
| F-28 | Real data added after launch: 1,773 daily headlines (29 Oct – 2 Nov) labelled; meeting-place corpus 1,092 real articles = seed 286 + seed_new 35 + daily 338 + search 433 (older articles from 30 WordPress outlets via search feeds); multi-event set 410 = 268 seed + 142 daily; 34 fresh event-town articles | TODO §2; `labeled_locations/README.txt`; `multi-event_extraction/README.txt`; `event city/README.txt` |
| F-29 | Labels by one reader, Claude (the AI assistant), including seed gold, multi-event gold and the 1,092 meeting-place labels; no second annotator | TODO §5a, §5b; `event city/README.txt` known limits; deck l.572–573 ("checked by one person (the AI assistant)") |
| F-30 | Feed expansion 10 Nov: 77 → 257. +82 from a site list (movement radios, anarchist, communist, NO TAV, unions, local outlets: 104 candidates, 82 found), +101 from Google News | deck l.216–220; `RSS/candidate_feeds.csv` (104 rows: 65 local, 39 movement; 82 found) |
| F-31 | Google News discovery: 81 searches (protest words, alone and with each region, Italian edition, last 30 days): 788 outlets, 290 new, 171 with a feed; each feed rated by the headline filter (protest headlines per week) | deck l.208–211, 217; `RSS/discover_gnews.py` docstring; `RSS/candidate_feeds_gnews.csv` (290 rows, 171 found) |
| F-32 | No feed: FAI, NO TAV Torino, Spinta dal Bass, Rifondazione, Ultima Generazione, Resistenze. Refused (403): CARC, VicenzaToday. USB's feed stopped 9 Oct | TODO §6; deck l.223–224 |
| F-33 | First 257-feed run: 379 of 389 protest headlines came from new feeds, inflated by their older items read once. **Do not use as a yield figure without that caveat** | deck l.220 |

### D.3 Headline filter
| ID | Fact | Source |
|---|---|---|
| F-40 | Italian BERT (dbmdz/bert-base-italian-xxl-cased) fine-tuned on synthetic headlines. Seed test: 208 real protest + 9 real hard negatives + 754 ordinary RSS headlines. AUC 0.993, AP 0.954; recall 0.966 at cut-off 0.5, 0.962 at 0.7; false alarms on ordinary headlines 1.2%. Deck: "97% caught, 1.2% wrongly flagged" | `run_config.json`; `bert_finetune.ipynb` eval output; deck l.242–244 |
| F-41 | Real check on 1,773 daily-run headlines (29 Oct – 2 Nov; labelled from the title only, generously): at 0.7 P 0.82, R 0.82, F1 0.824 | TODO §2; deck l.258 |
| F-42 | Retrained on real headlines + synthetic replay: later-day test (890 headlines) F1 0.869 vs 0.821 (+0.047, 95% CI +0.013 to +0.086). **Not deployed: the model was not saved; the 1,773 labels sit only in an old scratchpad** | TODO §2; deck l.262–264 |
| F-43 | Cheaper alternatives on the 1,773: SetFit 0.779 (7–13 ms), TF-IDF + logistic regression 0.752 (<1 ms), Model2Vec 0.742 (0.1 ms); BERT ~25 ms/headline | deck l.258–261; TODO §2 |
| F-44 | Cut-off 0.7 on a 0–1 score | `pipeline/config.py` TITLE_THRESH |
| F-45 | Every scored headline (kept or not) stored with its score since 9 Nov (`titles`, 8,939 rows on 11 Nov) | TODO §2; db |

### D.4 Protest-type classifier
| ID | Fact | Source |
|---|---|---|
| F-50 | Classes: none, march/demonstration (incl. *protesta*, flash mob), strike, sit-in/picket/occupation. Train 6,082 synthetic headlines; test 992 real (none 754, march 139, sit-in 52, strike 47) | `protest classifier/README.txt` |
| F-51 | About 60 ideas generated by prompting an AI with random persona panels (`all_ideas.json` 60, `vetted_ideas.json` 20); 41 result entries incl. baselines and controls | `classifier ideas/generate_ideas.ipynb`; `protest classifier/results.json` |
| F-52 | Kept: word statistics (TF-IDF logistic regression) + 14 event-shape detectors (gradient boosting), combined: macro-F1 0.901 (CI 0.868–0.932), 0.3 ms/headline. Shape detectors alone (with GBM) 0.890; TF-IDF alone 0.867; keyword rules 0.795; always "none" 0.216. Fine-tuned BERT 0.849 at ~40 ms (deck only, not in results.json) | `protest classifier/results.json`; deck l.279–283; `pipeline/s2b_event_type.py` |
| F-53 | First run: 216 protest headlines → 143 typed protests (73 dropped as "none" before download) | db `runs` run 1; deck l.287 |
| F-54 | The 14 detectors: span (duration), route, fixed place, days/camping, occupied, actor, claim, sector, strike words, march words, sit-in words, negation (revoked/suspended/postponed), question mark, upcoming weekday | `pipeline/s2b_event_type.py` SHAPE_DETECT |

### D.5 Place-name finder and event-town selector
| ID | Fact | Source |
|---|---|---|
| F-60 | Event-town method: headline comune wins; else a logistic regression on the ±10-token window (TF-IDF) + 12 features (position, first sentence, sentence index, in title, repeats, first mention, order of appearance, log population, metonymy cue before/after, origin cue, street-like context). Trained on 1,212 mentions (827 event places) from the multi-event gold. ~6 ms/article | `event city/README.txt`; `pipeline/s5_event_city.py` |
| F-61 | 5-fold CV, 125 articles with 2+ comuni: first-town rule 0.728 (97 km mean error); headline-else-first 0.816 (62 km); most mentioned 0.768; most populous 0.592 (114 km); classifier alone 0.840 (49 km); **headline-then-classifier 0.856 (45 km), +0.128 [CI +0.06, +0.20]**. Single-event subset (72): 0.708 → 0.875 | `event city/README.txt` |
| F-62 | Fresh check, 34 daily-run articles labelled before scoring: old rule 0.765 (76 km) → **0.912 (13 km)**, +0.146 [+0.03, +0.27]. Example "Workers from Valdagno protest at the Valentino shop in Venice". Literature: Tanev & De Longueville 2023 (window SVM within 2 F1 of BERT); Gritta et al. (metonymy "Roma risponde") | `event city/README.txt`; deck l.318–322 |
| F-63 | Place finder default: GLiNER multi v2.1, labels *città*, *persona* (persons kept to remove surname look-alikes). Gazetteer alternative rules: capital letter; longest name; skip "Italia", "Centro", "Monte"; street/building word before = street; small comuni need a locative word; shared names go to the biggest. ~10 ms vs ~1.2 s per article. False hits to fix: "Zadra", "Meta", "Celere", "Vinted", "TrentoToday" | `pipeline/config.py`; `pipeline/s4_gazetteer.py`; TODO §7 |
| F-64 | Finder comparison. Seed set (212 articles): recall 0.858 (gazetteer) vs 0.835 (GLiNER); first candidate = gold 0.708 vs 0.712; 8.6 vs 1,189 ms/article (gazetteer rules tuned on these articles). GLiNER playground TEST (172): true town among candidates 0.890 (GLiNER) vs 0.895 (gazetteer); GLiNER2 0.674–0.802; asking GLiNER for "the protest's place" 0.66 vs 0.75. "Differences under ~0.05 are noise" on these sets. Deck summary: "both about 85%" | TODO §1; `event city/GLiNER_Playground/README.txt`; deck l.304 |
| F-65 | Accepted risks: "Pablo Iglesias" → Iglesias, "America Latina" → Latina, "San Siro" stadium → San Siro (CO). Window words alone 0.69; metonymy cue fires on 4.5% of mentions, weight ~0. On 264 stored articles the selector changed the town of 26 and pinned 11 new, mostly fixes | `event city/README.txt` |

### D.6 Date and time
| ID | Fact | Source |
|---|---|---|
| F-70 | Test: 286 seed articles, split by event: DEV 78 / TEST 208; date scored on 201 test articles with a gold date (deck), hour on 208 | `date extractor/README.txt`; deck l.375 |
| F-71 | Ceiling: gold date among candidates or = publication date in 0.97 of articles | `date extractor/README.txt` |
| F-72 | Date (exact day): most-mentioned rule **0.836** (<1 ms); best stacked rankers 0.856 (36 ms); one trained ranker 0.851 (6 ms); first explicit date 0.761; previous neural approach (GLiNER) 0.761 at ~1 s; dateparser 0.632; publication date 0.308. Hour F1: first cued time **0.627**; stack 0.640; first clock time 0.597; GLiNER 0.424; dateparser 0.293. Deck: 22 date and 16 hour methods compared | `date extractor/README.txt`; deck l.376, 381–394 |
| F-73 | Half of date errors are strike calendars listing 5–16 strikes; single-event articles ~0.91. Gold hours incomplete. "Sabato" in a Tuesday article = last Saturday, but the rule picks the next. Feed times are UTC → converted to Italian time | `date extractor/README.txt`; TODO §4; deck l.357–360, 400–412 |

### D.7 Geocoding and meeting place
| ID | Fact | Source |
|---|---|---|
| F-80 | Town geocoding test: 1,095 names (347 GLiNER candidates from 209 real articles, 481 seed towns, 267 synthetic); right = within 15 km of the comune | `geocoding/geolab.py`, `build_testset.py`, `testset.csv` |
| F-81 | Offline gazetteer with context checks **0.980** (CI 0.972–0.987), wrong pins 0.7%, <1 ms/name; + verified online fallback 0.980 (1.1% wrong, ~168 ms); ladder + hamlet guard 0.974 (1.3%); exact comune name 0.963 (0.6%); unverified online fallback 0.941 (5.2%); online "name, Italia" (previous version) **0.586** (16.1% wrong, ~0.6 s); online Italy-only 0.331; largest place with that name 0.567 (42.6%) | `geocoding/results.json` |
| F-82 | Meeting-place candidates: street patterns 0.67, GLiNER places 0.77, both **0.81** of 229 articles with a known address | `Bert_For_address_extraction_playground/README.txt` |
| F-83 | First rule version, 86 test articles, pin within 1 km: town pin only 0.337; first street mention 0.674 (17.4% wrong street pins); best-scored 0.721 (12.8%); scored + abstain 0.674 (8.1%); + town named nearby (used until 9 Nov) 0.628 (4.7%) | `geocoding/results_addresses.json`; deck l.445–450 |
| F-84 | Meeting-place labels: 2 = meeting place, 1 = other protest place (route, end, landmark), 0 = other. Real set: 1,092 articles; 555 name a meeting place, 464 none; 4,689 candidates | `labeled_locations/README.txt` |
| F-85 | BERTino on 331 newer articles (trained on older seed articles): regression 0.858, BERTino real only 0.894, **BERTino + 2,000 synthetic 0.921**; vs regression +0.063 (CI +0.030 to +0.100; 28 wins / 7 losses); vs real only +0.027 (CI +0.000 to +0.054). With abstention P 0.78 / R 0.84 vs regression 0.65 / 0.75. Synthetic helps BERTino, hurts the regression. Mix training 88 min on 2 threads. Deployed 10 Nov; trained on the 321 older real articles + 2,000 synthetic | `Bert_For_address_extraction_playground/README.txt`; `pipeline/s7_address_classifier.py`; TODO §5a |
| F-86 | Attention/blanking: cue words *partito/partenza, da, concentramento, ritrovo, appuntamento, sotto, davanti, occupato* and hour numbers; removing cue words drops top-1 to 0.86 | playground README |
| F-87 | Street pins: first 257-feed run 74 of 252 articles got a street pin vs 38 of 338 under the rules. Street kept only if the online lookup lands in the same comune and the town name is within 400 characters; Nominatim max 1 request/s, cached | TODO §5a; deck l.476; `pipeline/s7_geocode.py` |
| F-88 | Speed: BERTino ~50 ms per candidate, ~0.2 s/article (s7 docstring) vs ~0.4 s/article (TODO, deck). **Use "a fraction of a second per article"** | `s7_address_classifier.py`; TODO §5a |

### D.8 Neural nets and multi-event study
| ID | Fact | Source |
|---|---|---|
| F-90 | From-scratch nets vs regression (5-fold CV tuning, 2 seeds): address (224 articles) LR 0.929, best MLP 0.935, best GRU 0.895; event town (125) LR 0.848, best MLP 0.856, best GRU 0.864 (2 articles of 125). 64 units best; 16 underfits; 1,024 overfits. Not adopted; no final test-set step | `event city/Tests_on_Neural_Nets/README.txt` |
| F-95 | Multi-event gold: 410 articles (none 51, single 185, multi 103, calendar 71); an event = one protest action in one comune on one day | `multi-event_extraction/README.txt` |
| F-96 | TEST (163): one event per article (today) event F1 0.535; rules 0.641; trained candidate filter + router 0.673 (P 0.79); embedding clustering 0.497–0.519 at ~170 ms; candidate recall ceiling 0.77; CI about ±0.07. **Studied, not in the pipeline** | `multi-event_extraction/README.txt` |

### D.9 Operations (db, 2026-11-11)
| ID | Fact | Source |
|---|---|---|
| F-100 | 14 runs, 29 Oct – 11 Nov; 13 ok, 1 left in status "running" (run 13); no runs 4–8 Nov (PC off) | db `runs`; deck l.532 |
| F-101 | Per-day runs (deck-aggregated, matches db): 29 Oct 1,726 headlines / 216 protest / 128 articles / 108 events; 30 Oct 215/25/14/9; 31 Oct 734/91/66/59; 1 Nov 399/45/20/18; 2 Nov 553/35/20/20; 3 Nov 613/40/16/16; 9 Nov 1,388/118/74/73; 10 Nov 5,029/422/264/237; 11 Nov (run 14) 111/6/3/3 | deck l.535–542; db `runs` counts |
| F-102 | First 257-feed run (10 Nov, run 12): 746.8 s total; place names 285.2 s, headline scoring 123.9 s, geocoding 115.9 s, meeting-place model 102.0 s, download 43.1 s, feeds 41.8 s | db run 12 `seconds`; TODO §6 |
| F-103 | Normal runs: 82.2 s (run 10, 77 feeds), 92.4 s (run 14, 257 feeds; 6,448 items, 111 new); run 1 ~7 min | db runs 10, 14, 1 |
| F-104 | Database: 605 articles, 558 events; precision address 105, city 305, none 148 (deck on 10 Nov: 602 / 555; 104 / 304 / 147) | db; deck l.544–546 |
| F-105 | Events by type: march 346, strike 136, sit-in/picket/occupation 76. Events with 2+ sources: 30. Top regions: Lazio 58, Piemonte 45, Lombardia 45, Emilia-Romagna 45, Toscana 41 | db |
| F-106 | Event dates span 2020-05-14 to 2027-01-03 (outliers; see Limitations) | db |
| F-107 | Run 13 (11 Nov 09:06): 3,546 new items, 174 protest headlines, 87 typed, 81 downloaded; the log stops after GLiNER loaded; run 14 five minutes later saw only 111 new items. So the interrupted run's items appear to have been marked seen without their articles being saved **[verify before claiming data loss]** | `data/daily.log`; db runs 13–14, `titles` (3,657 rows on 11 Nov) |
| F-110 | Distinct sources: 238 in `titles`, 180 in `articles` | db |
| F-111 | Funnel of 10 Nov (run 12): 6,364 items → 4,667 new → 389 protest headlines → 264 typed → 252 downloaded → 226 new events (+26 merged). Protest share: 216/1,726 = 12.5% on run 1 ("one in eight"); 389/4,667 = 8.3% on run 12; 174/3,546 = 4.9% on run 13 | db runs 1, 12, 13; deck l.133, 148–158 |
| F-114 | Seen fingerprints (URL hash, normalized-title hash), kept 14 days; 28,628 rows | `pipeline/db.py`; db `seen` |
| F-115 | Download: retries on network failure; blocked (403), paywalled and stubs (<60 words) dropped; text cut to 600 words for processing; user agent "Mozilla/5.0 (compatible; osint-research)" | `pipeline/daily.py`, `config.py`, `s3_fetch_articles.py` |
| F-116 | `runs` table logs counts per step, per-step seconds and the methods used; `titles` keeps every scored headline; `db.rebuild_events()` regroups after rule changes | `pipeline/db.py`; TODO §6 |
| F-117 | Merging: same comune, dates ±1 day, title word overlap (stricter when types differ); thresholds chosen on the first full run; an earlier looser rule merged unrelated Milan and Rome protests | `pipeline/db.py` constants comment; deck l.509–511 |
| F-118 | Map: one self-contained HTML file, events as JSON, filters by date and type, rebuilt every run; events without pins not shown | `visualization/build_map.py`; deck l.549–551 |
| F-119 | Scheduled task "OSINT V3 daily", 08:00, runs late if the PC was off (`run_daily.bat`) | TODO §6 |
| F-120 | Open items (future work): deploy the retrained filter; retrain BERTino on all 1,092; drop feeds without protest titles (~17 Nov); multi-event stage + link table; calendars; second annotator; finder comparison on a week; km-error column; twice-daily runs; title fallback for blocked pages | TODO.txt |

### D.10 Other
| ID | Fact | Source |
|---|---|---|
| F-130 | Literature as summarised in the project: CASE 2021/2022 event-sentence coreference (EN/ES/PT, gated, best 81–93 CoNLL F1); DEEIA (Liu et al., Findings ACL 2024; RoBERTa-large 388M, given triggers); GRIT (Du, Rush, Cardie, EACL 2021); Dukic et al., PeerJ CS 2024 (ASHNEE 2,279 articles, 26 types; CPU ≤ ~8 articles/s for type, ~1 argument/s for QA); EventNet-ITA (Italian frame parser, AGPL, gated) | `multi-event_extraction/README.txt` |
| F-131 | ISTAT comuni list: 7,904 entries; GeoNames Italy extract (`IT.txt`, 124,037 rows). Deck says "a free list of 71,000 Italian places" (probably a filtered subset) — **use "the GeoNames Italy extract", not 71,000** | `geocoding/geonames/`; deck l.421–423 |
| F-132 | Online services used: RSS feeds, article pages, Google News RSS search (feed discovery only), Nominatim (address check), Hugging Face (model download), Esri tiles (map display) | config, s7, discover_gnews, build_map, daily.log |
| F-133 | Model weights, databases, article texts and large synthetic files are excluded from git | `.gitignore`; TODO §8 |
| F-134 | Commands | `pipeline/daily.py` docstring; `visualization/build_map.py`; RSS scripts; `event city/README.txt` |
| F-135 | Software: Python 3.14, torch 2.13 (CPU), transformers 5.14 | `run_config.json` |

**Seed record example (use in §4.1, shortened):**
```json
{"source": "irpinianews.it", "article_url": "https://www.irpinianews.it/…-airola/",
 "title": "\"Basta bruciare il nostro futuro\": domenica 6 settembre il corteo pacifico e apartitico ad Airola",
 "published_at": "2026-09-03T00:00:00Z", "is_relevant": true, "event_types": ["corteo", "manifestazione"],
 "date": "2026-09-06", "time": "09", "city": "Airola", "address": "Piazza Caduti di Nassiriya (ex Piazza Mercato)"}
```
(`Claude_Input/0905.json`, first record.)

### D.11 Inconsistencies and which number to use
1. **Seed set size.** The deck says 276 articles → 235 events. The aggregator (9 Nov) gives 558 records → 499
   events. The folder now holds 628 records / 354 URLs. The labs use 286. → In §4.1 use the current folder
   counts (F-20) and the 9 Nov aggregation (F-21). For tests say "286 seed articles". Do not use 276/235.
2. **Headline filter "first test" cut-off.** 97%/1.2% are at a 0.5 cut-off (run_config); the pipeline uses 0.7
   (recall 0.962). → Say "about 96–97%".
3. **Two "real" filter scores**: 0.824 (all 1,773) and 0.821 (890 later-day headlines, the baseline for
   retraining). Both are correct. Use 0.824 for the deployed model and 0.821 vs 0.869 for the retraining
   comparison.
4. **Event town: 0.856 vs 0.848.** 0.856 = headline-then-classifier (event city README). 0.848 = the regression
   alone in the neural-net tuning setup (different split). The deck's "classifier alone" in CV is 0.840. Do not
   mix them. Neural-net numbers go only to the "not adopted" paragraph.
5. **Meeting place 0.929 vs 0.921/0.858.** 0.929 = regression in CV tuning (224 articles); 0.858/0.921 = held-out
   newer test (331). Not comparable. Use 0.858 / 0.894 / 0.921 in the results.
6. **Meeting-place training labels**: 649 articles (regression, s7 docstring), 321 (BERTino), 1,092 (the full
   corpus now). → "1,092 real articles labelled; the deployed model was trained on the 321 older ones plus 2,000
   synthetic".
7. **BERTino speed** 0.2 vs 0.4 s/article (F-88) → "a fraction of a second". Default since 10 Nov (run 10 is
   the first with `address: bertino`; one README says 9 Nov).
8. **Place finder recall**: 0.858/0.835 (212 seed articles) vs 0.895/0.890 (172 TEST articles). → "about
   85–90%, the same for both".
9. **Database totals**: deck 602/555 (10 Nov) vs db 605/558 (11 Nov). → Use the db numbers "as of 11 Nov 2026"
   and the same date everywhere.
10. **GeoNames size**: 71,000 (deck) vs 124,037 rows (file). → No count.
11. **"Checked by hand"** in the deck means labelled by Claude. → Always say "labelled by an AI assistant
    (Claude), one annotator".
12. **Run 13 interrupted** (F-107): not mentioned in TODO or the deck. → Mention it as an observed failure mode,
    with [verify].
13. **"Daily since 29 Oct"**: there is a 5-day gap and runs at various hours before the scheduler. → "daily
    runs since 29 Oct, with a gap of 4–8 Nov".

---

## E. Allowed references
- Tanev, H. & De Longueville, B. (2023). "Where 'where' matters: event location disambiguation with a BERT
  language model." CASE workshop 2023. aclanthology.org/2023.case-1.2
- Gritta, M., Pilehvar, M. T., & Collier, N. "A pragmatic guide to geoparsing evaluation." arXiv:1810.12368
  (deck says 2019; co-authors **[verify]**)
- Liu et al. (2024). "Beyond Single-Event Extraction" (DEEIA). Findings of ACL 2024.
- Du, X., Rush, A., & Cardie, C. (2021). GRIT. EACL 2021.
- Dukic et al. (2024). Closed-domain main event extraction for hard news. PeerJ Computer Science.
- CASE 2021/2022 shared task on protest news (event sentence coreference identification) **[verify authors]**
- GLiNER (Zaratiana et al. **[verify]**), model `urchade/gliner_multi-v2.1`; GLiNER2 **[verify]**
- Italian BERT `dbmdz/bert-base-italian-xxl-cased`; BERTino `indigo-ai/BERTino`
- SetFit **[verify citation]**; Model2Vec **[verify citation]**
- GeoNames (geonames.org); ISTAT municipality list; OpenStreetMap Nominatim
- ACLED, GDELT, PolDem: general context only, **[verify]** (not in the project files)

---

## F. Proposed tables and figures

**Figure 1: the chain (mermaid).**
```mermaid
flowchart TD
  A[News feeds<br/>257 RSS] --> B[Skip items seen in last 14 days]
  B --> C[Headline filter<br/>Italian BERT]
  C --> D[Protest-type classifier<br/>word statistics + event shape]
  D -->|type = none: dropped| X[(titles table)]
  D --> E[Download article text]
  E --> F[Place-name finder<br/>GLiNER or gazetteer]
  F --> G[Event-town selector<br/>headline first, then classifier]
  G --> H[Date and time extractor<br/>rules]
  H --> I[Meeting-place selector<br/>BERTino over candidates]
  I --> J[Geocoder<br/>offline gazetteer; street checked online]
  J --> K[(SQLite: articles, events,<br/>merge same protest)]
  K --> L[HTML map]
```
Caption with the 10 Nov funnel numbers (F-111).

**Table 1: evaluation summary** (§6). Columns: Stage | Test set (n) | Baseline | Kept method | Score | Speed | Note.
Rows:
- Headline filter | 1,773 real daily headlines | — | Italian BERT | F1 0.824 | ~25 ms | retrained 0.869 vs 0.821 on 890 later headlines, not deployed
- Protest type | 992 real headlines | keyword rules 0.795 | word stats + event shape | macro-F1 0.901 | 0.3 ms | BERT 0.849
- Place-name finder | 172–212 seed articles | — | GLiNER (gazetteer alt.) | true town among candidates ≈0.85–0.90 | 1.2 s vs 0.01 s |
- Event town | 125 multi-town (CV) / 34 fresh | first town 0.728 / 0.765 | headline then classifier | 0.856 / 0.912 | 6 ms | mean error 45 km / 13 km
- Date | 201 seed articles | publication date 0.308; first date 0.761 | most-mentioned date | 0.836 | <1 ms | rankers 0.856
- Start hour | 208 | first clock time 0.597 | first cued time | F1 0.627 | <1 ms |
- Town geocoding | 1,095 names | online search 0.586 | offline gazetteer + context | 0.980 (0.7% wrong) | <1 ms |
- Meeting place | 331 newer articles | regression 0.858 | BERTino + synthetic | 0.921 | ~0.2–0.4 s/article | +0.063 CI +0.03..+0.10
- Multi-event (study) | 163 | one event per article 0.535 | candidate filter + router | event F1 0.673 | ~7 ms | not deployed

**Table 2: bootstrapping timeline** (§4). Columns: Date | Step | Output.
5 Sep–9 Nov seed agent (58 files, 628 records) · 26 Sep feed extraction (91 sources, 68 feeds) → 77 feeds ·
1 Oct synthetic headlines start · 21 Oct synthetic location articles; headline BERT trained · 29 Oct type
classifier, first daily run · 29 Oct–2 Nov 1,773 real headlines labelled · 3 Nov event-town selector ·
9 Nov all scored headlines stored · 10 Nov 257 feeds; BERTino meeting-place model live.

**Table 3: run history** (§7). From F-101, with seconds where available (F-102, F-103).

**Table 4: what to swap per country** (§8). Columns: Component | Italian instance | What to replace it with |
Carries over?
- Seed agent prompt and schema | Italian protest words, Italian web | local language prompt; same schema | schema yes
- Feed discovery | Italian outlets, Citynews network, movement blogs/radios; Google News IT edition + 20 region names | local outlets and chains, movement sites; local news-search edition + regions | scripts yes
- Synthetic generator | Italian registers (agency, local paper, movement site), Italian few-shot | local registers, local few-shot | code yes
- Headline filter | Italian BERT (xxl) | monolingual BERT of the language or multilingual | training code yes
- Type classes + shape detectors | *corteo, sciopero, presidio, occupazione*; Italian regexes | local repertoire and words | design yes
- Place finder | GLiNER labels *città/persona*; ISTAT + GeoNames IT; Italian rules (via, stazione di, a/di/in) | labels in the language; national municipality list + GeoNames country file | GLiNER yes
- Event town | metonymy cues ("governo di Roma", "Roma risponde"), origin cues ("partiti da") | local cue lists; retrain | features yes
- Dates | *sabato, domani, ieri sera*, Italian months, *ore/alle/dalle*, Europe/Rome time | local weekday, month and relative words, time cues, time zone, date formats | logic yes
- Geocoder ladder | comune > provincial seat > district > hamlet; region/province tie-break | national admin ladder | code yes
- Meeting place | *via/piazza/corso*; *prefettura, questura, tribunale*; cues *concentramento, ritrovo, partenza*; BERTino | local street words, public buildings, cue words; a small local-language model | design yes
- Street check | Nominatim inside the comune | same | yes
- Ethics/legal | GDPR, Italian press | local law **[verify]** | —

**Table 5: repository map** (Appendix). `pipeline/` daily steps · `RSS/` feed lists and discovery ·
`Claude_Input/` seed records + aggregates · `synthetic data/` generators · `model finetuning/` headline BERT
notebook and saved models · `protest classifier/` type and date labs · `event city/` town selector, meeting
place, GLiNER and neural-net tests · `geocoding/` gazetteer and address labs · `multi-event_extraction/` study ·
`visualization/` map · `data/` database and log · `slides/` deck · `TODO.txt` status.

Optional Figure 2: a small bar chart or text table of "baseline → kept" per stage. Optional only; Table 1 is
enough.

---

## G. DO NOT CLAIM
1. That the retrained headline filter (+0.047) is in use. It is **not deployed** and the model was not saved.
2. That multi-event articles or strike calendars are split. This was **studied only**; the pipeline makes one event per article.
3. That labels were made or checked by humans. Almost all labels were made by **one AI annotator (Claude)**; no
   agreement was measured. Replace the deck's "checked by hand".
4. Any end-to-end accuracy, precision or recall of the finished map records, or the share of Italian protests
   covered. **Not measured.**
5. That the system ran every day at 08:00 since 29 Oct. There is a gap of 4–8 Nov, early runs were at other hours, and run 13
   was interrupted.
6. That the gazetteer replaced GLiNER. GLiNER is still the default; the week-long comparison is not done.
7. That the meeting-place model was trained on all 1,092 articles. It was trained on the 321 older ones + 2,000 synthetic.
8. That the GLiNER agreement guard, the kilometre-error column, the Nominatim city fallback scoring or the
   neural-net final test were done. All four are unfinished.
9. That the new feeds produce 379/389 protest headlines per day. That figure is inflated by a one-off backlog.
10. That feeds without protest news have been pruned. This is planned for about 17 Nov.
11. Exact person-hours or money cost. Not recorded. Say "no paid services" and "a few CPU minutes per day".
12. That no GPU exists. Say "no GPU was used" (an RTX 3060 is present but unused).
13. That the code or data is public or open source. Not stated anywhere [verify with the author].
14. Facts about ACLED, GDELT or PolDem beyond their existence, unless they carry a [verify] tag.
15. That the merge rule has been evaluated. Its thresholds were set on the first run; a week-long check is open.
16. That the seed records are verified ground truth. They are the agent's reading of each article.
17. That the 8,000 synthetic location articles were written by a specific model. Mark it [verify].
18. Hyperparameters, internal codes (G1b, E1, A6, S5, R1, …) or the deck's "71,000 places".

---

## H. Notes for the writer
- Each Italian subsection follows the same order: problem, example, method kept, result vs baseline, what failed.
  This repetition is deliberate and makes §5 easy to skim.
- Keep §3 free of Italian words, except for examples labelled "in the Italian case".
- Explain F1 and "macro-F1" once, in a footnote or in parentheses.
- Use confidence intervals where the sources give them (event town, meeting place, retrained filter, type).
- One mermaid block, five tables at most. No screenshots.
- At the end of the draft add a short "Data and code availability" paragraph: what exists locally, what is
  excluded from git (F-133), and that availability depends on the author [verify].

---

## I. PROGRESS TRACKER

| Section | Status | Notes |
|---|---|---|
| Title + Abstract | revised | ~206 words; numbers removed per author guidance; abstract now states the qualitative findings |
| 1 Introduction | revised | ~410 words; database claim rephrased without [verify] (no cost/delay claim) |
| 2 Related work | revised | all citations confirmed online and added (ACLED, GDELT, PolDem, CASE ×2, GLiNER, GLiNER2, SetFit, Model2Vec); no [verify] left |
| 3 General method | revised | ~1,000 words; funnel rounded; merge rule details checked against pipeline/db.py |
| 4 Bootstrapping | revised | ~1,070 words; problem/approach/lesson structure; 8,000-article generator still [verify] |
| 5 Case study: Italy | revised | ~1,910 words (slightly over 1,800); each stage = problem / approach + reasoning / alternatives dropped / lesson; numbers rounded |
| 6 Evaluation summary | revised | qualitative (worked / did not / surprised / unknown) + one compact rounded table |
| 7 Operating daily | revised | Table 3 (run history) dropped per author guidance; run-13 data loss now confirmed from db + code (no [verify]) |
| 8 Reproducing in another country | revised | ~880 words; a check per step, effort, pitfalls added |
| 9 Limitations | revised | date outliers explained (old feed items + one football report); [verify] resolved |
| 10 Ethics | revised | legal context kept general; [verify] moved to REVIEW open questions |
| 11 Conclusion and future work | revised | |
| References | revised | full bibliographic entries; Gritta et al. dated 2020 (LRE 54(3)) |
| Appendix A: repository map and commands | revised | unchanged except `--offline` comment |
| Data and code availability | revised | [verify: author decision; licence] remains — only the author can settle it |
