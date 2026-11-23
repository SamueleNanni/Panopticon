# A Protest Monitor on One PC: Building a Daily Protest-Event Map from Local News, Starting from Zero Labelled Data — with Italy as a Case Study

## Abstract

News about protests is spread across hundreds of local outlets and mixed with everything else they publish. We describe a small system that turns this stream into a daily map of protest events, each with a type, date, start hour, town, meeting place, map pin and source articles. The system runs unattended on one ordinary computer, uses no GPU and no paid service, and started with no labelled data. Training data was bootstrapped in three stages: an AI agent wrote seed records from daily web searches, language models wrote synthetic headlines and articles, and the system's own daily output was then labelled. Italy is our case study. The build reads 257 news feeds and has run daily since late October 2026. We give a reproducible recipe, a list of what to swap for another country, and an account of the limits and risks.

## 1 Introduction

### 1.1 The problem

Many people need to know where and when people protest: researchers who study contention, journalists, civic groups, local administrations. In most countries the raw information is public. Marches, strikes, sit-ins and occupations are announced and reported in the news, often days in advance. But the information is scattered across hundreds of local outlets, and protest news is a small share of what is published.

### 1.2 Why news, and why a cheap local system

News is public, timely and local. It also carries announcements, so an event can be mapped before it happens. Our aim is: the system runs on one ordinary PC with no powerful GPUs and no paid services, unattended. 

## 2 Related work

### 2.1 Protest event data

Protest event analysis has a long tradition in the social sciences, and several large event databases exist. ACLED (Raleigh et al., 2010) is coded by human researchers. GDELT (Leetaru & Schrodt, 2013) is coded automatically from global news. PolDem (Kriesi et al., 2020) covers protest events in 30 European countries, with machine pre-selection of news stories and human coding. We use them only as context. We do not compare our output with them, and we make no claim about their coverage of Italy. Our goal is narrower: a small, local, daily monitor that one person can run and adapt.

### 2.2 Event extraction from news

The CASE workshop has run shared tasks on protest news (Hürriyetoğlu et al., 2021, 2022), including one on telling which sentences describe the same event. Their data covers English, Spanish and Portuguese among other languages, is available only on application, and includes no Italian. Document-level multi-event extraction, such as DEEIA (Liu et al., 2024), assumes that the events have already been found and relies on large English models that need a GPU. GRIT (Du, Rush & Cardie, 2021) treats document-level extraction as template filling, so all events of a document end up in one template. Dukić et al. (2024) are closest to us in architecture: their system filters news, types the main event and then extracts its arguments, keeping only the main event of each article, and they report that the extraction step is slow on a CPU. For Italian, the EventNet-ITA frame parser exists, but its data is gated. The published systems assume English, GPUs or events already found. We had none of these.

### 2.3 Event location and geoparsing

Tanev and De Longueville (2023) treat event location as a classification of each place mention: is it the main event place or a secondary one? They classify each mention from the words around it, and a simple word-count classifier comes close to a BERT model. Gritta, Pilehvar and Collier (2020) discuss metonymy, as when "Rome" stands for the Italian government, and argue for measuring errors as distances and for the most-populous-place baseline. Our event-town selector follows Tanev and De Longueville's mention-window idea and adds metonymy cues after Gritta et al.; we report errors in kilometres and keep the most-populous rule as a baseline.

### 2.4 Tools

GLiNER (Zaratiana et al., 2024) is a small multilingual model that finds names of any requested kind ("city", "person") without task-specific training; GLiNER2 (Zaratiana et al., 2025) is its multi-task successor. GeoNames is a free world gazetteer, and Nominatim is the search service of OpenStreetMap; we used Nominatim only to check street addresses.

## 3 The general method

### 3.1 Task definition

The input is the day's items from a list of news feeds: a headline, a link, a publication time and sometimes a short summary. The output is one record per protest event. Each record has:

- a type from a small typology (for example march, strike, and sit-in/picket/occupation);
- a date and a start hour;
- the municipality;
- the meeting place, if one is named;
- coordinates with a precision flag: *street*, *town* or *none*;
- the list of source articles.

### 3.2 The chain

The system is designed as a chain of steps (Figure 1). Cheap decisions come first, so the computationally expensive ones (downloading, name finding, transformer scoring) run on hundreds of items rather than thousands. [note](maybe add example numbers)[note]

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

*Figure 1. The daily chain, as instantiated for Italy; the Italian components are named in the boxes. On the first day with all 257 feeds, about 6,400 feed items were read; some 4,700 were new, fewer than 400 had a protest headline, about 250 articles were downloaded, and they became some 230 new events. (That day's protest count was inflated by a one-off backlog of older items from newly added feeds.)*

The first step reads the feeds and drops every item already seen. An item's fingerprint combines its link and its normalized title, so the same story republished under a new link is still caught. Fingerprints are kept for two weeks. The headline filter then scores each new headline [note] to identify if it is related to protest events [note], and the type classifier assigns a protest type, or "none", from the headline alone. Only relevant items are downloaded. The text-level steps follow: which places are named, which one is the protest's town, when the protest happens, where people meet, and where that is on the map.

### 3.3 Design principles

**Candidates, then choice.**
[note] place and time identification are split into two steps, first we identify every plausible answer> every date and place possibly named in the title and article test, after this a model identifies the most plausible candidate. In the Italian build this ceiling was near-perfect for dates but only about four in five for meeting places. [note]

**The simplest method that ties wins.** Every stage was a bake-off: several methods, including trivial baselines, scored on real held-out articles. A more complex model was adopted only when it clearly won. A rule was kept when a model's gain was within noise, as it was for dates and for small neural networks.

**Synthetic data to train, real data to test.** Synthetic examples are cheap and plentiful, but a model that scores well on them may fail on real text. [note] 
here i want to say that after having a working model we can use it on daily feed, have a hosted model do the labeling and use this data for further training current models used in the pipeline [note]  Every day's output thus becomes material for later evaluation.

### 3.4 Storage and de-duplication of events

All state lives in one SQLite file with five tables: seen fingerprints, scored titles, articles, events and runs. Each run records what each step did, how long it took and which methods it used.

Many outlets report the same protest, so each new article either joins an existing event or starts a new one. Two articles describe the same event when they name the same municipality, their dates are at most a day apart, and their titles share enough words; when the predicted types differ, the titles must overlap more. 

## 4 Bootstrapping from zero labelled data

This section describes how we got from that state to a running system

*Table 2. Bootstrapping timeline of the Italian build (2026).*

| Date | Step | Output |
|---|---|---|
| 5 Sep – 9 Nov | AI seed agent, daily web searches | about 630 seed records |
| late Sep | Feed extraction from seed outlets | first list of 77 feeds |
| from 1 Oct | Synthetic headline generation | about 7,000 training headlines |
| 21 Oct | Synthetic location articles; headline filter trained | 11,000 synthetic articles; Italian BERT filter |
| 29 Oct | Protest-type classifier; first daily run | first events on the map |
| 29 Oct – 2 Nov | Real daily headlines labelled | about 1,800 headlines |
| 3 Nov | Event-town selector live | headline first, then mention classifier |
| 9 Nov | All scored headlines stored | `titles` table |
| 10 Nov | Feed expansion; meeting-place model live | 257 feeds; BERTino selector |

### 4.1 Seed records from an AI agent

*The problem.* Every later step needs examples of the answer: protest articles with their type, date, town and meeting place. Nobody had labelled  protest news in this form, and hand-labelling from scratch would have taken months.

*The approach.* each day an AI assistant (Claude) searched the web for  protest news and wrote one structured record per article: source, link, title, publication time, a relevance flag, the protest types, the event date and start hour, the town and the meeting address. A shortened example:

```json
{"source": "irpinianews.it", "article_url": "https://www.irpinianews.it/…-airola/",
 "title": "\"Basta bruciare il nostro futuro\": domenica 6 settembre il corteo pacifico e apartitico ad Airola",
 "published_at": "2026-09-03T00:00:00Z", "is_relevant": true, "event_types": ["corteo", "manifestazione"],
 "date": "2026-09-06", "time": "09", "city": "Airola", "address": "Piazza Caduti di Nassiriya (ex Piazza Mercato)"}
```
[note] maybe make it in english[note]

The headline reads "'Stop burning our future': on Sunday 6 September the peaceful, non-partisan march in Airola". The record already holds everything the final system must produce: the type (*corteo*, march), the date, the hour, the town and the meeting square.

Over about two months the agent gathered some 630 records covering about 350 distinct articles from some 260 outlets. Marches and demonstrations were the most frequent types, followed by strikes and pickets. 

### 4.2 From outlets to feeds

The seed records solve a second problem: every outlet they cite is, by construction, an outlet that reports protests. A script mapped each source name to its web domain and probed the usual feed locations (the standard WordPress feed path, `/rss` and similar). It found a feed for about three outlets in four, and after a manual check this gave a first list of 77 feeds. The list was biased towards outlets the agent's searches happened to find, mostly national and large regional papers.

### 4.3 Synthetic training data

*The problem.* A few hundred real protest headlines are too few to train a headline filter.

*The approach.* We generated training data whose labels are known by construction. A small local language model (gemma4:e4b, run through Ollama) wrote headlines from event specifications sampled in Python. Each specification fixed the type, topic, actor, place, status (announced, ongoing, cancelled), a date hint and the register of the outlet: news agency, local paper or movement site. Because the specification is sampled first and the text written from it, the label never depends on the model's own judgement. Few-shot examples from the seed headlines kept the style close to real  news, and ordinary headlines from the feeds served as negatives. 

[note] training a location classifier requires whole articles. We used about 8,000 articles written by ChatGPT Sol, in which every place mention is tagged with its role (event venue, route start, origin of participants, institution, and others), plus 3,000 template-built "hard" articles containing the traps of real ones: the police headquarters acting in one town about a protest in another, a past event mentioned for context, other towns named in passing. 

### 4.4 Vicious Cycles

Once the pipeline ran, its output became new real data. We labelled the headlines of the first five days of runs, extended the meeting-place set to about 1,100 labeled examples.
The first  test was sobering. On real headlines it was right only about four times in five: real feeds contain opinion pieces, slogans and borderline items that never appeared in the synthetic data. Retraining on real headlines, with synthetic examples mixed in so the model would not forget, clearly helped on later days.

## 5 Case study: Italy
[note] 5.0 was filled with useless information, i cut it[note]
### 5.1 Headline filter

*Problem.* The filter must find protest headlines among all others, cheaply enough to score every item. Italian has traps: *occupazione* means occupation but also employment; *presidio* is a picket but also a hospital or a garrison, this makes a rule-based filter tricky.

*Approach.* We fine-tuned a BERT-base model pretrained on a large Italian corpus on the synthetic headlines [note]reaching an accuracy of? [note]. Scoring a headline still takes only a few hundredths of a second on a CPU.

*Alternatives dropped.* Cheaper classifiers (SetFit, Model2Vec, word statistics with logistic regression) were faster but clearly less accurate on real headlines.

### 5.2 Protest-type classifier

*Problem.* A protest headline is not yet a protest event. "Strike revoked", "Will there be a march on Saturday?" and an interview with a union leader may all pass the headline filter. We wanted to decide the type, or "none", before retrieving further information on the issue.
[note] from here on becomes murky and confusing from an outside observer, overall id review section 5, maybe implement it across the previous sections, do not go too much into technicalities, just explain vaguely what should be solved and what are the aims of these steps, people will implement their solutions based on their national quirks[note]
## 6 Evaluation summary

Every stage was compared with simpler alternatives on real articles that it had not been trained on. Table 1 gives rounded headline results; the per-stage reasoning is in Section 5.

*Table 1. Headline results on real articles (rounded). All reference labels were made by one AI annotator.*

| Stage | Simple baseline | Kept method | Result (rounded) |
|---|---|---|---|
| Protest type | keyword rules | word statistics + event-shape detectors | macro-F1 about 0.9 |
| Event town | first town mentioned | headline first, then mention classifier | right about 6 times in 7 (9 in 10 on fresh articles) |
| Date | first date in the text | most-mentioned date | exact day about 5 times in 6 |
| Town coordinates | online "name, Italia" search | offline gazetteer with context checks | right about 98 times in 100 |
| Meeting place | hand-set rules / regression | BERTino over candidates | right about 9 times in 10 |


## 7 Operating it daily

Such pipeline can run as a a Windows scheduled task each morning. In less than two weeks the database held about 600 articles grouped into some 560 events. About one event in five had a street pin and a little over half a town pin; the rest, about a quarter, had no pin. Marches made up about six events in ten, strikes about a quarter and sit-ins, pickets and occupations the rest.

## 8 Reproducing it in another country
[note] maybe this could be integrated as the corpus, do not give specific solutions [note]
 The steps below are what we would do again in a new country, in this order. Each step says what to build and what to check before moving on. Only the first two steps need no code; from step 5 on, each step needs a few hundred labelled real examples, so start labelling early.

1. **Define the typology and the event unit.** Decide what counts as one event (we use one protest action, in one municipality, on one day) and list the local protest repertoire. A country where road blockades, hunger strikes or vigils are common needs those as types or sub-types.

2. **Collect seed records.** Run a scheduled AI agent, on daily web searches for four to eight weeks, writing one record per article in a fixed schema that already contains every output field. Validate the records and aggregate them into events.

4. **Generate synthetic data.** Generate headlines from sampled specifications so the label is known by construction. Use seed headlines as few-shot examples. Generate articles with role-tagged places, plus template-built hard negatives.

5. **Train the headline filter.** Fine-tune a monolingual BERT for the language, or a multilingual one if none exists.

6. **Build the type classifier.** 
7. **Identify named locations.**
8. **Build town selection.** 
9. **Write the date rules.** Rewrite the weekday, month, relative-day and time-cue patterns, and the numeric date formats (day/month or month/day). Set the local time zone before resolving "today".
10. **Build the meeting-place selector.** List the street-type words, the public buildings where protests gather and the meeting cue words. Use a small pretrained model in the local language if one exists, and limit the online street check to the chosen town. *Check:* the share of street pins that land in the wrong place, not only the share that land right.

11. **Run daily, label, retrain.** Store everything. Label a sample of daily output, retrain, and re-run the stored history with the new models.