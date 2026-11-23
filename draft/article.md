# Mapping protests from local news on one PC

*How to build a daily protest map from nothing, with Italy as the example*

## Summary

News about protests is spread across hundreds of local outlets and mixed with everything else they publish. This article describes a small system that turns that stream into a daily map of protest events. Each event has a type, a date, a start hour, a town, a meeting place, a map pin and its source articles. The system runs by itself on one ordinary computer, with no graphics card and no paid service, and it started without any labelled data. The training data was built in three stages: an AI assistant collected example records from daily web searches, language models wrote artificial headlines and articles, and the system's own daily output was then labelled and used again. Italy is the example: the Italian version reads 257 news feeds and has run every day since late October 2026. The method itself does not depend on Italy; the article points out, step by step, what has to change for another country.

## 1 The problem

Many people need to know where and when people protest: researchers who study social movements, journalists, civic groups, local administrations. In most countries the information is public. Marches, strikes, sit-ins and occupations are announced and reported in the news, often days in advance. But it is scattered across hundreds of local outlets, and protest news is a small share of what they publish.

News has three advantages as a source. It is public, it is quick, and it is local. It also carries announcements, so an event can be on the map before it happens.

Our aim was a system that one person can run: on one ordinary PC, without a powerful graphics card, without paid services, and without supervision.

## 2 What already exists

Protest events have long been studied in the social sciences, and several large event databases exist. ACLED is coded by human researchers. GDELT is coded automatically from news worldwide. PolDem covers protest events in 30 European countries, with stories pre-selected by machine and coded by people. These projects are built for comparisons across countries and years. They are not tools that one person can run, change and update every morning for one country.

Research on extracting events from news mostly assumes English text, a graphics card, or that the events have already been found. On the question of where an event happens, two ideas were useful to us. Tanev and De Longueville (2023) decide, for each place named in an article, whether it is the main place of the event, using the words around it. Gritta, Pilehvar and Collier (2020) point out that a place name often stands for something else, as when "Rome" means the Italian government, and suggest measuring location errors as distances.

## 3 What the system produces

The input is the day's items from a list of news feeds: a headline, a link, a publication time and sometimes a short summary. The output is one record per protest event:

- a type, from a short list (for Italy: march or demonstration, strike, and sit-in, picket or occupation);
- a date and a start hour;
- the town (in Italy, the *comune*);
- the meeting place, if one is named;
- a map pin, marked as street level, town level, or none;
- the list of source articles.

## 4 How it works

The system is a chain of steps. Cheap decisions come first, so that the slow steps (downloading pages, reading the full text) only run on a few hundred items instead of thousands.

On the first day with all 257 feeds, the chain looked like this:

1. Read the feeds: about 6,400 items.
2. Skip items already seen in the last two weeks: about 4,700 were new.
3. Keep headlines about protests: fewer than 400.
4. Decide the type of protest, or "not a protest": about 260 remained.
5. Download those articles: about 250.
6. In each article, find the town, the date and hour, and the meeting place, and place it on the map.
7. Group reports of the same protest: about 230 new events.

That day's numbers were higher than usual, because the newly added feeds were read for the first time, including their older items.

An item is recognised as already seen by its link and by its headline, so the same story published again under a new link is still skipped.

Two ideas run through the whole design.

**First list everything possible, then choose.** Finding a place or a date is split into two steps. First, collect every date and every place that could be the answer, from the headline and the text. Then a model picks the most likely one, or gives no answer if none is convincing. This makes errors easy to trace. If the right answer is not in the list, the first step needs work; if it is in the list but not chosen, the second step does. In Italy the right date was almost always in the list, while the right meeting place was in it in about four articles out of five.

**Train on artificial data, test on real data, then learn from the daily output.** Artificial examples are cheap, but a model that does well on them can fail on real text. Every step was therefore tested on real articles. Once a working model existed, the daily output itself became new material: another AI model labels a sample of each day's articles, and those labels are used to check the models and to train them further. Each day's output becomes data for the next round.

## 5 Building it from nothing

This section follows the order in which the system was built. Each step says what has to be solved, why it is hard, and what changes from one country to another. The Italian choices are given as examples, not as the only way.

### 5.1 Decide what counts as one event

Before any code, decide what one event is and which types exist. We count one protest action, in one town, on one day. The types follow the local repertoire: in Italy, marches, strikes, and sit-ins, pickets and occupations. A country where road blockades, hunger strikes or vigils are common needs them as types of their own.

### 5.2 Collect real examples with an AI assistant

Every later step needs examples of the right answer: protest articles with their type, date, town and meeting place. No such collection existed for Italian news, and labelling one by hand from scratch would have taken months.

Instead, every day an AI assistant (Claude) searched the web for protest news and wrote one structured record per article. A shortened example, translated:

```json
{"source": "irpinianews.it",
 "title": "'Stop burning our future': on Sunday 6 September the peaceful, non-partisan march in Airola",
 "published": "2026-09-03",
 "is_protest": true,
 "types": ["march", "demonstration"],
 "date": "2026-09-06", "hour": "09",
 "town": "Airola",
 "address": "Piazza Caduti di Nassiriya (formerly Piazza Mercato)"}
```

The record already holds everything the finished system must produce. Between September and November the assistant collected about 630 records, covering about 350 different articles from about 260 outlets. Marches and demonstrations were the most frequent, followed by strikes and pickets. These records were the first answer key against which every method was checked.

### 5.3 Turn the outlets into a feed list

The records also show which outlets report on protests. For each outlet, a script looked for an RSS feed (the machine-readable list of an outlet's new articles) at the usual addresses. It found one for about three outlets in four, which gave a first list of 77 feeds. The list leaned towards what the assistant's searches happened to find: mostly national and large regional papers.

Later we widened it with local outlets and with movement sites (radios, blogs, unions), found by checking sites one by one and by searching Google News for protest words region by region. The list grew to 257 feeds. Some sites have no feed or block automated requests; these are worth listing, because they are blind spots.

### 5.4 Generate artificial training data

A few hundred real headlines are too few to train a model. We therefore generated examples whose labels are known in advance. A small language model running on the same PC wrote about 7,000 headlines, each from a description chosen first: the type, the topic, who protests, where, whether the protest is announced, ongoing or cancelled, and the style of the outlet. Because the description comes first and the text is written from it, the label does not depend on the model's judgement. Ordinary headlines from the feeds served as examples of non-protest news.

Finding places requires whole articles. We used about 8,000 articles written by ChatGPT Sol, in which every place is marked with its role (where people gather, where a march starts, where participants come from, which institution is involved), and 3,000 articles built from templates to contain the traps of real news: a police headquarters in one town commenting on a protest in another, a past protest mentioned for context, towns named in passing.

### 5.5 Filter the headlines

The first filter must find protest headlines among all the others, and it must be cheap enough to read every item. Keyword lists fail in both directions. In Italian, *occupazione* means occupation but also employment, and *presidio* is a picket but also a hospital or a garrison. Many protest headlines contain none of the obvious words.

We adapted an Italian language model (BERT) on the artificial headlines. It reads a headline in a few hundredths of a second on an ordinary processor. On a first test, made of real protest headlines from the assistant's records and ordinary headlines from the feeds, it caught 97 protest headlines in 100 and wrongly flagged about one ordinary headline in 100. On the real daily feed it did worse: it caught about four protest headlines in five, and about one in five of the headlines it flagged were not protests. Real feeds contain opinion pieces, slogans and borderline items that the artificial headlines never showed. We then labelled about 9,000 real headlines from three days of runs and trained the model further on them, mixed with the artificial ones so it would not forget them. Tested on a day it had not seen, it raised far fewer false alarms (about one in four flagged headlines was wrong, against six in ten before) and missed slightly more. This version is now in use.

What changes by country: a language model for the language, and the local false friends of protest words.

### 5.6 Decide the type, or "not a protest"

A protest headline is not always a protest event. "Strike called off", "Will there be a march on Saturday?" and an interview with a union leader can all pass the first filter. The second step assigns a type, or "not a protest", from the headline alone, before anything is downloaded. On the first daily run it removed about a third of the headlines that had passed the filter.

The difficulty is that the type words overlap, and many headlines name no type at all. What helped in Italy was to describe the shape of the event: does it last a day or more, does it move along a route or stay in one place, who takes part. A fine-tuned language model was no better and much slower.

### 5.7 Find the places named in the article

Before choosing the protest's town, the system lists every town the article mentions. Town names hide in street names, surnames and brand names ("Via Roma", "TrentoToday"), and small towns share names with ordinary words. In Italy two methods worked about equally well: a general name-finding model that tells places from people, and a lookup in the official list of municipalities with rules for streets and common words. The second is about a hundred times faster.

What changes by country: the official list of municipalities, and the local ways of naming streets and places.

### 5.8 Choose the protest's town

Most articles name several towns: the town of the protest, but also the union's seat, the minister's city, the workers' home town. "Workers from Valdagno protest at the Valentino shop in Venice" names three. Taking the first town in the text was right about three times in four on such articles.

In Italy, a town named in the headline wins; otherwise each mention in the text is judged by the words around it, how often the town is repeated and where it appears. This was right about six times in seven, and nine times in ten on new articles from the daily runs. Choosing the largest town named, a common rule elsewhere, failed, because many protests happen in small towns. Place names that stand for an institution, such as "Rome replies", need to be recognised and skipped.

### 5.9 Find the date and the hour

Dates come as "Saturday 6 September", "06/09", "next Saturday", "tomorrow" or "last night", and articles also mention past protests and deadlines. All dates and times in the article are listed first, with words like "Saturday" and "tomorrow" turned into calendar dates from the publication date. The right date was in that list almost always. A simple rule, taking the date mentioned most often, chose the exact day about five times in six; trained models did not do clearly better.

Two details matter more than the method. Publication times in feeds are often in universal time, so they must be converted to local time, or "today" in a late-evening article points to the wrong day. And about half of the remaining date errors came from strike calendars: articles listing many strikes on different days, which should become one event per date.

What changes by country: weekday and month names, how relative days are written, the order of day and month in numeric dates, and the time zone.

### 5.10 Find the meeting place and put the event on the map

A town-level pin is close to the meeting point only about a third of the time. Getting closer requires the street or square where people gather, but articles name many places: the start of the march, the prefecture it walks to, the union's office, a school in the news.

The candidates are street names, squares and public buildings found in the text; the right meeting place was among them in about four articles out of five. When it was, a small Italian language model, trained on a few hundred real articles labelled for this purpose and on 2,000 of the artificial articles, picked it about nine times in ten. It relies on the words people use to announce a gathering point: "departure from", "gathering in", "in front of", and the hour. On its first full day it gave a street pin to almost one article in three, against about one in nine with the earlier rules.

Placing the town on the map works offline, from a free list of about 71,000 Italian places. Online map searches for "name, Italy" put many names in the wrong place: a province instead of its main town, or one of the Italian hamlets called Parigi or Calabria. The offline list with simple checks placed about 98 names in 100 in the right town, against about 59 for the online search. The street is then looked up online and kept only if the result falls inside the chosen town; otherwise the event gets a town pin. A wrong pin is worse than no pin.

What changes by country: the list of places, the words for streets and public buildings, and the phrases used to announce where people meet.

### 5.11 Group reports of the same protest

Many outlets report the same protest. Two articles are treated as the same event when they name the same town, their dates are at most a day apart, and their headlines share enough words. A first, looser rule merged unrelated protests in Milan and Rome; the lesson is to check merged events by hand after the first runs.

Everything is kept in one database file: which items were seen, every scored headline (kept or not), the protest articles with their text, the events, and a log of each run. Keeping the text means that every improved step can be run again on past days.

### 5.12 Run every day, label, retrain

Once the system ran, its output became new real data. The headlines of the first five days of runs, about 1,800, were labelled and showed how far the artificial test results were from reality. The meeting-place collection grew to about 1,100 labelled articles the same way; the model in use was trained before that, on the older few hundred. All these labels were made by one AI annotator, so a person should check a sample of them.

## 6 Results

Every step was compared with a simpler alternative on real articles it had not been trained on. The table gives rounded figures.

| Step | Simple alternative | Kept method | Result |
|---|---|---|---|
| Type of protest | keyword rules | event shape and word statistics | about 0.9 on a 0-to-1 score that balances misses and false alarms |
| Town of the protest | first town mentioned (about 3 in 4) | headline first, then the words around each town | about 6 in 7 right; 9 in 10 on new articles |
| Date | first date in the text | date mentioned most often | exact day about 5 times in 6 |
| Town on the map | online search (about 59 in 100) | offline list of places with checks | about 98 in 100 right |
| Meeting place | rules | small language model choosing among the candidates | about 9 in 10 right, when the place is among the candidates |

The pattern across steps: simple structure (headline first, list then choose, offline lookups) did more than large models, and results on artificial or hand-picked test data were consistently better than on the real daily feed.

## 7 Running it every day

The system runs as a Windows scheduled task every morning; if the PC was off, it runs at the next start-up. A day's run takes a few minutes of processing, downloads only the protest articles, and uses only free data. One rule turned out to matter: an article must be marked as seen only after it has been saved, otherwise a run cut off halfway loses the articles it had downloaded.

In its first two weeks the database collected about 680 articles, grouped into about 630 events. About one event in five had a street pin and about half a town pin; the remaining quarter had no pin, mostly national or foreign events, or articles that name no place. Marches made up about six events in ten, strikes about a quarter, and sit-ins, pickets and occupations the rest.

## 8 Closing

The parts that took the most work were not the models but the decisions around them: what counts as an event, which answer to give when unsure, and how to test on real data instead of convenient data. These decisions carry over to any country. The language model, the list of places, the date words and the local protest repertoire are what has to be replaced.
