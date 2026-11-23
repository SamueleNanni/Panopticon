# REVIEW — revision of draft/article.md (2026-11-11)

Two rounds in one pass: (1) fact check, citations, structure and prose; (2) a rewrite to the author's new
guidance (problems and reasoning over precise numbers; recorded in PLAN.md §B). Because of round 2 most exact
figures left the body; they survive in `<!-- source -->` comments so the author can trace each rounded claim.
Every rounded claim was re-checked against the source number (e.g. 0.856 → "about 6 times in 7").

## 1 Facts corrected

| § | Before | After | Source |
|---|---|---|---|
| 5.1 | "dbmdz bert-base-italian-xxl, a large Italian BERT model" | a BERT-base model pretrained on a large Italian corpus (xxl = corpus size, not model size) | model card name; run_config.json |
| 5.7, Table 1 | BERTino "trained on older real articles … tested on 331 newer ones" | tested on held-out articles from the daily runs and the outlets' search feeds; trained on the 321 seed articles + 2,000 synthetic. The search-feed articles are *older* articles of the same outlets, so "newer" was wrong | Bert_For_address_extraction_playground/README.txt; labeled_locations/README.txt |
| 4.5 | "added 82 + 101 feeds, for 257 in total" (77 + 82 + 101 = 260) | 260 entries, 257 distinct feed URLs (duplicates removed); now "roughly tripled the list, to 257 distinct feeds" | RSS/new_rss_sources.csv |
| 7 | Run 13: "articles may be lost **[verify before claiming data loss]**" | Loss confirmed: 3,546 run-13 headlines stored in `titles`, none of its 81 downloaded articles in `articles`; `seen` has 7,314 keys dated 11 Nov (= 2 × 3,657 items); `pipeline/daily.py` l.145 marks articles seen right after download. They will not be retried | db; data/daily.log; pipeline/daily.py |
| 9 | Date outliers "point to date-extraction errors or historical references **[verify individual cases]**" | 40 events dated before Oct 2026 come from old articles still listed in small outlets' feeds (43 of 605 articles published before Oct 2026), read on runs 1 and 12; dates mostly right relative to publication. The 2027-01-03 event is a football report ("ECCELLENZA, IL SAN CATALDO VINCE 3-1…") misread as protest | db `events` ⋈ `articles` |
| 7, Table 3 | "Typical runs take 1–4 minutes" | runs 1 and 8 took 6.7 and 7.6 min; now "one to a few minutes" (Table 3 later dropped) | db `runs` |
| 7, Table 3 | 29 Oct "~7 min"; 10 Nov first 257-feed run "12.5 min" | 6.7 min; 12.4 min (746.8 s) | db `runs` |
| 5.6 | no count / planner's "do not use 71,000" | "about 71,000 populated places and administrative areas from the GeoNames Italy extract" — the planner's flag was wrong: geolab.py loads feature class P + ADM1/2/3 = 71,069 of 124,037 rows (re-counted) | geocoding/geolab.py l.58–65; IT.txt |
| 2.3 | Tanev & De Longueville: "a window of about ten words … simple word-window model" | the words on either side (±10 tokens); an SVM on word counts comes close to BERT | event city/README.txt; paper |
| 5.4 | stored-article re-run "mostly as fixes" | "mostly fixes and some new errors" (README lists e.g. an Ostia article → Varese) | event city/README.txt |
| 5.2 | BERT "about 100 times the cost" | "over a hundred times" (~40 ms vs 0.3 ms) | deck; results.json |
| 1.1 | "one headline in eight was about a protest" | flagged as protest by the filter (a model output, not ground truth) | db runs |
| 4.1 | "58 daily files" | 58 files, one per search day (58 files over 66 calendar days) | Claude_Input/ |
| 3.4 | merge rule | added: both dates must be read from the text; articles without town or text date are never merged | pipeline/db.py l.198–201 |
| 5.6 | verified online fallback "not adopted" because of more wrong pins | kept ("added nothing over the offline gazetteer"); note: TODO §5 still lists Nominatim city scoring as open although results.json has the numbers | geocoding/results.json; TODO.txt |
| 4.3 | persona ideas: "about 40 runs scored" | kept "about forty" (41 entries) | protest classifier/results.json |

Checked and found correct (no change): seed counts (58 files, 628 records, 354 URLs, 615 relevant, 259 sources,
tag counts), aggregator 558 → 499, feed probe 91 → 68, 77 first feeds, synthetic 7,090 / 5,612 / 1,478, 8,000 +
3,000 articles, all run-level counts in the old Table 3, database totals (605 / 558; 105 / 305 / 148; 346 / 136
/ 76; 30 multi-source events; regions), 238 / 180 sources, 14-day fingerprints, date window −1/+60 days, hour
cue ≥ 07:00, UTC → Europe/Rome, type classifier scores (results.json), event-town, date, geocoding and
meeting-place scores (READMEs/results files), GLiNER finder comparison, multi-event study figures.

"Do not claim" list: respected throughout — retrained filter not deployed (4.4, 5.1, 9); multi-event splitting
studied only (5.8, 9); labels by one AI annotator (4.1, 4.4, 6, 9, 10); no end-to-end accuracy (6, 9, 11); gap
in daily runs stated (7); GLiNER still default (5.3); BERTino not trained on all 1,092 (11); no person-hours; no
claim the code is public.

## 2 Citations resolved / removed

All bibliographic details confirmed online (ACL Anthology, arXiv, publisher pages); no project data used in searches.

- **Tanev & De Longueville (2023)**: confirmed, CASE 2023 proceedings pp. 11–17.
- **Gritta, Pilehvar & Collier**: co-authors confirmed; year changed 2019 → **2020**, *Language Resources and Evaluation* 54(3), 683–712 (online 2019; arXiv 1810.12368 kept as preprint).
- **GRIT (Du, Rush & Cardie 2021)**: full title confirmed, EACL 2021 pp. 634–644.
- **Dukić et al. (2024)**: authors (Dukić, Došilović, Pluščec, Šnajder) and title corrected — "Closed-domain *event extraction for hard news event monitoring: a systematic study*", PeerJ CS 10:e2355.
- **DEEIA (Liu et al. 2024)**: full author list and title, Findings of ACL 2024 pp. 9470–9487.
- **CASE shared task**: replaced the anonymous entry with Hürriyetoğlu et al. (2021) CASE 2021 pp. 79–91 and Hürriyetoğlu et al. (2022) CASE 2022. Text now says the data covers EN/ES/PT "among other languages" (CASE 2021 Task 1 also had Hindi).
- **GLiNER**: Zaratiana, Tomeh, Holat & Charnois, NAACL 2024 pp. 5364–5376.
- **GLiNER2**: Zaratiana et al., EMNLP 2025 System Demonstrations pp. 130–140 (Anthology title "Schema-Driven Multi-Task Learning for Structured Information Extraction"; the arXiv preprint has a different title).
- **SetFit**: Tunstall et al. (2022), arXiv:2209.11055.
- **Model2Vec**: no paper exists; cited as software (Tulkens & van Dongen 2024, GitHub). Author order varies between sources — check the repo's CITATION before publication.
- **ACLED**: Raleigh, Linke, Hegre & Karlsen (2010), JPR 47(5).
- **GDELT**: Leetaru & Schrodt (2013), ISA Annual Convention paper.
- **PolDem**: Kriesi et al. (2020), dataset; full author list abbreviated "et al." (long list; confirm exact dataset citation from the PolDem website).
- **Removed claims**: §1.2 "some are coded with a delay, some are costly **[verify]**" → replaced by a framing claim that needs no source (built for cross-national comparison, not rerunnable by one person). §2.2 CoNLL F1 range, RoBERTa-large size and Dukić's CPU speeds dropped under the new guidance.

## 3 Structural changes

- **Author guidance applied throughout**: CIs, n=, win/loss counts, timings in seconds and three-decimal scores removed from the body; headline results rounded and in words. PLAN.md §B now records the guidance.
- **§5**: every stage restructured as Problem → Approach (with reasoning) → Alternatives dropped → Lesson. Multi-event study moved into 5.8 in words.
- **§6**: rewritten as a qualitative summary (what worked / did not / surprised / unknown) with one compact table of rounded results (5 rows, was 9 rows × 7 columns).
- **§7**: Table 3 (run history) dropped; replaced by four sentences. Run-13 loss now stated as confirmed, with mechanism and fix.
- **§8**: from 644 to ~880 words: each step now has a *Check*; effort (incl. "first daily run after about eight weeks"); new "Pitfalls we hit" (UTC, years-old feed items, synthetic over-optimism, mark-seen-before-save). Self-contained for any country.
- **§4**: tightened to ~1,070 words, each part framed as problem / approach / caveat or lesson; Table 2 rounded.
- **§3**: generic wording kept; Figure 1 caption states the boxes are the Italian instance; funnel rounded.
- **Abstract**: now matches the content (qualitative findings, gap mentioned, no exact scores).
- Word counts (body, excl. tables, code, references, appendix): ≈7,700 total; §3 ≈1,000; §4 ≈1,070; §5 ≈1,910 (slightly above the 1,800 target); §8 ≈880.

## 4 Prose

- Active voice and shorter sentences; removed filler ("We stress one point", "Again", "This turns …").
- Consistent terms: *headline filter*, *protest-type classifier*, *place-name finder*, *event-town selector*, *meeting-place selector*, *geocoder*; "reference labels"/"gold" unified as reference labels in the body.
- Numbers in words where possible; one style for proportions ("about N times in M").
- Section cross-references checked (§2.1, 4.3, 4.4, 4.5, 7, 9).
- No internal codes in the text (checked by grep for G1b, E1, A6, S5, R1, D3, H1, G6).
- Mermaid block and all tables use plain Markdown; `<!-- source -->` comments added for every rounded fact.

## Open questions for the author

1. **Synthetic location articles** (§4.3, `[verify]`): which LLM wrote the 8,000 role-tagged articles? The file sits in `synthetic data/protest_locations_synth_claude/` (dated 21 Oct), but `generate_synthetic_articles.py` targets qwen3.5:2b and writes elsewhere. Name the model or keep "not recorded".
2. **Code and data availability / licence** (Data availability, `[verify]`): public or not, under which licence, and can models be shared?
3. **Legal context**: keep the general GDPR/press-reuse sentence, or add a reviewed paragraph on Italian/EU law?
4. **Run-13 articles**: re-run them manually (they are lost to the automatic retry) and fix the mark-seen order before publishing?
5. **Old feed items**: add a publication-age cut-off to the pipeline (would remove ~40 events)? If yes, update §9.
6. **Section 5 length** (~1,910 vs ~1,800): trim further, or accept?
7. **Model2Vec and PolDem citations**: confirm the preferred citation forms (no paper for Model2Vec; long author list for PolDem).
8. **TODO §5 vs results.json**: Nominatim city-fallback scoring is listed as open in TODO but scored in results.json — which is current?


## Author answers (2026-11-11)
- Synthetic location articles: written by ChatGPT Sol (§4.3 and abstract updated).
- Code and data: not public (Data and code availability updated).
- PolDem and Model2Vec citation forms: not yet checked by the author.

## Round 2: author's notes (2026-11-11)
Annotated version kept as article_with_notes.md. Rewritten for a general audience (future Substack piece): plain
language, no internal names (no BERTino, GLiNER, SQLite, "seed records", "titles table"), few adjectives.
- §3.2 "add example numbers": the chain is now a numbered list with the counts of the first 257-feed day.
- §3.2 headline filter purpose: stated in the list and in 5.5.
- §3.3 "candidates, then choice": rewritten as "first list everything possible, then choose", with the dates vs
  meeting places example.
- §3.3 daily loop: added "another AI model labels a sample of each day's articles, used to check and retrain".
- §4.1 example record: translated to English.
- §4.3 location articles: rewritten as its own paragraph (ChatGPT Sol, 8,000 + 3,000 template articles).
- §4.4 heading "Vicious Cycles": the content describes improvement, so it became "Run every day, label, retrain".
- §5.1 "accuracy?": first test 97 in 100 caught, about 1 in 100 false alarms; on real feeds about 4 in 5.
- §5 "murky": Section 5 removed as a separate case study; each step now sits in "Building it from nothing"
  as problem / why hard / what changes by country, with the Italian choice as an example.
- §8 "integrate, no specific solutions": the reproduction list is merged into Section 5's step order.
- Sections on limitations, ethics and references were not in the annotated version and were not re-added; a
  short closing section was added.
- Fact fix: the meeting-place model in use was trained on the older few hundred labelled articles, not 1,100.
- Database figures refreshed after the run-13 recovery: about 680 articles, 630 events.
