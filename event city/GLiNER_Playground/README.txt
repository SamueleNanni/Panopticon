GLiNER PLAYGROUND - towns and meeting addresses
===============================================
Last updated: 2026-11-09

The question
------------
GLiNER is the neural name finder the daily pipeline uses to list the towns an article names (step 5). Can
other settings, other labels, the newer GLiNER2 model, or a mix with the existing rules find towns and
meeting addresses better?

Data and method
---------------
- 286 seed articles with a hand-checked town and meeting address (196 have an address). Texts cut to 600
  words, as in the pipeline. Settings chosen on DEV (78 articles), scores reported on TEST (208), the address
  lab's split (geocoding/addrlab.py), grouped by event.
- Each of 8 configurations ran once over every article (title + text), keeping all spans with confidence
  >= 0.1. The spans are cached in cache/, so thresholds and rules are tested without running the model again.
- CPU, 3 threads, low priority: about 1.0-1.3 s per article for every configuration.

Configurations
  it_base       GLiNER multi v2.1, labels città + persona, 900-character pieces       (the pipeline today)
  it_chunk400   same, 400-character pieces
  it_chunk1500  same, 1,500-character pieces
  it_rich       + indirizzo, piazza, edificio, organizzazione
  en_rich       the same six labels in English
  it_event      'luogo della manifestazione' (asks for the protest's place), città, persona, luogo di ritrovo
  g2_rich       GLiNER2 (DeBERTa base), six English labels
  g2_desc       GLiNER2 with label descriptions: protest town / other town / meeting point / person

Results: towns (TEST, 172 articles with a gold town)
----------------------------------------------------
                                  true town among    headline town,     first town      towns per
                                  the candidates     else first         in the text     article
  GLiNER, today's settings             0.890             0.750             0.669           3.5
  GLiNER, 400 / 1,500-char pieces      0.890             0.750          0.674 / 0.669      3.5
  GLiNER, six Italian or English       0.884             0.744             0.645           3.5
  GLiNER, 'luogo della manifestazione' 0.890             0.750             0.669           3.5
  GLiNER2, six labels                  0.674             0.552             0.517           2.6
  GLiNER2, label descriptions          0.802             0.674             0.552           2.5
  gazetteer lookup (no model)          0.895             0.750             0.663            -

  - Settings make no difference: the threshold only changes the junk (non-places) rate (15% at 0.1, 7% at
    0.7); piece size and label language change nothing that matters.
  - Asking GLiNER for 'the protest's place' directly is worse than 'headline town, else first'
    (0.60-0.61 vs 0.75-0.78 on DEV, 0.66 vs 0.75 on TEST). GLiNER2 with a description matches the rule on DEV (0.75) but not on TEST
    (0.67).
  - GLiNER2 misses many towns (recall 0.67-0.80) and a quarter to a third of its town spans are not places.
  - GLiNER and the gazetteer miss the same towns: using both adds nothing (0.895 either way).
  => For towns, GLiNER brings nothing the 100x faster gazetteer lookup does not already give.

Results: meeting addresses (TEST, 208 articles)
-----------------------------------------------
acc = right answer (matching address, or none when the article has none) · found = share of true addresses
found · false = share of articles without an address that still got one
                                                          acc     found    false
  pipeline: scored street / square / building patterns   0.495   0.377    0.226
  pipeline, else GLiNER best span (six Italian labels)    0.553   0.568    0.484   best acc
  GLiNER best span alone (six Italian labels)             0.543   0.548    0.468
  GLiNER span near a meeting cue                          0.534   0.534    0.468
  pipeline score + GLiNER bonus (GLiNER2 descriptions)    0.519   0.479    0.387
  pipeline score + GLiNER bonus ('luogo di ritrovo')      0.510   0.404    0.242   same false rate as today
  pipeline, else address-shaped GLiNER span               0.514   0.479    0.403
  pipeline only if GLiNER agrees                          0.462   0.322    0.210
  GLiNER2 alone (any setting)                         0.25-0.38   0.34-0.46  0.77-0.97

  - GLiNER spots far more of the true addresses (0.55-0.57 found vs 0.38) but also gives one to about half
    the articles that have none: most of these are real streets and buildings that are not the meeting point
    (the Questura, Palazzo Chigi, a square named in passing). Requiring an address shape or a meeting cue
    does not remove them.
  - The best accuracy (+0.06) comes with twice the false addresses. The project's rule is that a wrong pin is
    worse than no pin, so this is not an improvement as it stands. Adding GLiNER's opinion to the pipeline's
    score ('luogo di ritrovo' label) keeps today's false rate and finds a few more (0.40 vs 0.38): small.
  - GLiNER2 tags almost every place-like phrase as a meeting point.

What this suggests
------------------
  1. Towns: switch s4 to the gazetteer lookup (same quality, ~10 ms instead of ~1 s per article). This matches
     the comparison planned for the week's articles in TODO.txt.
  2. Addresses: keep the pipeline's method. GLiNER is a good *finder* of address candidates, not a *chooser*:
     a next step would feed its spans into the pipeline's scoring as extra candidates and judge the result by
     the final pin (within 1 km, needs Nominatim) rather than by the string.
  3. Caveats: one annotator (the seed agent); 'no address' in the gold may mean 'not recorded', which inflates
     the false rate of every method that finds more; TEST has 172-208 articles (differences under ~0.05 are noise).

Files
-----
  glab.py                    data, split, configurations, cached GLiNER runner, town and address scoring
  run_gliner.py              runs the configurations (python run_gliner.py [names] [--smoke]); 3 CPU threads
  bench.py                   the tables: speed, town sweep, town table, address table, error examples
  gliner_benchmark.ipynb     every table above with explanations, executed
  cache/                     cached spans per configuration (regenerable, not in git)
