"""OSINT V3 pipeline. Stages are numbered in run order:

    s1_feeds          RSS feed list -> titles DataFrame
    s2_title_analysis titles -> protest score, filtered
    s2b_event_type    titles -> event_type (G1b); non-protests dropped before downloading
    s3_fetch_articles links -> article text (cached)
    s4_city_extractor article text -> city mentions and candidates
    (s5               event city: still to be chosen, see TODO.txt)
    s6_date_time      title + text + published -> event_date, date_from, event_hour (regex rules)
    s7_geocode        city (GeoNames, offline) + address (Nominatim, verified) -> lat, lon, precision
    db                SQLite (data/osint.db): seen fingerprints (14 days), protest articles, events, runs
    daily             the whole chain, new items only:  python -m pipeline.daily

config.py and text_utils.py are shared by all stages.
Functions return DataFrames; saving is left to the caller.
"""
