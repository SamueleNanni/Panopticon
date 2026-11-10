"""Paths and default settings. ROOT is the Osint V3 folder, found from this file's location."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RSS_DIR      = ROOT / "RSS"
RUNS_DIR     = ROOT / "model finetuning" / "runs"
ARTICLE_CACHE = ROOT / "data" / "articles_cache.jsonl"   # optional cache (sample_pipeline.ipynb); the daily run uses none

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; osint-research)"}
TIMEOUT = 20

# s1_feeds
PER_FEED     = 200    # titles read per feed
FEED_WORKERS = 12

# s2_title_analysis
TITLE_THRESH = 0.7    # BERT score that counts as a protest title

# s3_fetch_articles
ARTICLE_TIMEOUT = 10      # seconds to connect, and max wait between pieces of data
ARTICLE_MAX_SECONDS = 20  # cap on the whole download of one page
ARTICLE_WORKERS = 8
MIN_WORDS = 60        # shorter texts are stubs or paywalls
MAX_WORDS = 600       # default length of returned text; None = full text

# s4 city candidates: "gliner" (default, s4_city_extractor.py) or "gazetteer" (s4_gazetteer.py, ~100x faster).
# Both kept until they are compared on a week of daily-run articles.
CITY_METHOD = "gliner"

# s4_city_extractor
GLINER_MODEL  = "urchade/gliner_multi-v2.1"
GLINER_LABELS = ("città", "persona")   # persone are kept to remove surnames that look like cities
GLINER_THRESH = 0.3

# s7 address: "bertino" (default since 2026-11-10: fine-tuned BERTino), "classifier" (logistic regression), both in
# s7_address_classifier.py, or "rules" (s7_geocode.extract_address, the old default). The models pick the meeting
# place among street / square / building candidates; with the GLiNER city method, s4 also tags places in the same call.
ADDRESS_METHOD = "bertino"
ADDRESS_METHODS = ("rules", "classifier", "bertino")
ADDRESS_LABELS = ("indirizzo", "piazza", "edificio")   # extra GLiNER labels for address candidates
ADDRESS_THRESH = 0.55                                  # regression score needed to give an address
ADDRESS_BERT_THRESH = 0.5                              # BERTino score needed to give an address
ADDRESS_BERT_THREADS = 2                               # CPU threads for BERTino
