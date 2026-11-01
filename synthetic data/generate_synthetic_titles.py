#!/usr/bin/env python3
"""
generate_synthetic_titles.py
============================
Synthetic Italian *protest-news* headline generator for fine-tuning a small classifier.

Pipeline (two stages)
  1. Python samples an EVENT SPEC (event_type, topic, actor, place, status, date hint)
     and a REGISTER (agenzia / quotidiano locale / ...)  ->  you control the distribution,
     and the label is known by construction.
  2. A local LLM (Ollama) writes ONE headline per spec, 10 specs per call, using few-shot
     real headlines sampled from your seed JSONs, with schema-constrained JSON output.

Safety / resume
  * Output is append-only JSONL, flushed + fsynced after EVERY call (10 headlines).
    Worst case on a crash: you lose the one call that was in flight.
  * On start, a half-written last line is truncated, dedup state is rebuilt from the file,
    and generation continues toward --target.  Just re-run the same command.

Usage
  python generate_synthetic_titles.py --dry-run --target 200        # no Ollama needed, tests the plumbing
  python generate_synthetic_titles.py --bench                       # compare models on identical specs
  python generate_synthetic_titles.py --model gemma4:e4b            # the real run (resumes automatically)
  python generate_synthetic_titles.py --model gemma4:e4b --workers 2   # if Ollama has OLLAMA_NUM_PARALLEL>=2

Dependencies:  pip install requests          (optional: pip install datasketch   for fuzzy near-dup)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import random
import re
import shutil
import statistics
import sys
import time
import unicodedata
from collections import Counter, deque
from pathlib import Path

try:
    import requests
except ImportError:  # only needed for the real backend
    requests = None

try:
    from datasketch import MinHash, MinHashLSH
    HAVE_LSH = True
except ImportError:
    HAVE_LSH = False

# ============================================================================
# 1. CONFIG  (edit freely, or override from the command line)
# ============================================================================
BASE_DIR = Path(r"C:\Users\86153\Desktop\PROJECTS\Osint V3\synthetic data")
INPUT_DIR = Path(r"C:\Users\86153\Desktop\PROJECTS\Osint V3\Claude_Input\aggregated")
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_NAME = "synthetic_titles.jsonl"
TARGET = 80_000
BATCH_SIZE = 10
FEWSHOT_K = 6                      # real headlines shown per call
OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:e4b"
BASE_SEED = 42

# Sampling. Google's recommended settings for Gemma 4 (also good for diversity).
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=64)
NUM_CTX = 4096
NUM_PREDICT = 900                  # 10 headlines ~ 300-450 tokens; this is just a safety cap

# Quality filters
MIN_WORDS, MAX_WORDS, MAX_CHARS = 4, 24, 150     # your real titles: 5-20 words, <=126 chars
MAX_PER_TEMPLATE = 2               # max titles sharing the same skeleton once place/date are removed
SEED_JACCARD_MAX = 0.75            # reject if too similar to a real seed headline
LSH_THRESHOLD = 0.85               # fuzzy near-duplicate threshold (needs datasketch)
MAX_CONSECUTIVE_FAILURES = 6        # HTTP/connection errors in a row -> abort
HEARTBEAT_SECS = 10                # while waiting on Ollama, print a 'still alive' line this often
MAX_ZERO_YIELD_CALLS = 15          # calls in a row with 0 accepted titles -> abort (filter/prompt problem)

# Spec distribution
EVENT_TYPES = ["manifestazione", "sciopero", "corteo", "protesta",
               "presidio", "flash_mob", "sit-in", "occupazione"]
EVENT_WEIGHT_POWER = 0.5           # weight = count**p  (1.0 = proportional to seed, 0 = uniform)
P_ACTOR = 0.40
P_WHEN_HINT = 0.70                 # real headlines carry a date/time ~2/3 of the time (68% contain a digit)
P_NATIONAL = 0.10                  # share of specs with place = "livello nazionale" (strike/manif only)

TODAY = dt.date.today()

# ============================================================================
# 2. VOCAB  (this is the diversity engine -- extend these lists!)
# ============================================================================
EVENT_HINTS = {
    "manifestazione": "a demonstration / rally",
    "sciopero": "a strike (work stoppage)",
    "corteo": "a march through the streets",
    "protesta": "a generic protest action (blockade, tractors, petition, banners...)",
    "presidio": "a stationary gathering in front of a building or site",
    "flash_mob": "a short staged public action / flash mob",
    "sit-in": "a static sit-in protest",
    "occupazione": "an occupation of a school, university, building or workplace",
}

REGISTERS = {
    "agenzia": (0.24, "Italian news-agency wire (ANSA/Adnkronos/AGI): neutral, factual, compact, present tense. "
                      "No emotional words, no slogans."),
    "quotidiano_nazionale": (0.20, "National daily (Repubblica/Corriere/Il Fatto): narrative, hints at the political "
                                   "context, may quote a participant or organiser."),
    "quotidiano_locale": (0.28, "Local/regional paper or town news site: concrete local detail (piazza, prefettura, "
                                "municipio, ospedale, via ...), practical information for residents."),
    "sito_movimento": (0.12, "Press release / website of a union, committee or movement: militant voice, slogan-like, "
                             "imperatives ('Tutti in piazza'), first person plural, calls to join."),
    "servizio": (0.13, "Service journalism / explainer: practical info -- dates, hours, routes, disruptions, "
                       "'orari e info', 'cosa sapere', 'come cambia'."),
    "web_clic": (0.03, "Web/social-optimised headline: punchy, emotional, curiosity-driven, still plausible news."),
}

# FORM = the structural shape of the headline. Python picks it (weighted per register) so a 4B model cannot
# collapse into one pattern. Calibrated against real headlines: only ~11% start with the place name,
# ~23% have a 'X: ...' opener, ~68% contain a digit, ~8% contain a quote, length SD ~3.3 words.
FORMS = {
    "place_colon": "start with the place name followed by a colon, then the news",
    "actor_first": "start with the organiser/actor (if none is given, start with the event noun)",
    "event_first": "start with the event noun itself (corteo, sciopero, presidio, ...)",
    "time_first": "start with a time or day (e.g. 'Sabato in piazza ...', 'Dalle 9 alle 13 ...', 'Domani ...')",
    "quote_slogan": "contain a short invented slogan or quote inside «», plus context",
    "subtitle": "two parts: a short punchy first part, a colon, then the detail",
    "telegraphic": "telegraphic noun phrase with no finite verb",
    "question": "phrase as a question or an exclamation",
    "numbers": "include a plausible number (participants, hours, km, euro, percentage)",
    "tension_outcome": "mention a concrete outcome or tension detail (traffic blocked, police, talks, agreement)",
    "short": "very short: 5-8 words",
    "long": "long and detailed: 16-22 words with extra context",
}
FORM_WEIGHTS = {
    "agenzia": {"place_colon": .20, "event_first": .20, "telegraphic": .15, "actor_first": .15, "numbers": .12,
                "time_first": .08, "short": .05, "long": .05},
    "quotidiano_nazionale": {"subtitle": .20, "quote_slogan": .18, "actor_first": .14, "tension_outcome": .14,
                             "event_first": .10, "numbers": .08, "question": .05, "long": .08, "place_colon": .03},
    "quotidiano_locale": {"event_first": .18, "time_first": .14, "numbers": .14, "tension_outcome": .12,
                          "actor_first": .12, "place_colon": .10, "telegraphic": .06, "short": .07, "long": .07},
    "sito_movimento": {"quote_slogan": .28, "actor_first": .18, "subtitle": .16, "question": .10, "event_first": .10,
                       "time_first": .10, "short": .08},
    "servizio": {"numbers": .24, "time_first": .20, "event_first": .16, "subtitle": .16, "place_colon": .10,
                 "telegraphic": .08, "long": .06},
    "web_clic": {"question": .24, "quote_slogan": .18, "subtitle": .22, "tension_outcome": .18, "telegraphic": .10,
                 "short": .08},
}

STATUSES = {  # status -> (weight, description)
    "annuncio": (0.40, "announced for a FUTURE date (use future tense or 'sarà', 'indetto', 'convocato')"),
    "in_corso": (0.20, "happening right now / today"),
    "resoconto": (0.40, "already happened: report with numbers, tension, outcome, reactions"),
}

STRIKE_TOPICS = [
    "trasporto ferroviario", "trasporto aereo", "trasporto pubblico locale (bus e metro)", "autostrade",
    "sanità", "medici e infermieri", "scuola", "università", "pubblico impiego", "metalmeccanici", "ex Ilva",
    "logistica e magazzini", "rider e consegne a domicilio", "commercio e grande distribuzione",
    "turismo e ristorazione", "edilizia", "braccianti agricoli", "igiene ambientale", "poste", "banche",
    "giornalisti", "call center", "multiservizi e pulizie", "porti e portuali", "taxi", "vigilanza privata",
    "cooperative sociali", "tessile", "automotive e indotto", "sciopero generale", "sciopero generale per Gaza",
    "sciopero generale contro la manovra", "sciopero studentesco per il clima", "trasporto marittimo e traghetti",
]

GENERAL_TOPICS = [
    "solidarietà con la Palestina", "stop al genocidio a Gaza", "contro il riarmo e le spese militari",
    "per la pace in Ucraina", "contro la guerra", "giustizia climatica", "contro le trivellazioni",
    "contro la costruzione di un data center", "contro l'inceneritore", "contro la discarica",
    "contro il rigassificatore", "difesa dell'acqua pubblica", "contro il caro affitti",
    "emergenza abitativa e sfratti", "contro gli sgomberi", "diritto alla casa", "contro il caro bollette",
    "contro il caro carburante", "contro la chiusura del pronto soccorso", "difesa della sanità pubblica",
    "contro i tagli alla scuola", "contro il numero chiuso", "contro il costo dell'università",
    "per la scuola pubblica", "contro la riforma della giustizia", "contro il decreto sicurezza",
    "contro le norme bavaglio", "contro la legge elettorale", "contro la privatizzazione dei servizi",
    "per il salario minimo", "contro il precariato", "per la sicurezza sul lavoro dopo una morte bianca",
    "contro i licenziamenti e la chiusura della fabbrica", "per salvare i posti di lavoro in un'azienda in crisi",
    "contro l'autonomia differenziata", "contro il Ponte sullo Stretto", "contro la linea ad alta velocità",
    "contro l'abbattimento degli alberi", "contro la cementificazione", "contro la violenza sulle donne",
    "contro i femminicidi", "per i diritti delle persone LGBTQ+", "contro il razzismo e le discriminazioni",
    "per i diritti dei migranti", "contro i CPR", "contro il sovraffollamento nelle carceri",
    "per la libertà di stampa", "per i diritti dei lavoratori della logistica", "contro lo sfruttamento dei rider",
    "contro il caporalato", "degli agricoltori contro prezzi e importazioni", "degli allevatori contro la peste suina",
    "dei pescatori contro i vincoli europei", "dei tassisti contro le nuove licenze", "dei balneari sulla Bolkestein",
    "dei commercianti contro le chiusure dei negozi", "dei pensionati per le pensioni minime",
    "contro la riforma delle pensioni", "dei ricercatori precari", "per i diritti degli animali", "contro la caccia",
    "contro il turismo di massa e gli affitti brevi", "contro un impianto di biometano",
    "contro la chiusura dell'ospedale", "contro la chiusura dell'ufficio postale",
    "contro i disservizi dei treni dei pendolari", "contro il taglio del trasporto pubblico locale",
    "contro le basi militari", "contro le sanzioni USA", "solidarietà con le donne iraniane",
    "contro un comizio di estrema destra", "antifascista", "contro la cancellazione di un servizio pubblico",
    "per la riapertura di un punto nascite", "contro l'aumento dei rifiuti e della Tari", "per la sicurezza stradale",
    "contro i tagli alla cultura", "contro i cantieri infiniti",
]

OCCUPATION_TOPICS = [
    "di una scuola superiore contro i tagli", "di una facoltà universitaria", "di uno stabile sfitto per l'emergenza abitativa",
    "di una fabbrica da parte dei lavoratori", "di un ex cinema da restituire al quartiere", "di una caserma dismessa",
    "degli uffici dell'azienda per i licenziamenti", "di un'area verde a difesa del parco", "di un municipio",
    "di un liceo per il clima", "di un ex ospedale chiuso",
]

ACTORS = [
    "CGIL", "UIL", "CISL", "USB", "Cobas", "Cub", "Fiom-Cgil", "Flc Cgil", "Fridays for Future", "Extinction Rebellion",
    "Ultima Generazione", "Non Una Di Meno", "ANPI", "Arci", "Legambiente", "un comitato di quartiere",
    "un comitato cittadino", "un collettivo studentesco", "la Rete degli Studenti Medi", "l'Unione degli Universitari",
    "i lavoratori", "gli studenti", "i genitori", "i pendolari", "i residenti", "gli agricoltori", "i sindaci",
    "le opposizioni", "attivisti e attiviste", "Potere al Popolo", "Rifondazione Comunista", "Sudd Cobas",
    "Giovani Palestinesi", "Rete No Ponte", "i sindacati di base", "le associazioni di categoria", "i docenti",
    "gli infermieri", "i ricercatori", "i lavoratori in appalto", "le famiglie",
]

CITIES = [
    "Roma", "Milano", "Napoli", "Torino", "Palermo", "Genova", "Bologna", "Firenze", "Bari", "Catania", "Venezia",
    "Verona", "Messina", "Padova", "Trieste", "Brescia", "Parma", "Taranto", "Prato", "Modena", "Reggio Calabria",
    "Reggio Emilia", "Perugia", "Livorno", "Ravenna", "Cagliari", "Foggia", "Rimini", "Salerno", "Ferrara", "Sassari",
    "Latina", "Monza", "Siracusa", "Pescara", "Bergamo", "Forlì", "Trento", "Vicenza", "Terni", "Bolzano", "Novara",
    "Piacenza", "Ancona", "Andria", "Arezzo", "Udine", "Cesena", "Lecce", "Pesaro", "La Spezia", "Pisa", "Como",
    "Cosenza", "Catanzaro", "Crotone", "Vibo Valentia", "Potenza", "Matera", "Campobasso", "Isernia", "L'Aquila",
    "Teramo", "Chieti", "Aosta", "Savona", "Imperia", "Cuneo", "Asti", "Alessandria", "Biella", "Varese", "Lecco",
    "Sondrio", "Cremona", "Mantova", "Pavia", "Lodi", "Treviso", "Belluno", "Rovigo", "Pordenone", "Gorizia", "Siena",
    "Grosseto", "Lucca", "Massa", "Carrara", "Pistoia", "Viterbo", "Rieti", "Frosinone", "Avellino", "Benevento",
    "Caserta", "Brindisi", "Trapani", "Agrigento", "Caltanissetta", "Enna", "Ragusa", "Nuoro", "Oristano", "Olbia",
    "Gela", "Pozzuoli", "Gioia Tauro", "Abbiategrasso", "Rozzano", "Sesto San Giovanni", "Cinisello Balsamo",
    "Legnano", "Busto Arsizio", "Aprilia", "Civitavecchia", "Tivoli", "Pomezia", "Giugliano in Campania",
    "Torre del Greco", "Castellammare di Stabia", "Marsala", "Bagheria", "Vittoria", "Altamura", "Molfetta",
    "Barletta", "Cerignola", "Termoli", "Sulmona", "Avezzano", "Fabriano", "Jesi", "Senigallia", "Imola", "Faenza",
    "Carpi", "Sassuolo", "Piombino", "Viareggio", "Empoli", "Montecatini Terme", "Pizzo", "Cassino", "Sora",
    "Lamezia Terme", "Rosarno", "Sibari", "Alghero", "Carbonia", "Iglesias", "Cagliari",
]

REGIONS = {"abruzzo", "basilicata", "calabria", "campania", "emilia-romagna", "emilia romagna", "friuli",
           "friuli-venezia giulia", "lazio", "liguria", "lombardia", "marche", "molise", "piemonte", "puglia",
           "sardegna", "sicilia", "toscana", "trentino", "umbria", "veneto", "valle d'aosta", "italia", "nazionale"}

WEEKDAYS = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
MONTHS = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre",
          "ottobre", "novembre", "dicembre"]

# ============================================================================
# 3. TEXT UTILITIES  (normalisation, dedup keys, filters)
# ============================================================================
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\d+")
_CJK_CYR_RE = re.compile(r"[\u0400-\u04FF\u0590-\u06FF\u0900-\u0DFF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")
_EMOJI_RE = re.compile("[\U0001F000-\U0001FFFF\u2600-\u27BF]")
_META_RE = re.compile(r"^(ecco|certo|sure|here|ok\b|titolo\s*:|headline\s*:)|\b(headline|titoli generati|as an ai)\b", re.I)
_ENGLISH_LEAK = {"the", "and", "of", "for", "with", "against", "workers", "students", "protest", "protesters",
                 "strike", "rally", "march", "over", "after", "city", "people", "people's", "against"}
# English proper names that legitimately appear inside Italian headlines (removed before the leak check)
_ENGLISH_OK = ("fridays for future", "extinction rebellion", "black lives matter", "just stop oil",
               "women in black", "no tav", "no ponte", "spin time", "data center", "flash mob", "sit in")
_NUM_PREFIX_RE = re.compile(r"^\s*(?:\d+[\.\)]|[-*•])\s+")
_STOP = {"a", "di", "da", "in", "con", "su", "per", "tra", "fra", "il", "lo", "la", "i", "gli", "le", "un", "uno",
         "una", "e", "ed", "al", "allo", "alla", "ai", "agli", "alle", "del", "dello", "della", "dei", "degli",
         "delle", "nel", "nello", "nella", "nei", "negli", "nelle", "dal", "dalla", "sul", "sulla", "sui", "sulle"}
_DATE_WORDS = set(WEEKDAYS) | set(MONTHS) | {"oggi", "domani", "ieri", "sabato", "domenica"}


def norm(text: str) -> str:
    """lowercase, strip accents/punctuation, collapse whitespace."""
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = _PUNCT_RE.sub(" ", t)
    return _WS_RE.sub(" ", t).strip()


def template_key(title: str, place: str | None) -> str:
    """Skeleton of a headline with place/dates/numbers removed (to cap near-identical patterns)."""
    toks = norm(title).split()
    place_toks = set(norm(place).split()) if place else set()
    toks = [t for t in toks if t not in place_toks and t not in _DATE_WORDS and not _DIGITS_RE.fullmatch(t)]
    return " ".join(toks)


def shingles(text: str) -> set[str]:
    return set(text.split())


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def clean_title(raw: str) -> str:
    t = (raw or "").replace("\n", " ").strip()
    t = _NUM_PREFIX_RE.sub("", t)
    if len(t) > 2 and t[0] in "\"“'" and t[-1] in "\"”'" and t.count('"') <= 2:
        t = t[1:-1].strip()
    return _WS_RE.sub(" ", t)


def format_it_date(d: dt.date) -> str:
    return f"{WEEKDAYS[d.weekday()]} {d.day} {MONTHS[d.month - 1]}"


# ============================================================================
# 4. SEEDS  (your real titles)
# ============================================================================
def load_seeds(input_dir: Path) -> list[dict]:
    files = sorted(Path(input_dir).glob("aggregated_*.json"))
    if not files:
        print(f"[warn] no aggregated_*.json in {input_dir}", file=sys.stderr)
    seeds, seen = [], set()
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[warn] cannot read {f.name}: {e}", file=sys.stderr)
            continue
        for ev in data:
            for s in ev.get("sources", []):
                t = (s.get("title") or "").strip()
                k = norm(t)
                if not t or k in seen:
                    continue
                seen.add(k)
                seeds.append(dict(title=t, event_types=ev.get("event_types") or [],
                                  relevant=bool(ev.get("is_relevant")), cities=ev.get("cities") or [],
                                  source=s.get("source")))
    print(f"[seeds] {len(seeds)} unique titles from {len(files)} file(s)")
    return seeds


class SeedContext:
    """Everything derived from seeds: few-shot buckets, event weights, city pool, similarity index."""

    def __init__(self, seeds: list[dict]):
        self.seeds = seeds
        pos = [s for s in seeds if s["relevant"]]
        self.by_type: dict[str, list[dict]] = {t: [] for t in EVENT_TYPES}
        self.all_pos = pos
        for s in pos:
            for t in s["event_types"] or []:
                if t in self.by_type:
                    self.by_type[t].append(s)
        counts = {t: max(1, len(v)) for t, v in self.by_type.items()}
        w = {t: counts[t] ** EVENT_WEIGHT_POWER for t in EVENT_TYPES}
        z = sum(w.values())
        self.event_weights = [w[t] / z for t in EVENT_TYPES]
        seed_cities = {c.strip() for s in seeds for c in s["cities"]
                       if c and not re.search(r"[()/\-]", c) and len(c) < 30 and c.strip().lower() not in REGIONS}
        self.cities = sorted(set(CITIES) | seed_cities)
        self.seed_norm = {norm(s["title"]): shingles(norm(s["title"])) for s in seeds}

    def too_close_to_seed(self, title: str) -> bool:
        n = norm(title)
        if n in self.seed_norm:
            return True
        sh = shingles(n)
        return any(jaccard(sh, v) >= SEED_JACCARD_MAX for v in self.seed_norm.values())


def export_seed_validation(seeds: list[dict], out_dir: Path) -> None:
    """Real titles (both classes) saved once as a held-out validation set -- never train on these."""
    p = out_dir / "seed_real_titles_VALIDATION.jsonl"
    if p.exists():
        return
    with p.open("w", encoding="utf-8") as f:
        for s in seeds:
            f.write(json.dumps(dict(title=s["title"], label=int(s["relevant"]), event_types=s["event_types"],
                                    source=s["source"]), ensure_ascii=False) + "\n")
    print(f"[seeds] wrote validation set -> {p}")


# ============================================================================
# 5. SPEC SAMPLING + PROMPT
# ============================================================================
def wchoice(rng: random.Random, weighted: dict):
    keys = list(weighted)
    return rng.choices(keys, weights=[weighted[k][0] for k in keys], k=1)[0]


def make_spec(rng: random.Random, ctx: SeedContext, idx: int, register: str) -> dict:
    et = rng.choices(EVENT_TYPES, weights=ctx.event_weights, k=1)[0]
    if et == "sciopero":
        topic = rng.choice(STRIKE_TOPICS) if rng.random() < 0.8 else rng.choice(GENERAL_TOPICS)
    elif et == "occupazione":
        topic = rng.choice(OCCUPATION_TOPICS)
    else:
        topic = rng.choice(GENERAL_TOPICS)
    status = wchoice(rng, STATUSES)
    if et in ("sciopero", "manifestazione") and rng.random() < P_NATIONAL:
        place = "livello nazionale (tutta Italia)"
    else:
        place = rng.choice(ctx.cities)
    actor = rng.choice(ACTORS) if rng.random() < P_ACTOR else None
    when = None
    if rng.random() < P_WHEN_HINT:
        if status == "annuncio":
            when = format_it_date(TODAY + dt.timedelta(days=rng.randint(1, 45)))
        elif status == "in_corso":
            when = "oggi"
        else:
            when = rng.choice(["ieri", "ieri sera", "stamattina", format_it_date(TODAY - dt.timedelta(days=rng.randint(1, 6)))])
    fw = FORM_WEIGHTS[register]
    form = rng.choices(list(fw), weights=list(fw.values()), k=1)[0]
    if form == "tension_outcome" and status == "annuncio":      # an announced event has no outcome yet
        form = "event_first"
    return dict(i=idx, event_type=et, topic=topic, actor=actor, place=place, status=status, when=when, form=form)


def pick_fewshots(rng: random.Random, ctx: SeedContext, specs: list[dict], k: int) -> list[tuple[str, str]]:
    """Real headlines from the buckets matching the batch's event types."""
    types = list({s["event_type"] for s in specs})
    rng.shuffle(types)
    shots, used = [], set()
    for t in types:
        pool = [s for s in ctx.by_type.get(t, []) if s["title"] not in used]
        if pool and len(shots) < k:
            s = rng.choice(pool)
            used.add(s["title"])
            shots.append((t, s["title"]))
    while len(shots) < k and ctx.all_pos:
        s = rng.choice(ctx.all_pos)
        if s["title"] not in used:
            used.add(s["title"])
            shots.append(((s["event_types"] or ["protesta"])[0], s["title"]))
    rng.shuffle(shots)
    return shots


SYSTEM_PROMPT = (
    "You write realistic Italian news headlines for a synthetic dataset used to train a classifier that "
    "recognises news about protests, strikes and demonstrations. Output only valid JSON."
)


def build_prompt(register: str, specs: list[dict], shots: list[tuple[str, str]]) -> str:
    reg_desc = REGISTERS[register][1]
    lines = [f"Style / register: {register} -- {reg_desc}",
             f"Today's date: {format_it_date(TODAY)} {TODAY.year}",
             "",
             "Real headlines, for STYLE reference only (never copy or lightly rephrase them):"]
    lines += [f"[{t}] {title}" for t, title in shots]
    lines += ["", f"Write exactly {len(specs)} NEW Italian headlines, one per item below. "
                  "Each one must report a protest event matching its item.", "",
              "Rules:",
              "- Italian only. Realistic, as really published. Follow each item's FORM (see legend), including its length.",
              "- Do NOT start with the place name unless the form is place_colon.",
              "- Vary the opening word across the batch; no two headlines should open the same way.",
              "- If 'when' is given, include it in the headline in natural Italian (date, day, 'domani', 'ieri'...).",
              "- Express the topic in your own words; do not copy the topic text. The actor need not be the grammatical "
              "subject. Avoid the verbs annuncia/convoca/organizza/indice unless truly needed; vary the verbs.",
              "- Never write 'resoconto', 'annuncio' or 'in corso' as labels. Never mention the item fields literally.",
              "- Do not name real politicians or private individuals. Invented numbers and local committees are fine.",
              "- No hashtags, emojis, numbering, or quotation marks around the whole headline.",
              "", "Items:"]
    for n, s in enumerate(specs, 1):
        parts = [f"type={s['event_type']}", f"topic={s['topic']}", f"place={s['place']}", f"status={s['status']}",
                 f"form={s['form']}"]
        if s["actor"]:
            parts.append(f"actor={s['actor']}")
        if s["when"]:
            parts.append(f"when={s['when']}")
        lines.append(f"{n}. " + " | ".join(parts))
    lines += ["", "Legend:"]
    lines += [f"- type {t}: {EVENT_HINTS[t]}" for t in dict.fromkeys(s["event_type"] for s in specs)]
    lines += [f"- status {t}: {STATUSES[t][1]}" for t in dict.fromkeys(s["status"] for s in specs)]
    lines += [f"- form {t}: {FORMS[t]}" for t in dict.fromkeys(s["form"] for s in specs)]
    lines += ["", 'Return JSON: {"headlines":[{"id":1,"title":"..."}, ...]} with one entry per item id.']
    return "\n".join(lines)


def make_schema(n: int) -> dict:
    return {
        "type": "object",
        "properties": {"headlines": {
            "type": "array", "minItems": n, "maxItems": n,
            "items": {"type": "object",
                      "properties": {"id": {"type": "integer"}, "title": {"type": "string"}},
                      "required": ["id", "title"]}}},
        "required": ["headlines"],
    }


# ============================================================================
# 6. BACKENDS
# ============================================================================
class OllamaBackend:
    def __init__(self, host: str, model: str, options: dict, think: bool = False, timeout: int = 900):
        if requests is None:
            sys.exit("pip install requests")
        self.url, self.model, self.options, self.think, self.timeout = host.rstrip("/") + "/api/chat", model, options, think, timeout
        self._send_think = True

    def generate(self, system: str, user: str, schema: dict, specs=None) -> tuple[str, dict]:
        payload = dict(model=self.model, stream=False, format=schema, keep_alive="30m", options=self.options,
                       messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if self._send_think:
            payload["think"] = self.think
        r = requests.post(self.url, json=payload, timeout=self.timeout)
        if r.status_code == 400 and "think" in r.text.lower() and self._send_think:
            self._send_think = False                      # model/ollama build does not know `think`
            payload.pop("think")
            r = requests.post(self.url, json=payload, timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        j = r.json()
        meta = {k: j.get(k, 0) for k in ("eval_count", "eval_duration", "prompt_eval_count", "total_duration")}
        return j["message"]["content"], meta


class FakeBackend:
    """--dry-run: no LLM, produces plausible-looking junk so you can test resume/dedup/bench plumbing."""

    def __init__(self, model="fake"):
        self.model = model
        self.rng = random.Random()

    def generate(self, system, user, schema, specs=None):
        time.sleep(0.02)
        out = []
        for n, s in enumerate(specs, 1):
            tag = "".join(self.rng.choices("abcdefghilmnoprstuvz", k=5))
            actor = f" ({s['actor']})" if s["actor"] else ""
            out.append({"id": n, "title": f"{s['event_type'].replace('_', ' ').capitalize()} {s['topic']} a "
                                          f"{s['place'].split(' (')[0]}: {tag}{actor}"})
        return json.dumps({"headlines": out}, ensure_ascii=False), {"eval_count": 300, "eval_duration": 3_000_000_000}


# ============================================================================
# 7. STATE: dedup, counts, resume
# ============================================================================
def repair_jsonl(path: Path) -> None:
    """Truncate a half-written trailing line (crash mid-write) so appends stay valid."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    cut = data.rfind(b"\n") + 1
    print(f"[resume] truncating {len(data) - cut} bytes of partial last line")
    with path.open("r+b") as f:
        f.truncate(cut)


class State:
    def __init__(self, ctx: SeedContext, use_lsh: bool):
        self.ctx = ctx
        self.seen: set[str] = set()
        self.templates: Counter = Counter()
        self.by_event: Counter = Counter()
        self.by_register: Counter = Counter()
        self.total = 0
        self.max_call_id = -1
        self.lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=64) if (use_lsh and HAVE_LSH) else None

    @staticmethod
    def _mh(n: str):
        m = MinHash(num_perm=64)
        for i in range(len(n) - 3):
            m.update(n[i:i + 4].encode("utf-8"))
        return m

    def check(self, title: str, spec: dict) -> str | None:
        """Return a rejection reason, or None if the title is acceptable."""
        words = title.split()
        if not (MIN_WORDS <= len(words) <= MAX_WORDS) or len(title) > MAX_CHARS:
            return "length"
        if any(c in title for c in "{}[]<>#") or _EMOJI_RE.search(title):
            return "bad_chars"
        if _CJK_CYR_RE.search(title):
            return "wrong_script"
        if _META_RE.search(title):
            return "meta_text"
        if title.isupper():
            return "all_caps"
        n = norm(title)
        n_chk = n
        for ok in _ENGLISH_OK:
            n_chk = n_chk.replace(ok, " ")
        if _ENGLISH_LEAK & set(n_chk.split()):
            return "english"
        if n in self.seen:
            return "dup_exact"
        if self.templates[template_key(title, spec["place"])] >= MAX_PER_TEMPLATE:
            return "dup_template"
        if self.ctx.too_close_to_seed(title):
            return "copies_seed"
        if self.lsh is not None and self.lsh.query(self._mh(n)):
            return "dup_fuzzy"
        return None

    def add(self, rec: dict) -> None:
        n = norm(rec["title"])
        self.seen.add(n)
        self.templates[template_key(rec["title"], rec.get("place"))] += 1
        self.by_event[rec["event_type"]] += 1
        self.by_register[rec["register"]] += 1
        self.total += 1
        self.max_call_id = max(self.max_call_id, rec.get("call_id", -1))
        if self.lsh is not None:
            try:
                self.lsh.insert(f"k{self.total}", self._mh(n))
            except ValueError:
                pass

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        bad = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    self.add(json.loads(line))
                except Exception:
                    bad += 1
        print(f"[resume] loaded {self.total} records from {path.name}" + (f" ({bad} unreadable lines skipped)" if bad else ""))


# ============================================================================
# 7a. SAFETY TOOLS: single-instance lock, cleaner, stats
# ============================================================================
_LOCK_HANDLE = None


def acquire_lock(out_path: Path) -> None:
    """Refuse to start if another process is already writing this output file (the OS drops the lock if a
    process dies, so there are no stale locks)."""
    global _LOCK_HANDLE
    fh = open(out_path.with_name("." + out_path.name + ".lock"), "a+")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        sys.exit("[lock] ANOTHER INSTANCE is already writing to this file.\n"
                 "  Two writers corrupt the dataset (duplicate specs, near-duplicate titles).\n"
                 "  -> close the other terminal / Ctrl+C it, or check Task Manager for stray python.exe processes.")
    _LOCK_HANDLE = fh


def style_metrics(rows: list[dict]) -> dict:
    """Structural fingerprint of a set of headlines (rows need 'title'; optional 'place', 'topic')."""
    n = len(rows)
    if not n:
        return {}
    titles = [r["title"] for r in rows]
    pct = lambda k: f"{100 * k / n:.0f}%"
    place_first = sum(1 for r in rows if r.get("place") and norm(r["title"]).startswith(norm(re.sub(r"\s*\(.*", "", r["place"]))))
    echo = None
    if all(r.get("topic") for r in rows):
        echo = sum(1 for r in rows if norm(re.sub(r"^(di|dei|degli|delle|del)\s+", "", r["topic"])) in norm(r["title"]))
    rnd = random.Random(0)
    samp = rnd.sample(titles, min(n, 150))                       # fixed size, so distinct-2 is comparable across files
    grams = [tuple(t.split()[i:i + 2]) for t in map(norm, samp) for i in range(max(0, len(t.split()) - 1))]
    lens = [len(t.split()) for t in titles]
    return dict(n=n, place_first=pct(place_first), colon_open=pct(sum(1 for t in titles if re.match(r"^[^:]{2,35}:", t))),
                quotes=pct(sum(1 for t in titles if re.search(r"[«»\"“”]", t))),
                q_excl=pct(sum(1 for t in titles if re.search(r"[?!]", t))),
                digits=pct(sum(1 for t in titles if re.search(r"\d", t))),
                topic_echo=pct(echo) if echo is not None else "-",
                avg_words=f"{statistics.mean(lens):.1f}", sd_words=f"{statistics.pstdev(lens):.1f}",
                distinct2_150=f"{len(set(grams)) / max(1, len(grams)):.2f}")


def real_rows(ctx: "SeedContext") -> list[dict]:
    return [dict(title=s["title"], place=(s["cities"][0] if s["cities"] else None)) for s in ctx.all_pos]


def _spec_key(r: dict) -> tuple:
    return (r.get("call_id"), r.get("event_type"), r.get("place"), r.get("topic"), r.get("status"), r.get("register"))


def clean_file(path: Path, ctx: "SeedContext", use_lsh: bool) -> None:
    """Rewrite the output file in place (original kept as .bak): drop second copies of the same call/spec
    (from concurrent runs), then re-apply ALL current filters + dedup across the whole file."""
    repair_jsonl(path)
    if not path.exists():
        sys.exit(f"[clean] {path} does not exist")
    backup = path.with_name(path.stem + f".bak_{time.strftime('%Y%m%d_%H%M%S')}" + path.suffix)
    shutil.copy2(path, backup)
    st, specs_seen, drops, kept_lines, total = State(ctx, use_lsh), set(), Counter(), [], 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            total += 1
            try:
                r = json.loads(line)
                key = _spec_key(r)
            except Exception:
                drops["unreadable"] += 1
                continue
            if key in specs_seen:
                drops["same_spec_twice"] += 1
                continue
            specs_seen.add(key)
            reason = st.check(r["title"], r)
            if reason:
                drops[reason] += 1
                continue
            st.add(r)
            kept_lines.append(line if line.endswith("\n") else line + "\n")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(kept_lines), encoding="utf-8")
    os.replace(tmp, path)
    print(f"[clean] {total} -> {len(kept_lines)} records kept ({total - len(kept_lines)} dropped)")
    for k, v in drops.most_common():
        print(f"        {k}: {v}")
    print(f"[clean] backup of the original: {backup}")


def run_stats(args, ctx: "SeedContext") -> None:
    path = args.output_dir / args.output_name
    if not path.exists():
        sys.exit(f"[stats] {path} not found")
    rows = []
    for line in path.open(encoding="utf-8"):
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    keys = Counter(_spec_key(r) for r in rows)
    dup_specs = sum(v - 1 for v in keys.values() if v > 1)
    ts = sorted(r["ts"] for r in rows if r.get("ts"))
    print(f"\nFILE {path.name}: {len(rows)} records | {ts[0] if ts else '?'} -> {ts[-1] if ts else '?'}")
    print("  models:", dict(Counter(r.get("model") for r in rows)))
    if dup_specs:
        print(f"  !! {dup_specs} records repeat an already-used call/spec (two writers?)  -> run with --clean")
    cols = ["n", "place_first", "colon_open", "quotes", "q_excl", "digits", "topic_echo", "avg_words", "sd_words", "distinct2_150"]
    table = [("REAL seeds", style_metrics(real_rows(ctx))), ("SYNTHETIC", style_metrics(rows))]
    print("\n  " + f"{'':14s}" + "".join(f"{c:>14s}" for c in cols))
    for name, m in table:
        print("  " + f"{name:14s}" + "".join(f"{str(m.get(c, '-')):>14s}" for c in cols))
    print("\n  per register (do registers really differ?)")
    for reg in REGISTERS:
        sub = [r for r in rows if r.get("register") == reg]
        if sub:
            m = style_metrics(sub)
            print("  " + f"{reg:22s}" + "".join(f"{c}={m[c]}  " for c in ("n", "place_first", "colon_open", "quotes", "digits", "avg_words")))
    if any("form" in r for r in rows):
        fc = Counter(r["form"] for r in rows if "form" in r)
        print("\n  forms used:", dict(fc.most_common()))
    rnd = random.Random()
    print("\n  random samples:")
    for r in rnd.sample(rows, min(8, len(rows))):
        print(f"   [{r['register']}/{r['event_type']}/{r['status']}] {r['title']}")


# ============================================================================
# 7b. PREFLIGHT  (fail fast with a clear message instead of silence)
# ============================================================================
def preflight(host: str, model: str) -> tuple[bool, bool]:
    """Return (model_installed, model_already_loaded). Exits if Ollama itself is unreachable."""
    if requests is None:
        sys.exit("[preflight] pip install requests")
    host = host.rstrip("/")
    try:
        tags = requests.get(host + "/api/tags", timeout=5).json()
    except Exception as e:
        sys.exit(f"[preflight] Cannot reach Ollama at {host}\n  ({e})\n"
                 "  -> start the Ollama app (system tray) or run `ollama serve`, then re-run.")
    names = [m.get("name", "") for m in tags.get("models", [])]
    installed = model in names or f"{model}:latest" in names
    if not installed:
        print(f"[preflight] model '{model}' is NOT installed. Installed: {', '.join(names) or '(none)'}\n"
              f"  -> run: ollama pull {model}", flush=True)
        return False, False
    try:
        running = [m.get("name", "") for m in requests.get(host + "/api/ps", timeout=5).json().get("models", [])]
    except Exception:
        running = []
    loaded = model in running or f"{model}:latest" in running
    print(f"[preflight] Ollama OK at {host} | model '{model}' installed | "
          + ("already loaded in memory" if loaded else "NOT loaded yet -> first call will take longer (loading)"), flush=True)
    return True, loaded


# ============================================================================
# 8. RUNNER
# ============================================================================
class Runner:
    def __init__(self, backend, ctx: SeedContext, state: State, out_path: Path, cfg: argparse.Namespace,
                 log_dir: Path | None = None):
        self.b, self.ctx, self.st, self.out_path, self.cfg = backend, ctx, state, out_path, cfg
        self.reject_counts: Counter = Counter()
        self.rejects_sample: list[tuple[str, str]] = []
        self.calls = self.ok_calls = self.returned = 0
        self.eval_tokens = self.eval_ns = 0
        self.wall = 0.0
        self.log_path = (log_dir or out_path.parent) / (out_path.stem + "_calls.log.jsonl")
        self.fail_streak = 0
        self.zero_streak = 0
        self.abort_reason = None

    # -- one prepared call ---------------------------------------------------
    def prepare(self, call_id: int) -> dict:
        rng = random.Random(f"{self.cfg.seed}-{call_id}")
        register = wchoice(rng, REGISTERS)
        specs = [make_spec(rng, self.ctx, i, register) for i in range(self.cfg.batch_size)]
        shots = pick_fewshots(rng, self.ctx, specs, FEWSHOT_K)
        return dict(call_id=call_id, register=register, specs=specs,
                    prompt=build_prompt(register, specs, shots), schema=make_schema(len(specs)))

    def call(self, job: dict):
        t0 = time.time()
        text, meta = self.b.generate(SYSTEM_PROMPT, job["prompt"], job["schema"], specs=job["specs"])
        return text, meta, time.time() - t0

    # -- parse + filter + persist (main thread only) ---------------------------
    def handle(self, job: dict, text: str, meta: dict, secs: float, fh, max_accept: int) -> int:
        self.calls += 1
        self.wall += secs
        self.eval_tokens += meta.get("eval_count", 0)
        self.eval_ns += meta.get("eval_duration", 0)
        specs = job["specs"]
        self.last_recs, self.last_returned = [], 0
        ec, ed = meta.get("eval_count", 0), meta.get("eval_duration", 0)
        self.last_tok_s = ec / (ed / 1e9) if ed else 0.0
        try:
            items = json.loads(text)["headlines"]
            assert isinstance(items, list)
        except Exception:
            m = re.search(r"\{.*\}", text, re.S)
            try:
                items = json.loads(m.group(0))["headlines"] if m else []
            except Exception:
                items = []
        if items:
            self.ok_calls += 1
        self.last_returned = len(items)
        accepted = 0
        for pos, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            idx = it.get("id")
            idx = idx - 1 if isinstance(idx, int) and 1 <= idx <= len(specs) else pos
            if idx >= len(specs):
                continue
            spec, title = specs[idx], clean_title(str(it.get("title", "")))
            self.returned += 1
            reason = self.st.check(title, spec) if self.st.total < max_accept else "target_reached"
            if reason:
                self.reject_counts[reason] += 1
                if len(self.rejects_sample) < 400:
                    self.rejects_sample.append((reason, title))
                continue
            rec = dict(title=title, label=1, event_type=spec["event_type"], topic=spec["topic"], actor=spec["actor"],
                       place=spec["place"], status=spec["status"], when=spec["when"], form=spec["form"], register=job["register"],
                       city_in_title=(spec["place"].lower() in title.lower()),
                       source="llm", model=getattr(self.b, "model", "?"), call_id=job["call_id"],
                       ts=dt.datetime.now().isoformat(timespec="seconds"))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.st.add(rec)
            self.last_recs.append((spec["event_type"], job["register"], title))
            accepted += 1
        fh.flush()
        os.fsync(fh.fileno())                                  # <- the checkpoint
        with self.log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(dict(call_id=job["call_id"], register=job["register"], returned=len(items),
                                     accepted=accepted, secs=round(secs, 2),
                                     eval_count=meta.get("eval_count", 0))) + "\n")
        return accepted

    # -- main loop -------------------------------------------------------------
    def run(self, target: int, max_calls: int | None, start_call_id: int) -> None:
        workers = max(1, self.cfg.workers)
        next_id, started = start_call_id, 0
        self.recent: deque = deque(maxlen=21)          # (time, total) after each finished call -> rolling rate
        self.interrupted = False
        inflight: dict[cf.Future, dict] = {}
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        ex = cf.ThreadPoolExecutor(workers)
        try:
            with self.out_path.open("a", encoding="utf-8") as fh:
                try:
                    while True:
                        done_enough = self.st.total >= target or (max_calls is not None and started >= max_calls)
                        halted = (self.fail_streak >= MAX_CONSECUTIVE_FAILURES or self.zero_streak >= MAX_ZERO_YIELD_CALLS)
                        while not done_enough and not halted and len(inflight) < workers:
                            job = self.prepare(next_id)
                            job["t_sub"] = time.time()
                            next_id += 1
                            started += 1
                            inflight[ex.submit(self.call, job)] = job
                            done_enough = max_calls is not None and started >= max_calls
                        if not inflight:
                            break
                        done, _ = cf.wait(inflight, timeout=HEARTBEAT_SECS, return_when=cf.FIRST_COMPLETED)
                        if not done:
                            self._heartbeat(inflight)
                            continue
                        for fut in done:
                            job = inflight.pop(fut)
                            try:
                                text, meta, secs = fut.result()
                            except Exception as e:
                                self.fail_streak += 1
                                wait = min(30, 2 ** self.fail_streak)
                                print(f"[error] call {job['call_id']}: {str(e)[:200]}\n        failure {self.fail_streak}/"
                                      f"{MAX_CONSECUTIVE_FAILURES}, retrying in {wait}s", file=sys.stderr, flush=True)
                                time.sleep(wait)
                                continue
                            self.fail_streak = 0
                            n = self.handle(job, text, meta, secs, fh, target)
                            self.zero_streak = 0 if n else self.zero_streak + 1
                            self._progress(job, n, secs, target)
                except KeyboardInterrupt:
                    self.interrupted = True
        finally:
            ex.shutdown(wait=not self.interrupted, cancel_futures=True)
        if self.interrupted:
            print("\n[stop] Ctrl+C -- everything already written is safe. Re-run the same command to resume.", flush=True)
            sys.stdout.flush()
            os._exit(130)          # don't wait for the in-flight HTTP request
        if self.fail_streak >= MAX_CONSECUTIVE_FAILURES:
            self.abort_reason = "too many consecutive request failures -- is Ollama running and the model pulled?"
        elif self.zero_streak >= MAX_ZERO_YIELD_CALLS:
            self.abort_reason = (f"{MAX_ZERO_YIELD_CALLS} calls in a row produced 0 accepted titles. "
                                 f"Top rejects: {dict(self.reject_counts.most_common(4))}. Check prompt/model/filters.")
        if self.abort_reason:
            print(f"[abort] {self.abort_reason}", file=sys.stderr, flush=True)

    def _heartbeat(self, inflight: dict) -> None:
        job = min(inflight.values(), key=lambda j: j["t_sub"])        # oldest in-flight call
        w = time.time() - job["t_sub"]
        note = ""
        if self.calls == 0:
            note = "  (first call also loads the model into memory - this is normal)"
        elif w > 180:
            note = "  (unusually slow - check `ollama ps` and GPU usage)"
        print(f"  ... call {job['call_id']} waiting for Ollama: {w:.0f}s{note}", flush=True)

    def _progress(self, job: dict, n: int, secs: float, target: int) -> None:
        now = time.time()
        self.recent.append((now, self.st.total))
        if self.calls % max(1, self.cfg.print_every) and self.st.total < target:
            return
        t0, c0 = self.recent[0]
        have_rate = len(self.recent) >= 3 and now > t0
        per_min = (self.st.total - c0) / (now - t0) * 60 if have_rate else 0.0
        top = ", ".join(f"{k}:{v}" for k, v in self.reject_counts.most_common(3)) or "none"
        head = f"[{time.strftime('%H:%M:%S')}] call {job['call_id']:>5} | kept {n:>2}/{self.last_returned:<2} | {secs:5.1f}s"
        if self.last_tok_s:
            head += f" | {self.last_tok_s:4.0f} tok/s"
        if target < 10 ** 9:
            eta = f"{(target - self.st.total) / per_min / 60:6.1f} h" if per_min > 0 else "warming up"
            head += (f" | total {self.st.total:,}/{target:,} ({100 * self.st.total / target:.1f}%)"
                     f" | {per_min:5.1f}/min | ETA {eta}")
        print(head + f" | rejects: {top}", flush=True)
        if self.calls <= 3 or self.calls % max(1, self.cfg.samples_every) == 0:
            for et, reg, title in self.last_recs[:3]:
                print(f"      -> [{et} / {reg}] {title}", flush=True)


# ============================================================================
# 9. BENCH MODE  (same specs for every model)
# ============================================================================
def distinct_n(titles: list[str], n: int) -> float:
    grams = [tuple(t.split()[i:i + n]) for t in map(norm, titles) for i in range(max(0, len(t.split()) - n + 1))]
    return len(set(grams)) / len(grams) if grams else 0.0


def run_bench(args, ctx: SeedContext) -> None:
    bench_dir = args.output_dir / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    rows, samples_md = [], []
    for model in args.bench_models:
        if not args.dry_run and not preflight(args.host, model)[0]:
            print(f"[bench] skipping {model}")
            continue
        safe = re.sub(r"[^\w.-]", "_", model)
        out = bench_dir / f"bench_{safe}.jsonl"
        for p in (out, bench_dir / f"bench_{safe}_calls.log.jsonl"):
            p.unlink(missing_ok=True)
        backend = FakeBackend(model) if args.dry_run else OllamaBackend(
            args.host, model, dict(SAMPLING, num_ctx=NUM_CTX, num_predict=NUM_PREDICT), think=args.think)
        st = State(ctx, use_lsh=False)
        r = Runner(backend, ctx, st, out, args)
        print(f"\n=== BENCH {model}: {args.bench_calls} calls x {args.batch_size} ===")
        t_bench = time.time()
        r.run(target=10**9, max_calls=args.bench_calls, start_call_id=0)
        bench_secs = time.time() - t_bench
        recs = [json.loads(l) for l in out.open(encoding="utf-8")] if out.exists() else []
        titles = [x["title"] for x in recs]
        first = Counter(norm(t).split()[0] for t in titles if t.strip())
        tok_s = r.eval_tokens / (r.eval_ns / 1e9) if r.eval_ns else 0
        rows.append(dict(model=model, calls=r.calls, json_ok=f"{r.ok_calls / max(1, r.calls):.0%}",
                         returned=r.returned, accepted=len(titles), accept=f"{len(titles) / max(1, r.returned):.0%}",
                         sec_per_call=f"{r.wall / max(1, r.calls):.1f}", tok_s=f"{tok_s:.0f}",
                         est_hours_80k=f"{bench_secs / max(1, len(titles)) * 80000 / 3600:.1f}",
                         distinct2=f"{distinct_n(titles, 2):.2f}", top1_first_word=f"{(first.most_common(1)[0][1] / len(titles)) if titles else 0:.0%}",
                         city_in_title=f"{sum(x['city_in_title'] for x in recs) / max(1, len(recs)):.0%}",
                         avg_words=f"{sum(len(t.split()) for t in titles) / max(1, len(titles)):.1f}",
                         **{k: v for k, v in style_metrics(recs).items() if k in
                            ("place_first", "colon_open", "quotes", "digits", "topic_echo", "sd_words")},
                         rejects=dict(r.reject_counts.most_common(5))))
        rng = random.Random(7)
        picks = rng.sample(recs, min(30, len(recs)))
        samples_md.append(f"\n## {model}\n\n" + "\n".join(
            f"- `{x['register']}` / `{x['event_type']}` / {x['place']} / {x['status']}: {x['title']}" for x in picks)
            + "\n\nRejected examples:\n" + "\n".join(f"- {rs}: {t}" for rs, t in r.rejects_sample[:15]))
    if not rows:
        sys.exit("[bench] no models were benchmarked")
    hdr = list(rows[0])
    real = style_metrics(real_rows(ctx))
    rows.append({h: real.get(h, "-") for h in hdr} | dict(model=f"REAL seeds (n={real['n']})", avg_words=real["avg_words"]))
    table = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "\n".join(
        "| " + " | ".join(str(r[h]) for h in hdr) + " |" for r in rows)
    report = bench_dir / "bench_report.md"
    report.write_text("# Bench report\n\n" + table + "\n" + "".join(samples_md), encoding="utf-8")
    print("\n" + table + f"\n\nRead the samples yourself: {report}")


# ============================================================================
# 10. MAIN
# ============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--host", default=OLLAMA_HOST)
    p.add_argument("--target", type=int, default=TARGET)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--workers", type=int, default=1, help="parallel Ollama requests (needs OLLAMA_NUM_PARALLEL)")
    p.add_argument("--seed", type=int, default=BASE_SEED)
    p.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--output-name", default=OUTPUT_NAME)
    p.add_argument("--temperature", type=float, default=SAMPLING["temperature"])
    p.add_argument("--top-p", type=float, default=SAMPLING["top_p"])
    p.add_argument("--top-k", type=int, default=SAMPLING["top_k"])
    p.add_argument("--think", action="store_true", help="enable model thinking (slow; off by default)")
    p.add_argument("--no-lsh", action="store_true", help="disable fuzzy near-dup (datasketch)")
    p.add_argument("--print-every", type=int, default=1, help="status line every N calls")
    p.add_argument("--samples-every", type=int, default=50, help="also show 3 sample headlines every N calls (first 3 calls always)")
    p.add_argument("--dry-run", action="store_true", help="fake backend, no Ollama")
    p.add_argument("--bench", action="store_true", help="compare models on identical specs")
    p.add_argument("--no-lock", action="store_true", help="skip the single-instance lock (only if it misbehaves on your system)")
    p.add_argument("--stats", action="store_true", help="print quality/structure stats of the output file and exit")
    p.add_argument("--clean", action="store_true", help="repair the output file in place (drops concurrent-run duplicates, "
                                                         "re-applies all filters); original kept as .bak")
    p.add_argument("--bench-models", nargs="+", default=["gemma4:e4b", "gemma3:4b", "qwen3.5:4b"])
    p.add_argument("--bench-calls", type=int, default=30)
    return p.parse_args()


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace", line_buffering=True)   # Windows consoles + accented titles
    except Exception:
        pass
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds(args.input_dir)
    ctx = SeedContext(seeds)
    export_seed_validation(seeds, args.output_dir)
    SAMPLING.update(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)

    if args.stats:
        run_stats(args, ctx)
        return
    if args.bench:
        run_bench(args, ctx)
        return

    out_path = args.output_dir / args.output_name
    if not args.no_lock:
        acquire_lock(out_path)
    if args.clean:
        clean_file(out_path, ctx, HAVE_LSH and not args.no_lsh)
        return
    repair_jsonl(out_path)
    use_lsh = HAVE_LSH and not args.no_lsh
    print(f"[init] fuzzy dedup: {'on' if use_lsh else 'off (pip install datasketch to enable)'}")
    st = State(ctx, use_lsh)
    st.load(out_path)
    if st.total >= args.target:
        print(f"[done] already have {st.total} >= target {args.target}")
        return
    if not args.dry_run and not preflight(args.host, args.model)[0]:
        sys.exit(1)
    backend = FakeBackend(args.model) if args.dry_run else OllamaBackend(
        args.host, args.model, dict(SAMPLING, num_ctx=NUM_CTX, num_predict=NUM_PREDICT), think=args.think)
    print(f"[run] model={args.model} target={args.target} have={st.total} workers={args.workers}")
    runner = Runner(backend, ctx, st, out_path, args)
    runner.run(target=args.target, max_calls=None, start_call_id=st.max_call_id + 1)
    print(f"\n[summary] total={st.total}")
    print("  by event_type:", dict(st.by_event))
    print("  by register  :", dict(st.by_register))
    print("  rejects      :", dict(runner.reject_counts))
    print(f"  file         : {out_path}")


if __name__ == "__main__":
    main()
