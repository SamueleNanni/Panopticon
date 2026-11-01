#!/usr/bin/env python3
"""
generate_synthetic_articles.py  (v2: title-conditioned, tuned for a small writer such as qwen3.5:2b)
==================================================================================================
Writes the BODY of a protest news article for every title in synthetic_titles.jsonl, with a KNOWN event place,
so a classifier can be trained to decide "is this place mention the location of THIS event?".
  event  = the (given) title          candidate places = places mentioned in the body

How a 2B model is helped
  * the title, its city (= gold event city), register, status, topic, actor and date hint come from your titles file
  * Python adds a venue (piazza / via / institution) and 0-3 DISTRACTOR places, each with a role
    (origin of participants, previous/next/parallel event, seat of the institution, company HQ, 'Leggi anche' link)
  * the prompt is in Italian and contains a per-article OUTLINE (with example sentences) + 2 worked examples
    picked to match the register / roles; ONE article per call, plain text (no JSON), low temperature
  * every body is checked (gold city / venue / distractors present, NO other known city, length, language);
    on failure the model is retried with a specific correction (--retries)
Labels come from the spec, never from the model.  Optional --verify pass (stronger model) catches role swaps.

Files (synthetic data\\articles):
  synthetic_articles.jsonl                append-only, fsync after every article, resumable (skips done titles)
  synthetic_articles_verification.jsonl   output of --verify
Needs generate_synthetic_titles.py in the same folder.

Usage
  python generate_synthetic_articles.py --dry-run --target 20        # plumbing test, no Ollama
  python generate_synthetic_articles.py --bench --bench-calls 20     # how does the model do? (read the samples!)
  python generate_synthetic_articles.py                              # real run with qwen3.5:2b (resumes)
  python generate_synthetic_articles.py --verify --verify-model gemma4:e4b
  python generate_synthetic_articles.py --stats
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import generate_synthetic_titles as gt
except ImportError:
    sys.exit("generate_synthetic_articles.py needs generate_synthetic_titles.py in the same folder.")

# ============================================================================
# CONFIG
# ============================================================================
OUT_DIR = gt.BASE_DIR / "articles"
OUT_NAME = "synthetic_articles.jsonl"
VERIFY_NAME = "synthetic_articles_verification.jsonl"
TITLES_PATH = gt.OUTPUT_DIR / gt.OUTPUT_NAME
DEFAULT_MODEL = "qwen3.5:2b"
VERIFY_MODEL = "qwen3.5:2b"
TARGET = 4000
# typical Qwen non-thinking settings (low temperature = better constraint following); adjust if output is bland
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20)
NUM_CTX, NUM_PREDICT = 6144, 800
RETRIES = 2                          # extra attempts per article after a failed check
MAX_PER_LEAD = 2
MAX_CONSECUTIVE_FAILURES, MAX_ZERO_YIELD, HEARTBEAT_SECS = 6, 25, 10
P_VENUE, P_GOLD_FIRST = 0.70, 0.60
DISTRACTOR_COUNT_WEIGHTS = {0: 0.20, 1: 0.35, 2: 0.30, 3: 0.15}
LENGTHS = {(60, 90): 0.30, (90, 130): 0.50, (130, 180): 0.20}

# ============================================================================
# VOCAB (Italian, because the writer is prompted in Italian)
# ============================================================================
ROLES = {   # role: (weight, short description, outline instruction with {X}, example sentence with {X})
    "origin": (0.22, "da lì sono arrivati i partecipanti",
               "Scrivi che molti partecipanti sono arrivati da {X}.", "Molti manifestanti sono arrivati da {X} con i pullman."),
    "previous_event": (0.14, "lì si è già svolta una protesta simile (altro evento, passato)",
                       "Ricorda che una mobilitazione simile si era già svolta a {X} nelle settimane scorse (è un altro evento, nel passato).",
                       "Una protesta analoga si era già tenuta a {X} il mese scorso."),
    "next_event": (0.10, "lì è previsto un altro appuntamento più avanti (altro evento)",
                   "Annuncia che un altro appuntamento (evento diverso) è previsto più avanti a {X}.",
                   "Un secondo appuntamento è già in programma a {X}."),
    "seat": (0.18, "lì ha sede l'ente che ha preso la decisione contestata",
             "Scrivi che la decisione contestata è stata presa a {X}, dove ha sede l'ente responsabile.",
             "La decisione è stata presa a {X}, sede dell'ente competente."),
    "company_hq": (0.10, "lì ha la sede principale l'azienda",
                   "Scrivi che l'azienda ha la sede principale a {X}.", "L'azienda ha la sede principale a {X}."),
    "parallel_event": (0.14, "negli stessi giorni lì c'è stata una protesta simile (altro evento)",
                       "Aggiungi che negli stessi giorni una protesta simile (evento diverso) c'è stata anche a {X}.",
                       "Negli stessi giorni una protesta simile si è svolta a {X}."),
    "related_link": (0.12, "citato solo nella riga finale «Leggi anche:»",
                     "Chiudi con una riga che inizia con «Leggi anche:» e contiene un breve titolo NON collegato che nomina {X}.", ""),
}
ROLE_ANNUNCIO = {   # for ANNOUNCED (future) events the wording must be future too
    "origin": ("da lì arriveranno i partecipanti", "Scrivi che molti partecipanti arriveranno da {X}.",
               "Molti partecipanti arriveranno da {X} con i pullman."),
    "parallel_event": ("negli stessi giorni lì è prevista una protesta simile (altro evento)",
                       "Aggiungi che negli stessi giorni è prevista una protesta simile (evento diverso) anche a {X}.",
                       "Negli stessi giorni è prevista una protesta simile a {X}."),
}


def role_text(role: str, status: str) -> tuple[str, str, str]:
    """(short description, outline instruction, example sentence) -- wording follows the event status."""
    _, d, i, e = ROLES[role]
    if status == "annuncio" and role in ROLE_ANNUNCIO:
        d, i, e = ROLE_ANNUNCIO[role]
    return d, i, e


BIG_SEATS = ["Roma", "Milano", "Torino", "Napoli", "Firenze", "Bologna", "Venezia", "Genova"]
PIAZZE = ["Maggiore", "Duomo", "Garibaldi", "della Repubblica", "del Popolo", "Cavour", "Verdi", "XX Settembre", "Matteotti",
          "Mazzini", "San Marco", "della Libertà", "dell'Unità", "Vittorio Emanuele", "Dante", "del Castello"]
VIE = ["Mazzini", "Garibaldi", "Cavour", "Dante", "Verdi", "Manzoni", "Marconi", "Matteotti", "Gramsci", "Carducci",
       "Leopardi", "Don Minzoni", "Kennedy", "della Libertà", "dei Mille", "XXIV Maggio", "Cesare Battisti", "Pascoli",
       "Fratelli Rosselli", "Aldo Moro"]
INSTITUTION_PHRASE = {   # venue key noun (must appear verbatim in the text) -> natural phrase for the outline
    "prefettura": "davanti alla prefettura", "municipio": "davanti al municipio", "stazione": "alla stazione",
    "tribunale": "davanti al tribunale", "ospedale": "davanti all'ospedale", "sede della Regione": "davanti alla sede della Regione",
    "questura": "davanti alla questura", "Camera di Commercio": "davanti alla Camera di Commercio",
    "ufficio postale": "davanti all'ufficio postale", "cancelli dello stabilimento": "ai cancelli dello stabilimento",
    "palazzo del Comune": "davanti al palazzo del Comune", "sede dell'INPS": "davanti alla sede dell'INPS"}
VENUE_WORDS_IN_TITLE = re.compile(
    r"\b(piazza|via|viale|corso|davanti|presso|sede|prefettura|municipio|stazione|tribunale|ospedale|questura|cancelli)\b", re.I)
EVENT_IT = {  # type: (article+noun, gender, description)
    "manifestazione": ("la manifestazione", "f", "una manifestazione pubblica"),
    "sciopero": ("lo sciopero", "m", "uno sciopero"),
    "corteo": ("il corteo", "m", "un corteo per le strade"),
    "protesta": ("la protesta", "f", "una protesta (blocco, trattori, striscioni...)"),
    "presidio": ("il presidio", "m", "un presidio fermo davanti a un luogo"),
    "flash_mob": ("il flash mob", "m", "un'azione breve e simbolica in piazza"),
    "sit-in": ("il sit-in", "m", "un sit-in"),
    "occupazione": ("l'occupazione", "f", "l'occupazione di una scuola, università o stabile"),
}
STATUS_IT = {
    "annuncio": "ANNUNCIATO, ancora da svolgere (usa il futuro: «si terrà», «è convocato»)",
    "in_corso": "IN CORSO adesso/oggi (usa il presente)",
    "resoconto": "GIÀ AVVENUTO (usa il passato: numeri, tensioni, esito, reazioni)",
}
STATUS_CLOSE = {
    "annuncio": "Indica orario e programma (dettagli plausibili inventati) e chi può partecipare.",
    "in_corso": "Descrivi la situazione di questo momento: quante persone ci sono e cosa chiedono.",
    "resoconto": "Riporta il numero di partecipanti (inventato), com'è andata e le reazioni.",
}
REGISTER_IT = {
    "agenzia": "agenzia di stampa (ANSA/Adnkronos): neutro, sintetico, nessuna enfasi, nessuno slogan",
    "quotidiano_nazionale": "quotidiano nazionale: più narrativo, accenna al contesto politico, può citare un partecipante",
    "quotidiano_locale": "giornale locale: dettagli concreti sulla città, istituzioni e luoghi locali, utile ai residenti",
    "sito_movimento": "comunicato di sindacato/comitato/movimento: tono militante, slogan, prima persona plurale, invito a partecipare",
    "servizio": "articolo di servizio: informazioni pratiche (date, orari, percorso, disagi), «cosa sapere»",
    "web_clic": "web: frasi brevi e incisive, tono emotivo ma plausibile",
}
AUTO_NEG = ["Italia", "Palestina", "Gaza", "Cisgiordania", "Israele", "Ucraina", "Russia", "Iran", "Stati Uniti", "USA", "Europa",
            "Francia", "Germania", "Spagna", "Libano", "Siria", "Bolivia", "Sudan", "Venezuela", "Argentina", "Cina", "Turchia",
            "Grecia", "Lombardia", "Piemonte", "Veneto", "Emilia-Romagna", "Toscana", "Lazio", "Campania", "Puglia", "Calabria",
            "Sicilia", "Sardegna", "Liguria", "Marche", "Abruzzo", "Umbria", "Basilicata", "Molise", "Friuli-Venezia Giulia",
            "Trentino-Alto Adige", "Valle d'Aosta"]
# city names that are also common Italian words: never sampled, never detected as stray mentions
EXCLUDE_CITIES = {"Potenza", "Prato", "Vittoria", "Massa", "Brindisi", "Lodi", "Marsala", "Cassino", "Pizzo", "Gela", "Carpi",
                  "Aprilia", "Sora"}
_LABEL_LEAK_RE = re.compile(r"(distrattore|distractor|citt[àa] dell'evento|luogo preciso|altri luoghi|scaletta|\bruolo\b)", re.I)
_BODY_JUNK_RE = re.compile(r"[*_`#]+")
_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


# ============================================================================
# WORKED EXAMPLES (few-shot).  Unit-tested against the same checker the generator uses.
# ============================================================================
def _ex(title, et, topic, status, when, actor, register, gold, venue, vkind, dis, gold_first, length, text):
    return dict(title=title, event_type=et, topic=topic, status=status, when=when, actor=actor, register=register,
                gold_city=gold, venue=venue, venue_kind=vkind, distractors=[dict(name=n, role=r) for n, r in dis],
                gold_first=gold_first, length=length, text=text)


EXAMPLES = [
    _ex("Corteo contro il caro affitti: in tremila a Pistoia", "corteo", "contro il caro affitti", "resoconto", "ieri",
        "i sindacati degli inquilini", "agenzia", "Pistoia", "piazza Garibaldi", "piazza", [("Firenze", "origin")], True, (60, 90),
        "Pistoia. In circa tremila hanno sfilato ieri pomeriggio per le vie del centro fino a piazza Garibaldi, nel corteo contro "
        "il caro affitti promosso dai sindacati degli inquilini e da alcuni collettivi studenteschi. Molti manifestanti sono "
        "arrivati da Firenze con i pullman. «Non si può spendere metà dello stipendio per una stanza», ha detto dal palco una "
        "portavoce degli organizzatori. La manifestazione si è conclusa senza incidenti. I promotori chiedono un tavolo con il "
        "Comune e il blocco degli sfratti per morosità incolpevole."),
    _ex("Lecce, presidio dei lavoratori davanti alla prefettura", "presidio", "contro la chiusura dello stabilimento", "annuncio",
        "giovedì 15 ottobre", None, "quotidiano_locale", "Lecce", "prefettura", "institution",
        [("Milano", "company_hq"), ("Bari", "previous_event")], False, (60, 90),
        "La multinazionale con sede principale a Milano ha confermato la chiusura dello stabilimento, e i lavoratori rispondono "
        "con un presidio davanti alla prefettura di Lecce, previsto per giovedì 15 ottobre alle 10. Già il mese scorso a Bari "
        "i dipendenti di un altro sito avevano protestato per le stesse ragioni. «Vogliamo che l'azienda riapra la trattativa», "
        "dice un delegato sindacale. Il presidio sarà aperto a cittadini e studenti. I sindacati hanno chiesto un incontro "
        "urgente al prefetto."),
    _ex("Sciopero nella logistica, stop riuscito a Cremona", "sciopero", "dei lavoratori della logistica e dei magazzini",
        "resoconto", "stamattina", None, "quotidiano_nazionale", "Cremona", "cancelli dello stabilimento", "institution",
        [("Roma", "seat")], True, (60, 90),
        "Adesione altissima allo sciopero di 24 ore dei lavoratori della logistica a Cremona, dove stamattina i cancelli dello "
        "stabilimento sono rimasti presidiati fin dalle cinque. I sindacati parlano di un'adesione superiore all'80 per cento. "
        "«Chiediamo il rispetto del contratto nazionale», spiega un delegato. Nel mirino c'è l'accordo firmato nei giorni scorsi "
        "al ministero a Roma, che secondo i lavoratori peggiora turni e salari. Nel pomeriggio un'assemblea ha deciso di "
        "proseguire la mobilitazione con nuove iniziative."),
    _ex("Sabato in piazza contro il riarmo: appuntamento ad Ancona", "manifestazione", "contro il riarmo e le spese militari",
        "annuncio", "sabato 17 ottobre", "i comitati per la pace", "sito_movimento", "Ancona", "piazza Cavour", "piazza",
        [("Perugia", "parallel_event"), ("Torino", "related_link")], True, (90, 130),
        "Sabato tutte e tutti in piazza Cavour, ad Ancona, per la manifestazione contro il riarmo e le spese militari! "
        "L'appuntamento è alle 15, con interventi di studenti, lavoratori e dei comitati per la pace. Non siamo soli: negli "
        "stessi giorni è prevista una grande protesta con le stesse parole d'ordine anche a Perugia. Portate bandiere, striscioni "
        "e la voglia di cambiare le cose. Il corteo partirà dopo gli interventi e attraverserà il centro cittadino, fino al "
        "porto.\nLeggi anche: Torino, il sindacato di base lancia l'assemblea nazionale dei trasporti"),
    _ex("Sciopero dei treni regionali venerdì: orari e fasce garantite", "sciopero", "dei ferrovieri del trasporto regionale",
        "annuncio", "venerdì 16 ottobre", None, "servizio", "Savona", "stazione", "institution", [("Genova", "next_event")],
        False, (60, 90),
        "Dopo lo sciopero già annunciato a Genova per il mese prossimo, venerdì si ferma anche Savona: il personale dei treni "
        "regionali incrocerà le braccia per otto ore, dalle 9 alle 17. Come cambia il servizio: alla stazione di Savona saranno "
        "garantite le corse nelle fasce 6-9 e 17-20, mentre le altre saranno cancellate. Gli utenti possono controllare gli orari "
        "aggiornati sul sito dell'azienda o in biglietteria. Lo sciopero è stato indetto per il rinnovo del contratto e i "
        "biglietti non utilizzati saranno rimborsati."),
    _ex("Sit-in dei genitori contro la chiusura della scuola a Cosenza", "sit-in", "contro la chiusura della scuola del quartiere",
        "in_corso", "oggi", "i genitori", "quotidiano_locale", "Cosenza", "municipio", "institution", [("Catanzaro", "seat")],
        True, (60, 90),
        "Da stamattina un centinaio di genitori e insegnanti è seduto davanti al municipio di Cosenza per protestare contro la "
        "chiusura della scuola elementare del quartiere. «I nostri figli non possono fare chilometri ogni giorno», dice una mamma "
        "con il megafono. La decisione è stata presa dall'ufficio scolastico regionale di Catanzaro, che ha parlato di classi "
        "troppo poco numerose. Il sit-in andrà avanti fino a sera e i genitori hanno chiesto di incontrare il sindaco. Domani è "
        "prevista un'assemblea pubblica nella palestra della scuola."),
    _ex("Studenti occupano la facoltà a Pisa: «No ai tagli»", "occupazione", "contro i tagli ai fondi per la didattica",
        "in_corso", "stanotte", "il collettivo studentesco", "agenzia", "Pisa", None, None, [], True, (60, 90),
        "Pisa. Una cinquantina di studenti ha occupato nella notte i locali di una facoltà umanistica per protestare contro i "
        "tagli ai fondi per la didattica. «Resteremo qui finché non avremo risposte», ha dichiarato un portavoce del collettivo "
        "studentesco. L'occupazione è pacifica e nell'aula magna sono previste assemblee e laboratori aperti a tutti. "
        "L'università ha fatto sapere di essere disponibile al dialogo, ma di non poter modificare il bilancio senza un "
        "intervento del ministero. Le lezioni proseguono regolarmente negli altri edifici."),
]

# ============================================================================
# DETECTORS / CHECKS (module-level so worker threads can use them)
# ============================================================================
_CITY_RX = _AUTO_RX = None


def init_detectors(ctx) -> None:
    global _CITY_RX, _AUTO_RX
    names = sorted({c for c in (set(ctx.cities) | set(gt.CITIES)) if c not in EXCLUDE_CITIES}, key=len, reverse=True)
    _CITY_RX = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n) for n in names) + r")(?!\w)")          # case-sensitive
    _AUTO_RX = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n) for n in AUTO_NEG) + r")(?!\w)")


def _present(name: str, text: str) -> int:
    m = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I)
    return m.start() if m else -1


def check_static(spec: dict, title: str, body: str) -> tuple[str | None, str]:
    """Stateless checks. Returns (reason, detail) -- reason None means OK."""
    full = f"{title}. {body}"
    nw, (lo, hi) = len(body.split()), spec["length"]
    if nw < 0.6 * lo:
        return "length", f"troppo corto ({nw} parole)"
    if nw > 1.6 * hi:
        return "length", f"troppo lungo ({nw} parole)"
    if any(c in body for c in "{}[]<>") or gt._EMOJI_RE.search(body):
        return "bad_chars", ""
    if gt._CJK_CYR_RE.search(body):
        return "wrong_script", ""
    if gt._META_RE.search(body[:80]) or _LABEL_LEAK_RE.search(body):
        return "meta_text", ""
    n_chk = gt.norm(body)
    for ok in gt._ENGLISH_OK:
        n_chk = n_chk.replace(ok, " ")
    if len(gt._ENGLISH_LEAK & set(n_chk.split())) >= 2:
        return "english", ""
    if _present(spec["gold_city"], body) < 0:
        return "missing_event_city", spec["gold_city"]
    if spec["venue"] and _present(spec["venue"], body) < 0:
        return "missing_venue", spec["venue"]
    miss = [d["name"] for d in spec["distractors"] if _present(d["name"], body) < 0]
    if miss:
        return "missing_distractor", ", ".join(miss)
    rest = full
    for name in [spec["gold_city"]] + [d["name"] for d in spec["distractors"]]:
        rest = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", rest, flags=re.I)
    m = _CITY_RX.search(rest)
    if m:
        return "unlabeled_place", m.group(0)
    return None, ""


def make_hint(reason: str, detail: str, spec: dict) -> str:
    lo, hi = spec["length"]
    msgs = {
        "missing_event_city": f"nel tentativo precedente mancava il nome della città dell'evento «{detail}». Scrivilo esattamente così.",
        "missing_venue": f"nel tentativo precedente mancava il luogo preciso «{detail}». Usa proprio queste parole.",
        "missing_distractor": f"nel tentativo precedente mancavano questi luoghi: {detail}. Scrivili con il nome esatto, ciascuno nel suo ruolo.",
        "unlabeled_place": f"nel tentativo precedente hai scritto «{detail}», che NON è nella lista. Non nominare nessun altro luogo.",
        "length": f"nel tentativo precedente il testo era {detail}. Scrivi circa {lo}-{hi} parole.",
        "english": "nel tentativo precedente c'erano parole inglesi. Scrivi solo in italiano.",
        "meta_text": "nel tentativo precedente c'erano commenti o etichette. Scrivi SOLO il testo dell'articolo.",
    }
    return "ATTENZIONE: " + msgs.get(reason, "il tentativo precedente non rispettava le regole. Rileggi le regole e riscrivi.")


class ArticleState:
    """Stateful (main thread only): dedup + counters + resume."""

    def __init__(self):
        self.leads: Counter = Counter()
        self.done_ids: set[str] = set()
        self.by_register, self.by_event = Counter(), Counter()
        self.total = 0

    @staticmethod
    def lead_key(body: str, gold: str) -> str:
        drop = set(gt.norm(gold).split())
        return " ".join([t for t in gt.norm(body).split() if t not in drop][:6])

    def dup(self, spec: dict, body: str) -> str | None:
        return "dup_lead" if self.leads[self.lead_key(body, spec["gold_city"])] >= MAX_PER_LEAD else None

    def add(self, rec: dict) -> None:
        self.leads[self.lead_key(rec["text"], rec["event_city"])] += 1
        self.done_ids.add(rec["title_id"])
        self.by_register[rec["register"]] += 1
        self.by_event[rec["event_type"]] += 1
        self.total += 1

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        bad = 0
        for line in path.open(encoding="utf-8"):
            try:
                self.add(json.loads(line))
            except Exception:
                bad += 1
        print(f"[resume] loaded {self.total} articles from {path.name}" + (f" ({bad} unreadable lines skipped)" if bad else ""))


# ============================================================================
# TITLES -> SPECS
# ============================================================================
def title_id(title: str) -> str:
    return hashlib.sha1(gt.norm(title).encode("utf-8")).hexdigest()[:12]


def load_title_pool(path: Path, ctx, seed: int) -> list[dict]:
    if not path.exists():
        sys.exit(f"[titles] {path} not found (use --titles)")
    pool, seen, skipped = [], set(), Counter()
    for line in path.open(encoding="utf-8"):
        try:
            t = json.loads(line)
        except Exception:
            continue
        key = gt.norm(t["title"])
        if key in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(key)
        place = t.get("place") or ""
        if "nazionale" in place.lower() or "italia" in place.lower():
            skipped["national"] += 1
            continue
        if place in EXCLUDE_CITIES or place not in ctx.cities:
            skipped["city_not_usable"] += 1
            continue
        rest = re.sub(r"(?<!\w)" + re.escape(place) + r"(?!\w)", " ", t["title"], flags=re.I)
        if _CITY_RX.search(rest):
            skipped["other_city_in_title"] += 1
            continue
        t["title_id"] = title_id(t["title"])
        pool.append(t)
    random.Random(seed).shuffle(pool)
    print(f"[titles] {len(pool)} usable titles from {path.name}" + (f"  (skipped: {dict(skipped)})" if skipped else ""))
    return pool


def _clash(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    return a in b or b in a


def make_spec(rng: random.Random, ctx, t: dict) -> dict:
    gold = t["place"]
    pool = [c for c in ctx.cities if c not in EXCLUDE_CITIES]
    venue, vkind = None, None
    if rng.random() < P_VENUE and not VENUE_WORDS_IN_TITLE.search(t["title"]):
        vkind = rng.choices(["piazza", "via", "institution"], weights=[0.3, 0.3, 0.4], k=1)[0]
        venue = (f"piazza {rng.choice(PIAZZE)}" if vkind == "piazza" else f"via {rng.choice(VIE)}" if vkind == "via"
                 else rng.choice(list(INSTITUTION_PHRASE)))
    k = rng.choices(list(DISTRACTOR_COUNT_WEIGHTS), weights=list(DISTRACTOR_COUNT_WEIGHTS.values()), k=1)[0]
    roles_left, distractors, used = list(ROLES), [], [gold]
    for _ in range(k):
        role = rng.choices(roles_left, weights=[ROLES[r][0] for r in roles_left], k=1)[0]
        roles_left.remove(role)
        cands = [c for c in (BIG_SEATS if role == "seat" and rng.random() < 0.8 else pool) if not any(_clash(c, u) for u in used)]
        if cands:
            name = rng.choice(cands)
            used.append(name)
            distractors.append(dict(name=name, role=role))
    gold_first = True if not distractors else rng.random() < P_GOLD_FIRST
    length = rng.choices(list(LENGTHS), weights=list(LENGTHS.values()), k=1)[0]
    return dict(title=t["title"], title_id=t["title_id"], event_type=t["event_type"], topic=t["topic"], status=t["status"],
                when=t.get("when"), actor=t.get("actor"), register=t["register"], gold_city=gold, venue=venue, venue_kind=vkind,
                distractors=distractors, gold_first=gold_first, length=length, title_has_gold=bool(t.get("city_in_title")),
                title_form=t.get("form"))


# ============================================================================
# PROMPT
# ============================================================================
SYSTEM_PROMPT = ("Sei un giornalista italiano. Scrivi articoli di cronaca realistici, in italiano corretto e naturale. "
                 "Rispetta alla lettera le istruzioni sui nomi dei luoghi: sono la parte più importante.")


def _venue_phrase(spec: dict) -> str:
    v = spec["venue"]
    if not v:
        return ""
    return INSTITUTION_PHRASE.get(v, f"in {v}") if spec["venue_kind"] == "institution" else f"in {v}"


def build_plan(spec: dict) -> list[str]:
    ev_noun, gender, _ = EVENT_IT[spec["event_type"]]
    tense = {"annuncio": "si terrà", "in_corso": "è in corso",
             "resoconto": "si è svolto" if gender == "m" else "si è svolta"}[spec["status"]]
    g = spec["gold_city"]
    where = f"{'ad' if g[:1] in 'Aa' else 'a'} {g}" + (f", {_venue_phrase(spec)}" if spec["venue"] else "")
    when = f", {spec['when']}" if spec["when"] else ""
    dis = list(spec["distractors"])
    lines = []
    if spec["gold_first"] or not dis:
        lines.append(f"Apri con una frase che dice dove e quando {ev_noun} {tense}: {where}{when}.")
    else:
        first = dis.pop(0)
        lines.append(f"Apri nominando {first['name']} ({role_text(first['role'], spec['status'])[0]}). "
                     f"Nella seconda frase di' che {ev_noun} {tense} {where}{when}.")
    topic = f"Spiega il motivo: {spec['topic']}."
    if spec["actor"]:
        topic += f" Cita chi protesta o organizza: {spec['actor']}."
    lines.append(topic + " Aggiungi una dichiarazione tra virgolette di un portavoce senza nome.")
    link = None
    for d in dis:
        if d["role"] == "related_link":
            link = d
            continue
        _, instr, ex = role_text(d["role"], spec["status"])
        lines.append(f"{instr.format(X=d['name'])} Esempio: «{ex.format(X=d['name'])}» "
                     f"(riscrivila con parole tue, ma tieni il nome «{d['name']}»).")
    lines.append(STATUS_CLOSE[spec["status"]])
    if link:
        lines.append(ROLES["related_link"][2].format(X=link["name"]))
    return [f"{i}. {l}" for i, l in enumerate(lines, 1)]


def render_item(spec: dict) -> str:
    _, _, desc = EVENT_IT[spec["event_type"]]
    L = [f"TITOLO: {spec['title']}", f"TIPO: {spec['event_type']} ({desc})", f"TEMA: {spec['topic']}",
         f"QUANDO: {STATUS_IT[spec['status']]}" + (f" — {spec['when']}" if spec["when"] else "")]
    if spec["actor"]:
        L.append(f"ORGANIZZATORI: {spec['actor']}")
    L += [f"STILE: {REGISTER_IT[spec['register']]}", f"CITTÀ DELL'EVENTO: {spec['gold_city']}"]
    if spec["venue"]:
        L.append(f"LUOGO PRECISO: {spec['venue']}")
    L.append("ALTRI LUOGHI (NON sono il luogo dell'evento): " +
             ("; ".join(f"{d['name']} = {role_text(d['role'], spec['status'])[0]}" for d in spec["distractors"]) or "nessuno"))
    lo, hi = spec["length"]
    L.append(f"LUNGHEZZA: circa {lo}-{hi} parole")
    L.append("SCALETTA:")
    L += build_plan(spec)
    return "\n".join(L)


def pick_examples(rng: random.Random, spec: dict, k: int = 2) -> list[dict]:
    names = {spec["gold_city"]} | {d["name"] for d in spec["distractors"]}
    roles = {d["role"] for d in spec["distractors"]}
    scored = []
    for e in EXAMPLES:
        if ({e["gold_city"]} | {d["name"] for d in e["distractors"]}) & names:
            continue                                                  # never show an example that shares a place name
        score = (3 * (e["register"] == spec["register"]) + 2 * len({d["role"] for d in e["distractors"]} & roles)
                 + (e["status"] == spec["status"]) + (e["event_type"] == spec["event_type"]) + rng.random())
        scored.append((score, e))
    scored.sort(key=lambda x: -x[0])
    return [e for _, e in scored[:k]]


RULES = """REGOLE (importanti):
1. Scrivi solo in italiano e solo il testo dell'articolo: niente titolo, niente elenchi, niente markdown, niente commenti.
2. L'evento si svolge nella CITTÀ DELL'EVENTO: scrivi il suo nome esattamente come indicato, almeno una volta.
3. Se c'è un LUOGO PRECISO, l'evento si svolge lì: usa quelle stesse parole.
4. I luoghi in ALTRI LUOGHI vanno scritti con il nome esatto, nel ruolo indicato. Non sono mai il luogo dell'evento: non scrivere né suggerire che l'evento si svolge lì.
5. Non scrivere nessun altro nome di città, paese, provincia o regione. Vanno bene i paesi esteri legati al tema (Palestina, Ucraina...). Niente «la Capitale», niente aggettivi come «milanese» al posto del nome.
6. Segui la SCALETTA nell'ordine, trasformando ogni punto in frasi naturali. Le frasi tra «» sono solo esempi: riscrivile con parole tue, tenendo i nomi dei luoghi.
7. Non nominare politici veri o persone private. Numeri, comitati e dichiarazioni di portavoce senza nome si possono inventare.
8. Non copiare frasi o nomi dagli esempi."""


def build_prompt(spec: dict, examples: list[dict], hint: str | None = None) -> str:
    L = ["Scrivi il TESTO di un articolo di cronaca (solo il corpo, senza titolo) per il titolo indicato.",
         f"Data di oggi: {gt.format_it_date(gt.TODAY)} {gt.TODAY.year}.", "", RULES, ""]
    for n, e in enumerate(examples, 1):
        L += [f"=== ESEMPIO {n} ===", render_item(e), "ARTICOLO:", e["text"], ""]
    L += ["=== ORA TOCCA A TE ===", render_item(spec), "",
          f"Scrivi solo il testo dell'articolo (circa {spec['length'][0]}-{spec['length'][1]} parole)."]
    if hint:
        L += ["", hint]
    L += ["", "ARTICOLO:"]
    return "\n".join(L)


def clean_body(text: str, title: str) -> str:
    t = _THINK_RE.sub("", text or "")
    t = _BODY_JUNK_RE.sub("", t).replace("\r", "")
    out = []
    for l in (x.rstrip() for x in t.split("\n")):
        s = l.strip()
        if not out and (not s or re.match(r"^(articolo|testo|titolo)\s*:", s, re.I) or gt.norm(s) == gt.norm(title)):
            continue                                                  # drop echoed headings at the top
        out.append(l)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# ============================================================================
# BACKENDS
# ============================================================================
class TextBackend(gt.OllamaBackend):
    """Plain-text generation (no JSON schema): better prose from small models."""

    def generate(self, system, user, schema=None, specs=None):
        payload = dict(model=self.model, stream=False, keep_alive="30m", options=self.options,
                       messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if self._send_think:
            payload["think"] = self.think
        r = gt.requests.post(self.url, json=payload, timeout=self.timeout)
        if r.status_code == 400 and "think" in r.text.lower() and self._send_think:
            self._send_think = False
            payload.pop("think")
            r = gt.requests.post(self.url, json=payload, timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        j = r.json()
        return j["message"]["content"], {k: j.get(k, 0) for k in ("eval_count", "eval_duration", "prompt_eval_count")}


class FakeBackend:
    """--dry-run: no LLM. The first attempt sometimes 'forgets' a distractor so the retry path is exercised."""

    def __init__(self, model="fake"):
        self.model, self.rng = model, random.Random()

    def generate(self, system, user, schema=None, specs=None):
        time.sleep(0.01)
        if isinstance(specs, dict) and specs.get("verify"):
            ans = specs["gold"] if self.rng.random() < 0.9 else self.rng.choice(specs["options"])
            return json.dumps({"answer": ans}), {"eval_count": 5, "eval_duration": 10 ** 8}
        s, attempt = specs["spec"], specs["attempt"]
        filler = "i lavoratori hanno sfilato con bandiere e striscioni chiedendo risposte concrete al governo e alle imprese del settore".split()
        tag = "".join(self.rng.choices("abcdefghilmnoprstuvz", k=6))
        first = s["gold_city"] if s["gold_first"] or not s["distractors"] else s["distractors"][0]["name"]
        parts = [first, tag, f"a {s['gold_city']}"]
        if s["venue"]:
            parts.append(_venue_phrase(s))
        for i, d in enumerate(s["distractors"]):
            if attempt == 1 and i == 0 and self.rng.random() < 0.4:
                continue                                                             # simulate a forgotten distractor
            parts.append(f"da {d['name']}")
        parts += self.rng.choices(filler, k=int(s["length"][0] * 0.9))
        return " ".join(parts) + ".", {"eval_count": 200, "eval_duration": 4 * 10 ** 9}


# ============================================================================
# RUNNER
# ============================================================================
def build_record(spec: dict, body: str, attempts: int, model: str, order: int) -> dict:
    pos = {spec["gold_city"]: _present(spec["gold_city"], body)}
    if spec["venue"] and spec["venue_kind"] in ("piazza", "via"):
        pos[spec["gold_city"]] = min(p for p in (pos[spec["gold_city"]], _present(spec["venue"], body)) if p >= 0)
    for d in spec["distractors"]:
        pos[d["name"]] = _present(d["name"], body)
    first = min((p, n) for n, p in pos.items() if p >= 0)[1]
    auto = sorted({m.group(0) for m in _AUTO_RX.finditer(f"{spec['title']}. {body}")})
    return dict(id=f"a{spec['title_id']}", title_id=spec["title_id"], title=spec["title"], text=body, event_city=spec["gold_city"],
                event_venue=spec["venue"], venue_kind=spec["venue_kind"], distractors=spec["distractors"],
                auto_negatives=[dict(name=n, role="topic_or_region") for n in auto], event_type=spec["event_type"],
                topic=spec["topic"], actor=spec["actor"], status=spec["status"], when=spec["when"], register=spec["register"],
                gold_first=spec["gold_first"], first_place_in_text=first, first_is_gold=(first == spec["gold_city"]),
                title_has_gold=spec["title_has_gold"], n_words=len(body.split()), attempts=attempts, model=model, order=order,
                ts=dt.datetime.now().isoformat(timespec="seconds"))


class Runner:
    def __init__(self, backend, ctx, state: ArticleState, out_path: Path, cfg):
        self.b, self.ctx, self.st, self.out_path, self.cfg = backend, ctx, state, out_path, cfg
        self.reject_counts, self.attempt_fails = Counter(), Counter()
        self.rejects_sample: list[tuple[str, str]] = []
        self.n_done = self.first_pass = self.attempts_total = 0
        self.eval_tokens = self.eval_ns = 0
        self.wall = 0.0
        self.fail_streak = self.zero_streak = 0
        self.interrupted, self.abort_reason, self.last_rec = False, None, None
        self.recent: deque = deque(maxlen=21)
        self.log_path = out_path.with_name(out_path.stem + "_calls.log.jsonl")

    def prepare(self, t: dict, order: int) -> dict:
        rng = random.Random(f"{self.cfg.seed}-A-{t['title_id']}")
        spec = make_spec(rng, self.ctx, t)
        return dict(spec=spec, order=order, examples=pick_examples(rng, spec, 2), t_sub=time.time())

    def call(self, job: dict) -> dict:
        spec, t0, hint, fails = job["spec"], time.time(), None, []
        ec = ed = 0
        body, reason, detail, attempt = "", "no_output", "", 0
        for attempt in range(1, self.cfg.retries + 2):
            text, meta = self.b.generate(SYSTEM_PROMPT, build_prompt(spec, job["examples"], hint), None,
                                         specs=dict(spec=spec, attempt=attempt))
            ec += meta.get("eval_count", 0)
            ed += meta.get("eval_duration", 0)
            body = clean_body(text, spec["title"])
            reason, detail = check_static(spec, spec["title"], body)
            if reason is None:
                break
            fails.append(reason)
            hint = make_hint(reason, detail, spec)
        return dict(body=body, reason=reason, attempts=attempt, fails=fails, eval_count=ec, eval_ns=ed, secs=time.time() - t0)

    def handle(self, job: dict, res: dict, fh) -> int:
        spec = job["spec"]
        self.n_done += 1
        self.wall += res["secs"]
        self.eval_tokens += res["eval_count"]
        self.eval_ns += res["eval_ns"]
        self.attempts_total += res["attempts"]
        self.attempt_fails.update(res["fails"])
        reason = res["reason"] or self.st.dup(spec, res["body"])
        ok = 0
        if reason:
            self.reject_counts[reason] += 1
            if len(self.rejects_sample) < 200:
                self.rejects_sample.append((reason, f"[{spec['gold_city']}] {spec['title']}"))
        else:
            if res["attempts"] == 1:
                self.first_pass += 1
            rec = build_record(spec, res["body"], res["attempts"], getattr(self.b, "model", "?"), job["order"])
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.st.add(rec)
            ok = 1
            self.last_rec = rec
        fh.flush()
        os.fsync(fh.fileno())
        with self.log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(dict(title_id=spec["title_id"], ok=bool(ok), reason=reason, attempts=res["attempts"],
                                     secs=round(res["secs"], 2), eval_count=res["eval_count"])) + "\n")
        return ok

    def run(self, queue: list[dict], target: int) -> None:
        workers = max(1, self.cfg.workers)
        idx, inflight = 0, {}
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        ex = cf.ThreadPoolExecutor(workers)
        try:
            with self.out_path.open("a", encoding="utf-8") as fh:
                try:
                    while True:
                        halted = self.fail_streak >= MAX_CONSECUTIVE_FAILURES or self.zero_streak >= MAX_ZERO_YIELD
                        while (not halted and idx < len(queue) and len(inflight) < workers
                               and self.st.total + len(inflight) < target):
                            job = self.prepare(queue[idx], idx)
                            idx += 1
                            inflight[ex.submit(self.call, job)] = job
                        if not inflight:
                            break
                        done, _ = cf.wait(inflight, timeout=HEARTBEAT_SECS, return_when=cf.FIRST_COMPLETED)
                        if not done:
                            job = min(inflight.values(), key=lambda j: j["t_sub"])
                            w = time.time() - job["t_sub"]
                            note = ("  (first call also loads the model - normal)" if self.n_done == 0 else
                                    "  (slow - check `ollama ps` / GPU)" if w > 300 else "")
                            print(f"  ... article {job['order']} waiting for Ollama: {w:.0f}s{note}", flush=True)
                            continue
                        for fut in done:
                            job = inflight.pop(fut)
                            try:
                                res = fut.result()
                            except Exception as e:
                                self.fail_streak += 1
                                wait = min(30, 2 ** self.fail_streak)
                                print(f"[error] article {job['order']}: {str(e)[:200]}\n        failure {self.fail_streak}/"
                                      f"{MAX_CONSECUTIVE_FAILURES}, retrying in {wait}s", file=sys.stderr, flush=True)
                                time.sleep(wait)
                                continue
                            self.fail_streak = 0
                            ok = self.handle(job, res, fh)
                            self.zero_streak = 0 if ok else self.zero_streak + 1
                            self._progress(job, res, ok, target)
                except KeyboardInterrupt:
                    self.interrupted = True
        finally:
            ex.shutdown(wait=not self.interrupted, cancel_futures=True)
        if self.interrupted:
            print("\n[stop] Ctrl+C -- everything already written is safe. Re-run the same command to resume.", flush=True)
            os._exit(130)
        if self.fail_streak >= MAX_CONSECUTIVE_FAILURES:
            self.abort_reason = "too many consecutive request failures -- is Ollama running and the model pulled?"
        elif self.zero_streak >= MAX_ZERO_YIELD:
            self.abort_reason = (f"{MAX_ZERO_YIELD} articles in a row rejected. Final rejects: {dict(self.reject_counts.most_common(4))}; "
                                 f"per-attempt failures: {dict(self.attempt_fails.most_common(4))}. Read the bench samples.")
        elif idx >= len(queue) and self.st.total < target:
            print(f"[info] title pool exhausted at {self.st.total} articles (target {target}). Generate more titles to continue.")
        if self.abort_reason:
            print(f"[abort] {self.abort_reason}", file=sys.stderr, flush=True)

    def _progress(self, job, res, ok, target) -> None:
        self.recent.append((time.time(), self.st.total))
        if self.n_done % max(1, self.cfg.print_every) and self.st.total < target:
            return
        t0, c0 = self.recent[0]
        per_min = (self.st.total - c0) / (time.time() - t0) * 60 if len(self.recent) >= 3 and time.time() > t0 else 0.0
        tok = res["eval_count"] / (res["eval_ns"] / 1e9) if res["eval_ns"] else 0
        top = ", ".join(f"{k}:{v}" for k, v in self.attempt_fails.most_common(3)) or "none"
        head = (f"[{time.strftime('%H:%M:%S')}] #{job['order']:>5} | {'ok' if ok else 'REJECT':6s} (attempt {res['attempts']}) | "
                f"{res['secs']:5.1f}s | {tok:4.0f} tok/s")
        if target < 10 ** 9:
            eta = f"{(target - self.st.total) / per_min / 60:6.1f} h" if per_min > 0 else "warming up"
            head += f" | total {self.st.total:,}/{target:,} ({100 * self.st.total / target:.1f}%) | {per_min:4.1f}/min | ETA {eta}"
        print(head + f" | first-pass {100 * self.first_pass / max(1, self.n_done):.0f}% | failed attempts: {top}", flush=True)
        if self.n_done <= 3 and ok:
            r = self.last_rec
            print(f"      -> [{r['register']} | {r['event_type']} | gold={r['event_city']}"
                  f"{' @ ' + r['event_venue'] if r['event_venue'] else ''} | "
                  f"distractors={[d['name'] + ':' + d['role'] for d in r['distractors']]}]\n"
                  f"         {r['title']}\n         {r['text'][:300].replace(chr(10), ' ')}...", flush=True)


# ============================================================================
# VERIFY / STATS / BENCH
# ============================================================================
def run_verify(args) -> None:
    path, vpath = args.output_dir / OUT_NAME, args.output_dir / VERIFY_NAME
    if not path.exists():
        sys.exit(f"[verify] {path} not found")
    gt.acquire_lock(vpath)
    gt.repair_jsonl(vpath)
    done = set()
    if vpath.exists():
        for line in vpath.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    recs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    todo = [r for r in recs if r["id"] not in done]
    print(f"[verify] {len(recs)} articles | already verified {len(done)} | to do {len(todo)} | model {args.verify_model}")
    if not args.dry_run and not gt.preflight(args.host, args.verify_model)[0]:
        sys.exit(1)
    backend = FakeBackend(args.verify_model) if args.dry_run else gt.OllamaBackend(
        args.host, args.verify_model, dict(temperature=0.0, num_ctx=NUM_CTX, num_predict=60), think=args.think)

    def one(r):
        opts = [r["event_city"]] + [d["name"] for d in r["distractors"]]
        if len(opts) == 1:
            return dict(id=r["id"], answer=opts[0], agree=None, n_options=1, model=args.verify_model)
        random.Random(r["id"]).shuffle(opts)
        prompt = (f"Articolo:\nTitolo: {r['title']}\n{r['text']}\n\nDomanda: in quale luogo si svolge l'evento di protesta "
                  f"descritto in questo articolo? Scegli UNA sola opzione tra: {', '.join(opts)}.\n"
                  'Rispondi in JSON: {"answer": "<opzione>"}')
        schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": opts}}, "required": ["answer"]}
        text, _ = backend.generate("Rispondi solo con JSON valido.", prompt, schema,
                                   specs=dict(verify=True, gold=r["event_city"], options=opts))
        try:
            ans = json.loads(text)["answer"]
        except Exception:
            ans = None
        return dict(id=r["id"], answer=ans, agree=(ans == r["event_city"]), n_options=len(opts), model=args.verify_model)

    t0, n_done = time.time(), 0
    with vpath.open("a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(max(1, args.workers)) as ex:
        try:
            for res in ex.map(one, todo):
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                n_done += 1
                if n_done % 25 == 0 or n_done == len(todo):
                    el = time.time() - t0
                    print(f"[{time.strftime('%H:%M:%S')}] verified {n_done}/{len(todo)} | {n_done / el:.1f}/s | "
                          f"ETA {(len(todo) - n_done) / max(n_done / el, 1e-9) / 60:.1f} min", flush=True)
                    os.fsync(fh.fileno())
        except KeyboardInterrupt:
            print("\n[stop] Ctrl+C -- verification so far is saved; re-run to continue.")
            os._exit(130)
    print_verify_summary(recs, vpath)


def print_verify_summary(recs: list[dict], vpath: Path) -> None:
    V = {}
    for line in vpath.open(encoding="utf-8"):
        try:
            v = json.loads(line)
            V[v["id"]] = v
        except Exception:
            pass
    judged = [(r, V[r["id"]]) for r in recs if r["id"] in V and V[r["id"]]["agree"] is not None]
    if not judged:
        print("[verify] nothing judged yet")
        return
    ok = sum(v["agree"] for _, v in judged)
    print(f"\n[verify] agreement with the gold event city: {ok}/{len(judged)} = {100 * ok / len(judged):.1f}%  "
          f"(articles with >=1 distractor; disagreements are probably role-swapped texts -> drop them)")
    bad = Counter()
    for r, v in judged:
        if not v["agree"]:
            for d in r["distractors"]:
                if d["name"] == v["answer"]:
                    bad[d["role"]] += 1
    print("  verifier picked a distractor with role:", dict(bad.most_common()))
    for key in ("register", "gold_first"):
        c = Counter((r[key], v["agree"]) for r, v in judged)
        print(f"  agreement by {key}:", {k: f"{100 * c[(k, True)] / max(1, c[(k, True)] + c[(k, False)]):.0f}%"
                                         for k in sorted({k for k, _ in c}, key=str)})


def stats_block(recs: list[dict]) -> dict:
    n = max(1, len(recs))
    pct = lambda k: f"{100 * k / n:.0f}%"
    w = [r["n_words"] for r in recs] or [0]
    return dict(n=len(recs), avg_words=f"{sum(w) / len(w):.0f}", first_is_gold=pct(sum(r["first_is_gold"] for r in recs)),
                first_matches_spec=pct(sum(r["first_is_gold"] == r["gold_first"] for r in recs)),
                with_venue=pct(sum(bool(r["event_venue"]) for r in recs)),
                with_distractor=pct(sum(bool(r["distractors"]) for r in recs)),
                avg_attempts=f"{sum(r.get('attempts', 1) for r in recs) / n:.2f}")


def run_stats(args) -> None:
    path = args.output_dir / OUT_NAME
    if not path.exists():
        sys.exit(f"[stats] {path} not found")
    recs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    print(f"\nFILE {path.name}: {len(recs)} articles | models {dict(Counter(r['model'] for r in recs))}")
    print("  ", stats_block(recs))
    print("   distractor roles:", dict(Counter(d['role'] for r in recs for d in r['distractors']).most_common()))
    print("   by register:", dict(Counter(r['register'] for r in recs)))
    vp = args.output_dir / VERIFY_NAME
    if vp.exists():
        print_verify_summary(recs, vp)
    for r in random.Random().sample(recs, min(3, len(recs))):
        print(f"\n  [{r['register']}/{r['event_type']}] gold={r['event_city']} venue={r['event_venue']} "
              f"distractors={[(d['name'], d['role']) for d in r['distractors']]}\n  {r['title']}\n  {r['text'][:420]}")


def run_bench(args, ctx, pool) -> None:
    bdir = args.output_dir / "bench"
    bdir.mkdir(parents=True, exist_ok=True)
    rows, md = [], []
    for model in args.bench_models:
        if not args.dry_run and not gt.preflight(args.host, model)[0]:
            print(f"[bench] skipping {model}")
            continue
        safe = re.sub(r"[^\w.-]", "_", model)
        out = bdir / f"bench_{safe}.jsonl"
        for p in (out, bdir / f"bench_{safe}_calls.log.jsonl"):
            p.unlink(missing_ok=True)
        backend = FakeBackend(model) if args.dry_run else TextBackend(
            args.host, model, dict(SAMPLING, num_ctx=NUM_CTX, num_predict=NUM_PREDICT), think=args.think)
        r = Runner(backend, ctx, ArticleState(), out, args)
        print(f"\n=== BENCH {model}: {args.bench_calls} articles (retries={args.retries}) ===")
        t0 = time.time()
        r.run(pool[:args.bench_calls], 10 ** 9)
        secs = time.time() - t0
        recs = [json.loads(l) for l in out.open(encoding="utf-8")] if out.exists() else []
        sb = stats_block(recs) if recs else {}
        tok_s = r.eval_tokens / (r.eval_ns / 1e9) if r.eval_ns else 0
        total_target = min(args.target, len(pool))
        rows.append(dict(model=model, articles=r.n_done, accepted=len(recs), accept=f"{len(recs) / max(1, r.n_done):.0%}",
                         first_pass=f"{r.first_pass / max(1, r.n_done):.0%}",
                         attempts_per_article=f"{r.attempts_total / max(1, r.n_done):.2f}",
                         sec_per_article=f"{r.wall / max(1, r.n_done):.1f}", tok_s=f"{tok_s:.0f}",
                         hours_for_target=f"{secs / max(1, len(recs)) * total_target / 3600:.1f}",
                         avg_words=sb.get("avg_words", "-"), first_matches_spec=sb.get("first_matches_spec", "-"),
                         final_rejects=dict(r.reject_counts.most_common(5)), failed_attempts=dict(r.attempt_fails.most_common(5))))
        samples = random.Random(7).sample(recs, min(6, len(recs)))
        md.append(f"\n## {model}\n\n" + "\n\n".join(
            f"**[{x['register']} | {x['event_type']} | {x['status']}]** gold = `{x['event_city']}`"
            f"{' @ ' + x['event_venue'] if x['event_venue'] else ''} | distractors = {[(d['name'], d['role']) for d in x['distractors']]}"
            f" | first place in text = `{x['first_place_in_text']}` | attempts = {x['attempts']}\n\n*{x['title']}*\n\n{x['text']}"
            for x in samples) + "\n\nRejected after all retries:\n" + "\n".join(f"- {rs}: {t}" for rs, t in r.rejects_sample[:12]))
    if not rows:
        sys.exit("[bench] no models benchmarked")
    hdr = list(rows[0])
    table = ("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n"
             + "\n".join("| " + " | ".join(str(x[h]) for h in hdr) + " |" for x in rows))
    (bdir / "bench_report.md").write_text("# Article bench\n\n" + table + "\n" + "".join(md), encoding="utf-8")
    print("\n" + table + f"\n\nREAD the samples (are the roles respected? does it sound like Italian news?): {bdir / 'bench_report.md'}")


# ============================================================================
# MAIN
# ============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--verify-model", default=VERIFY_MODEL)
    p.add_argument("--host", default=gt.OLLAMA_HOST)
    p.add_argument("--titles", type=Path, default=TITLES_PATH, help="synthetic_titles.jsonl")
    p.add_argument("--target", type=int, default=TARGET)
    p.add_argument("--retries", type=int, default=RETRIES)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=gt.BASE_SEED)
    p.add_argument("--input-dir", type=Path, default=gt.INPUT_DIR)
    p.add_argument("--output-dir", type=Path, default=OUT_DIR)
    p.add_argument("--temperature", type=float, default=SAMPLING["temperature"])
    p.add_argument("--think", action="store_true")
    p.add_argument("--no-lock", action="store_true")
    p.add_argument("--print-every", type=int, default=5)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--bench-models", nargs="+", default=["qwen3.5:2b", "qwen3.5:4b"])
    p.add_argument("--bench-calls", type=int, default=20)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--stats", action="store_true")
    return p.parse_args()


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace", line_buffering=True)
    except Exception:
        pass
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    SAMPLING["temperature"] = args.temperature
    if args.stats:
        run_stats(args)
        return
    if args.verify:
        run_verify(args)
        return
    ctx = gt.SeedContext(gt.load_seeds(args.input_dir))
    init_detectors(ctx)
    pool = load_title_pool(args.titles, ctx, args.seed)
    if args.bench:
        run_bench(args, ctx, pool)
        return
    out_path = args.output_dir / OUT_NAME
    if not args.no_lock:
        gt.acquire_lock(out_path)
    gt.repair_jsonl(out_path)
    st = ArticleState()
    st.load(out_path)
    queue = [t for t in pool if t["title_id"] not in st.done_ids]
    target = min(args.target, st.total + len(queue))
    if st.total >= target:
        print(f"[done] already have {st.total} articles (target {args.target}, titles available {len(pool)})")
        return
    if not args.dry_run and not gt.preflight(args.host, args.model)[0]:
        sys.exit(1)
    backend = FakeBackend(args.model) if args.dry_run else TextBackend(
        args.host, args.model, dict(SAMPLING, num_ctx=NUM_CTX, num_predict=NUM_PREDICT), think=args.think)
    print(f"[run] writer={args.model} target={target} have={st.total} titles_left={len(queue)} "
          f"retries={args.retries} workers={args.workers}")
    runner = Runner(backend, ctx, st, out_path, args)
    runner.run(queue, target)
    print(f"\n[summary] total={st.total} | first-pass accept {100 * runner.first_pass / max(1, runner.n_done):.0f}% | "
          f"avg attempts {runner.attempts_total / max(1, runner.n_done):.2f}")
    print("  final rejects   :", dict(runner.reject_counts))
    print("  failed attempts :", dict(runner.attempt_fails))
    print(f"  file            : {out_path}\n  next: python generate_synthetic_articles.py --verify --verify-model {VERIFY_MODEL}")


if __name__ == "__main__":
    main()
