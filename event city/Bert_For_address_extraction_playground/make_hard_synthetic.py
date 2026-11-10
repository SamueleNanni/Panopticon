"""Phase 1: a template-built synthetic set aimed at the cases real articles get wrong.

    python make_hard_synthetic.py [n]     # writes labeled_locations/synthetic_hard.jsonl (default 3,000 articles)

Why: the LLM-written synthetic articles rarely contain places that look like a meeting point but are not one.
Each article here has 0-1 meeting places (label 2), sometimes a march destination (label 1), and 1-4 places
named for other reasons (label 0): the Questura or Prefettura acting, Palazzo Chigi / Viminale standing for the
government, the square of last year's protest, the union's office, a protest in another town, the next
protest, a hospital or factory that is only the topic, traffic diversions. The same buildings also appear as the
real meeting place ("presidio davanti alla Questura"), so no word alone decides the label.
Labels come from the template, never guessed. Sentences are hand-written Italian templates with slots; the order of
sentences is shuffled. Fixed seed. Use for extra training only: every score is measured on real articles.
"""
import json
import random
import sys

from alab import LABELS

SEED = 0
CITIES = ["Milano", "Roma", "Torino", "Napoli", "Bologna", "Firenze", "Genova", "Palermo", "Bari", "Catania", "Venezia",
          "Verona", "Padova", "Trieste", "Brescia", "Parma", "Modena", "Reggio Emilia", "Perugia", "Ancona", "Pescara",
          "Cagliari", "Sassari", "Livorno", "Pisa", "Lecce", "Taranto", "Salerno", "Bergamo", "Trento", "Bolzano",
          "Udine", "Rimini", "Ravenna", "Ferrara", "Messina", "Cosenza", "Potenza", "Campobasso", "Aosta"]
SQUARE_NAMES = ["Garibaldi", "del Duomo", "del Popolo", "Castello", "della Repubblica", "Dante", "Cavour", "Vittorio Veneto",
                "San Marco", "Matteotti", "Mazzini", "XX Settembre", "della Libertà", "dell'Indipendenza", "Municipio",
                "Verdi", "Unità d'Italia", "dei Martiri", "Cairoli", "Gramsci", "Santa Croce", "San Domenico", "Vittorio Emanuele",
                "della Loggia", "Bra", "Plebiscito", "Maggiore", "Fontana", "Grande", "delle Erbe", "Carducci", "Galilei"]
STREET_NAMES = ["Roma", "Garibaldi", "Mazzini", "Cavour", "dei Mille", "Nazionale", "XX Settembre", "Dante", "Manzoni",
                "Verdi", "della Repubblica", "Matteotti", "Gramsci", "Indipendenza", "Libertà", "Marconi", "Torino",
                "Milano", "Pascoli", "Carducci", "San Francesco", "Vittorio Emanuele II", "Umberto I", "Diaz", "Battisti"]
STREET_TYPES = ["via", "viale", "corso", "largo"]
SQUARE_TYPES = ["piazza", "piazzale", "largo"]
BUILDINGS = ["la Prefettura", "la Questura", "il Municipio", "la sede della Regione", "il Tribunale", "la stazione centrale",
             "l'ospedale civile", "la sede Rai", "il consolato degli Stati Uniti", "il rettorato", "la sede dell'Inps",
             "i cancelli dello stabilimento", "il porto", "la sede di Confindustria", "il Consiglio regionale"]
HOURS = ["9", "9.30", "10", "10.30", "11", "15", "16", "17", "17.30", "18", "18.30", "20.30"]
DAYS = ["sabato", "domenica", "venerdì", "lunedì", "domani", "giovedì"]
ACTORS = ["i sindacati di base", "la Cgil", "gli studenti", "i comitati di quartiere", "i lavoratori della logistica",
          "il coordinamento per la Palestina", "i medici di base", "gli insegnanti precari", "i rider", "le associazioni ambientaliste",
          "i tassisti", "gli agricoltori", "i movimenti per la casa", "le femministe di Non Una di Meno"]
CAUSES = ["contro il carovita", "per il rinnovo del contratto", "contro la guerra", "per il diritto alla casa",
          "contro i tagli alla scuola", "contro la chiusura del reparto", "per la Palestina", "contro il riarmo",
          "per salari dignitosi", "contro la privatizzazione dei trasporti", "per il clima"]
EVENTS = ["corteo", "presidio", "sit-in", "flash mob"]          # masculine: templates say "il {e}"


def davanti(b, word="davanti"):
    """'la Prefettura' -> 'davanti alla Prefettura', "l'ospedale" -> "davanti all'ospedale"."""
    if b.startswith("l'"):
        return f"{word} all'{b[2:]}"
    art, rest = b.split(" ", 1)
    return f"{word} " + {"la": "alla", "il": "al", "i": "ai"}[art] + " " + rest


def sotto(b):
    return davanti(b, "sotto")


def square(r):
    return f"{r.choice(SQUARE_TYPES)} {r.choice(SQUARE_NAMES)}"


def street(r):
    return f"{r.choice(STREET_TYPES)} {r.choice(STREET_NAMES)}"


# templates: text with {P} = the labelled place (marked), other slots filled freely
MEET_SQUARE = ["Il concentramento è fissato alle {h} in {P}.", "Appuntamento alle {h} in {P}.",
               "I manifestanti si ritroveranno {d} alle {h} in {P}.", "Il {e} partirà alle {h} da {P}.",
               "La partenza è prevista da {P} alle {h}.", "Il ritrovo è in {P}, a partire dalle {h}.",
               "Centinaia di persone si sono radunate in {P}.", "Il {e} si è svolto in {P} con una grande partecipazione.",
               "Dalle {h} {a} saranno in {P} con striscioni e bandiere.", "In {P} è stato allestito un palco per gli interventi."]
MEET_STREET = ["Il {e} si terrà in {P}, all'altezza del civico 12.", "Il presidio è in {P}, davanti all'ingresso degli uffici.",
               "I lavoratori si sono riuniti in {P} dalle {h}.", "Appuntamento in {P} alle {h} per il volantinaggio."]
MEET_BUILDING = ["Il {e} si terrà {dav} alle {h}.", "Dalle {h} presidio {sot}.", "Sit-in {dav} per tutta la mattina.",
                 "I manifestanti si sono dati appuntamento {dav}.", "La protesta si è spostata {dav}, dove una delegazione è stata ricevuta."]
END = ["Il corteo arriverà in {P}, dove sono previsti gli interventi conclusivi.", "Il percorso terminerà in {P}.",
       "Dopo aver attraversato il centro, il {e} si è concluso in {P}."]
NEG_INSTITUTION = ["{Bcap} ha vietato il passaggio del corteo nel centro storico.", "Secondo {b} i partecipanti erano circa {n}.",
                   "{Bcap} ha convocato un tavolo con i sindacati per la prossima settimana.",
                   "Alla vigilia {b} aveva espresso preoccupazione per l'ordine pubblico.",
                   "{Bcap} ha fatto sapere di essere disponibile al confronto."]
NEG_GOVERNMENT = ["Da {P} non è arrivata nessuna risposta.", "{P} ha liquidato la protesta come strumentale.",
                  "Fonti di {P} parlano di numeri gonfiati."]
GOVERNMENT = ["Palazzo Chigi", "il Viminale", "Montecitorio", "Palazzo Madama", "la Farnesina"]
NEG_PAST = ["Lo scorso anno la mobilitazione si era tenuta in {P}.", "Già a marzo {a} avevano manifestato in {P}.",
            "Nel 2024 un analogo {e} in {P} era finito con alcuni momenti di tensione."]
NEG_OFFICE = ["La conferenza stampa di presentazione si è tenuta nella sede del sindacato in {P}.",
              "Per informazioni ci si può rivolgere alla sede dell'associazione, in {P}.",
              "Il comitato si riunisce ogni martedì nei locali di {P}."]
NEG_OTHER_TOWN = ["In contemporanea si manifesterà anche a {c}, in {P}.", "A {c} il presidio sarà invece in {P}.",
                  "Iniziative simili sono previste a {c}, con un {e} in {P}."]
NEG_NEXT = ["La prossima mobilitazione è già fissata per il mese prossimo in {P}.", "Il {e} successivo partirà da {P}."]
NEG_TOPIC = ["Al centro della protesta c'è la chiusura dell'ospedale di {P}.", "La vertenza riguarda la sede di {P}, che dovrebbe chiudere a fine anno.",
             "Il cantiere di {P} è fermo da mesi."]
NEG_TRAFFIC = ["Per tutta la durata della manifestazione i bus saranno deviati su {P}.",
               "Possibili disagi al traffico anche in {P}.", "Il parcheggio di {P} resterà chiuso fino alle 20."]
FILLER = ["«Non ci fermeremo finché non avremo risposte», ha detto una portavoce.", "Alla mobilitazione hanno aderito anche alcune associazioni studentesche.",
          "Gli organizzatori parlano di una partecipazione superiore alle attese.", "La giornata si è svolta senza incidenti.",
          "Sui social è stato lanciato un hashtag per seguire la protesta.", "Tra gli striscioni anche quello dei lavoratori in cassa integrazione.",
          "«È una battaglia che riguarda tutta la città», spiega uno dei promotori.", "Il presidio è stato seguito da un'assemblea pubblica.",
          "Le forze dell'ordine hanno monitorato la situazione per tutta la giornata.", "I promotori chiedono un incontro urgente con le istituzioni."]
TITLES = ["{C}, {e} {cause}: {a} in piazza", "{Ecap} a {C} {cause}", "{C}, {a} protestano {cause}", "{Ecap} {cause}, appuntamento {d} a {C}",
          "{C}: {a} di nuovo in strada {cause}", "Protesta a {C} {cause}"]


def build(r, i):
    city = r.choice(CITIES)
    other = r.choice([c for c in CITIES if c != city])
    slots = dict(h=r.choice(HOURS), d=r.choice(DAYS), e=r.choice(EVENTS), a=r.choice(ACTORS), c=other, n=r.choice([300, 800, 1500, 3000]))
    parts = []                                         # (sentence, [(place_text, label, role)])

    def add(tpl, place, label, role, **extra):
        s = tpl.format(**{**slots, **extra, "P": place})
        parts.append((s, [(place, label, role)] if place else []))

    kind = r.random()
    used = set()
    if kind < 0.85:                                    # 15% of articles have no meeting place
        mk = r.random()
        if mk < 0.55:
            p = square(r); add(r.choice(MEET_SQUARE), p, 2, "meeting")
        elif mk < 0.7:
            p = street(r); add(r.choice(MEET_STREET), p, 2, "meeting")
        else:
            b = r.choice(BUILDINGS); used.add(b)
            name = b.split(" ", 1)[1] if not b.startswith("l'") else b[2:]
            tpl = r.choice(MEET_BUILDING)
            s = tpl.format(**slots, dav=davanti(b), sot=sotto(b))
            parts.append((s, [(name, 2, "meeting")]))
        if r.random() < 0.3:
            add(r.choice(END), square(r), 1, "route_end")
    negs = [("institution", 0.45), ("government", 0.15), ("past", 0.35), ("office", 0.25), ("other_town", 0.3),
            ("next", 0.15), ("topic", 0.25), ("traffic", 0.3)]
    for role, p in negs:
        if r.random() >= p:
            continue
        if role == "institution":
            b = r.choice([x for x in BUILDINGS[:5] if x not in used] or BUILDINGS[:2])
            name = b.split(" ", 1)[1] if not b.startswith("l'") else b[2:]
            s = r.choice(NEG_INSTITUTION).format(**slots, b=b, Bcap=b[0].upper() + b[1:])
            parts.append((s, [(name, 0, role)]))
        elif role == "government":
            g = r.choice(GOVERNMENT); s = r.choice(NEG_GOVERNMENT).format(**slots, P=g)
            s = s[0].upper() + s[1:]
            parts.append((s, [(g.replace("il ", "").replace("la ", ""), 0, role)]))
        else:
            tpl = {"past": NEG_PAST, "office": NEG_OFFICE, "other_town": NEG_OTHER_TOWN, "next": NEG_NEXT,
                   "topic": NEG_TOPIC, "traffic": NEG_TRAFFIC}[role]
            place = street(r) if role in ("office", "traffic", "topic") else square(r)
            if role == "topic":
                place = r.choice(["Santa Maria", "San Giovanni", "via Marconi", "Borgo Nuovo"]) if "ospedale" in tpl[0] else place
            add(r.choice(tpl), place, 0, role)
    for _ in range(r.randint(1, 3)):
        parts.append((r.choice(FILLER), []))
    head, rest = parts[:1], parts[1:]
    r.shuffle(rest)
    order = head + rest if r.random() < 0.6 else rest[:1] + head + rest[1:]
    t = r.choice(TITLES).format(C=city, e=slots["e"], Ecap=slots["e"].capitalize(), cause=r.choice(CAUSES), a=slots["a"], d=slots["d"])
    lead = f"{city} - "
    text, cands = lead, []
    for s, places in order:
        start = len(text)
        for place, label, role in places:
            k = s.find(place)
            if k >= 0:
                cands.append(dict(field="text", start=start + k, end=start + k + len(place), text=place, src="template",
                                  role=role, label=label))
        text += s + " "
    return dict(id=f"hard{i:05d}", source="synthetic_hard", split="train" if i % 10 else "dev", title=t, text=text.strip(),
                event_city=city, meeting=[c["text"] for c in cands if c["label"] == 2], candidates=cands)


def main(n=3000):
    r = random.Random(SEED)
    rows = [build(r, i) for i in range(n)]
    with open(LABELS / "synthetic_hard.jsonl", "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    lab = [c["label"] for x in rows for c in x["candidates"]]
    print(f"{n} articles · {len(lab)} candidates · label 2: {lab.count(2)} · label 1: {lab.count(1)} · label 0: {lab.count(0)}"
          f" · without a meeting place: {sum(not x['meeting'] for x in rows)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
