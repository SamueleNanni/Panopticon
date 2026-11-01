"""Writes gold.json: the right answer for every real test name (cand + seed). Synthetic rows get theirs
automatically in geolab.py from the synthetic record.

Each name was reviewed by hand. Names not listed in COMUNE / OTHER take the largest comune of that exact
name, which was checked to be right for every remaining name. Context-dependent cases were decided from
the article (notes below).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
GOLD = HERE / "gold.json"
if GOLD.exists():
    GOLD.unlink()                     # geolab reads gold.json at import; start clean
import geolab as g                    # noqa: E402

# name -> (comune name, province): districts, hamlets and ambiguous names, decided from the article
COMUNE = {
    "Albano": ("Albano Laziale", "RM"),
    "Baiano": ("Baiano", "AV"),                       # "A Baiano, in provincia di Avellino"
    "Falconara": ("Falconara Marittima", "AN"),
    "Castelferretti": ("Falconara Marittima", "AN"),
    "Perarolo": ("Vigonza", "PD"),                    # hamlets of Vigonza (Pionca, Codiverno, Perarolo)
    "Pionca": ("Vigonza", "PD"),
    "Rivalta": ("Rivalta di Torino", "TO"),           # "Comuni di Rivoli, Rivalta e Avigliana"
    "San Giuliano": ("Susa", "TO"),                   # No Tav "Presidio di San Giuliano", Val di Susa
    "SAN Giuliano": ("Susa", "TO"),
    "Traduerivi": ("Susa", "TO"),                     # No Tav presidio, Val di Susa (GeoNames puts it in Susa)
    "San Gregorio": ("San Gregorio di Catania", "CT"),# Sicilian truckers at the San Gregorio toll gate
    "Minervino": ("Minervino Murge", "BT"),           # mayor Bevilacqua, ex ospedale civile
    "Massa Carrara": ("Massa", "MS"),                 # the corteo was in Massa
    "Massa": ("Massa", "MS"),
    "Testaccio": ("Roma", "RM"),
    "Porta Romana": ("Firenze", "FI"),                # Istituto d'arte / liceo artistico di Porta Romana
    "Mestre": ("Venezia", "VE"),
    "Sampierdarena": ("Genova", "GE"),
    "Barriera Di Milano": ("Torino", "TO"),
    "Vanchiglia": ("Torino", "TO"),
    "Ibla": ("Ragusa", "RG"),
    "Davoli Marina": ("Davoli", "CZ"),
    "Vibo Marina": ("Vibo Valentia", "VV"),
    "Pian Di Mommio": ("Massarosa", "LU"),
    "Piano Di Mommio": ("Massarosa", "LU"),
    "Lago Patria": ("Giugliano in Campania", "NA"),
    "Sigonella": ("Lentini", "SR"),
    "Sibari": ("Cassano all'Ionio", "CS"),
    "Lamezia": ("Lamezia Terme", "CZ"),
    "Comune Di Bologna": ("Bologna", "BO"),
    "Reggio Emilia": ("Reggio nell'Emilia", "RE"),
    "Reggio Calabria": ("Reggio di Calabria", "RC"),
}

REGION = {"Abruzzo": "Abruzzo", "Basilicata": "Basilicata", "Calabria": "Calabria", "Campania": "Campania",
          "Emilia Romagna": "Emilia-Romagna", "Lazio": "Lazio", "Puglia": "Puglia", "Sicilia": "Sicilia",
          "Toscana": "Toscana", "Umbria": "Umbria",
          "Val Di Susa": "Piemonte", "Valle Di Susa": "Piemonte", "Valle Susa": "Piemonte",
          "Andria-Corato": "Puglia"}                  # a provincial road between two towns

FOREIGN = """Abu Falah, Atene, Berna, Bogotà, Bordeaux, Bruxelles, Buenos Aires, Camp Levieux, Créteil, Delhi,
Gaza, Gerusalemme, Gerusalemme Est, Grenoble, Kalamata, Liegi, Lilla, Lille, Lione, Londra, Madrid, Marsiglia,
Mosca, Nantes, New York, Nizza, Notting Hill, Parigi, Paris Viii, París, Ramallah, Rennes, Saint-Denis,
Saint-Paul, Santiago, Santiago De Chile, Strasburgo, Tel Aviv, Tirana, Tolosa, Tunisi, Vacoas-Phoenix,
Varsavia, Vjosa-Narta, Washington, Zvërnec, La Capitale Francese"""

NONE = """Celere, Ipazia, La Marie, Le Nostre Città, TrentoToday, Vinted, Milano-Napoli, Torino-Lione,
Torino-Milano, Tambosi, Rotonda, Italia, Italia (nazionale), Nazionale"""          # Rotonda: a tag list


def code(name, prov):
    hits = [c for c in g.COMUNI.values() if g.norm(c["name"]) == g.norm(name) and c["a2"] == prov]
    assert len(hits) == 1, (name, prov, hits)
    return "IT:" + hits[0]["a3"]


def largest_comune(name):
    best = None
    for p in g.NAME_INDEX.get(g.norm(name), []):
        c = g.comune_of(p)
        if c and p["fcode"] != "ADM2":
            pop = p["pop"] + (10 ** 8 if p["fcode"] == "ADM3" else 0)
            if best is None or pop > best[0]:
                best = (pop, c["a3"])
    return "IT:" + best[1] if best else None


split = lambda s: [x.strip() for x in s.replace("\n", " ").split(",") if x.strip()]
names = {}
for n in sorted(set(g.TESTSET[g.TESTSET.src != "synth"].name)):
    if n in COMUNE:
        names[n] = code(*COMUNE[n])
    elif n in REGION:
        names[n] = "REGION:" + REGION[n]
    elif n in split(FOREIGN):
        names[n] = "FOREIGN"
    elif n in split(NONE):
        names[n] = "NONE"
    else:
        names[n] = largest_comune(n)
        assert names[n], f"no gold for {n!r}"

GOLD.write_text(json.dumps({"names": names, "rows": {}}, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(names), "names labelled")
