"""Find and rate candidate RSS feeds: local news outlets and movement / left / anarchist / NO TAV / antimilitarist
sites not yet in new_rss_sources.csv.

    python RSS/discover_feeds.py          (from the Osint V3 folder; a few minutes, network + 1 CPU thread)

For each candidate site it tries a known or guessed feed URL, then the usual WordPress / Drupal / Citynews paths,
then the <link rel="alternate"> of the home page. A feed counts when it parses with 3+ entries.
Each working feed is rated with the pipeline's own headline classifier (s2_title_analysis):
  n_items, newest (latest entry), per_day (entries per day over the span the feed shows),
  protest (titles with score >= 0.7) and protest_share.
Output: RSS/candidate_feeds.csv, best first. Nothing is added to the pipeline here.
"""
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlparse

import feedparser
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.config import HEADERS, TITLE_THRESH                                   # noqa: E402

M, L = "movement", "local"
# (name, home page, category, known feed or None)
CANDIDATES = [
    # --- radios, counter-information, anarchist
    ("Radio Onda Rossa", "https://www.ondarossa.info", M, None),
    ("Anarres (Torino)", "https://www.anarresinfo.org", M, None),
    ("Radio Blackout", "https://radioblackout.org", M, "https://radioblackout.org/feed/"),
    ("Radio Città Fujiko", "https://www.radiocittafujiko.it", M, None),
    ("Radio Sherwood", "https://www.radiosherwood.it", M, None),
    ("Round Robin", "https://roundrobin.info", M, None),
    ("Il Rovescio", "https://ilrovescio.info", M, None),
    ("Federazione Anarchica Italiana", "https://www.federazioneanarchica.org", M, None),
    ("Milano in Movimento", "https://milanoinmovimento.com", M, None),
    ("Global Project", "https://www.globalproject.info", M, "https://globalproject.info/feed"),
    ("DINAMOpress", "https://www.dinamopress.it", M, "https://www.dinamopress.it/feed/"),
    ("Contropiano", "https://contropiano.org", M, "https://contropiano.org/feed"),
    ("Ex OPG Je so' pazzo", "https://jesopazzo.org", M, None),
    ("Askatasuna", "https://www.askatasuna.org", M, None),
    ("Clash City Workers", "https://www.clashcityworkers.org", M, None),
    ("Abitare nella crisi", "https://www.abitarenellacrisi.org", M, None),
    # --- NO TAV and territorial struggles
    ("NO TAV Torino", "https://www.notavtorino.org", M, None),
    ("Spinta dal Bass", "https://www.spintadalbass.org", M, None),
    ("No Grandi Navi", "https://www.nograndinavi.it", M, None),
    ("A Foras (Sardegna)", "https://aforas.noblogs.org", M, None),
    ("Extinction Rebellion Italia", "https://extinctionrebellion.it", M, None),
    ("Ultima Generazione", "https://ultima-generazione.com", M, None),
    # --- communist / anticapitalist parties and papers
    ("Partito dei CARC", "https://www.carc.it", M, "https://www.carc.it/feed/"),
    ("Rete dei Comunisti", "https://www.retedeicomunisti.net", M, None),
    ("Rifondazione Comunista", "https://www.rifondazione.it", M, None),
    ("Potere al Popolo", "https://poterealpopolo.org", M, None),
    ("Senza Tregua (FGC)", "https://www.senzatregua.it", M, None),
    ("Partito Comunista Italiano", "https://www.ilpartitocomunistaitaliano.it", M, None),
    ("Partito Comunista dei Lavoratori", "https://www.pclavoratori.it", M, None),
    ("Sinistra Anticapitalista", "https://anticapitalista.org", M, None),
    ("Rivoluzione (Tendenza Marxista)", "https://www.rivoluzione.red", M, None),
    ("La Città Futura", "https://www.lacittafutura.it", M, None),
    ("Il Pane e le Rose", "https://www.pane-rose.it", M, None),
    ("Resistenze.org", "https://www.resistenze.org", M, None),
    # --- unions, antifascist, antimilitarist / antimperialist
    ("USB", "https://www.usb.it", M, None),
    ("ADL Cobas", "https://www.adlcobas.it", M, None),
    ("ANPI", "https://www.anpi.it", M, None),
    ("UIKI Onlus (Kurdistan)", "https://www.uikionlus.org", M, None),
    ("Weapon Watch", "https://www.weaponwatch.net", M, None),
    # --- Citynews local sites (feed at /rss)
    *[(n, f"https://www.{d}", L, f"https://www.{d}/rss") for n, d in [
        ("RomaToday", "romatoday.it"), ("TorinoToday", "torinotoday.it"), ("BresciaToday", "bresciatoday.it"),
        ("ModenaToday", "modenatoday.it"), ("ParmaToday", "parmatoday.it"), ("IlPiacenza", "ilpiacenza.it"),
        ("RiminiToday", "riminitoday.it"), ("ForlìToday", "forlitoday.it"), ("RavennaToday", "ravennatoday.it"),
        ("CesenaToday", "cesenatoday.it"), ("LivornoToday", "livornotoday.it"), ("ArezzoNotizie", "arezzonotizie.it"),
        ("VeronaSera", "veronasera.it"), ("VicenzaToday", "vicenzatoday.it"), ("TrevisoToday", "trevisotoday.it"),
        ("UdineToday", "udinetoday.it"), ("TriestePrima", "triesteprima.it"), ("NovaraToday", "novaratoday.it"),
        ("MonzaToday", "monzatoday.it"), ("LeccoToday", "leccotoday.it"), ("LatinaToday", "latinatoday.it"),
        ("FrosinoneToday", "frosinonetoday.it"), ("SalernoToday", "salernotoday.it"), ("CasertaNews", "casertanews.it"),
        ("LeccePrima", "lecceprima.it"), ("BrindisiReport", "brindisireport.it"), ("FoggiaToday", "foggiatoday.it"),
        ("ReggioToday", "reggiotoday.it"), ("MessinaToday", "messinatoday.it"), ("AgrigentoNotizie", "agrigentonotizie.it"),
        ("IlPescara", "ilpescara.it"), ("ChietiToday", "chietitoday.it"), ("PerugiaToday", "perugiatoday.it"),
        ("SassariToday", "sassaritoday.it"), ("TerniToday", "ternitoday.it"), ("SienaToday", "sienatoday.it")]],
    # --- other local / province outlets
    ("Bergamonews", "https://www.bergamonews.it", L, None),
    ("VareseNews", "https://www.varesenews.it", L, None),
    ("Torino Oggi", "https://www.torinoggi.it", L, None),
    ("Genova24", "https://www.genova24.it", L, None),
    ("Riviera24", "https://www.riviera24.it", L, None),
    ("Città della Spezia", "https://www.cittadellaspezia.com", L, None),
    ("Estense (Ferrara)", "https://www.estense.com", L, None),
    ("Bologna2000", "https://www.bologna2000.com", L, None),
    ("Reggio Sera", "https://www.reggiosera.it", L, None),
    ("La Pressa (Modena)", "https://www.lapressa.it", L, None),
    ("Il Dolomiti", "https://www.ildolomiti.it", L, None),
    ("Salto.bz", "https://salto.bz/it", L, None),
    ("Umbria24", "https://www.umbria24.it", L, None),
    ("Cronache Maceratesi", "https://www.cronachemaceratesi.it", L, None),
    ("Cronache Ancona", "https://www.cronacheancona.it", L, None),
    ("Tuscia Web", "https://www.tusciaweb.eu", L, None),
    ("LivornoPress", "https://www.livornopress.it", L, None),
    ("Firenze Post", "https://www.firenzepost.it", L, None),
    ("BlogSicilia", "https://www.blogsicilia.it", L, None),
    ("LiveSicilia", "https://livesicilia.it", L, None),
    ("Cuneo24", "https://www.cuneo24.it", L, None),
    ("Il Lametino", "https://www.illametino.it", L, None),
    ("Cosenza Channel", "https://www.cosenzachannel.it", L, None),
    ("Corriere della Calabria", "https://www.corrieredellacalabria.it", L, None),
    ("L'Unione Sarda", "https://www.unionesarda.it", L, None),
    ("Sardegna Live", "https://www.sardegnalive.net", L, None),
    ("NapoliClick", "https://www.napoliclick.it", L, None),
    ("Internapoli", "https://www.internapoli.it", L, None),
    ("IrpiniaNews", "https://www.irpinianews.it", L, None),
]
PATHS = ["/feed/", "/feed", "/rss", "/rss.xml", "/?feed=rss2", "/feed.xml", "/index.php?format=feed&type=rss"]
ALT = re.compile(r'<link[^>]+type="application/(?:rss|atom)\+xml"[^>]*>', re.I)


def parse(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return None
        f = feedparser.parse(r.content)
        return f if len(f.entries) >= 3 else None
    except Exception:
        return None


def find_feed(home, known):
    tries = ([known] if known else []) + [home.rstrip("/") + p for p in PATHS]
    for u in tries:
        f = parse(u)
        if f:
            return u, f
    try:                                                   # <link rel="alternate"> on the home page
        html = requests.get(home, headers=HEADERS, timeout=15).text
        for tag in ALT.findall(html):
            href = re.search(r'href="([^"]+)"', tag)
            if href and "comments" not in href.group(1):
                u = urljoin(home, href.group(1))
                f = parse(u)
                if f:
                    return u, f
    except Exception:
        pass
    return None, None


def check(row):
    name, home, cat, known = row
    url, f = find_feed(home, known)
    if not f:
        return dict(source=name, domain=urlparse(home).netloc.replace("www.", ""), category=cat, rss_feed_url=None,
                    status="no feed found")
    dates = pd.to_datetime([e.get("published") or e.get("updated") for e in f.entries], errors="coerce", utc=True,
                           format="mixed").dropna()
    span = max((dates.max() - dates.min()).total_seconds() / 86400, 1) if len(dates) > 1 else None
    return dict(source=name, domain=urlparse(home).netloc.replace("www.", ""), category=cat, rss_feed_url=url,
                status="found", n_items=len(f.entries), newest=dates.max().date().isoformat() if len(dates) else None,
                per_day=round(len(dates) / span, 1) if span else None,
                titles=[(e.get("title") or "").strip() for e in f.entries if e.get("title")])


def main():
    import torch
    torch.set_num_threads(1)
    have = set(pd.read_csv(ROOT / "RSS" / "new_rss_sources.csv")["rss_feed_url"].str.rstrip("/"))
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(check, CANDIDATES))
    from pipeline.s2_title_analysis import load_title_model
    model = load_title_model()
    for r in rows:
        t = r.pop("titles", None)
        if r["rss_feed_url"] and r["rss_feed_url"].rstrip("/") in have:
            r["status"] = "already in the pipeline"
        if t:
            s = model.score(t)
            r["protest"] = int((s >= TITLE_THRESH).sum())
            r["protest_share"] = round(float((s >= TITLE_THRESH).mean()), 3)
            r["example"] = t[int(s.argmax())][:120]
    df = pd.DataFrame(rows).sort_values(["status", "protest", "protest_share"], ascending=[True, False, False])
    df.to_csv(ROOT / "RSS" / "candidate_feeds.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 60):
        print(df.drop(columns=["example", "domain"]).to_string(index=False))


if __name__ == "__main__":
    main()
