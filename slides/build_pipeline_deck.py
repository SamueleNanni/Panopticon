"""Builds slides/pipeline_v3.pptx: the project told as problem -> attempts -> solution, no internal shorthand.

    python slides/build_pipeline_deck.py      (needs python-pptx; numbers are typed in here, update them by hand)
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Pt

OUT = Path(__file__).resolve().parent / "pipeline_v3.pptx"
TOTAL = 21
BUILD = "UPDATED 2026-11-11"
FONT = "Consolas"
BG, PANEL, BORDER = "0B0F14", "121922", "2A3644"
T, M, D, A, G, R = "E6EDF3", "8B98A5", "5C6B7A", "FFB020", "3FB950", "F85149"

prs = Presentation()
prs.slide_width, prs.slide_height = Emu(12191695), Emu(6858000)
BLANK = prs.slide_layouts[6]
rgb = RGBColor.from_string
L, W = 457200, 11274552            # left margin, content width


def tb(slide, x, y, w, h, paras, size=14, spacing=None, wrap=True, align=PP_ALIGN.LEFT, name=None):
    box = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    if name: box.name = name
    tf = box.text_frame; tf.word_wrap = wrap
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing: p.line_spacing = Emu(spacing)
        if isinstance(line, str): line = [(line, T, False)]
        for text, color, bold in line:
            r = p.add_run(); r.text = text
            r.font.name, r.font.size, r.font.bold = FONT, Pt(size), bold
            r.font.color.rgb = rgb(color)
    return box


def panel(slide, x, y, w, h, name="Panel"):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h)); s.name = name
    s.fill.solid(); s.fill.fore_color.rgb = rgb(PANEL)
    s.line.color.rgb = rgb(BORDER); s.line.width = Emu(9525); s.shadow.inherit = False
    return s


_n = [0]


def new_slide(section, title=None, kicker=None, notes=""):
    _n[0] += 1
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(BG)
    tb(s, L, 256032, 7315200, 228600, [[("OSINT V3 ", A, True), (f" ·  {section}", M, False)]], 10, name="Header")
    tb(s, 8988552, 256032, 2743200, 228600, [[(f"{_n[0]} / {TOTAL}", M, False)]], 10, align=PP_ALIGN.RIGHT,
       name="Slide counter")
    tb(s, L, 6419088, 7315200, 228600, [[("Protest events in Italian news · research project", M, False)]], 10,
       name="Footer")
    tb(s, 7159752, 6419088, 4572000, 228600, [[(BUILD, M, False)]], 10, align=PP_ALIGN.RIGHT, name="Footer build")
    if title:
        tb(s, L, 566928, W, 594360, [[(">  ", A, True), (title, T, True)]], 28, name="Title")
    if kicker:
        tb(s, L, 1188720, W, 365760, [[(kicker, M, False)]], 14, name="Kicker")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def bars(rows, width=30, label_w=38, vmax=1.0, dec=2):
    """rows: (label, value, note, highlight) ; (header, None, None, None) for a section line."""
    out = []
    for label, v, note, hi in rows:
        if v is None:
            out.append([(label, A, True)]); continue
        units = v / vmax * width; full = int(units)
        bar = "█" * full + ("▌" if units - full >= 0.5 else "")
        out.append([(label.ljust(label_w), T if hi else M, hi), (bar, A if hi else D, False),
                    (" " * (width - len(bar) + 2) + f"{v:.{dec}f}", T, hi), ("  " + (note or ""), G if hi else M, False)])
    return out


def story(slide, items, top=1645920, h=4389120):
    """Three columns: problem / what we tried / what we kept. items: 3 x (heading, [lines])."""
    w, gap = 3566160, 297180
    for i, (head, lines) in enumerate(items):
        x = L + i * (w + gap)
        panel(slide, x, top, w, h, name=f"Story {i}")
        tb(slide, x + 182880, top + 164592, w - 365760, 320040, [[(head, A, True)]], 14)
        tb(slide, x + 182880, top + 548640, w - 365760, h - 731520,
           [[(ln, T, False)] if not ln.startswith("·") else [("· ", A, False), (ln[1:].strip(), T, False)]
            for ln in lines], 13, spacing=210000)


def facts(slide, rows, top=4937760, h=1188720):
    panel(slide, L, top, W, h, name="Facts panel")
    tb(slide, L + 228600, top + 155448, W - 457200, h - 200000,
       [[(k.ljust(11), A, True), (v, T, False)] for k, v in rows], 13, spacing=228600, wrap=False, name="Facts")


# ====================================================================== 1 COVER
s = new_slide("OVERVIEW", notes=(
    "A system that reads Italian online news every day, finds articles about protests, strikes and sit-ins, and "
    "turns each one into a point on a map with its type, date, time and place. It runs on one ordinary PC, without "
    "paid services. The following slides tell how each step was built: the problem, what was tried, and what was "
    "kept."))
tb(s, L, 1371600, W, 914400, [[("Mapping protests in Italy", T, True)], [("from the daily news", A, True)]], 40,
   spacing=548640)
tb(s, L, 2651760, W, 914400, [[("Every morning the system reads the headlines of 257 Italian news sites and movement "
   "blogs, keeps the protest news, works out what kind of protest it is, when and where it happens, and puts it on a map.", T, False)]],
   16, spacing=274320)
tb(s, L, 3749040, W, 2286000, [
    [("What it delivers   ", A, True), ("one record per protest: type · date · hour · town · street · map pin · sources", T, False)],
    [("How it runs        ", A, True), ("one ordinary PC, every day at 08:00, no paid services, no GPU", T, False)],
    [("How it was built   ", A, True), ("every step compared several methods on real, hand-checked articles", T, False)],
    [("Status             ", A, True), ("running daily since 29 October 2026 · 602 articles, 555 events stored", T, False)],
], 14, spacing=320040, wrap=False, name="Summary")

# ====================================================================== 2 PROBLEM
s = new_slide("THE PROBLEM", "Where and when are people protesting today?",
              "Protest news is scattered over hundreds of local outlets, mixed with everything else",
              notes=("The question is simple; the obstacles are many small ones. Headlines that mention a protest "
                     "are a small minority. Articles name several towns. Dates are written as 'sabato' or 'domani'. "
                     "The same protest is reported by several outlets. The constraints shaped every choice: it must "
                     "run unattended on one PC, and a wrong pin on the map is worse than no pin."))
story(s, [
    ("THE TASK", ["Read Italian news every day.", "", "For each protest, strike, sit-in or occupation: what kind, which day, "
                  "what time, which town, which street.", "", "Put it on a map and keep it for later analysis."]),
    ("WHY IT IS HARD", ["· Only about 1 headline in 8 is about a protest", "· Articles name several towns: the event's, "
                        "the union's, the minister's", "· 'Sabato', 'domani', 'ieri sera' instead of dates",
                        "· Ten outlets, one protest", "· Same town names exist in several regions"]),
    ("GROUND RULES", ["· One ordinary PC, no GPU, no paid services", "· Runs every day without supervision",
                      "· A wrong pin is worse than no pin", "· Never download the same article twice",
                      "· Every method is tested on real articles before it is used"]),
])

# ====================================================================== 3 THE CHAIN
s = new_slide("THE SOLUTION IN ONE PICTURE", "A chain of steps, cheapest first",
              "Numbers from the run of 10 November 2026, the first with 257 feeds (12.5 minutes)",
              notes=("Each step only receives what the previous one let through, so the slow steps (downloading pages, "
                     "reading full text) run on a few hundred articles instead of thousands of headlines. Headlines "
                     "already seen on earlier days are skipped before anything else. This run also read the new feeds' "
                     "older items once, so it is larger than a normal day."))
flow = [("1", "Read the news feeds", "257 RSS feeds", "6,364 headlines"),
        ("", "skip what was seen before", "", "4,667 new"),
        ("2", "Is it about a protest?", "Italian BERT on the headline", "389"),
        ("3", "What kind of protest?", "word patterns + event shape", "264"),
        ("4", "Download the article", "text only, never twice", "252"),
        ("5", "Which towns are named?", "name recognition", ""),
        ("6", "Which town is the protest in?", "title first, then a classifier", ""),
        ("7", "When?", "date and start time rules", ""),
        ("8", "Where exactly?", "place list + BERT meeting place", ""),
        ("", "", "", ""),
        ("", "Store and map", "same protest, several outlets = 1", "226 events")]
panel(s, L, 1645920, 7680960, 4480560, name="Flow panel")
lines = []
for n, step, how, cnt in flow:
    if not step:
        lines.append([("    ▼", A, False)]); continue
    if not n and not how:
        lines.append([("    │ ", D, False), (step.ljust(62), M, False), (cnt.rjust(15), M, False)]); continue
    lines.append([((n or " ").rjust(2) + "  ", A, True), (step.ljust(31), T, True), (how.ljust(33), M, False),
                  (cnt.rjust(15), G, True)])
tb(s, L + 228600, 1828800, 7315200, 4206240, lines, 12, spacing=338328, wrap=False, name="Flow")
tb(s, 8412480, 1645920, 3319272, 4480560, [
    [("CHEAP STEPS FIRST", A, True)],
    [("Headlines are filtered before any page is downloaded: 4,667 new headlines became 252 downloads.", T, False)],
    [("", T, False)],
    [("NOTHING TWICE", A, True)],
    [("Every headline leaves a fingerprint; the next day it is skipped, so each run reads only new headlines.",
      T, False)],
    [("", T, False)],
    [("MODELS ONLY WHEN NEEDED", A, True)],
    [("The language models load only if an earlier step left something for them.", T, False)],
], 13, spacing=210000, name="Flow notes")

# ====================================================================== 4 BOOTSTRAP
s = new_slide("GETTING STARTED", "No labelled data at the start",
              "Before any model could be trained, the project needed examples, a list of sources and a first model",
              notes=("An AI agent (Claude) searched the web daily for protest news and wrote structured records: source, "
                     "link, title, type, date, time, city, address. These records are the first ground truth and showed "
                     "which outlets cover protests. Their RSS feeds became the daily input. Because a few hundred real "
                     "examples are not enough to train a classifier, thousands of protest headlines were also written by "
                     "a language model (synthetic data)."))
story(s, [
    ("1  REAL EXAMPLES", ["An AI agent searched the web every day for protests and wrote one record per article: "
                          "title, type, date, time, town, address.", "", "276 articles, merged into 235 distinct events.",
                          "", "They are the first answer key every method is checked against."]),
    ("2  SOURCES", ["The outlets in those records are the ones that cover protests.", "",
                    "For each outlet the system looked for an RSS feed (a machine-readable list of new articles).", "",
                    "Result: 77 feeds read every day; 257 since 10 November (next slide)."]),
    ("3  TRAINING DATA", ["A few hundred real protest headlines are too few to train on.", "",
                          "A language model wrote about 7,000 headlines in Italian news style (protests and non-protests); "
                          "ordinary headlines from the feeds added negatives.", "",
                          "Dates were masked so the model cannot learn 'October means protest'."]),
])

# ====================================================================== 5 MORE SOURCES
s = new_slide("STEP 1 · MORE SOURCES", "From 77 to 257 news feeds",
              "Local outlets and movement sites, found by checking sites and by searching Google News",
              notes=("The first 77 feeds came from the outlets the agent had found: mostly national and large regional "
                     "papers. Small local protests and the calls published by movement radios, blogs and unions were "
                     "missing. Two searches added feeds: a hand-made list of movement and local sites, each checked for "
                     "a working feed; and 81 Google News searches (protest words, alone and with each region, last 30 "
                     "days), keeping outlets with their own feed. Every feed was rated with the headline filter: how "
                     "many of its headlines are protest news per week. The first run with all feeds read their older "
                     "items once, so its share for the new feeds is inflated; feeds without protest headlines after a "
                     "week will be dropped."))
story(s, [
    ("THE GAP", ["77 feeds, mostly national and large regional papers.", "",
                 "Missing: small local protests, and the calls published by movement radios, blogs and unions."]),
    ("HOW FEEDS WERE FOUND", ["· A list of movement sites (radios, anarchist, communist, NO TAV, unions) and local "
                              "outlets, each checked for a feed", "· 81 Google News searches: 788 outlets, 290 new, "
                              "171 with a feed", "· Each feed rated by the headline filter"]),
    ("RESULT", ["+82 feeds from the site list, +101 from Google News: 257 feeds.", "",
                "First run with all feeds: 379 of 389 protest headlines came from new feeds (partly their older items).",
                "", "After a week, feeds with no protest news are dropped."]),
], h=3017520)
facts(s, [("NO FEED", "FAI, NO TAV Torino, Spinta dal Bass, Rifondazione, Ultima Generazione, Resistenze"),
          ("REFUSED", "CARC and VicenzaToday block the system's requests · USB's feed stopped on 9 October"),
          ("TOOLS", "RSS/discover_feeds.py, RSS/discover_gnews.py · ratings in RSS/candidate_feeds*.csv")],
      top=4846320)

# ====================================================================== 6 HEADLINE FILTER
s = new_slide("STEP 2 · IS THIS HEADLINE ABOUT A PROTEST?", "A language model reads every headline",
              "An Italian BERT model, fine-tuned on the synthetic headlines, scores each headline from 0 to 1",
              notes=("BERT is a language model that reads a sentence in context. The Italian version was fine-tuned on "
                     "the synthetic headlines. A headline counts as protest news above 0.7. On the first test set "
                     "(real protest headlines from the agent and ordinary news headlines) it looked almost perfect. "
                     "The next slide shows what happened on the real daily feeds."))
story(s, [
    ("THE PROBLEM", ["About 1,700 headlines a day; only one in eight is protest news.", "",
                     "Keyword lists fail both ways: 'occupazione' is also employment, 'presidio' also a hospital; many "
                     "protest headlines use none of the obvious words."]),
    ("WHAT WE BUILT", ["An Italian BERT model, fine-tuned on about 6,000 synthetic headlines plus ordinary news "
                       "headlines.", "", "Headline in, protest score out. Kept above 0.7.", "",
                       "About 25 ms per headline on the CPU: the whole day's feed in under a minute."]),
    ("FIRST TEST", ["208 real protest headlines and 754 ordinary ones:", "",
                    "· 97% of protest headlines caught", "· 1.2% of ordinary headlines wrongly flagged", "",
                    "Too good to be true? The daily runs answered that."]),
])

# ====================================================================== 6 REAL HEADLINES
s = new_slide("STEP 2 · CHECKED ON REAL DAILY HEADLINES", "On real headlines the filter slips; retraining helps",
              "Headlines the daily runs actually saw, labelled by an AI reader  ·  F1 score: 1.0 = perfect",
              notes=("Headlines were labelled by reading the title only: anything that may be about a protest counts. "
                     "F1 combines 'how many protest headlines were caught' and 'how many flagged headlines were really "
                     "protests'. Cheaper alternatives were trained on the old data plus half of the new headlines and "
                     "tested on the other half. Lower block: 8,939 headlines of 9-11 November labelled with stricter rules "
                     "(statements, petitions and threats of protest do not count). The same BERT model was trained "
                     "further on 9-10 November plus synthetic headlines and tested on 11 November: false alarms fell from "
                     "112 to 24, misses rose from 12 to 15 (of 80). The gain in F1 (+0.25) is far outside the noise "
                     "range (+0.19 to +0.31). The final version, trained on all three days, is in use since 11 November."))
tb(s, L, 1645920, W, 2926080, bars([
    ("1,773 HEADLINES, 29 OCT - 2 NOV", None, None, None),
    ("BERT model, October version", 0.824, "25 ms per headline", False),
    ("small sentence model, few-shot (SetFit)", 0.779, "7-13 ms", False),
    ("word statistics + logistic regression", 0.752, "under 1 ms", False),
    ("static word vectors (Model2Vec)", 0.742, "0.1 ms", False),
    ("11 NOV HEADLINES, STRICTER LABELS (3,657)", None, None, None),
    ("BERT model, October version", 0.523, "112 false alarms", False),
    ("BERT retrained on 8,939 real headlines", 0.769, "24 false alarms  ◄ in use", True),
], width=28, label_w=42), 13, spacing=228600, wrap=False, name="Headline bars")
facts(s, [("FOUND", "real feeds hold opinion pieces and slogans the synthetic examples never showed"),
          ("TRIED", "four faster models: none reaches BERT; the fastest lose 8-15 points"),
          ("DECIDED", "keep BERT, retrain it on labelled real headlines: in use since 11 November")])

# ====================================================================== 7 TYPE
s = new_slide("STEP 3 · WHAT KIND OF PROTEST?", "March, strike or sit-in: decided from the headline",
              "Average F1 over the four classes, 992 real headlines  ·  details in protest classifier/",
              notes=("Four classes: march or demonstration, strike, sit-in / picket / occupation, and 'none'. The type "
                     "is decided from the headline, before downloading anything, so headlines judged 'none' cost "
                     "nothing more. About sixty ideas were tested. The winner adds two simple models: word statistics, "
                     "and fourteen 'event shape' detectors that look at how the event is described (a duration, a "
                     "route, a fixed place, people camping...). A fine-tuned BERT was not better and 100 times slower."))
tb(s, L, 1645920, W, 2560320, bars([
    ("word statistics + event-shape detectors", 0.901, "0.3 ms  ◄ in use", True),
    ("event-shape detectors alone", 0.890, "", False),
    ("word statistics alone", 0.867, "", False),
    ("fine-tuned BERT", 0.849, "40 ms: too slow for the gain", False),
    ("keyword rules", 0.795, "starting point", False),
], width=28, label_w=42), 14, spacing=280000, wrap=False, name="Type bars")
facts(s, [("PROBLEM", "'corteo', 'sciopero', 'presidio' overlap; many headlines name no type at all"),
          ("IDEA", "describe the event's shape: how long, where it moves, where it stays, who takes part"),
          ("EFFECT", "headlines typed 'none' are dropped before download: 216 → 143 on the first run")],
      top=4572000)

# ====================================================================== 8 TOWNS
s = new_slide("STEP 5 · WHICH TOWNS DOES THE ARTICLE NAME?", "Finding place names in the text",
              "Before choosing the protest's town, the system lists every town the article mentions",
              notes=("Two ways of finding towns were compared on 212 hand-checked articles. GLiNER is a neural model "
                     "that recognises names of places and people in context; it is the default. The alternative looks "
                     "every capitalised word up in the official list of Italian municipalities, with rules against "
                     "street names and common words. It found the right town as often and is about 100 times faster. "
                     "Both stay available; a comparison on a week of daily articles is planned."))
story(s, [
    ("THE PROBLEM", ["'Via Roma', 'Mario Firenze', 'Le Nostre Città', 'TrentoToday': town names hide in streets, "
                     "surnames and brand names.", "", "Small towns share names with ordinary words."]),
    ("TWO METHODS", ["· A neural name finder (GLiNER) that tells places from people. About 1.2 s per article.", "",
                     "· A lookup in the official list of Italian municipalities, with rules for streets, common words "
                     "and small towns. About 0.01 s per article."]),
    ("RESULT", ["On 212 checked articles both find the right town in the list about 85% of the time.", "",
                "The neural finder stays the default; the list lookup is the fast alternative.", "",
                "A comparison on a week of daily articles is planned."]),
])

# ====================================================================== 9 EVENT TOWN problem
s = new_slide("STEP 6 · WHICH TOWN IS THE PROTEST IN?", "Most articles name several towns",
              "The event's town, but also the union's seat, the minister's city, the workers' home town...",
              notes=("Until November the system simply took the first town named in the article body. On articles that "
                     "name two or more towns this was right 73% of the time. Two published studies guided the new "
                     "method: Tanev and De Longueville (CASE workshop 2023) classify each place mention as main or "
                     "secondary from the ten words around it; Gritta and colleagues (2019) show that many place names "
                     "in news stand for something else, like 'Rome' for the government."))
story(s, [
    ("THE PROBLEM", ["'Workers from Valdagno protest at the Valentino shop in Venice' names three towns.", "",
                     "Taking the first town in the article was right 73% of the time on such articles."]),
    ("WHAT THE LITERATURE SAYS", ["· Look at the ten words around each place name: a simple word model comes "
                                  "within 2 points of a large language model (Tanev & De Longueville, 2023)",
                                  "· Place names often stand for something else: 'Roma risponde' is the government "
                                  "(Gritta et al., 2019)"]),
    ("WHAT WE BUILT", ["1  A town named in the headline wins.", "",
                       "2  Otherwise each mention in the text is scored: the words around it, whether it repeats, "
                       "where in the article it appears, the town's size.", "", "3  The best-scored town wins."]),
])

# ====================================================================== 10 EVENT TOWN results
s = new_slide("STEP 6 · RESULTS", "Headline first, then classifier: 13-15 points better",
              "Share of articles where the chosen town is the protest's town  ·  articles naming two or more towns",
              notes=("Upper block: 125 hand-checked articles, each scored by a model trained on the other articles. "
                     "Lower block: 34 articles from the daily runs, checked by hand before any method was scored. "
                     "The kilometres column is the average distance between the chosen town and the true one, as "
                     "Gritta et al. recommend: a wrong neighbouring town is a smaller error than a wrong region. "
                     "Choosing the largest town, a strong rule in other studies, fails here because many protests "
                     "happen in small towns."))
tb(s, L, 1645920, W, 2834640, bars([
    ("125 CHECKED ARTICLES", None, None, None),
    ("headline town, else classifier", 0.856, "45 km off on average  ◄ in use", True),
    ("classifier alone", 0.840, "49 km", False),
    ("headline town, else first in text", 0.816, "62 km", False),
    ("first town in the text (old rule)", 0.728, "97 km", False),
    ("largest town named", 0.592, "114 km", False),
    ("34 NEW ARTICLES FROM THE DAILY RUNS", None, None, None),
    ("headline town, else classifier", 0.912, "13 km  ◄", True),
    ("first town in the text (old rule)", 0.765, "76 km", False),
], width=28, label_w=42), 13, spacing=228600, wrap=False, name="Town bars")
facts(s, [("SIGNALS", "the headline, repeated mentions and position matter most; the surrounding words alone score 0.69"),
          ("TRIED", "five ways of combining rules and classifier: none beat 'headline first, then classifier'"),
          ("RISK", "a surname or phrase may pass for a town ('Pablo Iglesias'): rare, accepted")])

# ====================================================================== 11 DATES method
s = new_slide("STEP 7 · WHEN?", "Find every date in the article, then pick one",
              "286 articles whose real date and start time were checked by hand",
              notes=("A set of text patterns lists every date and clock time in the headline and text, and turns words "
                     "like 'sabato' or 'domani' into calendar dates using the publication date. The right date is among "
                     "these candidates, or is the publication day, for 97% of articles, so the methods only differ in "
                     "which candidate they pick. Publication times in feeds are in universal time; they are converted "
                     "to Italian time first, otherwise 'oggi' in a late-evening article points to the wrong day."))
story(s, [
    ("THE PROBLEM", ["Dates come as 'sabato 6 settembre', '06/09', 'sabato prossimo', 'domani', 'ieri sera'.", "",
                     "An article may also mention past protests, deadlines and the next strike."]),
    ("FIND EVERYTHING", ["Text patterns list every date and clock time in headline and text.", "",
                         "Relative words are resolved from the publication date, in Italian time.", "",
                         "The right date is among these for 97% of articles."]),
    ("PICK ONE", ["Date: among dates from the day before publication to two months after, the most mentioned "
                  "wins; ties go to the earliest.", "",
                  "Start time: the first 'ore / alle / dalle' time from 7:00, headline first; end times are skipped.",
                  "", "No date found: the publication day."]),
])

# ====================================================================== 12 DATES results
s = new_slide("STEP 7 · RESULTS", "Simple rules are as good as trained models",
              "Share of articles with the exact right day (201 test articles)  ·  start time: F1 (208)",
              notes=("Twenty-two ways of picking the date and sixteen for the start time were compared. Trained "
                     "ranking models and combinations of them gain at most two points on dates and one on times, "
                     "within the noise, at 30 to 50 times the cost. The neural name finder used in the previous "
                     "version of the project took a second per article and was less accurate, so it was dropped. "
                     "Half of the remaining date errors are strike calendars that list many dates."))
tb(s, L, 1645920, W, 4206240, bars([
    ("DATE", None, None, None),
    ("three trained rankers combined", 0.856, "36 ms", False),
    ("one trained ranker", 0.851, "6 ms", False),
    ("most-mentioned date (rule)", 0.836, "under 1 ms  ◄ in use", True),
    ("first explicit date", 0.761, "", False),
    ("neural name finder (previous version)", 0.761, "1 s: dropped", False),
    ("date-parsing library", 0.632, "", False),
    ("publication date", 0.308, "starting point", False),
    ("START TIME", None, None, None),
    ("three trained rankers combined", 0.640, "17 ms", False),
    ("first 'ore / alle / dalle' time (rule)", 0.627, "under 1 ms  ◄ in use", True),
    ("first clock time", 0.597, "", False),
    ("neural name finder (previous version)", 0.424, "", False),
], width=28, label_w=42), 13, spacing=228600, wrap=False, name="Date bars")

# ====================================================================== 13 DATE LESSONS
s = new_slide("STEP 7 · WHAT STILL GOES WRONG", "The remaining date errors are not a model problem",
              notes=("Calendar articles list many strikes and have no single date; on single-event articles accuracy is "
                     "about 0.91. Many hand-checked articles lack a start time although the text gives one, so the "
                     "time score is underestimated. 'Il corteo di sabato' in a Tuesday article usually means last "
                     "Saturday, but the rule picks the next one."))
story(s, [
    ("STRIKE CALENDARS", ["Half of the date errors are articles listing 5 to 16 strikes.", "",
                          "They have no single date: they should become one event per date.", "",
                          "On articles about one protest the right day is found 91% of the time."]),
    ("MORE DATA BEATS MORE MODEL", ["A simple trained ranker with more examples already reaches 0.85.", "",
                                    "Richer features, ranking losses, sentence embeddings and stacking add almost "
                                    "nothing."]),
    ("KNOWN GAPS", ["· Many checked articles lack a start time that the text does give: right answers count as wrong.",
                    "", "· 'Il corteo di sabato' in a Tuesday article means last Saturday; the rule picks the next "
                    "one."]),
])

# ====================================================================== 14 CITY PIN
s = new_slide("STEP 8 · WHERE EXACTLY? THE TOWN", "An offline list of places beats an online map search",
              "1,095 place names from articles  ·  share placed in the right town  ·  (share in a wrong place)",
              notes=("The test set holds every town candidate from 209 real articles (districts, hamlets, foreign "
                     "cities, junk), the towns of the seed events, and synthetic names with a known region. The "
                     "previous version of the project asked the online OpenStreetMap search (Nominatim) for 'name, "
                     "Italia': it put 16% of names in the wrong place. The chosen method uses GeoNames, a free list of "
                     "71,000 Italian places, offline: municipalities first, then provincial seats, districts and "
                     "hamlets only with supporting evidence in the article."))
tb(s, L, 1645920, W, 2834640, bars([
    ("place list + safety checks + context", 0.980, "(0.7%)  under 1 ms  ◄ in use", True),
    ("same, online search when unsure", 0.980, "(1.1%)  170 ms", False),
    ("place list + village check", 0.974, "(1.3%)", False),
    ("exact municipality name only", 0.963, "(0.6%)  misses districts", False),
    ("place list + online search, unchecked", 0.941, "(5.2%)", False),
    ("online search 'name, Italia' (old)", 0.586, "(16.1%)  0.6 s", False),
    ("any place with that name, largest", 0.567, "(42.6%)", False),
], width=28, label_w=42), 13, spacing=240000, wrap=False, name="City bars")
facts(s, [("TRAPS", "'Brescia' is also a province (centre 30 km off) · Italy has hamlets called Parigi and Calabria"),
          ("RULES", "municipality > provincial seat > district > hamlet; districts and hamlets need evidence"),
          ("CONTEXT", "a province or region named in the article breaks ties between towns with the same name")])

# ====================================================================== 15 ADDRESS
s = new_slide("STEP 8 · WHERE EXACTLY? THE STREET", "Street-level pins, only when safe: first version",
              "Pin within 1 km of the real spot  ·  86 test articles  ·  (share of street pins in the wrong place)",
              notes=("A town pin is within 1 km of the real meeting point only a third of the time. Street candidates "
                     "come from text patterns: a street word plus a name, or a public building. In this first version "
                     "each was scored by hand-set rules; the best is looked up online and kept only if the search puts "
                     "it inside the chosen town. Each safety rule gives up a few right street pins to avoid wrong ones. "
                     "The next slide shows the trained model that now picks the street; the online check stays."))
tb(s, L, 1645920, W, 2286000, bars([
    ("best-scored street mention", 0.721, "(12.8%)", False),
    ("first street mention", 0.674, "(17.4%)", False),
    ("best-scored, skipped when unsure", 0.674, "(8.1%)", False),
    ("... and town named nearby", 0.628, "(4.7%)  ◄ used until 9 Nov", True),
    ("town centre only", 0.337, "(0%)  starting point", False),
], width=28, label_w=42), 14, spacing=280000, wrap=False, name="Address bars")
facts(s, [("FIND", "via / piazza / corso + name · prefettura, questura, stazione, tribunale ..."),
          ("SCORE", "a location word just before ('davanti a', 'concentramento in') · in the headline · a time nearby"),
          ("CHECK", "weak score → no street · online search must land in the same town, else the town pin")],
      top=4206240, h=1554480)

# ====================================================================== 17 MEETING PLACE MODEL
s = new_slide("STEP 8 · WHICH STREET IS THE MEETING PLACE?", "A fine-tuned BERT picks the meeting place",
              "Share of articles where the chosen candidate is the real meeting place  ·  331 newer articles",
              notes=("Articles name many places: the march's start, the prefecture it walks to, the union's office, "
                     "a school in the news. Candidates come from the street patterns plus GLiNER, asked for squares, "
                     "addresses and buildings; the real meeting place is among them in 81% of articles. 1,092 real "
                     "articles were read by hand to mark it. BERTino, a small Italian BERT, reads each candidate "
                     "marked in its 30 words of context, with the headline. Trained on older articles, tested on 331 "
                     "newer ones. Adding 2,000 synthetic articles helps BERT, while it hurts the regression. The model "
                     "relies on cue words: partenza, concentramento, ritrovo, davanti, and the hour. It replaced the "
                     "rules in the daily run on 10 November."))
tb(s, L, 1645920, W, 1645920, bars([
    ("BERTino, real + 2,000 synthetic articles", 0.921, "0.4 s per article  ◄ in use", True),
    ("BERTino, real articles only", 0.894, "", False),
    ("word window + logistic regression", 0.858, "1 ms per article", False),
], width=28, label_w=42), 14, spacing=280000, wrap=False, name="Meeting place bars")
facts(s, [("CANDIDATES", "street patterns + GLiNER places: the real meeting place is among them in 81% of articles"),
          ("LABELS", "1,092 real articles read by hand, plus 2,000 synthetic ones"),
          ("GAIN", "+6.3 points over the regression (95% range +3 to +10) · 28 articles won, 7 lost"),
          ("RESULT", "first full run with it: 74 of 252 articles got a street pin (rules before: 38 of 338)")],
      top=2834640, h=1371600)

# ====================================================================== 18 NEURAL NETS
s = new_slide("DO BIGGER NETWORKS HELP?", "Neural nets trained from scratch: no real gain",
              "Best of 20-80 settings per kind of model  ·  cross-validation on the labelled articles",
              notes=("Both classifiers that choose among candidates (which town, which street) are logistic "
                     "regressions on hand-made features. They were compared with feed-forward networks (1 to 4 layers, "
                     "16 to 1,024 units) and recurrent networks (GRU and LSTM reading the words around the candidate), "
                     "with a random search over learning rate, dropout, epochs and sizes, then a grid of depth and "
                     "width. Scores are tuning scores on a different split from the previous slide, so the street "
                     "numbers are not comparable with 0.921. On the town a GRU gains 2 articles of 125; on the street "
                     "nothing beats the regression clearly. Details: event city/Tests_on_Neural_Nets/README.txt."))
tb(s, L, 1645920, W, 2286000, bars([
    ("WHICH TOWN (125 ARTICLES)", None, None, None),
    ("logistic regression", 0.848, "0.3 s to train  ◄ in use", True),
    ("feed-forward network", 0.856, "3 s", False),
    ("recurrent network (GRU)", 0.864, "10-40 s", False),
    ("WHICH STREET (224 ARTICLES)", None, None, None),
    ("logistic regression", 0.929, "0.1 s to train", False),
    ("feed-forward network", 0.935, "4 s", False),
    ("recurrent network (GRU)", 0.895, "11 s", False),
], width=28, label_w=42, dec=3), 13, spacing=228600, wrap=False, name="Network bars")
facts(s, [("SIZE", "64 units per layer is best; 16 is too few, 1,024 overfits; more layers do not help"),
          ("WHY", "about 1,000 labelled examples: the hand-made features already carry most of the signal"),
          ("DECIDED", "keep the regressions; gains come from more labels or a pretrained model (BERTino)")],
      top=3840480, h=1005840)

# ====================================================================== 16 STORE
s = new_slide("REMEMBERING", "One database, one record per protest",
              "Everything is kept in a single local file (SQLite), so later improvements can be re-run on history",
              notes=("Rejected headlines leave only a short fingerprint, deleted after 14 days. Protest articles keep "
                     "their full text. When several outlets report the same protest they are merged into one event: "
                     "same town, dates at most one day apart, both dates written in the articles, and titles sharing "
                     "enough words. A first, looser rule merged unrelated Milan and Rome protests and was tightened "
                     "after the first full run."))
story(s, [
    ("NEVER TWICE", ["Each headline leaves a fingerprint of its link and wording.", "",
                     "Seen headlines are skipped the next day before any scoring.", "",
                     "Failed downloads are retried; blocked and paywalled pages are not."]),
    ("SAME PROTEST, ONE EVENT", ["Several outlets, one protest: same town, dates at most a day apart, titles "
                                 "sharing words.", "", "A first looser rule merged unrelated protests in Milan and Rome; "
                                 "it was tightened after the first run.", "", "A street pin replaces a town pin."]),
    ("KEPT FOR LATER", ["Protest articles keep their text: every improved step can be re-run on past days.", "",
                        "Every headline is stored with its protest score, kept or not.", "",
                        "Each run records what it read, kept, merged, its methods and each step's time.", "",
                        "The map is rebuilt from the database after every run."]),
])

# ====================================================================== 17 DAILY
s = new_slide("RUNNING EVERY DAY", "Unattended, every morning at 08:00",
              "A Windows scheduled task starts the run; if the PC was off it runs at the next start-up",
              notes=("The first full run read every headline once (1,726) and took 7 minutes. Later runs only see new "
                     "headlines and take a few minutes. On 10 November the feed list grew to 257: that run read the new "
                     "feeds' older items once and took 12.5 minutes, most of it the town finder (4.8 min), the headline "
                     "filter (2 min), the online street check (2 min) and the meeting-place model (1.7 min). The map is "
                     "a single HTML file with filters by date and type. No run between 4 and 8 November: the PC was off."))
tb(s, L, 1645920, 6858000, 4206240, [
    [("RUNS SO FAR", A, True)],
    [("29 Oct  ", M, False), ("1,726 headlines · 216 protest · 128 articles · 108 events", T, False)],
    [("30 Oct  ", M, False), ("  215 new      ·  25 protest ·  14 articles ·   9 events", T, False)],
    [("31 Oct  ", M, False), ("  734 new      ·  91 protest ·  66 articles ·  59 events", T, False)],
    [(" 1 Nov  ", M, False), ("  399 new      ·  45 protest ·  20 articles ·  18 events", T, False)],
    [(" 2 Nov  ", M, False), ("  553 new      ·  35 protest ·  20 articles ·  20 events", T, False)],
    [(" 3 Nov  ", M, False), ("  613 new      ·  40 protest ·  16 articles ·  16 events", T, False)],
    [(" 9 Nov  ", M, False), ("1,388 new      · 118 protest ·  74 articles ·  73 events", T, False)],
    [("10 Nov  ", M, False), ("5,029 new      · 422 protest · 264 articles · 237 events", T, False)],
    [("IN THE DATABASE", A, True)],
    [("602 protest articles · 555 events", T, False)],
    [("104 with a street pin · 304 with a town pin", T, False)],
    [("147 without a pin: abroad, national or no place given", T, False)],
], 13, spacing=260000, wrap=False, name="Runs")
tb(s, 7680960, 1645920, 4050792, 4206240, [
    [("THE MAP", A, True)],
    [("One HTML file, rebuilt after each run: events as points, filters by date and type, a list of events.",
      T, False)],
    [("", T, False)],
    [("THE LOG", A, True)],
    [("Every step prints what it did to a log file; each run is also recorded in the database.", T, False)],
    [("", T, False)],
    [("COST", A, True)],
    [("A few minutes of CPU per day (12.5 for the first 257-feed run). Downloads only for the protest articles.",
      T, False)],
], 13, spacing=210000, name="Daily notes")

# ====================================================================== 18 NEXT
s = new_slide("WHAT COMES NEXT", "Open problems and next steps",
              notes=("The main open items. Retraining the headline filter is ready to deploy. The meeting-place model "
                     "was trained on the 321 older labelled articles and can now use all 1,092. The new feeds are "
                     "reviewed after a week of runs. Articles reporting several protests are studied in "
                     "multi-event_extraction/ and are not yet split by the daily run. All tests rest on a few hundred "
                     "hand-checked articles; more labels would tighten every number."))
story(s, [
    ("NEXT STEPS", ["· Test the retrained headline filter on new days", "· Retrain the meeting-place model "
                    "on all 1,092 articles", "· Drop new feeds with no protest news after a week",
                    "· Split articles that report several protests", "· One event per date for strike calendars"]),
    ("KNOWN LIMITS", ["· Test sets are small: 34-331 articles per question", "· Answer keys were checked by one "
                      "person (the AI assistant)", "· A rare surname or phrase can be taken for a town",
                      "· Past weekdays ('sabato' in a Tuesday article) resolve forward", "· The PC must be on"]),
    ("WHERE TO LOOK", ["pipeline/  the daily steps", "RSS/  feeds and feed search", "protest classifier/  type, dates",
                       "geocoding/  towns and streets", "event city/  town, meeting place",
                       "multi-event_extraction/  several protests in one article", "TODO.txt  open items"]),
])

prs.save(OUT)
print("saved", OUT, _n[0], "slides")
