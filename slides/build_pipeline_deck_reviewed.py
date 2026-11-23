"""Builds slides/pipeline_v3_reviewed.pptx: the project told as problem -> attempts -> solution.

    python slides/build_pipeline_deck_reviewed.py      (needs python-pptx, matplotlib, pandas, pillow; reads data/osint.db
                                                        for the example record, the maps and the daily chart; other
                                                        numbers are typed in here)
    DECK_FONT="Segoe UI" python slides/...             (preview with another font; the default is Bodoni MT, an Office
                                                        font: viewers without it substitute a wider sans, so every text
                                                        box is sized against a wide fallback font)

Second version of the deck (2026-11-23), rewritten after outside-reader feedback: product shown first, one reconciled
run, how the answer keys were made, real bar charts with the sample size and noise on the slide, limits stated.
"""
import os
import re
import sqlite3
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "pipeline_v3_reviewed.pptx"
DB = HERE.parent / "data" / "osint.db"
TOTAL = 17
FONT = os.environ.get("DECK_FONT", "Bodoni MT")   # Bodoni MT is an Office font; other viewers substitute a wider sans
SAFETY = 1.06                                       # measured against a wide fallback sans, so nothing overflows there
BG, PANEL, BORDER, TRACK = "0B0D12", "141820", "262D38", "1B222C"
T, M, D, A, G, R = "F2EEE6", "B9BFCA", "7A879A", "F5A623", "3DBE6A", "D4604A"
BASE = "566176"

try:
    from PIL import ImageFont
    _FB = {False: ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 100),
           True: ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 100)}
except Exception:                                   # no fallback font to measure with: skip the auto-fit
    _FB = None


def text_w(text, size, bold=False):
    """width in pt of `text` in the wide fallback font"""
    if _FB is None:
        return 0.0
    return _FB[bool(bold)].getlength(text) / 100.0 * size * SAFETY


def fit_size(texts, size, w_emu, bold=False, floor=0.72):
    """largest size (<= size) at which every text in `texts` fits on one line of width w_emu"""
    if _FB is None:
        return size
    if isinstance(texts, str):
        texts = [texts]
    w = w_emu / 12700.0
    need = max([text_w(t, size, bold) for t in texts] + [1.0])
    if need <= w:
        return size
    return max(size * floor, round(size * w / need * 2 - 0.5) / 2)


def wrap_count(paras, size, w_emu):
    w = w_emu / 12700.0
    n = 0
    for para in paras:
        words = []
        for t, c, b in para:
            words += [(x, b) for x in t.split(" ")]
        cur, lines = 0.0, 1
        for x, b in words:
            ww = text_w(x + " ", size, b)
            if cur + ww > w and cur > 0:
                lines += 1
                cur = ww
            else:
                cur += ww
        n += lines
    return n


def fit_box(paras, size, w_emu, h_emu, wrap, spacing, floor=0.72):
    """shrink `size` until the paragraphs fit the box (one line each when not wrapping)"""
    if _FB is None:
        return size
    sz = size
    while True:
        lh = (spacing / 12700.0) if spacing else sz * 1.2
        if wrap:
            ok = wrap_count(paras, sz, w_emu) * lh <= h_emu / 12700.0 + 3
        else:
            ok = all(sum(text_w(t, sz, b) for t, c, b in para) <= w_emu / 12700.0 for para in paras)
        if ok or sz <= size * floor:
            return sz
        sz -= 0.5


def set_font(r, size, bold, color):
    r.font.name, r.font.size, r.font.bold = FONT, Pt(size), bold
    r.font.color.rgb = rgb(color)
    rPr = r._r.get_or_add_rPr()
    latin = rPr.find(qn("a:latin"))
    for tag in ("a:ea", "a:cs"):
        el = rPr.makeelement(qn(tag), {"typeface": FONT})
        latin.addnext(el)
        latin = el


prs = Presentation()
try:                                                # theme fonts: anything without an explicit font follows too
    for _part in prs.part.package.iter_parts():
        if str(_part.partname).endswith("theme1.xml"):
            _b = _part.blob.decode("utf-8")
            _b = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*(")', r"\g<1>" + FONT + r"\g<2>", _b)
            _part._blob = _b.encode("utf-8")
except Exception:
    pass
prs.slide_width, prs.slide_height = Emu(12191695), Emu(6858000)
BLANK = prs.slide_layouts[6]
rgb = RGBColor.from_string
L, W = 457200, 11274552            # left margin, content width


def tb(slide, x, y, w, h, paras, size=14, spacing=None, wrap=True, align=PP_ALIGN.LEFT, name=None, fit=True):
    box = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    if name: box.name = name
    tf = box.text_frame; tf.word_wrap = wrap
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    paras = [[(line, T, False)] if isinstance(line, str) else line for line in paras]
    if fit:
        size = fit_box(paras, size, w, h, wrap, spacing)
    for i, line in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing: p.line_spacing = Emu(spacing)
        for text, color, bold in line:
            r = p.add_run(); r.text = text
            set_font(r, size, bold, color)
    return box


def put(slide, x, y, w, text, color=T, bold=False, size=14, align=PP_ALIGN.LEFT, h=330000, wrap=False, name="Cell"):
    return tb(slide, x, y, w, h, [[(text, color, bold)]], size, wrap=wrap, align=align, name=name)


def rect(slide, x, y, w, h, fill, name="Rect", line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(int(x)), Emu(int(y)), Emu(max(int(w), 1)), Emu(int(h)))
    s.name = name
    s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    if line: s.line.color.rgb = rgb(line); s.line.width = Emu(9525)
    else: s.line.fill.background()
    s.shadow.inherit = False
    return s


def panel(slide, x, y, w, h, name="Panel"):
    return rect(slide, x, y, w, h, PANEL, name, line=BORDER)


_n = [0]


def new_slide(section, title=None, kicker=None, notes="", strip=None):
    import re
    m_ = re.match(r"STEPS? (\d)(?:-(\d))?", section)
    if strip is None and m_:
        strip = list(range(int(m_.group(1)), int(m_.group(2) or m_.group(1)) + 1))
    _n[0] += 1
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(BG)
    tb(s, L, 256032, 4300000, 228600, [[(section, M, True)]], 11, name="Header")
    if strip:
        put(s, 4400000, 235000, 650000, "step", M, False, 11, align=PP_ALIGN.RIGHT, wrap=True, h=230000)
        for k in range(1, 9):
            on = k in strip
            c = s.shapes.add_shape(MSO_SHAPE.OVAL, Emu(5100000 + (k - 1) * 360000), Emu(190000), Emu(300000), Emu(300000))
            c.name = f"Step {k}"; c.shadow.inherit = False
            if on:
                c.fill.solid(); c.fill.fore_color.rgb = rgb(A); c.line.fill.background()
            else:
                c.fill.background(); c.line.color.rgb = rgb("3A4452"); c.line.width = Emu(9525)
            tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p_ = tf.paragraphs[0]; p_.alignment = PP_ALIGN.CENTER
            r_ = p_.add_run(); r_.text = str(k)
            set_font(r_, 11, True, BG if on else "9AA3B0")
    tb(s, 8988552, 256032, 2743200, 228600, [[(f"{_n[0]} / {TOTAL}", M, False)]], 11, align=PP_ALIGN.RIGHT,
       name="Slide counter")
    tb(s, L, 6419088, 7315200, 228600, [[("Protest events in Italian news · research project", M, False)]], 11,
       name="Footer")
    if title:
        rect(s, L, 600000, 56000, 400000, A, "Title bar")
        tb(s, L + 190000, 560000, W - 190000, 594360, [[(title, T, True)]], 26, name="Title")
    if kicker:
        tb(s, L, 1143000, W, 365760, [[(kicker, M, False)]], 14, name="Kicker")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def chart(slide, rows, top, vmin=0.0, vmax=1.0, rowh=290000, size=13, dec=2, label_w=4350000, plot_w=3100000,
          ticks=None, baseline=None, name="Chart"):
    """Dot plot: a stem from the axis start to a dot, an optional noise whisker, gridlines with tick labels.
    rows: (label, value, note, style[, noise]); style True = in use (amber), 'bad' = failed (red), 'base' = starting
    point (dim), False = compared (slate); (header, None, None, None) is a section line."""
    x0 = L + label_w
    size += 1
    lsize = min([size] + [fit_size(r[0], size, label_w - 100000, r[3] is True) for r in rows if r[1] is not None])
    nsize = min([size - 1] + [fit_size(r[2], size - 1, W - label_w - plot_w - 850000) for r in rows if r[2]])
    _gap = [rowh * 0.4 if (r[1] is None and k > 0) else 0 for k, r in enumerate(rows)]
    total = len(rows) * rowh + sum(_gap)
    if ticks is None:
        ticks = [round(vmin + i * 0.1, 2) for i in range(int(round((vmax - vmin) / 0.1)) + 1)]

    def X(v):
        return x0 + plot_w * (min(max(v, vmin), vmax) - vmin) / (vmax - vmin)
    for t_ in ticks:
        rect(slide, X(t_), top, 9525, total, TRACK, f"{name} grid")
        put(slide, X(t_) - 250000, top + total + 15000, 500000, f"{t_:g}", "9AA3B0", False, 11, align=PP_ALIGN.CENTER,
            wrap=True, h=200000, name=f"{name} tick")
    if baseline is not None:
        cn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Emu(int(X(baseline))), Emu(int(top)),
                                        Emu(int(X(baseline))), Emu(int(top + total)))
        cn.line.color.rgb = rgb("8A94A0"); cn.line.width = Emu(12700); cn.line.dash_style = MSO_LINE.DASH
    y = top
    for idx, row in enumerate(rows):
        y += _gap[idx]
        label, v, note, hi = row[:4]
        noise = row[4] if len(row) > 4 else None
        if v is None:
            tb(slide, L, y + 20000, W, rowh, [[(label, T, True)]], size, name=f"{name} header")
            y += rowh; continue
        col = A if hi is True else (R if hi == "bad" else (BASE if hi == "base" else D))
        tb(slide, L, y + 20000, label_w - 100000, rowh, [[(label, T if hi is True else M, hi is True)]], lsize,
           wrap=False, name=f"{name} label")
        cy = y + rowh / 2
        rect(slide, x0, cy - 6000, X(v) - x0, 12000, col if hi is True else "3A4452", f"{name} stem")
        if noise:
            lo_, hi_ = X(v - noise), X(v + noise)
            rect(slide, lo_, cy - 9525, hi_ - lo_, 19050, col, f"{name} whisker")
            rect(slide, lo_, cy - 55000, 12700, 110000, col, f"{name} cap")
            rect(slide, hi_, cy - 55000, 12700, 110000, col, f"{name} cap")
        d_ = 150000 if hi is True else 120000
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Emu(int(X(v) - d_ / 2)), Emu(int(cy - d_ / 2)), Emu(d_), Emu(d_))
        dot.name = f"{name} dot"; dot.fill.solid(); dot.fill.fore_color.rgb = rgb(col)
        dot.line.color.rgb = rgb(BG); dot.line.width = Emu(12700); dot.shadow.inherit = False
        tb(slide, x0 + plot_w + 90000, y + 20000, 700000, rowh, [[(f"{v:.{dec}f}", T, hi is True)]], size, wrap=False,
           name=f"{name} value")
        if note:
            tb(slide, x0 + plot_w + 850000, y + 20000, W - label_w - plot_w - 850000, rowh,
               [[(note, G if hi is True else M, False)]], nsize, wrap=False, name=f"{name} note")
        y += rowh
    return y


def story(slide, items, top=1645920, h=4389120, size=15):
    """Three columns of text. items: 3 x (heading, [lines])."""
    w, gap = 3566160, 297180
    size += 2
    _p = [[[(ln[1:] if ln.startswith("#") else ln, T, False)] for ln in lines] for head, lines in items]
    size = min(fit_box(pp, size, w - 365760, h - 731520, True, 210000) for pp in _p)
    for i, (head, lines) in enumerate(items):
        x = L + i * (w + gap)
        panel(slide, x, top, w, h, name=f"Story {i}")
        tb(slide, x + 182880, top + 164592, w - 365760, 320040, [[(head, A, True)]], 16)
        tb(slide, x + 182880, top + 548640, w - 365760, h - 731520,
           [[(ln[1:], A, True)] if ln.startswith("#") else
            ([(ln, T, False)] if not ln.startswith("·") else [("· ", A, False), (ln[1:].strip(), T, False)])
            for ln in lines], size, spacing=210000)


def facts(slide, rows, top=4937760, h=None, size=13, w=W):
    """Key / value rows on a panel (proportional font, so the two columns are separate text boxes)."""
    size += 1
    size = min([size] + [fit_size(v, size, w - 457200 - 1300000) for k, v in rows]
               + [fit_size(k, size, 1250000, True) for k, v in rows])
    rh = int(size * 1.5 * 12700)
    h = len(rows) * rh + 300000
    panel(slide, L, top, w, h, name="Facts panel")
    for i, (k, v) in enumerate(rows):
        y = top + 150000 + i * rh
        put(slide, L + 228600, y, 1250000, k, A, True, size, h=rh)
        put(slide, L + 228600 + 1300000, y, w - 457200 - 1300000, v, T, False, size, h=rh)


# ---- real numbers from the database, for the product slide -----------------------------------------------------
con = sqlite3.connect(DB)
ex = con.execute("select event_type, event_date, event_hour, comune, address, n_sources, title from events "
                 "where event_id = 1570").fetchone()
con.close()
EX_TYPE = {"manifestazione_corteo": "march or demonstration", "sciopero": "strike",
           "sitin_presidio_occupazione": "sit-in, picket or occupation"}.get(ex[0], ex[0])

def make_maps():
    """Dot maps of the events with a pin in Italy (no base map), drawn from the database."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    c = sqlite3.connect(DB)
    e = pd.read_sql("select event_id, lat, lon, precision from events", c)
    c.close()
    it = e[(e.lat.between(35.4, 47.2)) & (e.lon.between(6.5, 18.8))]
    ct, ad = it[it.precision == "city"], it[it.precision == "address"]
    tmp = Path(tempfile.gettempdir())
    # cover: every event as a small amber dot with a soft glow
    fig, ax = plt.subplots(figsize=(4.4, 5.4), dpi=220)
    fig.patch.set_alpha(0); ax.set_facecolor("none")
    for size_, alpha_ in [(70, .03), (28, .06), (9, .55)]:
        ax.scatter(it.lon, it.lat, s=size_, c="#F5A623", alpha=alpha_, lw=0)
    ax.set_aspect(1 / 0.74); ax.axis("off"); fig.tight_layout(pad=0)
    fig.savefig(tmp / "osint_cover_map.png", transparent=True); plt.close(fig)
    # slide 2: street pins filled, town pins hollow, the example event ringed
    fig, ax = plt.subplots(figsize=(4.6, 5.6), dpi=220)
    fig.patch.set_facecolor("#141820"); ax.set_facecolor("#141820")
    ax.scatter(ct.lon, ct.lat, s=11, facecolors="none", edgecolors="#7A879A", linewidths=.5, alpha=.9)
    ax.scatter(ad.lon, ad.lat, s=11, c="#F5A623", lw=0, alpha=.95)
    ex_ = e[e.event_id == 1570]
    ax.scatter(ex_.lon, ex_.lat, s=170, facecolors="none", edgecolors="#F2EEE6", linewidths=1.1)
    ax.set_aspect(1 / 0.74); ax.axis("off"); fig.tight_layout(pad=0.3)
    fig.savefig(tmp / "osint_event_map.png", facecolor=fig.get_facecolor()); plt.close(fig)
    return tmp / "osint_cover_map.png", tmp / "osint_event_map.png"


COVER_MAP, EVENT_MAP = make_maps()


# ====================================================================== 1 COVER
s = new_slide("OVERVIEW", notes=(
    "A system that reads Italian online news every day, finds articles about protests, strikes and sit-ins, and "
    "turns each one into a point on a map with its type, date, time and place. Three principles shaped it: free "
    "(no paid services, no GPU), fast (cheap steps first, a run takes minutes) and effective (it must catch the "
    "protests that matter and pin them right). The dots on the cover are the 1,244 events that have a pin in Italy. "
    "The following slides tell how each step was built: the problem, what was tried, and what was kept."))
s.shapes.add_picture(str(COVER_MAP), Emu(L + W - 3050000), Emu(330000), height=Emu(3750000))
tb(s, L, 1250000, 8000000, 1500000, [[("Mapping protests in Italy", T, True)], [("from the daily news", A, True)]], 42,
   spacing=560000)
tb(s, L, 2850000, 7600000, 1350000, [[("Every morning the system reads the headlines of 257 Italian news sites and "
   "movement blogs, keeps the protest news, works out what kind of protest it is, when and where it happens, and "
   "puts it on a map.", M, False)]], 17, spacing=270000)
_cov = [("What it delivers", "one record per protest: type · date · hour · town · street · map pin · sources"),
        ("How it runs", "one ordinary PC, every day at 08:00, no paid services, no GPU"),
        ("Principles", "free · fast · effective"),
        ("Status", "running since 29 October 2026 · on 23 November: 2,094 articles, 1,665 events")]
_cs = fit_size([v for k, v in _cov], 16, W - 2400000)
for i, (k, v) in enumerate(_cov):
    rect(s, L, 4450000 + i * 450000 - 40000, W, 9525, TRACK, "Cover rule")
    put(s, L, 4450000 + i * 450000, 2300000, k, A, True, _cs, h=400000)
    put(s, L + 2400000, 4450000 + i * 450000, W - 2400000, v, T, False, _cs, h=400000)

# ====================================================================== 2 WHAT IT DELIVERS
s = new_slide("WHAT YOU GET", "One record per protest, one dot on the map",
              "A real record from the database (a march announced for 5 December in Trieste) and every event pinned in Italy so far",
              notes=("The record shows what the system extracts from the articles: type, date, start time, town and "
                     "street, how many outlets reported it. This one was reported by three outlets and merged into one "
                     "event. The map shows the 1,244 events that have a pin in Italy: 446 with a street-level pin, 798 "
                     "with a town pin. 421 events have no pin: abroad, national, or no place given. The pins are "
                     "plotted on longitude and latitude without a base map. The 558 events stored before 11 November "
                     "came through the first headline model and were not re-scored."))
panel(s, L, 1645920, 7360920, 3108960, name="Record panel")
put(s, L + 228600, 1783080, 3000000, "A RECORD", A, True, 16)
for i, (k, v) in enumerate([("type", EX_TYPE), ("date", f"{ex[1]}  (Saturday)"), ("start", f"{int(ex[2]):02d}:00"),
                            ("town", ex[3]), ("street", ex[4]),
                            ("sources", f"{ex[5]} outlets reported it (merged into one event)"),
                            ("headline", "Manifestazione nazionale a Trieste per i diritti delle persone migranti")]):
    y = 2190000 + i * 330000
    put(s, L + 228600, y, 1400000, k, A, True, 16, h=330000)
    put(s, L + 1700000, y, 5400000, v, T, False, 15, h=330000 if k != "headline" else 600000, wrap=(k == "headline"))
facts(s, [("IN THE DB", "1,665 events from 2,094 articles, 29 Oct - 23 Nov"),
          ("PINS", "446 street + 798 town = 1,244 dots · 421 without a pin"),
          ("USE", "research base: where, when and what kind of protest happens")],
      top=4846320, size=13, w=7360920)
s.shapes.add_picture(str(EVENT_MAP), Emu(L + W - 3550000), Emu(1645920), height=Emu(4400000))
put(s, L + W - 3550000, 6060000, 3550000, "filled = street pin (446) · ring = town pin (798) · ringed white: this record",
    M, False, 11, align=PP_ALIGN.CENTER, wrap=True, h=380000)

# ====================================================================== 3 PROBLEM
s = new_slide("THE PROBLEM", "Where and when are people protesting today?",
              "Protest news is scattered over hundreds of local outlets, mixed with everything else",
              notes=("The question is simple; the obstacles are many small ones. Only 2 to 5% of headlines are about a "
                     "protest (on 22 November 93 of 2,850 new headlines). Articles name several towns. Dates are "
                     "written as 'sabato' or 'domani'. The same protest is reported by several outlets. Three "
                     "principles shaped every choice: free, fast and effective."))
story(s, [
    ("THE TASK", ["Read Italian news every day.", "", "For each protest, strike, sit-in or occupation: what kind, which "
                  "day, what time, which town, which street.", "", "Put it on a map and keep it for later analysis."]),
    ("WHY IT IS HARD", ["· Only about 1 headline in 30 is about a protest", "· Articles name several towns: the event's, "
                        "the union's, the minister's", "· 'Sabato', 'domani', 'ieri sera' instead of dates",
                        "· Ten outlets, one protest", "· Same town names exist in several regions"]),
    ("PRINCIPLES", ["#Free", "No paid services, no GPU: one ordinary PC.", "", "#Fast",
                    "Cheap steps first; a daily run takes minutes; nothing is downloaded twice.", "", "#Effective",
                    "Catch the protests that matter and pin them right: a wrong pin is worse than no pin."]),
])

_wx, _wy = L + 3566160 + 297180 + 182880, 4700000
for _i in range(30):
    rect(s, _wx + (_i % 10) * 215000, _wy + (_i // 10) * 215000, 170000, 170000, A if _i == 13 else "2F3948", "Waffle")
put(s, _wx, _wy + 3 * 215000 + 40000, 3100000, "1 protest headline in 30", M, False, 14, h=300000)

# ====================================================================== 4 THE CHAIN
s = new_slide("THE SOLUTION IN ONE PICTURE", "A chain of steps, cheapest first",
              "Run of 22 Nov (8 min) · counts: headlines until step 3, then articles · bar length is on a log scale",
              notes=("Each step only receives what the previous one let through, so the slow steps (downloading pages, "
                     "reading full text) run on 82 articles instead of 6,316 headlines. Headlines already seen on "
                     "earlier days are skipped before anything else: 2,850 of 6,316 were new. 'None' is a fourth "
                     "protest type: headlines judged not to be a protest after all. BERT is a language model that "
                     "reads whole sentences. The pin counts are per article; the 82 articles became 67 new events "
                     "because several outlets report the same protest. The numbers of 10 November, the first run with "
                     "257 feeds, were larger (4,667 new headlines, 252 articles, 226 events) because that run also "
                     "read the older items of the new feeds. Bar lengths use a log scale, otherwise the last steps "
                     "would be invisible next to the 6,316 headlines."))
import math
flow = [("1", "Read the news feeds", "257 RSS feeds", 6316, "6,316"),
        ("", "Skip what was seen before", "", 2850, "2,850 new"),
        ("2", "Is it about a protest?", "language model (BERT)", 93, "93"),
        ("3", "What kind? (or none)", "word patterns", 88, "88"),
        ("4", "Download the article", "text only, never twice", 82, "82"),
        ("5", "Which towns are named?", "name recognition", 82, "82"),
        ("6", "Which town is the protest in?", "headline, then a classifier", 82, "82"),
        ("7", "When?", "date and time rules", 82, "82"),
        ("8", "Where exactly?", "place list + BERT", 82, "82"),
        ("", "Store and map", "several outlets = 1 event", 67, "67 events")]
PW = 8500000
panel(s, L, 1600200, PW, 4480560, name="Flow panel")
px = L + 200000
c_num, c_step, c_how, c_bar = px, px + 380000, px + 3500000, px + 6050000
_ss = fit_size([f[1] for f in flow], 15, 3050000, True)
_hs = fit_size([f[2] for f in flow], 13, 2450000)
_cs2 = fit_size([f[4] for f in flow], 14, 900000, True)
bmax = 1050000
for i, (n, step, how, cnt, label) in enumerate(flow):
    y = 1720000 + i * 440000
    last = i == len(flow) - 1
    skip = n == "" and how == ""
    if n:
        put(s, c_num, y, 350000, n, A, True, 15, h=380000)
    put(s, c_step, y, 3100000, step, M if skip else T, not skip, _ss, h=380000)
    put(s, c_how, y + 10000, 2500000, how, M, False, _hs, h=380000)
    w_ = bmax * math.log10(cnt) / math.log10(6316)
    rect(s, c_bar, y + 5000, w_, 240000, A if (n == "2" or last) else "475266", "Funnel bar")
    put(s, c_bar + w_ + 70000, y, 1000000, label, G if last else (M if skip else T), last, _cs2, h=380000)
tb(s, L + PW + 200000, 1600200, W - PW - 200000, 4480560, [
    [("CHEAP STEPS FIRST", A, True)],
    [("2,850 new headlines became 82 downloads: headlines are filtered before any page is downloaded.", T, False)],
    [("", T, False)],
    [("NOTHING TWICE", A, True)],
    [("Every headline leaves a fingerprint, so each run reads only new headlines.", T, False)],
    [("", T, False)],
    [("MODELS ONLY WHEN NEEDED", A, True)],
    [("The language models load only if an earlier step left something for them.", T, False)],
    [("", T, False)],
    [("THAT DAY", A, True)],
    [("93 flagged, 5 typed 'none' → 88; 6 pages blocked or too short → 82 articles.", T, False)],
    [("Pins: 27 street, 38 town, 17 none.", T, False)],
], 13, spacing=205000, name="Flow notes")

# ====================================================================== 5 RESULTS AT A GLANCE
s = new_slide("RESULTS AT A GLANCE", "One score per step, on its own test set",
              "The method in use at every step, with its score and the number of test items (details on later slides)",
              notes=("One row per step: the method kept, its score, how many items it was scored on, and what the score "
                     "means. F1 combines precision and recall; 'share' is the fraction of items that were right. The "
                     "headline filter's F1 0.81 means about one flagged headline in five is not a protest and about one "
                     "real protest headline in five is missed (precision 0.82, recall 0.80 on 22-23 November). The "
                     "small bar next to each score runs from 0 to 1."))
panel(s, L, 1600200, W, 3566160, name="Glance panel")
rows = [("step", "method in use", "score", "", "n", "what the score means"),
        ("2  headline", "BERT, retrained", "F1 0.81", 0.81, "5,350", "1 flag in 5 wrong, 1 protest in 5 missed"),
        ("3  type", "words + shape rules", "F1 0.90", 0.90, "992", "picked among ~60 ideas, same data"),
        ("6  town", "headline, then classifier", "share 0.86", 0.86, "125", "articles naming 2+ towns"),
        ("7  date", "most-mentioned date", "share 0.84", 0.84, "201", "share with the exact right day"),
        ("7  time", "first 'ore / alle' time", "F1 0.63", 0.63, "208", "labels are often missing: a floor"),
        ("8  town pin", "place list + checks", "share 0.98", 0.98, "1,095", "0.7% of names in a wrong place"),
        ("8  street", "BERTino picks the place", "share 0.92", 0.92, "331", "only if the place is a candidate (81%)")]
gx = L + 200000
cw = [1450000, 2750000, 1400000, 1100000, 650000, 3350000]
cx = [gx]
for _w in cw[:-1]:
    cx.append(cx[-1] + _w + 40000)
_f = [fit_size([r[k] for r in rows[1:]], 15, cw[k], k in (0, 2)) for k in (0, 1, 2)] + [15,
      15, fit_size([r[5] for r in rows[1:]], 14, cw[5])]
for i, (a1, b1, c1, v1, d1, e1) in enumerate(rows):
    y = 1783080 + i * 420000
    hd = i == 0
    put(s, cx[0], y, cw[0], a1, M if hd else A, not hd, _f[0], h=400000)
    put(s, cx[1], y, cw[1], b1, M if hd else T, False, _f[1], h=400000)
    put(s, cx[2], y, cw[2], c1, M if hd else T, not hd, _f[2], h=400000)
    if not hd:
        rect(s, cx[3], y + 130000, cw[3], 130000, TRACK, "Score track")
        rect(s, cx[3], y + 130000, cw[3] * v1, 130000, A, "Score bar")
    put(s, cx[4], y, cw[4], d1, M, False, 15, align=PP_ALIGN.RIGHT, wrap=True, h=400000)
    put(s, cx[5] + 140000, y, cw[5] - 80000, e1, M, False, _f[5], h=400000)
facts(s, [("METRICS", "F1 = balance of precision and recall (slide 7) · share = fraction of items right · n = test items"),
          ("CHAIN", "each step only sees what the headline filter lets through")],
      top=5303520)

# ====================================================================== 5 BOOTSTRAP + SOURCES
s = new_slide("GETTING STARTED", "No labelled data at the start: examples, sources, training headlines",
              "Before any model could be trained the project needed examples, news sources and training headlines",
              notes=("An AI agent (Claude) searched the web daily for protest news and wrote structured records: source, "
                     "link, title, type, date, time, city, address. These records are the first answer key and showed "
                     "which outlets cover protests. Their RSS feeds became the daily input: 77 feeds, mostly national "
                     "and large regional papers, so small local protests and the calls published by movement radios, "
                     "blogs and unions were missing. Two searches added about 180 feeds (82 from a hand-made list of "
                     "movement and local sites, each checked for a working feed, and 101 from 81 Google News searches, "
                     "788 outlets found, 171 with a feed; some were found twice): 257 in total from 10 November. "
                     "Every feed was rated with the headline filter. The first run with all feeds read their older "
                     "items once, so the share of protest headlines it shows for the new feeds is inflated; feeds "
                     "without protest headlines after a week will be dropped. Not read: FAI, NO TAV Torino, Spinta dal "
                     "Bass, Rifondazione, Ultima Generazione and Resistenze have no feed; CARC and VicenzaToday refuse "
                     "the system's requests (it does not disguise itself); USB's feed stopped on 9 October. Because a "
                     "few hundred real examples are not enough to train a classifier, about 7,000 protest and "
                     "non-protest headlines were also written by a language model (synthetic data)."))
story(s, [
    ("1  REAL EXAMPLES", ["An AI agent searched the web every day for protests and wrote one record per article: "
                          "title, type, date, time, town, address.", "", "276 articles, merged into 235 distinct events.",
                          "", "They are the first answer key. Searches favour prominent protests, so they are easier "
                          "than the average daily article."]),
    ("2  SOURCES: 77 → 257 FEEDS", ["The outlets in those records gave 77 RSS feeds (machine-readable lists of new "
                                    "articles): mostly national papers.", "", "Added by search: about 180 feeds of "
                                    "movement sites, radios, unions and local outlets (a checked site list and 81 "
                                    "Google News searches).", "", "6 outlets have no feed, 2 block the system's "
                                    "requests (it is not disguised)."]),
    ("3  TRAINING DATA", ["A few hundred real protest headlines are too few to train on.", "",
                          "A language model wrote about 7,000 headlines in Italian news style (protests and "
                          "non-protests); ordinary headlines from the feeds added negatives.", "",
                          "Dates were masked, so the model cannot learn that a certain month means protest."]),
], h=3900000)

# ====================================================================== 6 TRUST
s = new_slide("HOW THE SCORES WERE MEASURED", "Labelled test sets, one for each question",
              "Every score is measured against labels made by an AI assistant reading each item, with written rules",
              notes=("All answer keys (headline labels, protest types, towns, dates, meeting places) were made by an AI "
                     "assistant reading each item; the same family of tools also wrote the synthetic training "
                     "headlines and produced the first example records. What was done to check the labels: strict "
                     "written rules; the labels where the model and the labeller disagreed were re-read (1 error in 70 "
                     "checked headlines); a second model (Haiku) labelled 1,488 headlines with a written guide and "
                     "agreed with the first labeller on 99% (kappa 0.96). F1 is used for protest headlines: precision "
                     "is the share of flagged headlines that really are protests, recall the share of real protest "
                     "headlines that were caught. Noise: with n test items a share around 0.85 has a 95% range of "
                     "roughly +-2*sqrt(0.85*0.15/n): 6 points for 125 articles, 5 for 200, 2 for 1,000."))
panel(s, L, 1600200, 6858000, 4572000, name="Test sets panel")
put(s, L + 228600, 1700000, 6000000, "THE TEST SETS", A, True, 16, h=330000)
tsets = [("step", "what was scored", "n", True),
         ("headline filter", "headlines, generous rules", "1,773", False),
         ("", "headlines 11 Nov, strict rules", "3,657", False),
         ("", "headlines 12 Nov, strict rules", "2,758", False),
         ("", "unseen 22-23 Nov, strict rules", "5,350", False),
         ("protest type", "headlines", "992", False),
         ("towns listed", "articles", "212", False),
         ("choose the town", "articles, cross-validated", "125", False),
         ("", "new articles from daily runs", "34", False),
         ("date, start time", "articles labelled", "286", False),
         ("", "scored: 201 dates · 208 times", "", False),
         ("town pin", "place names", "1,095", False),
         ("street, rules", "articles, pin within 1 km", "86", False),
         ("street, BERT", "newer articles", "331", False)]
for i, (a1, b1, c1, hd) in enumerate(tsets):
    y = 2060000 + i * 250000
    put(s, L + 228600, y, 2100000, a1, M if hd else A, False, 13, h=250000)
    put(s, L + 2400000, y, 3300000, b1, M if hd else T, False, 13, h=250000)
    put(s, L + 5400000, y, 1000000, c1, M if hd else T, False, 13, align=PP_ALIGN.RIGHT, wrap=True, h=250000)
put(s, L + 228600, 2060000 + 14 * 250000 + 50000, 6400000,
    "Training labels: first AI (16,051 headlines) + second AI with a guide (34,629). Test labels: first AI.", M, False,
    12, wrap=True, h=450000)
panel(s, 7529000, 1600200, 4203552, 1900000, name="Checks panel")
tb(s, 7711880, 1737360, 3840000, 1900000, [
    [("HOW LABELS WERE CHECKED", A, True)],
    [("· Of 70 headlines where model and labeller disagreed, re-read: 1 labeller error", T, False)],
    [("· A second AI, given the written guide, labelled 1,488 headlines (170 protest): 99% agreement, kappa 0.96 (agreement beyond chance)", T, False)],
], 14, spacing=225000, name="Checks")
panel(s, 7529000, 3620000, 4203552, 2552000, name="Read panel")
tb(s, 7711880, 3757000, 3840000, 2350000, [
    [("HOW TO READ A SCORE", A, True)],
    [("F1 = balance of two questions: of the real protests, how many were caught (recall); of those flagged, how many "
      "were real (precision). 1.0 = perfect.", T, False)],
    [("Generous rules: anything that may be a protest counts. Strict: statements, petitions and threats do not.", T, False)],
    [("Noise: 125 articles ≈ ±6 points, 1,000 ≈ ±2: smaller gaps are not wins.", T, False)],
], 13, spacing=205000, name="Read")

# ====================================================================== 8 HEADLINE FILTER
s = new_slide("STEP 2 · IS THIS HEADLINE ABOUT A PROTEST?", "A language model reads every headline",
              "An Italian BERT model (a language model that reads a sentence in context) scores each headline from 0 to 1",
              notes=("BERT is a language model that reads a sentence in context. The Italian version was fine-tuned on "
                     "about 7,000 synthetic headlines plus ordinary news headlines. A headline counts as protest news "
                     "above 0.7. On the first test set (208 real protest headlines found by the search agent, and 754 "
                     "ordinary news headlines) it looked almost perfect, but the agent's headlines are the easy, "
                     "prominent ones. The next slide shows what happened on the real daily feeds."))
story(s, [
    ("THE PROBLEM", ["About 6,000 headlines sit in the feeds each day, 2,500-6,000 of them new; 2 to 5% are protest news (10% on a strike day).", "",
                     "Keyword lists fail both ways: 'occupazione' is also employment, 'presidio' also a hospital; many "
                     "protest headlines use none of the obvious words."]),
    ("WHAT WE BUILT", ["An Italian BERT model, fine-tuned on about 7,000 synthetic headlines plus ordinary news "
                       "headlines.", "", "Headline in, protest score out. Kept above 0.7.", "",
                       "About 25 ms per headline on the CPU: the whole day's feed in about two minutes."]),
    ("FIRST TEST", ["208 real protest headlines (found by the search agent) and 754 ordinary ones:", "",
                    "· 97% of protest headlines caught", "· 1.2% of ordinary headlines wrongly flagged", "",
                    "Too good to be true: those are the easy ones. Of 6,000 real headlines about 180 are protests: 175 caught, plus 1.2% of the other 5,820 = 70 wrong flags (precision 0.71)."]),
], h=3560000)

import random as _rnd
_r = _rnd.Random(7)
_hot = set(_r.sample(range(300), 9))
for _i in range(300):
    rect(s, L + _i * 37500, 5400000, 15000, 330000, A if _i in _hot else "2F3948", "Haystack tick")
put(s, L, 5800000, W, "a day's 6,000 headlines (one tick = 20): about 180 are protests", M, False, 14, h=300000)

# ====================================================================== 9 HEADLINE RESULTS
s = new_slide("STEP 2 · CHECKED ON REAL DAILY HEADLINES", "First model: 0.52 on real headlines; retrained: 0.77-0.81",
              "F1 for protest headlines at threshold 0.7  ·  labels differ between the two panels: compare only inside a panel",
              notes=("Headlines were labelled by an AI reader from the title only. The right-hand panel uses generous "
                     "rules (anything that may be about a protest counts); the left-hand panel uses stricter rules "
                     "(statements, petitions and threats of protest do not count), so the numbers of the two panels "
                     "are not comparable. Cheaper models were trained on the old data plus half of the new headlines "
                     "and tested on the other half. Retraining: the same BERT model was trained further on real "
                     "labelled headlines plus synthetic ones. Test 11 November: trained on 9-10 November, false alarms "
                     "fell from 112 to 24, misses rose from 12 to 15 (of 80). Later days, never seen: 12 November F1 "
                     "0.56 to 0.81, the evening of 11 November 0.65 to 0.81. The model in use since 23 November was "
                     "trained on 50,680 real headlines (34,629 of them labelled with a written guide by a second AI) "
                     "plus 7,090 synthetic, about 13.5% protest; it was tested on 22-23 November, days it had not seen "
                     "(5,350 headlines, 149 protest): 0.81 against 0.77 for the model before it (95% range of the gain "
                     "+0.00 to +0.08). XGBoost (word statistics) on the 34,629 headlines of 12-23 November scored 0.80 "
                     "against 0.84 for the BERT model before it."))
put(s, L, 1560000, 1700000, "0.52", R, True, 60, h=900000)
put(s, L + 2000000, 1640000, 800000, "→", M, False, 44, h=700000)
put(s, L + 2900000, 1560000, 2200000, "0.77", A, True, 60, h=900000)
put(s, L + 4950000, 1650000, 2200000, "F1 on 11 Nov headlines: October model → retrained on 9-10 Nov",
    M, False, 14, wrap=True, h=700000)
pairs = [("11 Nov · n 3,657", 0.523, 0.769, R, "112 → 24 false alarms"),
         ("12 Nov · n 2,758", 0.563, 0.81, R, "unseen day"),
         ("22-23 Nov · n 5,350", 0.772, 0.811, D, "model of 11 Nov → model in use")]
ax0, axw, avmin, avmax = L + 2250000, 4300000, 0.4, 0.9


def AX(v):
    return ax0 + axw * (v - avmin) / (avmax - avmin)


top9 = 2650000
for t_ in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    rect(s, AX(t_), top9, 9525, 3 * 420000, TRACK, "grid")
    put(s, AX(t_) - 250000, top9 + 3 * 420000 + 10000, 500000, f"{t_:g}", "9AA3B0", False, 11, align=PP_ALIGN.CENTER,
        wrap=True, h=200000)
for i, (lab, v0, v1, c0, note) in enumerate(pairs):
    y = top9 + i * 420000
    put(s, L, y + 5000, 2200000, lab, T, False, 15, h=250000)
    put(s, L, y + 215000, 2200000, note, M, False, 13, h=210000)
    rect(s, AX(v0), y + 200000 - 12700, AX(v1) - AX(v0), 25400, "4A5466", "Dumbbell link")
    for v_, c_, big in [(v0, c0, False), (v1, A, True)]:
        d_ = 190000 if big else 160000
        o = s.shapes.add_shape(MSO_SHAPE.OVAL, Emu(int(AX(v_) - d_ / 2)), Emu(int(y + 200000 - d_ / 2)), Emu(d_), Emu(d_))
        o.fill.solid(); o.fill.fore_color.rgb = rgb(c_); o.line.color.rgb = rgb(BG); o.line.width = Emu(12700)
        o.shadow.inherit = False
    put(s, AX(v0) - 640000, y + 55000, 560000, f"{v0:.2f}", c0, False, 14, align=PP_ALIGN.RIGHT, wrap=True, h=300000)
    put(s, AX(v1) + 120000, y + 55000, 600000, f"{v1:.2f}", T, True, 15, h=300000)
put(s, L + 7200000, 1560000, 4000000, "CHEAPER MODELS  (n = 1,773, generous labels)", T, True, 14, h=300000)
for i, (lab, v, note, hi) in enumerate([("BERT, October version", 0.824, "25 ms", True),
                                        ("small sentence model", 0.779, "7-13 ms", False),
                                        ("word statistics", 0.752, "under 1 ms", False),
                                        ("static word vectors", 0.742, "0.1 ms", False)]):
    y = 1960000 + i * 330000
    put(s, L + 7200000, y, 2100000, lab, T if hi else M, hi, 14, h=300000)
    x0_, w_ = L + 9300000, 1100000
    rect(s, x0_, y + 150000 - 6000, w_ * (v - 0.7) / 0.15, 12000, "3A4452", "stem")
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Emu(int(x0_ + w_ * (v - 0.7) / 0.15 - 55000)), Emu(y + 95000), Emu(110000), Emu(110000))
    o.fill.solid(); o.fill.fore_color.rgb = rgb(A if hi else D); o.line.fill.background(); o.shadow.inherit = False
    put(s, x0_ + w_ + 60000, y, 700000, f"{v:.2f}", T, hi, 14, h=300000)
facts(s, [("TRIED", "faster models (right) and XGBoost (12-23 Nov, 34,629 headlines: 0.80 vs 0.84 for BERT): none reaches BERT"),
          ("DECIDED", "keep BERT and retrain on real headlines: +0.25 on unseen days (11, 12 Nov) is far outside the noise; 22-23 Nov +0.04 (+0.00 to +0.08)"),
          ("IN USE", "22-23 Nov (149 protest in 5,350): precision 0.82, recall 0.80; threshold 0.7, F1 moves 0.02 over 0.3-0.9"),
          ("CAUTION", "0.82 (generous labels) is not comparable with 0.52 (strict labels); 0.52 → 0.77 compares the same strict labels")],
      top=4750000, size=12)

# ====================================================================== 10 TYPE
s = new_slide("STEP 3 · WHAT KIND OF PROTEST?", "March, strike or sit-in: decided from the headline",
              "Average F1 over the four classes  ·  n = 992 real headlines  ·  whiskers: noise about ±2 points  ·  axis starts at 0.7",
              notes=("Four classes: march or demonstration, strike, sit-in / picket / occupation, and 'none' (the "
                     "headline is not a protest after all). The type is decided from the headline, before downloading "
                     "anything, so headlines judged 'none' cost nothing more. About sixty ideas were tested; the winner "
                     "was chosen on these 992 headlines, so its 0.90 is slightly optimistic. The winner adds two "
                     "simple models: word statistics, and fourteen 'event shape' detectors, small pattern rules that "
                     "look at how the event is described (a duration, a route, a fixed place, people camping...). A "
                     "fine-tuned BERT was not better and 100 times slower."))
chart(s, [
    ("word statistics + event-shape detectors", 0.901, "0.3 ms", True, .02),
    ("event-shape detectors alone", 0.890, "", False, .02),
    ("word statistics alone", 0.867, "", False, .02),
    ("fine-tuned BERT", 0.849, "40 ms: too slow for the gain", False, .02),
    ("keyword rules", 0.795, "starting point", "base", .02),
], top=1645920, vmin=0.7, vmax=1.0, ticks=[.7, .75, .8, .85, .9, .95, 1.0], size=14, rowh=330000)
facts(s, [("PROBLEM", "'corteo', 'sciopero', 'presidio' overlap; many headlines name no type at all"),
          ("IDEA", "describe the event's shape: how long, where it moves, where it stays, who takes part"),
          ("EFFECT", "the type step also removes non-protests before download: 29 Oct, 216 flagged → 143 kept"),
          ("CAVEAT", "winner chosen among about sixty ideas on the same 992 headlines: 0.90 is a little optimistic"),
          ("CLASSES", "march or demonstration · strike · sit-in, picket or occupation · none (not a protest)"),
          ("PROTEST", "a collective public action making a claim; statements, petitions and charity walks do not count")],
      top=3900000)
# ====================================================================== 11 TOWN (method + results)
s = new_slide("STEPS 5-6 · WHICH TOWN IS THE PROTEST IN?", "Headline first, then classifier: town accuracy 0.73 → 0.86",
              "Share of articles where the chosen town is the protest's town  ·  articles naming 2+ towns  ·  whiskers: noise  ·  axis starts at 0.5",
              notes=("Listing the towns: two ways were compared on 212 labelled articles. GLiNER is a neural model that "
                     "recognises names of places and people in context; it is the default (about 1.2 s per article). "
                     "The alternative looks every capitalised word up in the official list of Italian municipalities, "
                     "with rules against street names and common words. On 212 articles both find the protest's town "
                     "in the list 85% of the time (list recall, on a different set from the 125 below); the lookup is "
                     "about 100 times faster, and a comparison on a week of daily articles is planned before switching. "
                     "Choosing: until November the system took the first town named in the article body: right 73% of "
                     "the time on articles with two or more towns. Two published studies guided the new method: Tanev "
                     "and De Longueville (CASE workshop 2023) classify each place mention as main or secondary from the "
                     "ten words around it; Gritta and colleagues (2019) show that many place names in news stand for "
                     "something else, like 'Rome' for the government. Upper block: 125 labelled articles, each scored "
                     "by a model trained on the other articles (cross-validation); the winner was chosen among five "
                     "variants on the same articles, so 0.86 is slightly optimistic. Lower block: 34 articles from the "
                     "daily runs, labelled before any method was scored (noise about 10 points). The kilometres "
                     "column is the average distance between the chosen town and the true one, as Gritta et al. "
                     "recommend; it is pulled up by a few wrong-region cases. Choosing the largest town, a strong rule "
                     "in other studies, fails because many protests happen in small towns."))
chart(s, [
    ("125 LABELLED ARTICLES", None, None, None),
    ("headline town, else classifier", 0.856, "45 km off on average", True, .06),
    ("classifier alone", 0.840, "49 km  (same within noise)", False, .06),
    ("first town in the text (old rule)", 0.728, "97 km", "base", .06),
    ("largest town named", 0.592, "114 km", "bad", .06),
    ("34 NEW ARTICLES FROM THE DAILY RUNS", None, None, None),
    ("headline town, else classifier", 0.912, "13 km", True, .10),
    ("first town in the text (old rule)", 0.765, "76 km", "base", .10),
], top=1600200, vmin=0.5, vmax=1.0, ticks=[.5, .6, .7, .8, .9, 1.0], size=13, rowh=290000)
facts(s, [("1 LIST", "GLiNER (neural, 1.2 s) or a municipality lookup (0.01 s): both list the true town for 85% of 212 articles"),
          ("WHY", "'Workers from Valdagno protest at the Valentino shop in Venice' names 3 towns; the first one is right 73%"),
          ("2 CHOOSE", "headline town wins; else score each mention: the 10 words around it, repeats, position, town size"),
          ("DISTANCE", "km = average distance between the chosen and the true town; a few wrong-region picks raise it")],
      top=4560000, size=12)
# ====================================================================== 12 DATE (method + results)
s = new_slide("STEP 7 · WHEN?", "A simple rule matches trained rankers on dates; start time is weak",
              "Share with the exact right day (n = 201)  ·  start time: F1 (n = 208)  ·  whiskers: noise ±5 points  ·  axis starts at 0.2",
              notes=("A set of text patterns lists every date and clock time in the headline and text, and turns words "
                     "like 'sabato' or 'domani' into calendar dates using the publication date. The right date is among "
                     "these candidates, or is the publication day, for 97% of articles (an upper bound for any "
                     "picking method), so the methods only differ in which candidate they pick. Publication times in "
                     "feeds are in universal time; they are converted to Italian time first, otherwise 'oggi' in a "
                     "late-evening article points to the wrong day. Twenty-two ways of picking the date and sixteen for "
                     "the start time were compared (the winner was chosen on the same articles, so its score is a "
                     "little optimistic). Trained ranking models (they score each candidate date from its words and "
                     "position) and combinations of them gain at most two points on dates and one on times, within the "
                     "noise, at 30 to 50 times the cost. The neural name finder used in the previous version of the "
                     "project (it was asked to tag dates) took a second per article and was less accurate, so it was "
                     "dropped. Half of the remaining date errors are strike calendars that list many dates; on "
                     "articles about one protest the right day is found 91% of the time. Many labelled articles lack a "
                     "start time although the text gives one, so the time score is underestimated."))
chart(s, [
    ("DATE", None, None, None),
    ("three trained rankers combined", 0.856, "36 ms", False, .05),
    ("one trained ranker", 0.851, "6 ms", False, .05),
    ("most-mentioned date (rule)", 0.836, "under 1 ms", True, .05),
    ("first explicit date", 0.761, "", False, .05),
    ("publication date", 0.308, "starting point", "base", .05),
    ("START TIME", None, None, None),
    ("three trained rankers combined", 0.640, "17 ms", False, .05),
    ("first 'ore / alle / dalle' time (rule)", 0.627, "under 1 ms", True, .05),
    ("neural name finder (older version)", 0.424, "1 s: dropped", "bad", .05),
], top=1600200, vmin=0.2, vmax=1.0, ticks=[.2, .4, .6, .8, 1.0], size=13, rowh=270000, baseline=0.97)
facts(s, [("1 FIND", "patterns list every date and clock time; 'sabato', 'domani' are resolved from the publication date"),
          ("2 PICK", "date: most mentioned between the day before publication and two months after; time: first 'ore / alle'"),
          ("CEILING", "dashed line: the right date is among the candidates for 97% of articles, the most any picker can reach"),
          ("ERRORS", "half of date errors are strike calendars (5-16 dates); labelled start times are often missing")],
      top=4900000, size=12)
# ====================================================================== 15 TOWN PIN
s = new_slide("STEP 8 · WHERE EXACTLY? THE TOWN", "Offline place list: 0.98 and instant; old online search: 0.59",
              "n = 1,095 place names  ·  share placed in the right town  ·  (share in a wrong place)  ·  whiskers: ±1.5 points  ·  axis starts at 0.5",
              notes=("The test set holds every town candidate from 209 labelled articles (districts, hamlets, foreign "
                     "cities, junk), the towns of the seed events, and synthetic names with a known region. The "
                     "previous version of the project asked the online OpenStreetMap search (Nominatim) for 'name, "
                     "Italia': it put 16% of names in the wrong place. The chosen method uses GeoNames, a free list of "
                     "71,000 Italian places, offline: municipalities first, then provincial seats, districts and "
                     "hamlets only with supporting evidence in the article. The top rows differ by under a point, which "
                     "is within noise: the choice among them rests on speed and on the wrong-place rate."))
chart(s, [
    ("place list + safety checks + context", 0.980, "(0.7% wrong)  under 1 ms", True, .015),
    ("same, online search when unsure", 0.980, "(1.1%)  170 ms", False, .015),
    ("place list + village check", 0.974, "(1.3%)", False, .015),
    ("exact municipality name only", 0.963, "(0.6%)  misses districts", False, .015),
    ("place list + online search, unchecked", 0.941, "(5.2%)", False, .015),
    ("online search 'name, Italia' (old)", 0.586, "(16.1%)  0.6 s", "bad", .015),
    ("any place with that name, largest", 0.567, "(42.6%)", "bad", .015),
], top=1645920, vmin=0.5, vmax=1.0, ticks=[.5, .6, .7, .8, .9, 1.0], size=13, rowh=310000)
facts(s, [("TRAPS", "'Brescia' is also a province (centre 30 km off) · Italy has hamlets called Parigi and Calabria"),
          ("RULES", "municipality > provincial seat > district > hamlet; districts and hamlets need evidence"),
          ("CONTEXT", "a province or region named in the article breaks ties between towns with the same name")],
      top=4260000)
put(s, L, 5380000, 1900000, "0.98", A, True, 46, h=800000)
put(s, L + 1750000, 5560000, 3300000, "offline place list: right town", T, False, 16, h=400000)
put(s, L + 5800000, 5380000, 1900000, "0.59", R, True, 46, h=800000)
put(s, L + 7550000, 5560000, 3600000, "online search, first version", M, False, 16, h=400000)

# ====================================================================== 16 STREET
s = new_slide("STEP 8 · WHERE EXACTLY? THE STREET", "Street pins: safe hand-set rules first, then a BERT model picks",
              "Two tests, not comparable: rules = pin within 1 km (86 articles) · BERT = chosen candidate is the real place (331)",
              notes=("A town pin is within 1 km of the real meeting point only a third of the time. Street candidates "
                     "come from text patterns (a street word plus a name, or a public building) and from GLiNER, asked "
                     "for squares, addresses and buildings; the real meeting place is among the candidates in 81% of "
                     "articles. First version: each candidate scored by hand-set rules; the best is looked up online "
                     "and kept only if the search puts it inside the chosen town. Each safety rule gives up a few right "
                     "street pins to avoid wrong ones. Now: BERTino, a small Italian BERT, reads each candidate marked "
                     "in its 30 words of context, with the headline. 1,092 articles were read by hand to mark the "
                     "meeting place. Trained on older articles, tested on 331 newer ones where the real place is among "
                     "the candidates. Adding 2,000 synthetic articles helps BERT, while it hurts the regression. The "
                     "two blocks use different metrics and test sets and cannot be compared. Because candidates "
                     "cover 81% of articles, roughly three in four articles with a meeting place get the right street "
                     "(an estimate, not a measurement). It replaced the rules in the daily run on 10 November: 74 of "
                     "252 articles got a street pin (rules before: 38 of 338). Neural networks trained from scratch "
                     "were no better (appendix)."))
chart(s, [
    ("FIRST VERSION: HAND-SET RULES  (pin within 1 km; wrong pins in brackets)", None, None, None),
    ("best-scored street mention", 0.721, "(12.8%)", False, .09),
    ("first street mention", 0.674, "(17.4%)", False, .09),
    ("best-scored, skipped when unsure", 0.674, "(8.1%)", False, .09),
    ("... and town named nearby", 0.628, "(4.7%)  used until 9 Nov", False, .09),
    ("town centre only", 0.337, "(0%)  starting point", "base", .09),
    ("DIFFERENT TEST AND METRIC: A BERT MODEL PICKS THE CANDIDATE (331 articles)", None, None, None),
    ("BERTino (small Italian BERT), real + synthetic", 0.921, "0.4 s per article", True, .03),
    ("BERTino, real articles only", 0.894, "", False, .03),
    ("word window + logistic regression", 0.858, "1 ms per article", False, .03),
], top=1600200, vmin=0.3, vmax=1.0, ticks=[.3, .4, .5, .6, .7, .8, .9, 1.0], size=13, rowh=285000)
facts(s, [("CANDIDATES", "street patterns + GLiNER places: the real meeting place is among them in 81% of articles"),
          ("GAIN", "BERTino over the regression +6.3 points (95% range +3 to +10)"),
          ("ESTIMATE", "0.92 x 0.81 (candidate coverage) = about 0.75 of articles with a meeting place"),
          ("PIN RATE", "street pins per article, first runs: rules 38 of 338 (11%) → BERTino 74 of 252 (29%)")],
      top=4950000, size=12)
# ====================================================================== 17 STORE + DAILY
s = new_slide("REMEMBERING AND RUNNING EVERY DAY", "One database, one record per protest, a run every morning",
              "A Windows scheduled task starts the run at 08:00; if the PC was off it runs at the next start-up",
              notes=("Everything is kept in a single local file (SQLite), so later improvements can be re-run on "
                     "history. Rejected headlines leave only a short fingerprint, deleted after 14 days (and, since 9 "
                     "November, their title and score are kept for retraining). Protest articles keep their full text. "
                     "When several outlets report the same protest they are merged into one event: same town, dates at "
                     "most one day apart, both dates written in the articles, and titles sharing enough words. A "
                     "first, looser rule merged unrelated Milan and Rome protests and was tightened after the first "
                     "full run; the merge rule has not been scored against labels. Some days have two runs (re-runs "
                     "after a change); counts are summed per day. 20 November was the general strike. No run between "
                     "4 and 8 November: the PC was off; two runs were cut off by a shutdown and their articles were "
                     "recovered afterwards. The column chart counts new events by the day they were first stored."))
import datetime as _dt
_c = sqlite3.connect(DB)
_per = dict(_c.execute("select substr(first_seen, 1, 10), count(*) from events group by 1").fetchall())
_c.close()
_days = [_dt.date(2026, 10, 29) + _dt.timedelta(days=i) for i in range(26)]
_vals = [_per.get(d.isoformat(), 0) for d in _days]
put(s, L, 1560000, 6300000, "NEW EVENTS PER DAY, 29 OCT - 23 NOV", T, True, 15, h=300000)
cx0, cy0, cw, ch = L + 420000, 1900000, 5880000, 1450000
vmax_ = max(_vals)
bw = cw / len(_days)
for i, (d, v) in enumerate(zip(_days, _vals)):
    h_ = ch * v / vmax_
    strike = d == _dt.date(2026, 11, 20)
    rect(s, cx0 + i * bw + bw * 0.12, cy0 + ch - h_, bw * 0.76, max(h_, 12000), A if strike else "3A4452", "Day column")
put(s, cx0 + (22 * bw) - 1700000, cy0 - 40000, 2700000, f"20 Nov · general strike · {_vals[22]}", A, True, 12,
    align=PP_ALIGN.RIGHT, wrap=True, h=300000)
put(s, cx0 + 6 * bw, cy0 + ch - 330000, 5 * bw + 400000, "PC off", M, False, 11, align=PP_ALIGN.CENTER, wrap=True,
    h=250000)
rect(s, cx0, cy0 + ch, cw, 9525, "3A4452", "Axis")
for _t in range(0, int(vmax_) + 1, 50):
    _yy = cy0 + ch - ch * _t / vmax_
    if _t:
        rect(s, cx0, _yy, cw, 6350, TRACK, "Day grid")
    put(s, L, _yy - 110000, 380000, str(_t), "9AA3B0", False, 11, align=PP_ALIGN.RIGHT, wrap=True, h=220000)
for lab, i in [("29 Oct", 0), ("5 Nov", 7), ("12 Nov", 14), ("19 Nov", 21)]:
    put(s, cx0 + i * bw, cy0 + ch + 30000, 600000, lab, "9AA3B0", False, 11, h=220000)
cols = [("", 0, 1500000, PP_ALIGN.LEFT), ("new headlines", 1500000, 1500000, PP_ALIGN.RIGHT),
        ("protest", 3000000, 900000, PP_ALIGN.RIGHT), ("articles", 3900000, 900000, PP_ALIGN.RIGHT),
        ("events", 4800000, 1000000, PP_ALIGN.RIGHT)]
days = [("17 Nov", "3,787", "117", "98", "82"), ("18 Nov", "5,539", "217", "183", "142"),
        ("19 Nov", "5,942", "233", "193", "123"), ("20 Nov  strike", "3,774", "363", "313", "182"),
        ("21 Nov", "2,956", "170", "143", "97"), ("22 Nov", "2,850", "93", "82", "67"),
        ("23 Nov", "2,502", "58", "40", "34")]
ty = 3850000
for j, (name, x0, w0, al) in enumerate(cols):
    put(s, L + x0, ty, w0, name, M, False, 12, align=al, wrap=True, h=240000)
for i, row in enumerate(days):
    y = ty + 250000 + i * 235000
    hl = "strike" in row[0]
    for j, (name, x0, w0, al) in enumerate(cols):
        put(s, L + x0, y, w0, row[j], A if hl else (M if j == 0 else T), hl, 13, align=al, wrap=True, h=230000)
put(s, L, 5900000, 6300000, "protest = headlines flagged · articles = pages saved · events = after merging · 23 Nov: morning runs only",
    M, False, 11, h=220000)
panel(s, 6985000, 1600200, 4746752, 4480560, name="Store panel")
tb(s, 7167880, 1783080, 4381000, 4200000, [
    [("EVERY RUN", A, True)],
    [("4 to 10 minutes on one PC; pages are downloaded only for protest articles.", T, False)],
    [("", T, False)],
    [("NEVER TWICE", A, True)],
    [("Each headline leaves a fingerprint; seen headlines are skipped next day. Failed downloads are retried; blocked "
      "pages are not.", T, False)],
    [("", T, False)],
    [("SAME PROTEST, ONE EVENT", A, True)],
    [("Same town, dates at most a day apart, titles sharing words. A looser first rule merged unrelated protests; "
      "it was tightened.", T, False)],
    [("", T, False)],
    [("KEPT FOR LATER", A, True)],
    [("Protest articles keep their text; every headline keeps its score, so each step can be re-run and retrained.",
      T, False)],
], 14, spacing=215000, name="Store notes")

# ====================================================================== 20 APPENDIX NEURAL NETS
s = new_slide("APPENDIX · DO BIGGER NETWORKS HELP?", "Neural nets trained from scratch: no real gain",
              "Best of 20-80 settings per kind of model  ·  own split: street numbers do not compare with 0.92 on slide 14  ·  noise ±3-6",
              notes=("Both classifiers that choose among candidates (which town, which street) are logistic "
                     "regressions on hand-made features. They were compared with feed-forward networks (1 to 4 layers, "
                     "16 to 1,024 units) and recurrent networks (GRU and LSTM reading the words around the candidate), "
                     "with a random search over learning rate, dropout, epochs and sizes, then a grid of depth and "
                     "width. Scores are the best tuning scores (the settings were chosen on the same split, so they "
                     "are slightly optimistic) on a different split from the street slide, so the street numbers are "
                     "not comparable with 0.921. On the town a GRU gains 2 articles of 125; on the street nothing "
                     "beats the regression clearly."))
chart(s, [
    ("WHICH TOWN (125 ARTICLES)", None, None, None),
    ("logistic regression", 0.848, "0.3 s to train  (in use)", True, .06),
    ("feed-forward network", 0.856, "3 s", False, .06),
    ("recurrent network (GRU)", 0.864, "10-40 s", False, .06),
    ("WHICH STREET (224 ARTICLES)", None, None, None),
    ("logistic regression", 0.929, "0.1 s to train", False, .04),
    ("feed-forward network", 0.935, "4 s", False, .04),
    ("recurrent network (GRU)", 0.895, "11 s", False, .04),
], top=1645920, vmin=0.75, vmax=1.0, ticks=[.75, .8, .85, .9, .95, 1.0], size=13, dec=3, rowh=310000)
facts(s, [("SIZE", "64 units per layer is best; 16 is too few, 1,024 overfits; more layers do not help"),
          ("WHY", "about 1,000 labelled examples: the hand-made features already carry most of the signal"),
          ("DECIDED", "keep the regressions; gains come from more labels or a pretrained model (BERTino)")],
      top=4650000)
# ====================================================================== 21 APPENDIX GLOSSARY
s = new_slide("APPENDIX · TERMS", "Terms used in this deck",
              notes="Plain-language definitions of the terms that appear on the slides.")
story(s, [
    ("MODELS", ["BERT: a language model that reads a sentence in context; BERTino is a small Italian version",
                "GLiNER: a neural model that tags names of places and people in text",
                "Logistic regression: a simple classifier on hand-made features",
                "Ranker: a model that scores each candidate and picks the best",
                "GRU: a recurrent neural network that reads words in order",
                "SetFit: few-shot sentence classifier · XGBoost: boosted decision trees"]),
    ("DATA", ["RSS feed: a machine-readable list of an outlet's new articles",
              "Synthetic data: examples written by a language model, not found in the news",
              "Fine-tuning: training a pretrained model further on your own labelled examples",
              "Gazetteer: a list of place names with coordinates (GeoNames)",
              "Masking: hiding dates so the model cannot use them",
              "Generous / strict rules: how widely 'protest' was read when labelling"]),
    ("MEASURES", ["Precision: of the items flagged, the share that were right",
                  "Recall: of the right items, the share that were caught",
                  "F1: one number from precision and recall; 1.0 is perfect",
                  "Kappa: agreement between two labellers beyond chance",
                  "95% range: where the true value probably lies"]),
], h=3800000, size=13)

assert _n[0] == TOTAL, (_n[0], TOTAL)
prs.save(OUT)
print("saved", OUT, _n[0], "slides")
