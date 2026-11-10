"""Stage 4: find city names in article text with GLiNER.

    gliner   = load_gliner()
    articles = add_cities(articles, gliner)   # adds mentions, title_mentions, candidates

A mention is {start, end, text, type, canonical, score}; type is NER_LOC, STREET or PERSON.
"""
import re

from .config import GLINER_MODEL, GLINER_LABELS, GLINER_THRESH

# words GLiNER sometimes tags as cities but never are
NOT_CITIES = {"lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica",
              "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto",
              "settembre", "ottobre", "novembre", "dicembre", "capitale"}
# a street word right before the span ("via Milano", "piazza della Repubblica") = street name, not a city
STREET_RE = re.compile(r"(via|viale|piazza|piazzale|corso|largo|vicolo|lungomare|lungotevere|strada|ponte)"
                       r"\s+(?:(?:di|del|della|dei|delle)\s+)?$", re.I)


def load_gliner(name=GLINER_MODEL):
    """Load a GLiNER model (downloaded from Hugging Face the first time)."""
    from gliner import GLiNER
    return GLiNER.from_pretrained(name)


def _chunks(text, size=900):
    """Split at sentence ends into pieces of about `size` characters. Yield (offset, piece)."""
    # GLiNER has a short input limit, so long articles are read piece by piece
    pos, n = 0, len(text)
    while pos < n:
        end = min(n, pos + size)
        if end < n:
            # prefer cutting after a sentence or line, if one is in the second half of the piece
            cut = max(text.rfind(". ", pos, end), text.rfind("\n", pos, end))
            end = cut + 1 if cut > pos + size // 2 else end
        yield pos, text[pos:end]
        pos = end


def find_entities(text, model, labels=GLINER_LABELS, threshold=GLINER_THRESH):
    """Text -> raw GLiNER spans [{start, end, text, label, score}], offsets into the full text."""
    spans = []
    for off, piece in _chunks(text):
        for e in model.predict_entities(piece, list(labels), threshold=threshold):
            # shift positions from the piece back to the full text
            spans.append(dict(start=off + e["start"], end=off + e["end"], text=e["text"],
                              label=e["label"], score=round(float(e["score"]), 3)))
    return spans


def normalize_city(city):
    """Fix casing: 'ROMA' / 'roma' -> 'Roma'; keeps short acronyms and mixed case words."""
    words = []
    for w in city.strip().split():
        # keep "USA"-like acronyms and words already in mixed case ("McDonald")
        keep = (len(w) <= 3 and w.isupper()) or not (w.islower() or w.isupper())
        words.append(w if keep else w.capitalize())
    return " ".join(words)


def clean_city_spans(text, spans):
    """Raw spans -> city mentions. Drops weekdays/months, short or lowercase spans, hashtag-like words
    and overlaps; marks spans that are really a person or a street name."""
    persons = [s for s in spans if s["label"] == "persona"]
    out = []
    # left to right; on equal start the longer span comes first and wins
    for s in sorted((s for s in spans if s["label"] == "città"), key=lambda s: (s["start"], -(s["end"] - s["start"]))):
        t = s["text"].strip(" ,.;:()\"'«»“”")
        # too short, lowercase, a weekday/month, or one long word (hashtags like "torinocontroilriarmo")
        if len(t) < 3 or not t[0].isupper() or t.lower() in NOT_CITIES or (" " not in t and len(t) > 14):
            continue
        start = s["start"] + s["text"].find(t)
        end = start + len(t)
        # overlaps the previous kept mention
        if out and start < out[-1]["end"]:
            continue
        # a surname that is also a city ("Firenze" in "Mario Firenze"): GLiNER is surer it is a person
        if any(start < p["end"] and end > p["start"] and p["score"] >= s["score"] for p in persons):
            typ = "PERSON"
        elif STREET_RE.search(text[max(0, start - 25):start]):
            typ = "STREET"
        else:
            typ = "NER_LOC"
        out.append(dict(start=start, end=end, text=t, type=typ, canonical=normalize_city(t), score=s["score"]))
    return out


def candidate_cities(mentions):
    """Mentions -> unique city names (type NER_LOC), in order of first appearance."""
    return list(dict.fromkeys(m["canonical"] for m in mentions if m["type"] == "NER_LOC"))


def add_cities(df, model, place_labels=()):
    """DataFrame with title and text -> same DataFrame with mentions, title_mentions, candidates added.
    place_labels (e.g. indirizzo / piazza / edificio): also tagged in the same GLiNER call and kept in a
    place_spans column ({'title': [...], 'text': [...]}) for the address classifier."""
    labels = tuple(GLINER_LABELS) + tuple(place_labels)
    body = [find_entities(t, model, labels=labels) for t in df["text"]]
    head = [find_entities(t, model, labels=labels) for t in df["title"]]
    mentions = [clean_city_spans(t, s) for t, s in zip(df["text"], body)]
    # title mentions are kept apart: candidates come from the body only
    title_mentions = [clean_city_spans(t, s) for t, s in zip(df["title"], head)]
    out = df.assign(mentions=mentions, title_mentions=title_mentions,
                    candidates=[candidate_cities(m) for m in mentions])
    if place_labels:
        keep = set(place_labels)
        out["place_spans"] = [dict(title=[e for e in h if e["label"] in keep], text=[e for e in b if e["label"] in keep])
                              for h, b in zip(head, body)]
    return out
