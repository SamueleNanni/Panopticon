"""Small text helpers shared by the stages."""
import re
import unicodedata


def norm_key(title):
    """Lowercase, strip accents and punctuation. Used to spot near-identical titles."""
    # NFKD splits "à" into "a" + accent mark, so the marks can be dropped
    t = unicodedata.normalize("NFKD", title.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    # punctuation -> space, then collapse repeated spaces
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


def shorten(text, max_words):
    """Cut text to about max_words, at a sentence end when one is close. None = no cut."""
    words = text.split()
    if max_words is None or len(words) <= max_words:
        return text
    cut = " ".join(words[:max_words])
    # end on the last full sentence, unless that would throw away more than 40% of the cut
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return cut[:end + 1] if end > len(cut) * 0.6 else cut
