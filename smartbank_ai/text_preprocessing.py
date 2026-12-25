import html
import re
import unicodedata

EMAIL_RE = re.compile(r"[\w.-]+@[\w.-]+\.\w+")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
HTML_TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


def normalize_text(value):
    text = unicodedata.normalize("NFKC", str(value))
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = EMAIL_RE.sub(" EMAIL ", text)
    text = URL_RE.sub(" URL ", text)
    text = PHONE_RE.sub(" PHONE ", text)
    return SPACE_RE.sub(" ", text).strip()
