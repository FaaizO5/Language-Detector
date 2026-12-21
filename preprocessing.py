"""Text cleaning for the model and optional NLP demonstrations for the UI."""

import re
import unicodedata
from functools import lru_cache
from html import unescape
from pathlib import Path

from nltk import data as nltk_data
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

ROOT = Path(__file__).resolve().parent
LOCAL_NLTK_DATA = ROOT / "nltk_data"
if LOCAL_NLTK_DATA.is_dir() and str(LOCAL_NLTK_DATA) not in nltk_data.path:
    nltk_data.path.append(str(LOCAL_NLTK_DATA))
URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
HTML_TAG = re.compile(r"</?[a-z][^<>]*>|<!--.*?-->", re.IGNORECASE | re.DOTALL)
URDU_VARIANTS = str.maketrans({"ي": "ی", "ك": "ک"})
STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    """Keep letters and attached marks. Punctuation and digits become boundaries."""
    text = HTML_TAG.sub(" ", unescape(text))
    text = URL.sub(" ", text)
    characters = []
    inside_word = False
    for character in text:
        if character.isalpha():
            characters.append(character)
            inside_word = True
        elif unicodedata.category(character).startswith("M") and inside_word:
            characters.append(character)
        elif character not in "\u0640\u200c\u200d":
            characters.append(" ")
            inside_word = False
    return " ".join("".join(characters).split())


def normalize_text(cleaned_text):
    """Unify common Urdu keyboard variants and lowercase cased text."""
    text = unicodedata.normalize("NFKC", cleaned_text).translate(URDU_VARIANTS)
    return " ".join(text.lower().split())


def prepare_text(text):
    """Top-level function that Joblib can import when loading the pipeline."""
    return normalize_text(clean_text(text))


def script_counts(text):
    """Count letters by Unicode script name for the input scope checks."""
    counts = {"latin": 0, "arabic": 0, "other": 0}
    for character in text:
        if character.isalpha():
            name = unicodedata.name(character, "")
            if name.startswith("LATIN"):
                counts["latin"] += 1
            elif name.startswith("ARABIC"):
                counts["arabic"] += 1
            else:
                counts["other"] += 1
    return counts


@lru_cache(maxsize=1)
def urdu_stopwords():
    lines = (ROOT / "data" / "urdu_stopwords.txt").read_text(encoding="utf-8")
    return {
        normalize_text(line.strip())
        for line in lines.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def demonstrate(text):
    """Apply each optional technique to the same normalized tokens."""
    cleaned = clean_text(text)
    normalized = normalize_text(cleaned)
    tokens = normalized.split()
    counts = script_counts(normalized)
    english_applicable = counts["latin"] > 0 and not (counts["arabic"] or counts["other"])
    urdu_applicable = counts["arabic"] > 0 and not (counts["latin"] or counts["other"])
    result = {
        "original": text,
        "cleaned": cleaned,
        "normalized": normalized,
        "tokens": tokens,
        "filtered": None,
        "stems": None,
        "lemmas": None,
        "missing": [],
    }
    if urdu_applicable:
        result["filtered"] = [word for word in tokens if word not in urdu_stopwords()]
    if english_applicable:
        result["stems"] = [STEMMER.stem(word) for word in tokens]
        try:
            common_words = set(stopwords.words("english"))
            result["filtered"] = [word for word in tokens if word not in common_words]
        except LookupError:
            result["missing"].append("stopwords")
        try:
            result["lemmas"] = [LEMMATIZER.lemmatize(word, pos="n") for word in tokens]
        except LookupError:
            result["missing"].append("wordnet")
    return result
