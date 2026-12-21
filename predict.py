"""Check scope, then predict with the saved English/Urdu pipeline."""

from dataclasses import dataclass
from functools import lru_cache

import joblib
from nltk.corpus import wordnet

from preprocessing import prepare_text, script_counts
from train_model import MODEL_PATH

MAX_CHARACTERS = 20_000
MIN_CONFIDENCE = 0.75

# Small, interpretable scope checks. These lists do not supply a language prediction.
ENGLISH_CLUES = set("""
    a an and are as at be been but by can could did do does for from had has have
    he her here him how i if in is it its me my no of on one or our please she
    so than that the their them then there these they this to too us was we well
    were what when where which who will with would yes you your hello thanks
    morning good welcome today dogs cats running
""".split())
ROMAN_URDU_CLUES = set("""
    aap ap kya kesa kaisi kaise kese kaun kahan kyun hain hun hoon mein main
    mujhe mera meri tum mujhay mujhy acha achha bohat bahut shukriya aaj kal
    nahi nahin hai tha chalo karna karo raha rahi hain kaisay milte khairiyat
    salam assalam walaikum zindagi khana dost
""".split())
# Look for multiple clues from the same language. Individual words can be shared.
OTHER_LATIN_CLUES = (
    set("bonjour voudrais avec chez est une des dans pour vous nous du elle suis êtes c'est le les huit heures".split()),
    set("hola quiero quedarme pero esta estamos usted ustedes nosotros muchas muy gracias para por del buenos días".split()),
    set("hallo guten morgen danke bitte ich nicht und das ein eine sind haben wir euch heute schön".split()),
)
URDU_CLUES = set("""
    کا کی کے کو میں ہیں ہوں ہے تھا تھی تھے نہیں آپ ہم تم انہوں مجھے یہ وہ
    لیے اپنا اپنی اپنے اور اگر لیکن بھی کیسے کیا کہاں بہت آج کل یہاں وہاں
    کیونکہ براہ شکریہ صبح اچھا خوش اسکول السلام علیکم
""".split())
URDU_DISTINCT_LETTERS = set("ٹڈڑںھہے")


@dataclass
class Prediction:
    word_count: int
    character_count: int
    language: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    warning: str | None = None


def load_model(path=MODEL_PATH):
    return joblib.load(path)


@lru_cache(maxsize=1)
def wordnet_available():
    try:
        wordnet.ensure_loaded()
    except LookupError:
        return False
    return True


@lru_cache(maxsize=4096)
def is_english_word(word):
    return word in ENGLISH_CLUES or wordnet.morphy(word) is not None


def validate_input(text, normalized):
    if not text.strip():
        return "Enter an English or Urdu sentence to begin."
    if len(text) > MAX_CHARACTERS:
        return f"Use {MAX_CHARACTERS:,} characters or fewer."
    counts = script_counts(normalized)
    total = sum(counts.values())
    if not total:
        return "Add readable words. Numbers, links, punctuation and emojis alone cannot be classified."
    if counts["latin"] and counts["arabic"]:
        return "The text mixes Latin and Arabic-script letters. Try one language at a time."
    if counts["other"]:
        return "This writing system is outside the scope of the English and Urdu model."
    if total < 5:
        return "This sample is too short. Try a complete sentence with at least five letters."
    words = set(normalized.split())
    if counts["latin"]:
        english = words & ENGLISH_CLUES
        roman_urdu = words & ROMAN_URDU_CLUES
        if len(roman_urdu) >= 2 and len(roman_urdu) > len(english):
            return "This may be Roman Urdu. Please use Urdu script."
        if any(len(words & clues) >= 2 for clues in OTHER_LATIN_CLUES):
            return "This text may include another Latin-script language. Try a sentence written entirely in English."
        enough_english = bool(english)
        if wordnet_available():
            english_count = sum(is_english_word(word) for word in words)
            enough_english = english_count >= max(1, (len(words) + 1) // 2)
        if not enough_english:
            return "This Latin-script text has limited English evidence. Try a longer English sentence or Urdu script."
    if counts["arabic"] and not (words & URDU_CLUES or set(normalized) & URDU_DISTINCT_LETTERS):
        return "This Arabic-script text has limited Urdu evidence. Try a longer sentence in standard Urdu."
    return None


def detect_language(text, pipeline=None):
    normalized = prepare_text(text) if len(text) <= MAX_CHARACTERS else ""
    result = Prediction(len(normalized.split()), len(text))
    result.warning = validate_input(text, normalized)
    if result.warning:
        return result
    if pipeline is None:
        pipeline = load_model()

    features = pipeline.named_steps["tfidf"].transform([text])
    if not features.nnz:
        result.warning = "The model found no familiar character patterns. Try a complete sentence."
        return result

    classifier = pipeline.named_steps["classifier"]
    scores = classifier.predict_proba(features)[0]
    probabilities = dict(zip(classifier.classes_.tolist(), scores.tolist(), strict=True))
    language = max(probabilities, key=probabilities.get)
    confidence = probabilities[language]
    if confidence < MIN_CONFIDENCE:
        result.warning = "The model scores are too close for a reliable prediction. Try a clearer sentence."
        return result
    result.language = language
    result.confidence = confidence
    result.probabilities = probabilities
    return result
