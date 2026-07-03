"""
preprocess.py
--------------
Lightweight text cleaning utilities. Kept dependency-free (no nltk/spacy
download required) so the project runs anywhere out of the box.
"""

import re

# A small, hand-picked stopword list is enough here because TF-IDF's
# sublinear_tf + max_df handling already suppresses very common words.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "with", "for",
    "of", "to", "is", "are", "was", "were", "be", "been", "being", "at",
    "by", "this", "that", "it", "as", "from", "we", "our", "their", "will",
}


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers noise, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\+\#\.\s]", " ", text)   # keep +, # for c++, c#
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text: str) -> str:
    tokens = [t for t in text.split() if t not in STOPWORDS]
    return " ".join(tokens)


def preprocess(text: str) -> str:
    return remove_stopwords(clean_text(text))


def extract_skills(text: str, skill_vocabulary: list) -> set:
    """Return the subset of a known skill vocabulary found in the text."""
    cleaned = clean_text(text)
    found = set()
    for skill in skill_vocabulary:
        if skill.lower() in cleaned:
            found.add(skill.lower())
    return found
