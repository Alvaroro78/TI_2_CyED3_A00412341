"""Reusable data-preparation functions for GoEmotions (CyED3 Integrative Task 2)."""
import re
import string

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
SPLIT_FILES = ["train.tsv", "dev.tsv", "test.tsv"]
COLUMNS = ["text", "labels", "id"]


# ---------- Step 1: loading ----------
def load_split(path_or_url):
    """Load one GoEmotions TSV file (the files have no header row)."""
    return pd.read_csv(path_or_url, sep="\t", header=None, names=COLUMNS)


def parse_labels(labels_series):
    """Convert label strings into lists of ints: '2,25' -> [2, 25]."""
    return labels_series.astype(str).str.split(",").apply(lambda xs: [int(x) for x in xs])


# ---------- Step 2: sentiment assignment ----------
def build_groups(emotions, sentiment_mapping):
    """Translate the official mapping (emotion names) into sets of emotion IDs."""
    return {
        "pos": {emotions.index(e) for e in sentiment_mapping["positive"]},
        "neg": {emotions.index(e) for e in sentiment_mapping["negative"]},
        "amb": {emotions.index(e) for e in sentiment_mapping["ambiguous"]},
        "neutral": emotions.index("neutral"),
    }


def assign_sentiment(ids, groups):
    """Return 'positive', 'negative', or the exclusion reason (checked in a fixed order)."""
    s = set(ids)  # a set lets us check ALL labels, not only the first one
    if groups["neutral"] in s:
        return "excluded_neutral"
    if s & groups["amb"]:
        return "excluded_ambiguous"
    if s & groups["pos"] and s & groups["neg"]:
        return "excluded_mixed"
    if s <= groups["pos"]:
        return "positive"
    if s <= groups["neg"]:
        return "negative"
    return "excluded_unknown"  # should never happen with valid IDs


# ---------- Step 3: deduplication ----------
def normalize_for_duplicates(text):
    """Lowercase and collapse whitespace. Used ONLY to compare duplicates."""
    text = text.lower().strip()
    return re.sub(r"\s+", " ", text)


def deduplicate(df):
    """
    1) Remove every copy of a text that appears with different sentiments (conflict).
    2) For the remaining repeated texts, keep the first occurrence.
    Returns (clean_df, report).
    """
    df = df.copy()
    df["text_norm"] = df["text"].apply(normalize_for_duplicates)

    n_sentiments = df.groupby("text_norm")["sentiment"].nunique()
    conflicting_texts = n_sentiments[n_sentiments > 1].index

    no_conflict = df[~df["text_norm"].isin(conflicting_texts)]
    clean = no_conflict.drop_duplicates(subset="text_norm", keep="first")

    report = {
        "rows_in": len(df),
        "conflicting_texts": len(conflicting_texts),
        "rows_removed_conflict": len(df) - len(no_conflict),
        "rows_removed_repeated": len(no_conflict) - len(clean),
        "rows_out": len(clean),
    }
    return clean, report


# ---------- Step 4: sampling ----------
def sample_balanced(df, n_per_class=500, seed=42):
    """Randomly sample n comments per sentiment class, reproducibly."""
    return df.groupby("sentiment", group_keys=False).sample(n=n_per_class, random_state=seed)


# ---------- Step 5: text preprocessing ----------
PUNCTUATION = set(string.punctuation) | {"’", "‘", "“", "”", "…", "–", "—"}
MASKED_TOKENS = {"[name]", "[religion]"}
BASE_NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "nobody", "neither", "nowhere"}

# Tokenizer regex, in priority order:
#   1) masked tokens [name] / [religion]
#   2) words with an optional contraction (don't, it's)
#   3) any other single non-space character (punctuation, emojis)
_TOKEN_PATTERN = re.compile(r"\[name\]|\[religion\]|[a-z0-9]+(?:'[a-z]+)?|[^\w\s]")


def to_lowercase(text):
    return text.lower()


def tokenize(text):
    text = text.replace("’", "'")  # curly apostrophe -> straight apostrophe
    return _TOKEN_PATTERN.findall(text)


def is_punctuation(token):
    return all(ch in PUNCTUATION for ch in token)


def remove_punctuation(tokens):
    return [t for t in tokens if not is_punctuation(t)]


def build_stopwords(stopword_list):
    """NLTK stopwords MINUS negations (documented exception)."""
    negations = BASE_NEGATIONS | {w for w in stopword_list if w.endswith("n't")}
    return set(stopword_list) - negations


def remove_stopwords(tokens, stopwords):
    return [t for t in tokens if t not in stopwords]


def preprocess(text, stopwords):
    """Full pipeline: lowercase -> tokenize -> remove punctuation -> remove stopwords."""
    tokens = tokenize(to_lowercase(text))
    tokens = remove_punctuation(tokens)
    return remove_stopwords(tokens, stopwords)
