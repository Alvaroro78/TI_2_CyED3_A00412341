# Data — GoEmotions → binary sentiment (CyED3 Integrative Task 2)

## Source

- **Dataset:** GoEmotions, the authors' filtered version (Demszky et al., 2020).
- **Files used:** `train.tsv`, `dev.tsv`, `test.tsv`, `emotions.txt`, `sentiment_mapping.json`
- **Download URL:** `https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/`
- **Format:** tab-separated, **no header**. Each row is one Reddit comment with three columns: `text`, `labels` (one or more emotion IDs separated by commas, e.g. `2,25`), and `id` (comment ID). Emotion IDs follow the order of `emotions.txt` (0 = admiration … 27 = neutral).
- A copy of the original files is kept unchanged in `data/raw/`.

> Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S. (2020). GoEmotions: A dataset of fine-grained emotions. *Proceedings of ACL 2020*, 4040–4054. https://doi.org/10.18653/v1/2020.acl-main.372

## Emotion → sentiment mapping (official `sentiment_mapping.json`)

| Sentiment | Emotions |
|---|---|
| Positive (12) | admiration, amusement, approval, caring, desire, excitement, gratitude, joy, love, optimism, pride, relief |
| Negative (11) | anger, annoyance, disappointment, disapproval, disgust, embarrassment, fear, grief, nervousness, remorse, sadness |
| Ambiguous (4) | confusion, curiosity, realization, surprise |
| Neutral | neutral |

## Eligibility rule

A comment is kept only if **all** of its emotions are positive or **all** are negative. Exclusions are checked in this order, so each comment gets exactly one category: neutral → ambiguous → mixed (positive + negative).

| Case | Example | Result |
|---|---|---|
| Several positive | joy + love | positive |
| Several negative | anger + sadness | negative |
| Positive + negative | joy + sadness | excluded (mixed) |
| Positive + ambiguous | joy + surprise | excluded (ambiguous) |
| Neutral only | neutral | excluded (neutral) |

## Preparation pipeline and counts

| Step | Operation | Rows |
|---|---|---|
| 1 | Load train + dev + test (`header=None`) and combine them | 54,263 (43,410 + 5,426 + 5,427) |
| 2 | Assign sentiment; exclude 17,772 neutral, 6,273 ambiguous, 981 mixed | 29,237 (19,020 pos / 10,217 neg) |
| 3 | Deduplicate on normalized text (lowercase + whitespace); drop all copies of 1 conflicting text (3 rows) and 213 repeats | 29,021 (18,833 pos / 10,188 neg) |
| 4 | Balanced random sample, seed 42 | 1,000 (500 pos / 500 neg) |
| 5 | Text preprocessing (see below) | 1,000 (0 empty) |
| 6 | Stratified 80/20 split, seed 42 | train 800 (400/400), test 200 (100/100) |

## Text preprocessing (`src/preprocessing.py → preprocess`)

1. Lowercasing.
2. Regex tokenization, which keeps contractions (`don't`), masked tokens (`[name]`, `[religion]`) and emojis as single tokens.
3. Punctuation removal.
4. Stopword removal with the NLTK English list, **except negations** (no, nor, not, and all "n't" forms), because removing them can invert sentiment.

The original text is kept in the `text` column. These transformations are fixed per comment. The vocabulary is the only learned step and is fit on the training set only (notebook 03).

## Files in `data/processed/`

| File | Content |
|---|---|
| `balanced_sample.csv` | The 1,000-comment balanced sample (before the split) |
| `train.csv` | 800 training comments |
| `test.csv` | 200 test comments |

Main columns: `id`, `text` (original), `labels`, `split_original` (source file), `sentiment` (positive/negative), `text_norm` (used for deduplication), `n_words`, `tokens`, and `text_clean` (final text used by the models).

## Known limitations

- After preprocessing, one text appears in both partitions ("Thank you!!" in train, "Thank you! :)" in test → `thank`). This is 1 of 200 test comments.
- Some labels describe emotions that are mentioned or perceived rather than expressed by the author (e.g., "Fear mongering." is labeled negative).
- Comment length is bounded by the authors' filter (3–30 tokens).

## Reproduce

Run `notebooks/01_eda.ipynb` from top to bottom (**Restart → Run All**).

Dependencies: `pandas`, `requests`, `matplotlib`, `nltk` (run `nltk.download("stopwords")` once), `scikit-learn`.
