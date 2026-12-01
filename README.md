# CyED3 Integrative Task 2 — Sentiment Analysis with GoEmotions

Binary sentiment classification (positive vs. negative) of Reddit comments from the GoEmotions dataset.

## Project structure

```
data/
  raw/                 original GoEmotions files (train.tsv, dev.tsv, test.tsv)
  processed/           balanced_sample.csv, train.csv, test.csv
  README.md            data source and preparation details
notebooks/
  01_eda.ipynb                     EDA and data preparation
  02_baseline_model.ipynb          baseline model
  03_dense_rnn_lstm.ipynb          dense, RNN and LSTM models
  04_transformer_extension.ipynb   transformer extension
  05_hyperparameter_tuning.ipynb   grid search over the notebook 03 models
src/
  preprocessing.py     reusable data-preparation functions
outputs/
  figures/             figures
  metrics/             model metrics
  saved_models/        trained models and vocabulary
prompts/               record of AI interactions
```

## How to run

**Locally (VS Code / Jupyter):**
```
pip install -r requirements.txt
```
Open `notebooks/01_eda.ipynb` and run all cells. It downloads the data, prepares it, and writes `data/processed/train.csv` and `test.csv`. Then run notebooks 02–05 (05 reads the metrics saved by 03).

**Google Colab:** open `notebooks/01_eda.ipynb` from GitHub (File → Open notebook → GitHub). In the first code cell, set `REPO_URL` to this repository's URL, then run all cells. The cell clones the repository so that `src/` and the data folders are available.

## Data

See [`data/README.md`](data/README.md).
