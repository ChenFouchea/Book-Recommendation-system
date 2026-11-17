# 📚 Smart Book Recommender

A web app that recommends your next book from 1–5 books you already loved.
Recommendations come from a **hybrid machine-learning model** trained on the
[Goodbooks-10k](https://www.kaggle.com/datasets/zygmunt/goodbooks-10k) dataset
(10,000 books, ~981k ratings). It combines:

- **Content-based filtering**: TF-IDF on cleaned reader tags + authors ("what the book is about")
- **Item-item collaborative filtering**: user-centred ratings ("readers who liked this also liked…")

Built with Python and Streamlit.

## Features

| Page | What it does |
|---|---|
| 🏠 **Home** | Overview, key numbers, how the model works, most-rated books |
| 📚 **Recommendation System** | Search and pick 1–5 books (or use a quick pick), adjust settings, press **Get recommendations**. Each result shows *why* it was picked (content vs readers score). Download results as CSV. Open Library search for books newer than the dataset. |
| 🔢 **Book Matrix** | Browse all 10,000 books, 100 per page |
| 📊 **Comparing Models** | Test-set results for every model, plus a live side-by-side of content, collaborative and hybrid |
| ℹ️ **About** | Dataset, method and limitations |

**Settings** on the Recommendation page: number of results, mode (hybrid / content / collaborative),
the content-vs-readers weight α, hide same author or series, minimum rating, publication years,
and minimum number of ratings.

## How it works

```
reader tags + authors ──► TF-IDF ──► content similarity ─┐
                                                         ├─► z-score each ─► α·content + (1−α)·readers ─► top N
ratings (user-centred) ─► item-item cosine ─► readers ───┘
```

For the chosen books, the app averages each book's similarity to them, standardises both signals,
and blends them with **α = 0.6**. α was tuned on 2,000 validation users.

## Results

Evaluated on **2,000 held-out test users**: give the model 3 books a user liked, hide a 4th liked
book, and check whether it appears in the top 10 of all 10,000 books.

| Model | Hit Rate@10 | MRR |
|---|---|---|
| Content (TF-IDF) | 11.7% | 0.056 |
| Item-item collaborative filtering | 11.5% | 0.060 |
| SVD (matrix factorisation) | 5.5% | 0.027 |
| **Hybrid content + CF (used in the app)** | **13.7%** | **0.072** |

The hybrid beats content-only by **+17%**. Random guessing would score about 0.1%.

## Getting started

Requires Python 3.10+.

```bash
git clone <your-repo-url>
cd <repo-folder>

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
streamlit run app.py
```

The trained model files are included in `models/`, so the app runs without retraining.

## Retraining the model

The dataset is included in `data/` (also available from
[Kaggle](https://www.kaggle.com/datasets/zygmunt/goodbooks-10k)). Run the notebooks in order:

1. `notebooks/01_content_based_tfidf.ipynb`: cleans tags, builds the TF-IDF model, evaluates it,
   and saves `tfidf_vectorizer.joblib`, `tfidf_matrix.npz` and `books_index.csv`
2. `notebooks/02_hybrid_content_collaborative.ipynb`: builds item-item CF and SVD, tunes α,
   evaluates on test users, and saves `item_cf_matrix.npz` and `hybrid_config.json`

The notebooks also need `matplotlib` and `jupyter` (`pip install matplotlib jupyter`).

## Project structure

```
├── app.py                     # Streamlit entry point and page navigation
├── views/                     # One file per page
│   ├── home.py
│   ├── recommend.py
│   ├── book_matrix.py
│   ├── compare_models.py
│   └── about.py
├── src/
│   ├── hybrid_recommender.py  # Loads models/ and produces recommendations
│   ├── open_library.py        # Fallback search for books not in the dataset
│   └── ui.py                  # Shared UI: book cards, grid, cached model
├── models/                    # Trained model files (produced by the notebooks)
├── notebooks/                 # Training and evaluation
├── data/                      # Goodbooks-10k CSV files
└── requirements.txt
```

## Limitations

- The dataset ends in **2017**. Newer books are only reachable through the Open Library search,
  which is a subject search and does not use the trained model.
- The sampled ratings file makes collaborative scores noisy for less-rated books.
- Only the 10,000 most popular Goodreads books are covered.

## Authors

- **Chen Fouchea**
- **Cheat Kimly**

WAD course project.

## Acknowledgements

- **Dataset:** [Goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) by Zygmunt Zając
- **Open Library API:** [openlibrary.org](https://openlibrary.org/developers/api) (Internet Archive)
- This project began as a fork of [CodeMaann/book-recommendation-](https://github.com/CodeMaann/book-recommendation-)
  and has since been rebuilt.
