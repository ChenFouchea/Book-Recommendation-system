import streamlit as st

from ui import get_recommender

rec = get_recommender()

st.title("ℹ️ About")

st.markdown(
    f"""
### The project
A book recommender that suggests your next read from 1–5 books you already loved.
It was built as a WAD course project and runs as a Streamlit web app.

### Dataset: Goodbooks-10k
| File | Contents |
|---|---|
| `books.csv` | 10,000 popular Goodreads books: title, authors, year, ratings, cover |
| `ratings.csv` | ~981k ratings (1–5 ★) from ~53k users (sampled version) |
| `book_tags.csv` + `tags.csv` | how often readers put each tag/shelf on each book |

### How the model works
1. **Content-based (TF-IDF).** Reader tags are cleaned: shelves like `to-read`, `kindle` and
   `favorites` say nothing about content and are removed. Each book is then described by its
   30 most-used tags plus its authors and turned into a TF-IDF vector. Similarity = cosine.
2. **Collaborative filtering (item-item).** A book × user matrix of ratings, each centred on the
   user's average. Two books are similar when the same readers rate them above or below their norm.
3. **Hybrid.** For your input books, both similarities are averaged, standardised (z-score) and
   blended: `score = α · content + (1 − α) · collaborative`, with **α = {rec.alpha}** tuned on
   2,000 validation users.

Details and the full evaluation are in `notebooks/01_content_based_tfidf.ipynb` and
`notebooks/02_hybrid_content_collaborative.ipynb`.

### Limitations
- The dataset stops at **2017**. For newer books the app falls back to an Open Library
  subject search, which does not use the trained model.
- Only the **sampled** ratings file is used, so collaborative scores are noisy for less-rated books.
- Only the 10,000 most popular Goodreads books are covered.

### Tech stack
Python · pandas · NumPy · SciPy (sparse matrices) · scikit-learn · Streamlit · Altair

### Authors
**Chen Fouchea** · **Cheat Kimly**
WAD course project

---
<small>Dataset: Goodbooks-10k by Zygmunt Zając. Newer-book search: Open Library API.
This project began as a fork of CodeMaann/book-recommendation- and has since been rebuilt.</small>
"""
)
