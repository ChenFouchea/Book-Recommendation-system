"""Hybrid book recommender (content-based TF-IDF + item-item collaborative filtering).

Loads the model files produced by the notebooks in ``notebooks/``:
- models/books_index.csv      row number -> book metadata
- models/tfidf_matrix.npz     books x tag features (notebook 1)
- models/item_cf_matrix.npz   books x users, normalised centred ratings (notebook 2)
- models/hybrid_config.json   tuned alpha + test results (notebook 2)

Scoring mirrors ``hybrid_recommend`` in notebook 2:
    score = alpha * z(mean content cosine) + (1 - alpha) * z(mean CF cosine)
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.preprocessing import normalize

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# "Dune (Dune Chronicles #1)" / "Harry Potter ... (Harry Potter, #1)" -> series name
SERIES_RE = re.compile(r"\(([^()]*?),?\s*#[^()]*\)\s*$")

MODES = {
    "hybrid": "Hybrid (content + readers)",
    "content": "Similar content",
    "collaborative": "Readers also liked",
}


def _z(s: np.ndarray) -> np.ndarray:
    return (s - s.mean()) / (s.std() + 1e-9)


def _top_share(s: np.ndarray) -> np.ndarray:
    """Share of all books scoring >= each book (0.01 = top 1%)."""
    n = len(s)
    return (n - rankdata(s, method="min") + 1) / n


class HybridRecommender:
    def __init__(self, model_dir: Path = MODEL_DIR):
        model_dir = Path(model_dir)
        self.books = pd.read_csv(model_dir / "books_index.csv")
        self.X_content = normalize(sp.load_npz(model_dir / "tfidf_matrix.npz").tocsr())
        self.X_cf = sp.load_npz(model_dir / "item_cf_matrix.npz").tocsr()  # already row-normalised
        self.config = json.loads((model_dir / "hybrid_config.json").read_text(encoding="utf-8"))
        self.alpha = float(self.config["alpha"])

        b = self.books
        b["first_author"] = b["authors"].str.split(",").str[0].str.strip()
        b["series"] = b["title"].str.extract(SERIES_RE)[0].str.strip().str.lower()
        b["year"] = b["original_publication_year"].astype("Int64")
        b["label"] = b["title"] + " — " + b["first_author"]
        b["has_cover"] = ~b["image_url"].fillna("nophoto").str.contains("nophoto")

        # Tag names for the TF-IDF columns (used to show "what the model sees" for a book)
        self.raw_content = sp.load_npz(model_dir / "tfidf_matrix.npz").tocsr()
        self.feature_names = joblib.load(model_dir / "tfidf_vectorizer.joblib").get_feature_names_out()
        self._author_slugs = b["authors"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
        # authors' surnames, to also catch misspelt name tags like "stephanie-meyer"
        self._author_surnames = [
            {re.sub(r"[^a-z0-9]", "", name.split()[-1]) for name in a.lower().split(",") if name.split()}
            for a in b["authors"]
        ]

    def top_tags(self, row: int, k: int = 4) -> list[str]:
        """Most distinctive genre/theme tags of a book (author-name tags removed)."""
        vec = self.raw_content[int(row)]
        authors = self._author_slugs.iat[int(row)]
        tags = []
        for j in vec.indices[np.argsort(-vec.data)]:
            name = self.feature_names[j]
            slug = name.replace("-", "")
            surnames = self._author_surnames[int(row)]
            if (name.startswith("author") or slug in authors
                    or any(len(s) >= 3 and s in name.split("-") for s in surnames)):
                continue
            tags.append(name.replace("-", " "))
            if len(tags) == k:
                break
        return tags

    # ------------------------------------------------------------------ lookup
    def find(self, title: str):
        """Row index of the best match for a title (exact, else most-rated partial), or None."""
        t = title.strip().lower()
        titles = self.books["title"].str.lower()
        exact = self.books.index[titles == t]
        if len(exact):
            return int(exact[0])
        partial = self.books[titles.str.contains(re.escape(t))]
        return None if partial.empty else int(partial["ratings_count"].idxmax())

    # ----------------------------------------------------------------- scoring
    def similarities(self, idx):
        """Mean content and CF cosine similarity of every book to the input rows."""
        content = np.asarray((self.X_content[idx] @ self.X_content.T).toarray().mean(axis=0)).ravel()
        cf = np.asarray((self.X_cf[idx] @ self.X_cf.T).toarray().mean(axis=0)).ravel()
        return content, cf

    def recommend(
        self,
        idx,
        n: int = 10,
        mode: str = "hybrid",
        alpha: float | None = None,
        exclude_same_author: bool = True,
        exclude_same_series: bool = True,
        min_rating: float = 0.0,
        min_ratings_count: int = 0,
        year_range: tuple[int, int] | None = None,
    ) -> pd.DataFrame:
        idx = [int(i) for i in idx]
        if not idx:
            return pd.DataFrame()

        content, cf = self.similarities(idx)
        if mode == "content":
            a = 1.0
        elif mode == "collaborative":
            a = 0.0
        else:
            a = self.alpha if alpha is None else float(alpha)
        score = a * _z(content) + (1 - a) * _z(cf)

        b = self.books
        keep = np.ones(len(b), dtype=bool)
        keep[idx] = False
        if exclude_same_author:
            keep &= ~b["first_author"].isin(set(b.loc[idx, "first_author"])).to_numpy()
        if exclude_same_series:
            series = set(b.loc[idx, "series"].dropna())
            keep &= ~b["series"].isin(series).to_numpy()
        if min_rating > 0:
            keep &= (b["average_rating"] >= min_rating).to_numpy()
        if min_ratings_count > 0:
            keep &= (b["ratings_count"] >= min_ratings_count).to_numpy()
        if year_range is not None:
            lo, hi = year_range
            keep &= b["year"].between(lo, hi).fillna(False).to_numpy(dtype=bool)

        score = np.where(keep, score, -np.inf)
        top = np.argsort(-score)[:n]
        top = top[np.isfinite(score[top])]

        out = b.loc[top, ["title", "authors", "first_author", "year", "average_rating",
                          "ratings_count", "image_url", "has_cover"]].copy()
        out.insert(0, "row", top)
        out["content_sim"] = content[top]
        out["cf_sim"] = cf[top]
        out["content_top"] = _top_share(content)[top]
        out["cf_top"] = _top_share(cf)[top]
        out["score"] = score[top]
        return out.reset_index(drop=True)
