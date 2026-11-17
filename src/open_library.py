"""Fallback for books that are not in Goodbooks-10k (e.g. published after 2017).

Uses the public Open Library search API (no key needed). This is a plain subject search,
not the trained model: find the book, take its main subjects, and return other
well-rated books that share them.
"""

import math
from dataclasses import dataclass

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SEARCH_URL = "https://openlibrary.org/search.json"
COVER_URL = "https://covers.openlibrary.org/b/id/{}-M.jpg"
FIELDS = "key,title,author_name,first_publish_year,ratings_average,ratings_count,subject,cover_i"
HEADERS = {"User-Agent": "BookRecommender-StudentProject/1.0"}

# Subjects too broad to be useful for "similar books"
GENERIC_SUBJECTS = {"fiction", "nonfiction", "non-fiction", "general", "literature", "english",
                    "accessible book", "protected daisy", "in library", "large type books",
                    "fiction, general", "open library staff picks", "new york times bestseller"}


@dataclass
class OLBook:
    key: str
    title: str
    authors: str
    year: int | None
    rating: float | None
    ratings_count: int
    cover_url: str | None
    subjects: list[str]


_session = requests.Session()
_session.headers.update(HEADERS)
_session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=0.6, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))))


def _search(params: dict, limit: int) -> list[OLBook]:
    resp = _session.get(SEARCH_URL, params={**params, "fields": FIELDS, "limit": limit}, timeout=15)
    resp.raise_for_status()
    return [
        OLBook(
            key=d.get("key", ""),
            title=d.get("title", "Unknown title"),
            authors=", ".join(d.get("author_name", [])[:2]) or "Unknown author",
            year=d.get("first_publish_year"),
            rating=d.get("ratings_average"),
            ratings_count=d.get("ratings_count") or 0,
            cover_url=COVER_URL.format(d["cover_i"]) if d.get("cover_i") else None,
            subjects=d.get("subject", []),
        )
        for d in resp.json().get("docs", [])
    ]


def find_book(title: str) -> OLBook | None:
    """Best Open Library match for a title (most-rated of the top results)."""
    if not title.strip():
        return None
    hits = _search({"title": title.strip()}, limit=5)
    return max(hits, key=lambda b: b.ratings_count) if hits else None


def similar_books(title: str, n: int = 8) -> tuple[OLBook | None, list[OLBook]]:
    """Return (matched book, up to n books sharing its main subjects, best-rated first)."""
    book = find_book(title)
    if book is None:
        return None, []

    subjects = [s for s in book.subjects if s.lower() not in GENERIC_SUBJECTS][:2]
    if not subjects:
        return book, []

    # 1) books sharing BOTH main subjects (precise), 2) then the first subject alone (broader)
    queries = [{"q": " AND ".join(f'subject:"{s}"' for s in subjects)}]
    if len(subjects) > 1:
        queries.append({"q": f'subject:"{subjects[0]}"'})

    seen = {book.title.lower()}
    found: list[OLBook] = []
    for params in queries:
        try:
            hits = _search(params, limit=30)
        except requests.RequestException:
            continue  # one failed query should not lose the others
        for b in hits:
            if b.title.lower() not in seen:
                seen.add(b.title.lower())
                found.append(b)
        if len(found) >= n:
            break

    # good rating AND many ratings: a 4.5 from 150 readers beats a 5.0 from 2
    found.sort(key=lambda b: (b.rating or 0) * math.log1p(b.ratings_count), reverse=True)
    return book, found[:n]
