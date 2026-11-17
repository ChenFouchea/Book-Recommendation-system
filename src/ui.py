"""Shared Streamlit helpers: cached model, book cards, quick picks."""

import html

import pandas as pd
import streamlit as st

from hybrid_recommender import HybridRecommender

QUICK_PICKS = {
    "🎭 Classics": ["Pride and Prejudice", "To Kill a Mockingbird", "The Great Gatsby"],
    "🚀 Sci-Fi": ["Dune (Dune Chronicles #1)", "Neuromancer",
                 "The Hitchhiker's Guide to the Galaxy (Hitchhiker's Guide to the Galaxy, #1)"],
    "🔮 Fantasy": ["The Hobbit", "Harry Potter and the Sorcerer's Stone (Harry Potter, #1)",
                  "The Name of the Wind (The Kingkiller Chronicle, #1)"],
    "🔪 Thrillers": ["Gone Girl", "The Girl on the Train", "The Da Vinci Code (Robert Langdon, #2)"],
}

CSS = """
<style>
.bk-cover {display:flex; justify-content:center; margin-bottom:.6rem;}
.bk-cover img {height:150px; max-width:100%; object-fit:cover; border-radius:4px;
               box-shadow:0 2px 6px rgba(0,0,0,.25);}
.bk-ph {height:150px; width:100px; display:flex; align-items:center; justify-content:center;
        border-radius:4px; background:rgba(128,128,128,.15); font-size:2.2rem;}
.bk-title {font-weight:600; line-height:1.3; min-height:3.9em; overflow:hidden;
           display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical;}
.bk-meta {font-size:.85rem; opacity:.75; margin-top:.15rem;}
.bk-one {white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.bk-why {font-size:.78rem; opacity:.85; margin-top:.5rem; padding-top:.45rem;
         border-top:1px solid rgba(128,128,128,.25); line-height:1.5;}
/* exactly two rows of 18px chips: a third row is hidden whole, never half-cut */
.bk-tags {display:flex; flex-wrap:wrap; align-content:flex-start; gap:4px; margin-top:.45rem;
          height:40px; overflow:hidden;}
.bk-tag {font-size:11px; line-height:16px; height:18px; padding:0 7px; border-radius:999px;
         white-space:nowrap; max-width:100%; overflow:hidden; text-overflow:ellipsis; box-sizing:border-box;
         background:rgba(42,120,214,.13); border:1px solid rgba(42,120,214,.3);}
</style>
"""


@st.cache_resource(show_spinner="Loading the recommendation model…")
def get_recommender() -> HybridRecommender:
    return HybridRecommender()


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def quick_pick_rows(name: str) -> list[int]:
    rec = get_recommender()
    return [i for i in (rec.find(t) for t in QUICK_PICKS[name]) if i is not None]


def _top(share: float) -> str:
    pct = share * 100
    if pct < 0.1:
        return "top 0.1%"  # never show a meaningless "top 0.0%"
    return f"top {pct:.1f}%" if pct < 1 else f"top {pct:.0f}%"


def _cover(row) -> str:
    if row.get("has_cover", False) and isinstance(row.get("image_url"), str):
        return f'<img src="{html.escape(row["image_url"])}" alt="" loading="lazy">'
    return '<div class="bk-ph">📖</div>'


def book_card(row, rank: int | None = None, show_why: bool = True, show_tags: bool = True,
              on_remove=None) -> None:
    title = html.escape(str(row["title"]))
    author = html.escape(str(row.get("first_author", row.get("authors", ""))))
    year = row.get("year")
    year_txt = f" · {int(year)}" if pd.notna(year) else ""
    count = int(row["ratings_count"])
    count_txt = f"{count / 1e6:.1f}M" if count >= 1e6 else f"{count / 1e3:.0f}k" if count >= 1e3 else str(count)
    prefix = f"{rank}. " if rank else ""
    tags = ""
    if show_tags and "row" in row:
        chips = "".join(f'<span class="bk-tag">{html.escape(t)}</span>'
                        for t in get_recommender().top_tags(row["row"], k=4))
        tags = f'<div class="bk-tags">{chips}</div>'
    why = ""
    if show_why and "content_top" in row:
        why = (f'<div class="bk-why">'
               f'<div class="bk-one" title="Content similarity rank among all 10,000 books">'
               f'📝 Content: <b>{_top(row["content_top"])}</b></div>'
               f'<div class="bk-one" title="Readers-also-liked rank among all 10,000 books">'
               f'👥 Readers: <b>{_top(row["cf_top"])}</b></div></div>')
    with st.container(border=True):
        st.markdown(
            f'<div class="bk-cover">{_cover(row)}</div>'
            f'<div class="bk-title" title="{title}">{prefix}{title}</div>'
            f'<div class="bk-meta bk-one">{author}{year_txt}</div>'
            f'<div class="bk-meta bk-one">⭐ {row["average_rating"]:.2f} · {count_txt} ratings</div>'
            f"{tags}{why}",
            unsafe_allow_html=True,
        )
        if on_remove is not None:
            st.button("✕ Remove", key=f"rm_{row['row']}", on_click=on_remove,
                      args=(int(row["row"]),), width="stretch")


def book_grid(df: pd.DataFrame, per_row: int = 5, show_why: bool = True, numbered: bool = True,
              show_tags: bool = True, on_remove=None) -> None:
    rows = list(df.iterrows())
    for start in range(0, len(rows), per_row):
        cols = st.columns(per_row)
        for col, (i, row) in zip(cols, rows[start:start + per_row]):
            with col:
                book_card(row, rank=i + 1 if numbered else None, show_why=show_why,
                          show_tags=show_tags, on_remove=on_remove)
