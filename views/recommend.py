import html

import requests
import streamlit as st

import open_library
from hybrid_recommender import MODES
from ui import QUICK_PICKS, book_grid, get_recommender, quick_pick_rows


@st.cache_data(ttl=3600, show_spinner=False)
def _open_library_similar(title: str):
    return open_library.similar_books(title, n=8)

rec = get_recommender()
books = rec.books
YEAR_MIN, YEAR_MAX = 1800, int(books["year"].max())

MAX_BOOKS = 5

# Chosen books live in plain session state (not a widget), so the search bar stays empty.
st.session_state.setdefault("chosen_books", [])
st.session_state.setdefault("alpha", rec.alpha)


def _set_picks(name: str) -> None:
    st.session_state.chosen_books = quick_pick_rows(name)


def _reset_alpha() -> None:
    st.session_state.alpha = rec.alpha


def _remove(row: int) -> None:
    st.session_state.chosen_books = [i for i in st.session_state.chosen_books if i != row]


def _clear() -> None:
    st.session_state.chosen_books = []


def _add_from_search() -> None:
    row = st.session_state.book_search
    chosen = st.session_state.chosen_books
    if row is not None and row not in chosen and len(chosen) < MAX_BOOKS:
        st.session_state.chosen_books = chosen + [row]
    st.session_state.book_search = None  # empty the search bar again


st.title("📚 Recommendation System")

# --------------------------------------------------------- choose books
st.caption("Quick picks:")
for col, name in zip(st.columns(len(QUICK_PICKS)), QUICK_PICKS):
    col.button(name, on_click=_set_picks, args=(name,), width="stretch")

picked = st.session_state.chosen_books
full = len(picked) >= MAX_BOOKS

st.selectbox(
    f"Add a book you loved ({MAX_BOOKS} max)",
    options=[i for i in range(len(books)) if i not in picked],
    format_func=lambda i: books.at[i, "label"],
    index=None,
    key="book_search",
    on_change=_add_from_search,
    placeholder=(f"You've chosen {MAX_BOOKS} books. Remove one to add another."
                 if full else "Start typing a title or author…"),
    disabled=full,
)

if picked:
    head, clear = st.columns([4, 1], vertical_alignment="center")
    head.markdown(f"**Your books ({len(picked)}/{MAX_BOOKS})**")
    clear.button("🗑️ Clear all", on_click=_clear, width="stretch")
    chosen = books.loc[picked].rename_axis("row").reset_index()
    book_grid(chosen, per_row=5, show_why=False, numbered=False, on_remove=_remove)
else:
    st.info("Search for a book above, or use a quick pick, to get started.")

# ------------------------------------------------------------- settings
with st.expander("⚙️ Settings", expanded=False):
    model_col, filter_col = st.columns(2, gap="large")

    with model_col:
        st.markdown("**Model**")
        n = st.slider("Number of recommendations", 5, 20, 10, step=5)
        mode = st.radio("Recommendation mode", list(MODES), format_func=MODES.get, horizontal=True)
        alpha = None
        if mode == "hybrid":
            alpha = st.slider(
                "Content ↔ Readers weight (α)", 0.0, 1.0, step=0.1, key="alpha",
                help="1 = only content similarity, 0 = only 'readers also liked'. "
                     f"{rec.alpha} was the best value on validation users.",
            )
            st.button(f"Reset to tuned value ({rec.alpha})", on_click=_reset_alpha,
                      disabled=st.session_state.alpha == rec.alpha)

    with filter_col:
        st.markdown("**Filters**")
        t1, t2 = st.columns(2)
        excl_author = t1.toggle("Hide same author", value=True)
        excl_series = t2.toggle("Hide same series", value=True)
        min_rating = st.slider("Minimum average rating", 0.0, 5.0, 3.5, step=0.1)
        years = st.slider("Publication year", YEAR_MIN, YEAR_MAX, (YEAR_MIN, YEAR_MAX),
                          help=f"Leave at {YEAR_MIN}–{YEAR_MAX} to include every book (even older ones).")
        min_count = st.select_slider(
            "Minimum number of ratings", options=[0, 1_000, 10_000, 50_000, 100_000, 500_000],
            value=0, format_func=lambda v: f"{v:,}",
        )

# ------------------------------------------------------------- run model
params = dict(
    idx=tuple(picked), n=n, mode=mode, alpha=alpha,
    exclude_same_author=excl_author, exclude_same_series=excl_series,
    min_rating=min_rating, min_ratings_count=min_count,
    year_range=None if years == (YEAR_MIN, YEAR_MAX) else years,
)

if st.button("🔍 Get recommendations", type="primary", width="stretch", disabled=not picked):
    with st.spinner("Scoring all 10,000 books…"):
        st.session_state.rec_results = rec.recommend(**params)
        st.session_state.rec_params = params

results = st.session_state.get("rec_results")
used = st.session_state.get("rec_params")

if results is not None and picked:
    st.divider()
    label = MODES[used["mode"]] + (f", α = {used['alpha']:.1f}" if used["mode"] == "hybrid" else "")
    st.subheader(f"Top {len(results)} for you")
    st.caption(f"Mode: {label}. 📝 *Content* = similar tags and author; 👥 *Readers* = liked by the "
               "same readers. *Top x%* means the book ranks among the x% most similar of all 10,000 books.")
    if used != params:
        st.info("Your books or settings changed. Press **Get recommendations** to update.", icon="🔄")

    if results.empty:
        st.warning("No books pass the current filters. Loosen them in ⚙️ Settings.")
    else:
        n = used["n"]
        if len(results) < n:
            st.warning(f"Only {len(results)} books pass the current filters.")
        book_grid(results, per_row=5)

        csv = results.assign(rank=range(1, len(results) + 1))[
            ["rank", "title", "authors", "year", "average_rating", "ratings_count",
             "content_sim", "cf_sim", "score"]
        ].to_csv(index=False)
        st.download_button("📥 Download recommendations (CSV)", csv,
                           file_name="book_recommendations.csv", mime="text/csv")

# ------------------------------------------------- fallback for newer books
st.divider()
with st.expander("🌐 Book not in the list? (e.g. published after 2017) Search Open Library"):
    st.caption("The dataset ends in 2017. Open Library results come from a subject search, "
               "**not** from the trained model, so they are less precise.")
    query = st.text_input("Book title", placeholder="e.g. Atomic Habits")
    if query.strip():
        try:
            with st.spinner("Searching Open Library…"):
                match, similar = _open_library_similar(query.strip())
        except requests.RequestException:
            st.error("Couldn't reach Open Library. Check your internet connection and try again.")
            match, similar = None, []
        else:
            if match is None:
                st.warning(f"No book called “{query}” was found on Open Library.")
            else:
                year = f" ({match.year})" if match.year else ""
                st.markdown(f"Matched **{match.title}**{year} by {match.authors}.")
                if not similar:
                    st.info("Open Library has no subjects for this book, so no similar books were found.")
        for start in range(0, len(similar), 4):
            for col, b in zip(st.columns(4), similar[start:start + 4]):
                cover = (f'<img src="{html.escape(b.cover_url)}" alt="" loading="lazy">' if b.cover_url
                         else '<div class="bk-ph">📖</div>')
                rating = f"⭐ {b.rating:.2f} · {b.ratings_count:,} ratings" if b.rating else "No ratings yet"
                year = f" · {b.year}" if b.year else ""
                with col.container(border=True):
                    st.markdown(
                        f'<div class="bk-cover">{cover}</div>'
                        f'<div class="bk-title">{html.escape(b.title)}</div>'
                        f'<div class="bk-meta bk-one">{html.escape(b.authors)}{year}</div>'
                        f'<div class="bk-meta bk-one">{rating}</div>',
                        unsafe_allow_html=True,
                    )
