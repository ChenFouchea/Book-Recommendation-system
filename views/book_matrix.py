import math

import streamlit as st

from ui import book_grid, get_recommender

PER_PAGE = 100
PER_ROW = 5

rec = get_recommender()
books = rec.books
n_pages = math.ceil(len(books) / PER_PAGE)

st.session_state.setdefault("matrix_page", 1)


def _go(page: int) -> None:
    st.session_state.matrix_page = min(max(1, page), n_pages)


def pager(where: str) -> None:
    """First / previous / page number / next / last controls."""
    page = st.session_state.matrix_page
    c1, c2, c3, c4, c5 = st.columns([1, 1, 2, 1, 1], vertical_alignment="center")
    c1.button("⏮ First", key=f"{where}_first", on_click=_go, args=(1,),
              disabled=page == 1, width="stretch")
    c2.button("◀ Prev", key=f"{where}_prev", on_click=_go, args=(page - 1,),
              disabled=page == 1, width="stretch")
    if where == "top":
        c3.number_input("Page", min_value=1, max_value=n_pages, step=1, key="matrix_page",
                        label_visibility="collapsed")
    else:
        c3.markdown(f"<div style='text-align:center'>Page <b>{page}</b> of {n_pages}</div>",
                    unsafe_allow_html=True)
    c4.button("Next ▶", key=f"{where}_next", on_click=_go, args=(page + 1,),
              disabled=page == n_pages, width="stretch")
    c5.button("Last ⏭", key=f"{where}_last", on_click=_go, args=(n_pages,),
              disabled=page == n_pages, width="stretch")


st.title("🔢 Book Matrix")
st.markdown(f"All **{len(books):,} books** in the dataset, in Goodbooks-10k order "
            f"(most-rated first), {PER_PAGE} per page.")

pager("top")

page = st.session_state.matrix_page
start = (page - 1) * PER_PAGE
end = min(start + PER_PAGE, len(books))
st.caption(f"Showing books {start + 1:,}–{end:,} of {len(books):,} · page {page} of {n_pages}")

chunk = books.iloc[start:end].copy()
chunk.insert(0, "row", chunk.index)  # row index → tags; index + 1 → the book's number
book_grid(chunk, per_row=PER_ROW, show_why=False, numbered=True)

st.divider()
pager("bottom")
