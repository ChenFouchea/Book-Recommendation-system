import streamlit as st

from ui import book_grid, get_recommender

rec = get_recommender()
results = rec.config["test_results"]
hybrid = next(v for k, v in results.items() if k.startswith("Hybrid content+CF"))
content = results["Content (TF-IDF)"]

st.title("📚 Smart Book Recommender")
st.markdown(
    "#### Pick up to 5 books you loved and get your next read.\n"
    "Suggestions come from a **hybrid model** that combines *what a book is about* with "
    "*what similar readers enjoyed*, trained on the Goodbooks-10k dataset."
)

st.page_link("views/recommend.py", label="Start recommending", icon="➡️")

st.divider()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Books", f"{len(rec.books):,}")
c2.metric("Ratings used", "981k", help="Sampled Goodbooks-10k ratings.csv (~53k users)")
c3.metric("Hit Rate@10 (hybrid)", f"{hybrid['Hit Rate@10']:.1%}",
          help="Share of test users whose hidden favourite book appeared in the top 10 of 10,000.")
c4.metric("vs content-only", f"+{hybrid['vs content']:.0%}",
          delta=f"{hybrid['Hit Rate@10'] - content['Hit Rate@10']:+.1%} pts")

st.divider()

st.subheader("How it works")
s1, s2, s3 = st.columns(3)
with s1:
    st.markdown("**1 · Choose books**\n\nSearch the 10,000-book catalogue and pick 1–5 favourites.")
with s2:
    st.markdown("**2 · Score every book**\n\n"
                "📝 *Content*: TF-IDF on reader tags (genre, themes, author).  \n"
                "👥 *Readers*: item-item collaborative filtering on ratings.")
with s3:
    st.markdown(f"**3 · Blend and rank**\n\n"
                f"Both scores are standardised and blended with weight α = {rec.alpha}, "
                f"which was tuned on held-out users.")

st.divider()

st.subheader("Most-rated books in the catalogue")
popular = rec.books.nlargest(5, "ratings_count")
book_grid(popular.reset_index(drop=True), per_row=5, show_why=False, numbered=False)
