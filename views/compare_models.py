import altair as alt
import pandas as pd
import streamlit as st

from hybrid_recommender import MODES
from ui import get_recommender, quick_pick_rows

rec = get_recommender()
books = rec.books

HIGHLIGHT = "#2a78d6"  # the chosen (hybrid) model
MUTED = "#9a9891"      # the other models

st.title("📊 Comparing Models")
st.markdown(
    "Every model was evaluated the same way on **2,000 test users** who were never used for "
    "training or tuning: give the model 3 books the user liked, hide a 4th liked book, and "
    "check where the hidden book ranks among all 10,000."
)

# ------------------------------------------------------------- test results
res = (pd.DataFrame(rec.config["test_results"]).T
       .rename_axis("Model").reset_index())
chosen = res["Model"].str.startswith("Hybrid content+CF")
res["Chosen"] = chosen.map({True: "Final model", False: "Other"})


def bar_chart(metric: str, fmt: str, title: str) -> alt.Chart:
    base = alt.Chart(res).encode(
        y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{metric}:Q", title=title, axis=alt.Axis(format=fmt, grid=True, gridOpacity=0.3)),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip(f"{metric}:Q", format=fmt.replace("%", ".1%"))],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=22).encode(
        color=alt.Color("Chosen:N", scale=alt.Scale(domain=["Final model", "Other"],
                                                    range=[HIGHLIGHT, MUTED]), legend=None),
    )
    labels = base.mark_text(align="left", dx=4).encode(
        text=alt.Text(f"{metric}:Q", format=fmt.replace("%", ".1%") if "%" in fmt else ".3f"),
    )
    return (bars + labels).properties(height=210)


c1, c2 = st.columns(2)
with c1:
    st.markdown("**Hit Rate@10**: share of users whose hidden book was in the top 10")
    st.altair_chart(bar_chart("Hit Rate@10", "%", "Hit Rate@10 (higher is better)"),
                    width="stretch")
with c2:
    st.markdown("**MRR**: mean of 1 / rank of the hidden book")
    st.altair_chart(bar_chart("MRR", ".2f", "MRR (higher is better)"), width="stretch")
st.caption(f"Blue = the model used in the app (content + item-item CF, α = {rec.alpha}). "
           "Random guessing would score a Hit Rate@10 of about 0.1%.")

with st.expander("Table view"):
    st.dataframe(
        res.drop(columns="Chosen"),
        hide_index=True, width="stretch",
        column_config={
            "Hit Rate@10": st.column_config.NumberColumn(format="percent"),
            "MRR": st.column_config.NumberColumn(format="%.4f"),
            "Median rank": st.column_config.NumberColumn(help="Lower is better", format="%d"),
            "vs content": st.column_config.NumberColumn("Hit Rate vs content-only", format="percent"),
        },
    )

st.markdown(
    """
**What the numbers say**
- **Content (TF-IDF)** and **item-item CF** reach a similar hit rate, but they make *different* mistakes.
  Content keeps results on-topic (good median rank). CF finds "readers also liked" links that tags miss,
  but it is noisy for books with few ratings (poor median rank).
- **SVD** (matrix factorisation) is weakest because the sampled ratings are too sparse.
- The **hybrid** blends both signals and beats each one alone (**+17%** hit rate over content-only).
  Adding SVD as a third signal did not help, so the app does not use it.
"""
)

# ----------------------------------------------------------- live comparison
st.divider()
st.subheader("Try it: the same books, three models")

st.session_state.setdefault("cmp_picked", quick_pick_rows("🚀 Sci-Fi")[:2])
picked = st.multiselect(
    "Input books",
    options=list(range(len(books))),
    format_func=lambda i: books.at[i, "label"],
    max_selections=5,
    key="cmp_picked",
)
excl = st.toggle("Hide same author / series", value=True)

if not picked:
    st.info("Pick at least one book.")
else:
    lists = {
        m: rec.recommend(picked, n=10, mode=m, exclude_same_author=excl, exclude_same_series=excl)
        for m in ("content", "collaborative", "hybrid")
    }
    in_all = set.intersection(*(set(df["row"]) for df in lists.values()))
    for col, (m, df) in zip(st.columns(3), lists.items()):
        with col:
            st.markdown(f"**{MODES[m]}**")
            lines = [
                f"{i}. {'**' if r.row in in_all else ''}{r.title}{'**' if r.row in in_all else ''}"
                f"  \n<small style='opacity:.7'>{r.first_author}</small>"
                for i, r in enumerate(df.itertuples(), 1)
            ]
            st.markdown("\n".join(lines), unsafe_allow_html=True)
    st.caption("**Bold** = recommended by all three models.")
