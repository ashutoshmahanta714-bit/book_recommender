from pathlib import Path

import joblib
import streamlit as st

from recommender import (
    prepare_model,
    recommend_for_profile,
    recommend_similar_to_books,
)

st.set_page_config(
    page_title="Project 726 — Book Recommendation System",
    page_icon="📚",
    layout="wide",
)

MODEL_PATH = Path(__file__).resolve().parent / "book_recommender.joblib"


@st.cache_resource(show_spinner="Loading recommendation model…")
def load_model():
    return prepare_model(joblib.load(MODEL_PATH))


st.title("📚 Project 726 — Book Recommendation System")
st.write(
    "Book recommendations using engineered user-interaction features and a "
    "tuned User-KNN + Item/Content Hybrid model."
)

if not MODEL_PATH.exists():
    st.error("Model file `book_recommender.joblib` was not found in the app folder.")
    st.stop()

model = load_model()
n_users, n_items = model["X"].shape
metrics = model["test_metrics"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Books in Catalogue", f"{n_items:,}")
m2.metric("Sampled User Profiles", f"{n_users:,}")
m3.metric("Test NDCG@10", f"{float(metrics.get('NDCG@10', 0)):.4f}")
m4.metric("Catalog Coverage", f"{float(metrics.get('Catalog_Coverage', 0)):.1%}")

tab_user, tab_books = st.tabs(
    ["Recommend for User (Best Model)", "Find Similar Books"]
)

with tab_user:
    st.subheader("Personalized Recommendations for a User Profile")
    profile_num = st.number_input(
        "Select User Profile (1 to 1,000)",
        min_value=1,
        max_value=n_users,
        value=1,
        step=1,
        help="Each number represents an anonymized user profile from the evaluated training sample.",
    )
    if st.button("Get User Recommendations", type="primary", key="btn_user"):
        with st.spinner("Generating recommendations…"):
            recs, msg = recommend_for_profile(model, int(profile_num) - 1, n=10)
        st.success(msg)
        st.dataframe(recs, use_container_width=True, hide_index=True)

with tab_books:
    st.subheader("Recommend Books Similar to Your Selection")
    meta = model["meta"]
    labels = [f"{row['Title']} — {row['Author']} [{row['ISBN']}]" for _, row in meta.iterrows()]
    label_to_idx = {label: i for i, label in enumerate(labels)}

    selected = st.multiselect(
        "Select up to 5 books you enjoy",
        options=labels,
        max_selections=5,
        placeholder="Type a book title or author…",
    )
    if st.button("Find Similar Books", type="primary", key="btn_books"):
        if not selected:
            st.warning("Please select at least one book.")
        else:
            with st.spinner("Finding similar books…"):
                recs = recommend_similar_to_books(model, [label_to_idx[x] for x in selected], n=10)
            st.dataframe(recs, use_container_width=True, hide_index=True)
