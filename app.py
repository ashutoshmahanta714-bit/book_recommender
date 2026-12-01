from pathlib import Path

import joblib
import streamlit as st

from recommender import (
    prepare_model,
    recommend_for_profile,
    recommend_popular,
    recommend_similar_to_books,
)

st.set_page_config(page_title="Project 726 — Book Recommender", page_icon="📚", layout="wide")

MODEL_PATH = Path(__file__).resolve().parent / "book_recommender.joblib"


@st.cache_resource
def load_model():
    return prepare_model(joblib.load(MODEL_PATH))


st.title("📚 Book Recommendation System (Project 726)")
st.write("Hybrid book recommender using User-KNN, Item-KNN, and TF-IDF book metadata.")

if not MODEL_PATH.exists():
    st.error("book_recommender.joblib not found in the app folder.")
    st.stop()

model = load_model()
n_users, n_items = model["X"].shape
metrics = model["test_metrics"]

tab1, tab2, tab3, tab4 = st.tabs(["User Profile", "Similar Books", "Popular Books", "Model Metrics"])

with tab1:
    profile_num = st.number_input("Select User Profile (1 to 1,000)", min_value=1, max_value=n_users, value=1, step=1)
    if st.button("Get Recommendations", type="primary"):
        recs, msg = recommend_for_profile(model, int(profile_num) - 1, n=10)
        st.success(msg)
        st.dataframe(recs, use_container_width=True, hide_index=True)

with tab2:
    meta = model["meta"]
    labels = [f"{row['Title']} — {row['Author']} [{row['ISBN']}]" for _, row in meta.iterrows()]
    label_to_idx = {label: i for i, label in enumerate(labels)}

    selected = st.multiselect("Pick up to 5 books you like", options=labels, max_selections=5)
    if st.button("Find Similar Books", type="primary"):
        if not selected:
            st.warning("Please select at least one book.")
        else:
            recs = recommend_similar_to_books(model, [label_to_idx[x] for x in selected], n=10)
            st.dataframe(recs, use_container_width=True, hide_index=True)

with tab3:
    st.dataframe(recommend_popular(model, n=20), use_container_width=True, hide_index=True)

with tab4:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Books", f"{n_items:,}")
    c2.metric("Sampled Users", f"{n_users:,}")
    c3.metric("Test NDCG@10", f"{float(metrics.get('NDCG@10', 0)):.4f}")
    c4.metric("Catalog Coverage", f"{float(metrics.get('Catalog_Coverage', 0)):.1%}")
