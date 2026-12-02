from pathlib import Path

import joblib
import streamlit as st

from recommender import prepare_model, recommend_similar_to_books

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
st.write("Select books you enjoy to get recommendations using Item-KNN and TF-IDF content similarity.")

if not MODEL_PATH.exists():
    st.error("Model file `book_recommender.joblib` was not found in the app folder.")
    st.stop()

model = load_model()
meta = model["meta"]
metrics = model["test_metrics"]

m1, m2, m3 = st.columns(3)
m1.metric("Books in Catalogue", f"{len(meta):,}")
m2.metric("Test NDCG@10", f"{float(metrics.get('NDCG@10', 0)):.4f}")
m3.metric("Catalog Coverage", f"{float(metrics.get('Catalog_Coverage', 0)):.1%}")

st.subheader("Find Similar Books")
labels = [f"{row['Title']} — {row['Author']} [{row['ISBN']}]" for _, row in meta.iterrows()]
label_to_idx = {label: i for i, label in enumerate(labels)}

selected = st.multiselect(
    "Select up to 5 books you enjoy",
    options=labels,
    max_selections=5,
    placeholder="Type a book title or author…",
)

if st.button("Find Similar Books", type="primary"):
    if not selected:
        st.warning("Please select at least one book.")
    else:
        recs = recommend_similar_to_books(model, [label_to_idx[x] for x in selected], n=10)
        st.dataframe(recs, use_container_width=True, hide_index=True)
