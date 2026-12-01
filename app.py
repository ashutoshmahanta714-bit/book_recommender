from pathlib import Path

import joblib
import streamlit as st

from recommender import (
    prepare_model,
    recommend_for_profile,
    recommend_popular,
    recommend_similar_to_books,
)

st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model_files" / "book_recommender.joblib"


@st.cache_resource(show_spinner="Loading the trained recommendation model…")
def load_model():
    # Only load model files that you generated and trust.
    bundle = joblib.load(MODEL_PATH)
    return prepare_model(bundle)


st.title("📚 Book Recommendation System")
st.write("Discover books using a hybrid recommendation model trained on Book-Crossing interactions and book metadata.")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH.relative_to(ROOT)}")
    st.info("Place book_recommender.joblib inside the model_files folder, then restart the app.")
    st.stop()

try:
    model = load_model()
except Exception as exc:
    st.error("The saved model could not be loaded. Check that the model file and requirements.txt match this project.")
    st.exception(exc)
    st.stop()

n_users, n_items = model["X"].shape
metrics = model["test_metrics"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Books in catalogue", f"{n_items:,}")
m2.metric("Sampled profiles", f"{n_users:,}")
m3.metric("Test NDCG@10", f"{float(metrics.get('NDCG@10', 0)):.4f}")
m4.metric("Test catalogue coverage", f"{float(metrics.get('Catalog_Coverage', 0)):.1%}")

st.caption("Portfolio demo: the saved model covers a sampled set of 1,000 training users and 5,000 books. A profile number below is an anonymous row in that sample, not a real visitor account.")

profile_tab, similar_tab, popular_tab, about_tab = st.tabs(
    ["Sample profile recommendations", "Find similar books", "Popular books", "Model details"]
)

with profile_tab:
    st.subheader("Recommendations for a sampled reader")
    profile_number = st.number_input(
        "Sample profile number",
        min_value=1,
        max_value=n_users,
        value=1,
        step=1,
        help="This is a row number in the model's sampled user matrix, not the original Book-Crossing User-ID.",
    )
    if model.get("user_ids") is not None:
        source_user_id = int(model["user_ids"][int(profile_number) - 1])
        st.caption(f"Source dataset User-ID for this sample profile: {source_user_id}")
    else:
        st.caption("The current ZIP does not contain the original User-ID mapping, so profiles are shown by sample row number.")

    if st.button("Get recommendations", type="primary", key="profile_recommend"):
        with st.spinner("Finding similar readers and ranking unseen books…"):
            recs, explanation = recommend_for_profile(model, int(profile_number) - 1, n=10)
        st.success(explanation)
        st.dataframe(recs, use_container_width=True, hide_index=True)

with similar_tab:
    st.subheader("Build recommendations from books you like")
    meta = model["meta"]
    title_col = "Title" if "Title" in meta.columns else meta.columns[0]
    author_col = "Author" if "Author" in meta.columns else None
    labels = []
    for i, row in meta.iterrows():
        title = str(row.get(title_col, "Unknown title"))
        author = str(row.get(author_col, "Unknown author")) if author_col else "Unknown author"
        isbn = str(row.get("ISBN", model["items"][i]))
        labels.append(f"{title} — {author} [{isbn}]")
    label_to_index = {label: i for i, label in enumerate(labels)}
    selected_labels = st.multiselect(
        "Select up to five books you enjoy",
        options=labels,
        max_selections=5,
        placeholder="Start typing a book title or author…",
    )
    if st.button("Find similar books", type="primary", key="similar_recommend"):
        if not selected_labels:
            st.warning("Choose at least one book to continue.")
        else:
            recs = recommend_similar_to_books(model, [label_to_index[x] for x in selected_labels], n=10)
            st.dataframe(recs, use_container_width=True, hide_index=True)

with popular_tab:
    st.subheader("Most interacted books in the training sample")
    st.write("Popularity is based on the number of training interactions, not average reader ratings.")
    st.dataframe(recommend_popular(model, n=20), use_container_width=True, hide_index=True)

with about_tab:
    st.subheader("Model and evaluation")
    st.markdown(
        "The selected model combines User-KNN recommendations with item-item and metadata-content similarity. "
        "The validation-selected settings saved in the model are shown below."
    )
    p1, p2, p3 = st.columns(3)
    p1.metric("User neighbours", str(model["params"]["neighbours"]))
    p2.metric("User-KNN weight", f"{model['params']['user_weight']:.2f}")
    p3.metric("Item/content hybrid weight", f"{model['params']['hybrid_weight']:.2f}")

    st.markdown("**Saved test metrics**")
    metric_columns = st.columns(5)
    for col, key in zip(metric_columns, ["Precision@10", "Recall@10", "NDCG@10", "MAP@10", "Catalog_Coverage"]):
        value = float(metrics.get(key, 0.0))
        display_value = f"{value:.1%}" if key == "Catalog_Coverage" else f"{value:.4f}"
        col.metric(key, display_value)

    st.info(
        "These are the notebook's benchmark results on its sampled evaluation setup. "
        "They are not a guarantee of recommendation quality for every new user or the full Book-Crossing catalogue."
    )

st.divider()
st.caption("Built with Python, Pandas, SciPy, scikit-learn, Joblib and Streamlit.")
