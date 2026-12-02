import numpy as np
from scipy.sparse import csr_matrix


def prepare_model(bundle):
    return {
        "meta": bundle["meta"].reset_index(drop=True),
        "S_item": bundle["S_item"].tocsr().astype(np.float32),
        "S_content": bundle["S_content"].tocsr().astype(np.float32),
        "test_metrics": bundle["test_metrics"],
    }


def recommend_similar_to_books(model, seed_indices, n=10):
    n_items = model["S_item"].shape[0]
    seed_vec = csr_matrix(
        (np.ones(len(seed_indices), np.float32), (np.zeros(len(seed_indices), int), seed_indices)),
        shape=(1, n_items),
    )
    scores = (0.70 * (seed_vec @ model["S_item"]) + 0.30 * (seed_vec @ model["S_content"])).toarray().ravel()
    scores[seed_indices] = -np.inf
    top_ids = np.argsort(scores)[::-1][:n]

    df = model["meta"].iloc[top_ids].copy().reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    df["Score"] = np.round(scores[top_ids], 4)
    return df
