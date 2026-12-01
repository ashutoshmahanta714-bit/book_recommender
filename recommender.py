import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def normalize_rows(matrix):
    result = matrix.tocsr(copy=True).astype(np.float32)
    for row in range(result.shape[0]):
        start, end = result.indptr[row], result.indptr[row + 1]
        if end > start:
            peak = float(result.data[start:end].max())
            if peak > 0:
                result.data[start:end] /= peak
    return result


def prepare_model(bundle):
    X = bundle["X"].tocsr().astype(np.float32)
    S_item = bundle["S_item"].tocsr().astype(np.float32)
    S_content = bundle["S_content"].tocsr().astype(np.float32)
    params = bundle["params"]
    k = int(params.get("neighbours", 50))

    item_scores = normalize_rows(X @ S_item)
    content_scores = normalize_rows(X @ S_content)
    hybrid_scores = normalize_rows(0.70 * item_scores + 0.30 * content_scores)

    knn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=k + 1).fit(X)

    return {
        "X": X,
        "meta": bundle["meta"].reset_index(drop=True),
        "S_item": S_item,
        "S_content": S_content,
        "hybrid_scores": hybrid_scores,
        "knn": knn,
        "params": params,
        "test_metrics": bundle["test_metrics"],
    }


def format_recs(model, ids, scores, source):
    df = model["meta"].iloc[ids].copy().reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    df["Score"] = np.round(scores[ids], 4)
    df["Method"] = source
    return df


def recommend_for_profile(model, profile_index, n=10):
    X = model["X"]
    k = int(model["params"].get("neighbours", 50))
    distances, neighbours = model["knn"].kneighbors(X.getrow(profile_index), n_neighbors=k + 1)

    sim_ids, sims = [], []
    for uid, dist in zip(neighbours[0], distances[0]):
        sim = 1.0 - float(dist)
        if int(uid) != profile_index and sim > 0:
            sim_ids.append(int(uid))
            sims.append(sim)

    user_vec = csr_matrix((sims, (np.zeros(len(sim_ids), int), sim_ids)), shape=(1, X.shape[0]))
    user_scores = normalize_rows(user_vec @ X)

    u_w = float(model["params"].get("user_weight", 0.70))
    h_w = float(model["params"].get("hybrid_weight", 0.30))
    hybrid_row = normalize_rows(model["hybrid_scores"].getrow(profile_index))

    scores = (u_w * user_scores + h_w * hybrid_row).toarray().ravel()
    scores[X.getrow(profile_index).indices] = -np.inf
    top_ids = np.argsort(scores)[::-1][:n]
    return format_recs(model, top_ids, scores, "Tuned User-KNN + Hybrid"), "Personalized recommendations generated"


def recommend_similar_to_books(model, seed_indices, n=10):
    n_items = model["X"].shape[1]
    seed_vec = csr_matrix(
        (np.ones(len(seed_indices), np.float32), (np.zeros(len(seed_indices), int), seed_indices)),
        shape=(1, n_items),
    )
    scores = (0.70 * (seed_vec @ model["S_item"]) + 0.30 * (seed_vec @ model["S_content"])).toarray().ravel()
    scores[seed_indices] = -np.inf
    top_ids = np.argsort(scores)[::-1][:n]
    return format_recs(model, top_ids, scores, "Item + Content Similarity")
