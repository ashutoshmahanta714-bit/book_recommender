"""Inference helpers for the saved Book-Crossing hybrid recommender."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def normalize_rows(matrix: csr_matrix) -> csr_matrix:
    """Scale each non-empty sparse row by its maximum value."""
    result = matrix.tocsr(copy=True).astype(np.float32)
    for row in range(result.shape[0]):
        start, end = result.indptr[row], result.indptr[row + 1]
        if end > start:
            peak = float(result.data[start:end].max())
            if peak > 0:
                result.data[start:end] /= peak
    return result


def prepare_model(bundle: dict[str, Any]) -> dict[str, Any]:
    """Validate the export and precompute the item/content score component."""
    required = {"items", "meta", "X", "S_item", "S_content", "item_pop", "params", "test_metrics"}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"Model bundle is missing required keys: {', '.join(sorted(missing))}")

    X = bundle["X"].tocsr().astype(np.float32)
    S_item = bundle["S_item"].tocsr().astype(np.float32)
    S_content = bundle["S_content"].tocsr().astype(np.float32)
    items = np.asarray(bundle["items"]).astype(str)
    meta = bundle["meta"].reset_index(drop=True).copy()
    item_pop = np.asarray(bundle["item_pop"], dtype=np.float32)

    n_users, n_items = X.shape
    if len(items) != n_items or len(meta) != n_items or len(item_pop) != n_items:
        raise ValueError("The saved item metadata and model matrices do not have matching lengths.")
    if S_item.shape != (n_items, n_items) or S_content.shape != (n_items, n_items):
        raise ValueError("Saved item-similarity matrices have an unexpected shape.")

    params = bundle["params"]
    item_weight = float(params.get("item_weight", 0.70))
    content_weight = float(params.get("content_weight", 0.30))
    user_weight = float(params.get("user_weight", 0.70))
    hybrid_weight = float(params.get("hybrid_weight", 0.30))
    k = int(params.get("neighbours", 50))

    item_scores = normalize_rows(X @ S_item)
    content_scores = normalize_rows(X @ S_content)
    hybrid_scores = normalize_rows(item_weight * item_scores + content_weight * content_scores)

    knn = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=min(k + 1, n_users),
        n_jobs=-1,
    ).fit(X)

    user_ids = bundle.get("user_ids")
    if user_ids is not None and len(user_ids) != n_users:
        user_ids = None

    return {
        "X": X,
        "items": items,
        "meta": meta,
        "item_pop": item_pop,
        "S_item": S_item,
        "S_content": S_content,
        "hybrid_scores": hybrid_scores,
        "knn": knn,
        "params": {
            "neighbours": k,
            "user_weight": user_weight,
            "hybrid_weight": hybrid_weight,
        },
        "test_metrics": bundle["test_metrics"],
        "user_ids": user_ids,
    }


def _format_recommendations(model: dict[str, Any], candidate_ids: np.ndarray, scores: np.ndarray, source: str) -> pd.DataFrame:
    result = model["meta"].iloc[candidate_ids].copy().reset_index(drop=True)
    result.insert(0, "Rank", np.arange(1, len(result) + 1))
    result["Score"] = np.round(scores[candidate_ids], 4)
    result["Recommendation type"] = source
    return result


def recommend_for_profile(model: dict[str, Any], profile_index: int, n: int = 10) -> tuple[pd.DataFrame, str]:
    """Recommend for an anonymous sampled profile; profile_index is zero-based."""
    X = model["X"]
    n_users, n_items = X.shape
    if not 0 <= profile_index < n_users:
        raise ValueError(f"Profile index must be between 0 and {n_users - 1}.")

    k = min(int(model["params"]["neighbours"]), max(0, n_users - 1))
    if k < 1:
        return recommend_popular(model, n), "Popularity fallback (not enough profiles)"

    distances, neighbours = model["knn"].kneighbors(X.getrow(profile_index), n_neighbors=min(k + 1, n_users))
    neighbour_ids: list[int] = []
    similarities: list[float] = []
    for neighbour_id, distance in zip(neighbours[0], distances[0]):
        neighbour_id = int(neighbour_id)
        similarity = max(0.0, 1.0 - float(distance))
        if neighbour_id != profile_index and similarity > 0:
            neighbour_ids.append(neighbour_id)
            similarities.append(similarity)
        if len(neighbour_ids) >= k:
            break

    if neighbour_ids:
        user_vector = csr_matrix(
            (np.asarray(similarities, dtype=np.float32),
             (np.zeros(len(neighbour_ids), dtype=np.int32), np.asarray(neighbour_ids, dtype=np.int32))),
            shape=(1, n_users),
        )
        user_scores = normalize_rows(user_vector @ X)
    else:
        user_scores = csr_matrix((1, n_items), dtype=np.float32)

    user_weight = float(model["params"]["user_weight"])
    hybrid_weight = float(model["params"]["hybrid_weight"])
    profile_hybrid = normalize_rows(model["hybrid_scores"].getrow(profile_index))
    final_scores = (user_weight * user_scores + hybrid_weight * profile_hybrid).toarray().ravel()

    seen = X.getrow(profile_index).indices
    final_scores[seen] = -np.inf
    candidate_ids = np.argsort(final_scores)[::-1]
    candidate_ids = candidate_ids[np.isfinite(final_scores[candidate_ids])][:n]
    if len(candidate_ids) == 0:
        return recommend_popular(model, n), "Popularity fallback (no unseen scored books)"

    frame = _format_recommendations(model, candidate_ids, final_scores, "Tuned User-KNN + item/content hybrid")
    return frame, "Personalized recommendation for a sampled training profile"


def recommend_similar_to_books(model: dict[str, Any], seed_indices: list[int], n: int = 10) -> pd.DataFrame:
    """Recommend books similar to one or more visitor-selected titles."""
    if not seed_indices:
        raise ValueError("Select at least one book first.")
    n_items = len(model["items"])
    seed_indices = sorted({int(i) for i in seed_indices})
    if any(i < 0 or i >= n_items for i in seed_indices):
        raise ValueError("One or more selected book indexes are invalid.")

    seed_vector = csr_matrix(
        (np.ones(len(seed_indices), dtype=np.float32),
         (np.zeros(len(seed_indices), dtype=np.int32), np.asarray(seed_indices, dtype=np.int32))),
        shape=(1, n_items),
    )
    params = model["params"]
    scores = (
        float(0.70) * (seed_vector @ model["S_item"])
        + float(0.30) * (seed_vector @ model["S_content"])
    ).toarray().ravel()
    scores[seed_indices] = -np.inf
    ranked = np.argsort(scores)[::-1]
    candidate_ids = ranked[np.isfinite(scores[ranked])][:n]
    return _format_recommendations(model, candidate_ids, scores, "Similar to your selected books")


def recommend_popular(model: dict[str, Any], n: int = 10) -> pd.DataFrame:
    scores = np.asarray(model["item_pop"], dtype=np.float32).copy()
    ranked = np.argsort(scores)[::-1][:n]
    return _format_recommendations(model, ranked, scores, "Most interacted books in training data")
