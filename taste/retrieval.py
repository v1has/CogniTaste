"""Exact cosine retrieval. All similarity scores are local to one vector space."""

import numpy as np

from .encode import unit


def centers(vectors):
    """Deterministic two-means on the sphere, seeded with the farthest pair."""
    if len(vectors) < 3:
        return vectors
    a, b = np.unravel_index(
        np.argmin(vectors @ vectors.T), (len(vectors), len(vectors))
    )
    c = vectors[[a, b]].copy()
    for _ in range(16):
        labels = (vectors @ c.T).argmax(axis=1)
        if len(set(labels)) < 2:
            return c[:1]
        updated = unit([vectors[labels == i].mean(axis=0) for i in range(2)])
        if np.allclose(c, updated):
            break
        c = updated
    return c


def rank_vector(
    query, memories, strategy="context-knn", context="", min_similarity=0.55
):
    """Return score and auditable signed evidence for one unit query."""
    relevant = [
        m
        for m in memories
        if m["label"]
        and (not strategy.startswith("context-") or m["context"] == context)
    ]
    evidence, votes, best = {}, {}, []
    for side, sign in [("preferred", 1), ("rejected", -1)]:
        selected = [m for m in relevant if m["label"] == sign]
        if not selected:
            evidence[side] = []
            continue
        matrix = np.stack([m["vector"] for m in selected])
        sim = matrix @ query
        order = np.argsort(-sim, kind="stable")[:3]
        evidence[side] = [
            {"id": selected[i]["id"], "similarity": float(sim[i])} for i in order
        ]
        best.append(float(sim[order[0]]))
        if strategy == "raw":
            votes[side] = sim.mean()
        elif strategy.endswith("centroid"):
            votes[side] = query @ unit(matrix.mean(axis=0))
        elif strategy == "clusters":
            votes[side] = np.max(centers(matrix) @ query)
        elif strategy == "nearest":
            votes[side] = sim.max()
        elif strategy == "context-knn":
            votes[side] = sim[order[:2]].mean()
        else:
            raise ValueError(f"Unknown strategy {strategy}")
    if len(votes) < 2:
        return dict(score=None, reason="missing signed evidence", **evidence)
    score = float(votes["preferred"] - votes["rejected"])
    reason = None
    if max(best) < min_similarity:
        reason = "weak reference match"
    elif abs(score) < 0.015:
        reason = "conflicting or indistinct evidence"
    return dict(score=score, reason=reason, **evidence)
