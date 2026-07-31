import math
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from retrieval_router.metrics import ndcg_at_k


TOKEN_PATTERN = re.compile(r"(?u)\b[a-z0-9]+\b")
ACRONYM_PATTERN = re.compile(r"\b[A-Z][A-Z0-9-]+\b")

QUERY_FEATURES = [
    "query_token_count",
    "query_number_count",
    "query_acronym_count",
    "query_special_count",
]
BM25_FEATURES = [
    "bm25_top1",
    "bm25_gap12",
    "bm25_top5_mean",
    "bm25_top10_mean",
    "bm25_top10_std",
    "bm25_top1_coverage",
    "bm25_top5_coverage",
]
DENSE_FEATURES = [
    "dense_top1",
    "dense_gap12",
    "dense_top5_mean",
    "dense_top10_mean",
    "dense_top10_std",
    "bm25_dense_jaccard10",
    "bm25_dense_jaccard50",
    "bm25_dense_reciprocal_overlap10",
    "dense_top10_document_diversity",
]


def tokens(text):
    return TOKEN_PATTERN.findall(text.lower())


def score_features(scores, prefix):
    values = np.asarray(scores, dtype="float32")
    return {
        f"{prefix}_top1": float(values[0]),
        f"{prefix}_gap12": float(values[0] - values[1]),
        f"{prefix}_top5_mean": float(values[:5].mean()),
        f"{prefix}_top10_mean": float(values[:10].mean()),
        f"{prefix}_top10_std": float(values[:10].std()),
    }


def coverage(query_tokens, document_tokens):
    query_tokens = set(query_tokens)
    if not query_tokens:
        return 0.0
    return len(query_tokens & document_tokens) / len(query_tokens)


def reciprocal_overlap(left, right):
    left_rank = {doc_id: rank for rank, doc_id in enumerate(left[:10], start=1)}
    right_rank = {doc_id: rank for rank, doc_id in enumerate(right[:10], start=1)}
    overlap = set(left_rank) & set(right_rank)
    value = sum(1 / (left_rank[doc_id] + right_rank[doc_id]) for doc_id in overlap)
    maximum = sum(1 / (2 * rank) for rank in range(1, 11))
    return value / maximum


def build_rows(queries, corpus, actions, corpus_embeddings):
    action_by_id = {
        name: {row["query_id"]: row for row in results}
        for name, results in actions.items()
    }
    corpus_text = {row["corpusid"]: row["text"] for row in corpus}
    corpus_index = {row["corpusid"]: index for index, row in enumerate(corpus)}
    document_tokens = {}

    def get_document_tokens(doc_id):
        if doc_id not in document_tokens:
            document_tokens[doc_id] = set(tokens(corpus_text[doc_id]))
        return document_tokens[doc_id]

    rows = []
    for query in queries:
        query_id = query["query_id"]
        query_tokens = tokens(query["query"])
        bm25 = action_by_id["bm25"][query_id]
        dense = action_by_id["dense"][query_id]
        rewrite = action_by_id["rewrite"][query_id]

        bm25_top5_tokens = set().union(
            *(get_document_tokens(doc_id) for doc_id in bm25["doc_ids"][:5])
        )
        vector_indices = [corpus_index[doc_id] for doc_id in dense["doc_ids"][:10]]
        vectors = np.asarray(corpus_embeddings[vector_indices], dtype="float32")
        vector_sum = vectors.sum(axis=0)
        pair_similarity = (
            float(vector_sum @ vector_sum) - float((vectors * vectors).sum())
        ) / (len(vectors) * (len(vectors) - 1))

        bm25_top10 = set(bm25["doc_ids"][:10])
        dense_top10 = set(dense["doc_ids"][:10])
        bm25_top50 = set(bm25["doc_ids"][:50])
        dense_top50 = set(dense["doc_ids"][:50])
        features = {
            "query_token_count": len(query_tokens),
            "query_number_count": sum(token.isdigit() for token in query_tokens),
            "query_acronym_count": len(ACRONYM_PATTERN.findall(query["query"])),
            "query_special_count": sum(
                not char.isalnum() and not char.isspace() for char in query["query"]
            ),
            **score_features(bm25["scores"], "bm25"),
            "bm25_top1_coverage": coverage(
                query_tokens, get_document_tokens(bm25["doc_ids"][0])
            ),
            "bm25_top5_coverage": coverage(query_tokens, bm25_top5_tokens),
            **score_features(dense["scores"], "dense"),
            "bm25_dense_jaccard10": len(bm25_top10 & dense_top10)
            / len(bm25_top10 | dense_top10),
            "bm25_dense_jaccard50": len(bm25_top50 & dense_top50)
            / len(bm25_top50 | dense_top50),
            "bm25_dense_reciprocal_overlap10": reciprocal_overlap(
                bm25["doc_ids"], dense["doc_ids"]
            ),
            "dense_top10_document_diversity": 1 - pair_similarity,
        }

        relevant = query["corpusids"]
        bm25_ndcg = ndcg_at_k(bm25["doc_ids"], relevant)
        dense_ndcg = ndcg_at_k(dense["doc_ids"], relevant)
        rewrite_ndcg = ndcg_at_k(rewrite["doc_ids"], relevant)
        rows.append(
            {
                "query_id": query_id,
                "group_id": query["group_id"],
                "fold": query["fold"],
                "tokens": query_tokens,
                "features": features,
                "labels": {
                    "bm25_ndcg": bm25_ndcg,
                    "dense_ndcg": dense_ndcg,
                    "rewrite_ndcg": rewrite_ndcg,
                    "delta1": dense_ndcg - bm25_ndcg,
                    "delta2": rewrite_ndcg - dense_ndcg,
                },
            }
        )
    return rows


def idf_features(train_rows, rows):
    frequency = Counter(token for row in train_rows for token in set(row["tokens"]))
    count = len(train_rows)
    rare_limit = max(1, round(0.05 * count))
    unseen = math.log(count + 1) + 1
    output = []
    for row in rows:
        values = [
            math.log((count + 1) / (frequency.get(token, 0) + 1)) + 1
            for token in row["tokens"]
        ]
        rare = sum(frequency.get(token, 0) <= rare_limit for token in row["tokens"])
        output.append(
            [
                float(np.mean(values)) if values else unseen,
                max(values, default=unseen),
                rare / len(values) if values else 0.0,
            ]
        )
    return np.asarray(output, dtype="float32")


def scalar_features(rows, names):
    return np.asarray(
        [[row["features"][name] for name in names] for row in rows],
        dtype="float32",
    )


def prepare_fold(rows, query_embeddings, fold, gate):
    train_indices = np.asarray(
        [index for index, row in enumerate(rows) if row["fold"] != fold]
    )
    dev_indices = np.asarray(
        [index for index, row in enumerate(rows) if row["fold"] == fold]
    )
    train_rows = [rows[index] for index in train_indices]

    names = BM25_FEATURES if gate == "gate1" else BM25_FEATURES + DENSE_FEATURES
    matrix = np.concatenate(
        [
            scalar_features(rows, QUERY_FEATURES),
            idf_features(train_rows, rows),
            scalar_features(rows, names),
        ],
        axis=1,
    )
    if gate == "gate2":
        pca = PCA(n_components=64, svd_solver="randomized", random_state=42)
        pca_values = pca.fit_transform(query_embeddings[train_indices])
        all_pca = np.empty((len(rows), 64), dtype="float32")
        all_pca[train_indices] = pca_values
        all_pca[dev_indices] = pca.transform(query_embeddings[dev_indices])
        matrix = np.concatenate([matrix, all_pca], axis=1)

    scaler = StandardScaler().fit(matrix[train_indices])
    matrix = scaler.transform(matrix).astype("float32")
    return train_indices, dev_indices, matrix[train_indices], matrix[dev_indices]

