import time

import bm25s
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from retrieval_router.config import (
    BATCH_SIZE,
    BM25_B,
    BM25_K1,
    CACHE_DIR,
    MODEL_NAME,
    RRF_K,
    RRF_WEIGHTS,
    TOP_K,
)
from retrieval_router.metrics import weighted_rrf


TOKEN_PATTERN = r"(?u)\b[a-z0-9]+\b"


def tokenize(texts):
    return bm25s.tokenize(
        texts,
        token_pattern=TOKEN_PATTERN,
        stopwords=[],
        return_ids=False,
        show_progress=False,
    )


def run_bm25(corpus, queries):
    index_dir = CACHE_DIR / "bm25"
    if (index_dir / "params.index.json").exists():
        retriever = bm25s.BM25.load(index_dir, mmap=True)
    else:
        retriever = bm25s.BM25(k1=BM25_K1, b=BM25_B, method="lucene")
        retriever.index(tokenize([row["text"] for row in corpus]))
        index_dir.mkdir(parents=True, exist_ok=True)
        retriever.save(index_dir)

    doc_ids = [row["corpusid"] for row in corpus]
    start = time.perf_counter()
    ranked_ids, ranked_scores = retriever.retrieve(
        tokenize([row["query"] for row in queries]),
        corpus=doc_ids,
        k=TOP_K,
    )
    mean_ms = (time.perf_counter() - start) * 1000 / len(queries)

    results = []
    for query, ids, scores in zip(queries, ranked_ids, ranked_scores):
        results.append(
            {
                "query_id": query["query_id"],
                "doc_ids": [int(value) for value in ids],
                "scores": [float(value) for value in scores],
            }
        )
    return results, mean_ms


def load_dense_model():
    if not torch.cuda.is_available():
        raise RuntimeError("Dense 复现需要 CUDA")
    model = SentenceTransformer(
        MODEL_NAME,
        device="cuda",
        model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    )
    model.max_seq_length = 512
    return model


def load_corpus_embeddings(model, corpus):
    path = CACHE_DIR / "dense" / "corpus_embeddings.npy"
    if path.exists():
        embeddings = np.load(path).astype("float32")
        if len(embeddings) != len(corpus):
            raise ValueError("语料向量数量不一致")
        return embeddings

    path.parent.mkdir(parents=True, exist_ok=True)
    embeddings = model.encode_document(
        [row["text"] for row in corpus],
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")
    np.save(path, embeddings)
    return embeddings


def make_index(embeddings):
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def dense_search(model, index, doc_ids, texts):
    start = time.perf_counter()
    embeddings = model.encode_query(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")
    scores, indices = index.search(embeddings, TOP_K)
    mean_ms = (time.perf_counter() - start) * 1000 / len(texts)

    rankings = []
    for score_row, index_row in zip(scores, indices):
        rankings.append(
            {
                "doc_ids": [doc_ids[index] for index in index_row],
                "scores": [float(value) for value in score_row],
            }
        )
    return rankings, embeddings, mean_ms


def run_dense(corpus, queries):
    model = load_dense_model()
    corpus_embeddings = load_corpus_embeddings(model, corpus)
    index = make_index(corpus_embeddings)
    doc_ids = [row["corpusid"] for row in corpus]
    rankings, query_embeddings, mean_ms = dense_search(
        model, index, doc_ids, [row["query"] for row in queries]
    )
    results = [
        {"query_id": query["query_id"], **ranking}
        for query, ranking in zip(queries, rankings)
    ]
    return results, query_embeddings, mean_ms


def run_rewrite(corpus, queries, rewrites, dense_results):
    rewrite_by_id = {row["query_id"]: row["rewrite"] for row in rewrites}
    missing = [row["query_id"] for row in queries if row["query_id"] not in rewrite_by_id]
    if missing:
        raise ValueError(f"缺少 {len(missing)} 条 rewrite")

    model = load_dense_model()
    corpus_embeddings = load_corpus_embeddings(model, corpus)
    index = make_index(corpus_embeddings)
    doc_ids = [row["corpusid"] for row in corpus]
    rewrite_rankings, _, mean_ms = dense_search(
        model,
        index,
        doc_ids,
        [rewrite_by_id[row["query_id"]] for row in queries],
    )

    dense_by_id = {row["query_id"]: row for row in dense_results}
    results = []
    fusion_start = time.perf_counter()
    for query, rewrite_ranking in zip(queries, rewrite_rankings):
        query_id = query["query_id"]
        ids, scores = weighted_rrf(
            [dense_by_id[query_id]["doc_ids"], rewrite_ranking["doc_ids"]],
            weights=RRF_WEIGHTS,
            rrf_k=RRF_K,
            top_k=TOP_K,
        )
        results.append({"query_id": query_id, "doc_ids": ids, "scores": scores})
    mean_ms += (time.perf_counter() - fusion_start) * 1000 / len(queries)
    return results, mean_ms

