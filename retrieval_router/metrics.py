import math


def hit_at_k(ranked_ids, relevant_ids, k=10):
    relevant_ids = set(relevant_ids)
    return int(any(doc_id in relevant_ids for doc_id in ranked_ids[:k]))


def ndcg_at_k(ranked_ids, relevant_ids, k=10):
    relevant_ids = set(relevant_ids)
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked_ids[:k], start=1)
        if doc_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked_ids, relevant_ids, k=100):
    relevant_ids = set(relevant_ids)
    if not relevant_ids:
        return 0.0
    hits = sum(doc_id in relevant_ids for doc_id in ranked_ids[:k])
    return hits / len(relevant_ids)


def mrr_at_k(ranked_ids, relevant_ids, k=10):
    relevant_ids = set(relevant_ids)
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1 / rank
    return 0.0


def evaluate(rankings, qrels):
    scores = {"Hit@10": [], "nDCG@10": [], "Recall@100": [], "MRR@10": []}
    for query_id, relevant_ids in qrels.items():
        ranked_ids = rankings.get(query_id, [])
        scores["Hit@10"].append(hit_at_k(ranked_ids, relevant_ids))
        scores["nDCG@10"].append(ndcg_at_k(ranked_ids, relevant_ids))
        scores["Recall@100"].append(recall_at_k(ranked_ids, relevant_ids))
        scores["MRR@10"].append(mrr_at_k(ranked_ids, relevant_ids))
    if not qrels:
        raise ValueError("qrels 为空")
    return {name: sum(values) / len(values) for name, values in scores.items()}


def weighted_rrf(rankings, weights=(0.5, 1.0), rrf_k=0, top_k=100):
    scores = {}
    for ranking, weight in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (rrf_k + rank)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], str(item[0])))
    ranked = ranked[:top_k]
    return [doc_id for doc_id, _ in ranked], [score for _, score in ranked]

