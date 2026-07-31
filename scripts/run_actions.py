import argparse
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_router.actions import run_bm25, run_dense, run_rewrite
from retrieval_router.config import (
    ACTION_DIR,
    CACHE_DIR,
    CORPUS_PATH,
    OUTPUT_DIR,
    QUERY_PATH,
    REWRITE_PATH,
)
from retrieval_router.io import read_json, read_jsonl, write_json, write_jsonl
from retrieval_router.metrics import evaluate


def action_path(name):
    return ACTION_DIR / f"{name}.jsonl"


def load_or_run(name, corpus, queries):
    path = action_path(name)
    if path.exists():
        return read_jsonl(path), None

    if name == "bm25":
        results, latency = run_bm25(corpus, queries)
    elif name == "dense":
        results, embeddings, latency = run_dense(corpus, queries)
        embedding_path = CACHE_DIR / "dense" / "query_embeddings.npy"
        embedding_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(embedding_path, embeddings)
    elif name == "rewrite":
        dense_results = read_jsonl(action_path("dense"))
        if not dense_results:
            raise FileNotFoundError("请先运行 dense")
        rewrites = read_jsonl(REWRITE_PATH)
        results, latency = run_rewrite(corpus, queries, rewrites, dense_results)
    else:
        raise ValueError(f"未知动作: {name}")

    write_jsonl(path, results)
    return results, latency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--actions",
        nargs="+",
        choices=["bm25", "dense", "rewrite"],
        default=["bm25", "dense", "rewrite"],
    )
    args = parser.parse_args()

    corpus = read_jsonl(CORPUS_PATH)
    queries = read_jsonl(QUERY_PATH)
    if not corpus or not queries:
        raise FileNotFoundError("请先运行 prepare_data.py")

    metric_path = OUTPUT_DIR / "action_metrics.json"
    report = read_json(metric_path) if metric_path.exists() else {}
    qrels = {row["query_id"]: row["corpusids"] for row in queries}

    for name in args.actions:
        results, latency = load_or_run(name, corpus, queries)
        rankings = {row["query_id"]: row["doc_ids"] for row in results}
        report.setdefault(name, {})
        report[name]["metrics"] = evaluate(rankings, qrels)
        if latency is not None:
            report[name]["mean_local_ms"] = latency
        write_json(metric_path, report)
        score = report[name]["metrics"]["nDCG@10"]
        print(f"{name}: nDCG@10={score:.4f}")


if __name__ == "__main__":
    main()

