import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_router.config import (
    ACTION_DIR,
    CACHE_DIR,
    CORPUS_PATH,
    OUTPUT_DIR,
    QUERY_PATH,
    REWRITE_PATH,
    ROOT,
)
from retrieval_router.features import build_rows
from retrieval_router.io import read_json, read_jsonl, write_json, write_jsonl
from retrieval_router.router import action_outcome, evaluate_routes, run_oof


def main():
    queries = read_jsonl(QUERY_PATH)
    corpus = read_jsonl(CORPUS_PATH)
    actions = {
        name: read_jsonl(ACTION_DIR / f"{name}.jsonl")
        for name in ["bm25", "dense", "rewrite"]
    }
    if not queries or not corpus or any(not rows for rows in actions.values()):
        raise FileNotFoundError("请先完成三种检索动作")

    corpus_embeddings = np.load(CACHE_DIR / "dense" / "corpus_embeddings.npy")
    query_embeddings = np.load(CACHE_DIR / "dense" / "query_embeddings.npy")
    rows = build_rows(queries, corpus, actions, corpus_embeddings)
    write_jsonl(OUTPUT_DIR / "router" / "rows.jsonl", rows)

    gate1, gate1_metrics = run_oof(rows, query_embeddings, "gate1")
    gate2, gate2_metrics = run_oof(rows, query_embeddings, "gate2")
    write_jsonl(
        OUTPUT_DIR / "router" / "oof.jsonl",
        [
            {
                "query_id": row["query_id"],
                "fold": row["fold"],
                "delta1": row["labels"]["delta1"],
                "delta2": row["labels"]["delta2"],
                "gate1_prediction": float(gate1[index]),
                "gate2_prediction": float(gate2[index]),
            }
            for index, row in enumerate(rows)
        ],
    )

    action_report = read_json(OUTPUT_DIR / "action_metrics.json")
    rewrites = read_jsonl(REWRITE_PATH)
    api_latency = float(np.mean([row["latency_ms"] for row in rewrites]))
    costs = {
        "bm25": action_report["bm25"].get("mean_local_ms", 0.0),
        "dense": action_report["dense"].get("mean_local_ms", 0.0),
        "rewrite_local": action_report["rewrite"].get("mean_local_ms", 0.0),
        "api": api_latency,
    }

    bm25 = np.asarray([row["labels"]["bm25_ndcg"] for row in rows])
    dense = np.asarray([row["labels"]["dense_ndcg"] for row in rows])
    rewrite = np.asarray([row["labels"]["rewrite_ndcg"] for row in rows])
    routes = evaluate_routes(rows, gate1, gate2, costs)
    best_route = max(value["nDCG@10"] for value in routes.values())
    trends = {
        "dense_better_than_bm25": bool(dense.mean() > bm25.mean()),
        "rewrite_close_to_dense": bool(abs(rewrite.mean() - dense.mean()) <= 0.03),
        "gate2_tie_dominated": bool(
            action_outcome(dense, rewrite)["tie"] / len(rows) > 0.5
        ),
        "gate2_prediction_weak": bool(
            gate2_metrics["r2"] < 0.05 and abs(gate2_metrics["pearson"]) < 0.15
        ),
        "router_gain_small": bool(best_route - dense.mean() <= 0.01),
    }

    summary = {
        "dataset": {
            "name": "LitSearch original public queries",
            "queries": len(rows),
            "folds": len({row["fold"] for row in rows}),
        },
        "fixed_actions": action_report,
        "action_outcomes": {
            "dense_minus_bm25": action_outcome(bm25, dense),
            "rewrite_minus_dense": action_outcome(dense, rewrite),
            "three_action_oracle": float(np.maximum.reduce([bm25, dense, rewrite]).mean()),
        },
        "router": {"gate1": gate1_metrics, "gate2": gate2_metrics},
        "costs_ms": costs,
        "routes": routes,
        "trend_check": trends,
        "reference": read_json(ROOT / "reference" / "main_results.json"),
    }
    write_json(OUTPUT_DIR / "summary.json", summary)

    print(f"gate1 r2={gate1_metrics['r2']:.4f} pearson={gate1_metrics['pearson']:.4f}")
    print(f"gate2 r2={gate2_metrics['r2']:.4f} pearson={gate2_metrics['pearson']:.4f}")
    print(f"output={OUTPUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()

