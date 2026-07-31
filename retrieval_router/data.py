import random
from collections import Counter, defaultdict

from datasets import load_dataset

from retrieval_router.config import (
    CORPUS_PATH,
    FOLD_SEED,
    N_FOLDS,
    OUTPUT_DIR,
    QUERY_PATH,
)
from retrieval_router.io import sha256, write_json, write_jsonl


class DisjointSet:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left, right):
        left = self.find(left)
        right = self.find(right)
        if left != right:
            self.parent[right] = left


def add_groups(rows):
    groups = DisjointSet(len(rows))
    first_query = {}
    for index, row in enumerate(rows):
        for corpus_id in row["corpusids"]:
            if corpus_id in first_query:
                groups.union(index, first_query[corpus_id])
            else:
                first_query[corpus_id] = index

    roots = {}
    for index, row in enumerate(rows):
        root = groups.find(index)
        if root not in roots:
            roots[root] = f"group_{len(roots):04d}"
        row["group_id"] = roots[root]
    return rows


def row_features(row):
    return [
        f"set|{row['query_set']}",
        f"specificity|{row['specificity']}",
        f"quality|{row['quality']}",
    ]


def imbalance(fold_counts, fold_sizes, totals, row_count):
    value = 0.0
    for name, total in totals.items():
        value += sum(
            (fold_counts[fold][name] / total - 1 / N_FOLDS) ** 2
            for fold in range(N_FOLDS)
        )
    value += sum(
        (size / row_count - 1 / N_FOLDS) ** 2 for size in fold_sizes
    )
    return value


def assign_folds(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row)

    totals = Counter(name for row in rows for name in row_features(row))
    items = []
    for group_id, group_rows in grouped.items():
        counts = Counter(name for row in group_rows for name in row_features(row))
        rarity = sum(count / totals[name] for name, count in counts.items())
        items.append((group_id, group_rows, counts, rarity))

    rng = random.Random(FOLD_SEED)
    rng.shuffle(items)
    items.sort(key=lambda item: (-item[3], -len(item[1])))

    fold_counts = [Counter() for _ in range(N_FOLDS)]
    fold_sizes = [0] * N_FOLDS
    assignments = {}
    for group_id, group_rows, counts, _ in items:
        candidates = list(range(N_FOLDS))
        rng.shuffle(candidates)
        best = None
        for fold in candidates:
            fold_counts[fold].update(counts)
            fold_sizes[fold] += len(group_rows)
            score = imbalance(fold_counts, fold_sizes, totals, len(rows))
            fold_counts[fold].subtract(counts)
            fold_sizes[fold] -= len(group_rows)
            if best is None or score < best[0]:
                best = score, fold
        assignments[group_id] = best[1]
        fold_counts[best[1]].update(counts)
        fold_sizes[best[1]] += len(group_rows)

    for row in rows:
        row["fold"] = assignments[row["group_id"]]
    return rows


def prepare_queries(dataset):
    rows = []
    for index, item in enumerate(dataset):
        rows.append(
            {
                "query_id": f"litsearch_{index:04d}",
                "query": item["query"].strip(),
                "corpusids": [int(value) for value in item["corpusids"]],
                "query_set": item["query_set"],
                "specificity": int(item["specificity"]),
                "quality": int(item["quality"]),
            }
        )
    return assign_folds(add_groups(rows))


def prepare_corpus(dataset):
    rows = []
    for item in dataset:
        title = (item.get("title") or "").strip()
        abstract = (item.get("abstract") or "").strip()
        full_paper = (item.get("full_paper") or "").strip()
        text = f"{title} {abstract}".strip()
        if not text:
            text = full_paper[:5000]
        if text:
            rows.append({"corpusid": int(item["corpusid"]), "text": text})
    return rows


def check_split(rows):
    targets = [set() for _ in range(N_FOLDS)]
    for row in rows:
        targets[row["fold"]].update(row["corpusids"])
    for left in range(N_FOLDS):
        for right in range(left + 1, N_FOLDS):
            if targets[left] & targets[right]:
                raise RuntimeError("fold 存在 citation target 重叠")


def prepare_data():
    if CORPUS_PATH.exists() or QUERY_PATH.exists():
        raise FileExistsError("处理后数据已经存在")

    query_data = load_dataset("princeton-nlp/LitSearch", "query", split="full")
    corpus_data = load_dataset(
        "princeton-nlp/LitSearch", "corpus_clean", split="full"
    )
    queries = prepare_queries(query_data)
    corpus = prepare_corpus(corpus_data)
    check_split(queries)

    write_jsonl(QUERY_PATH, queries)
    write_jsonl(CORPUS_PATH, corpus)
    write_json(
        OUTPUT_DIR / "data_summary.json",
        {
            "queries": len(queries),
            "corpus": len(corpus),
            "groups": len({row["group_id"] for row in queries}),
            "folds": {
                str(fold): sum(row["fold"] == fold for row in queries)
                for fold in range(N_FOLDS)
            },
            "sha256": {
                "queries": sha256(QUERY_PATH),
                "corpus": sha256(CORPUS_PATH),
            },
        },
    )
    return queries, corpus

