import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_router.config import QUERY_PATH, REWRITE_PATH
from retrieval_router.io import read_jsonl, write_jsonl


PROMPT = """
You are an academic literature search query rewriting assistant.

Rewrite the user's query into one clear English query for retrieving academic papers.
Preserve the topic, entities, relationships, constraints, and literature-search intent.
Do not answer the query or add facts that are not present in it.
Return one natural question as valid JSON:
{"rewrite": "rewritten academic search query"}
""".strip()


def parse_content(content):
    content = (content or "").strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    value = json.loads(content)
    rewrite = value.get("rewrite")
    if not isinstance(rewrite, str) or not rewrite.strip():
        raise ValueError("rewrite 格式错误")
    return rewrite.strip()


def generate(client, model, query):
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": query["query"]},
        ],
        temperature=0.0,
        max_tokens=256,
    )
    latency_ms = (time.perf_counter() - start) * 1000
    return {
        "query_id": query["query_id"],
        "rewrite": parse_content(response.choices[0].message.content),
        "model": model,
        "latency_ms": latency_ms,
    }


def main():
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        raise RuntimeError("没有设置 LLM_API_KEY")
    base_url = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
    model = os.environ.get("LLM_MODEL", "deepseek-v4-flash")
    workers = int(os.environ.get("LLM_WORKERS", "8"))

    queries = read_jsonl(QUERY_PATH)
    if not queries:
        raise FileNotFoundError("请先运行 prepare_data.py")

    saved = read_jsonl(REWRITE_PATH)
    saved_by_id = {row["query_id"]: row for row in saved}
    pending = [row for row in queries if row["query_id"] not in saved_by_id]
    client = OpenAI(api_key=api_key, base_url=base_url)

    errors = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(generate, client, model, row): row for row in pending}
        for completed, future in enumerate(as_completed(futures), start=1):
            query = futures[future]
            try:
                result = future.result()
                saved_by_id[result["query_id"]] = result
            except Exception as error:
                errors.append(query["query_id"])
                print(f"FAILED {query['query_id']}: {error}")

            ordered = [
                saved_by_id[row["query_id"]]
                for row in queries
                if row["query_id"] in saved_by_id
            ]
            write_jsonl(REWRITE_PATH, ordered)
            if completed % 25 == 0 or completed == len(futures):
                print(f"completed={completed}/{len(futures)} saved={len(ordered)}")

    if errors:
        raise RuntimeError(f"{len(errors)} 条生成失败，重新运行即可继续")


if __name__ == "__main__":
    main()

