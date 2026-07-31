import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_router.data import prepare_data


def main():
    queries, corpus = prepare_data()
    print(f"queries={len(queries)} corpus={len(corpus)}")


if __name__ == "__main__":
    main()

