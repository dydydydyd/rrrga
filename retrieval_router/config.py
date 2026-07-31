from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
OUTPUT_DIR = ROOT / "outputs"

CORPUS_PATH = DATA_DIR / "processed" / "corpus.jsonl"
QUERY_PATH = DATA_DIR / "processed" / "queries.jsonl"
REWRITE_PATH = DATA_DIR / "generated" / "rewrites.jsonl"
ACTION_DIR = OUTPUT_DIR / "actions"

MODEL_NAME = "nvidia/Nemotron-3-Embed-1B-BF16"
BATCH_SIZE = 16
TOP_K = 100

BM25_K1 = 1.0
BM25_B = 0.8
RRF_K = 0
RRF_WEIGHTS = (0.5, 1.0)

N_FOLDS = 5
FOLD_SEED = 42
ROUTER_SEEDS = [42, 43, 44, 45, 46]
POSITIVE_THRESHOLD = 0.02

