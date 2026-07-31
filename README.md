# Retrieval Router 复现

复现代码。

使用 LitSearch 公开的 597 条原始查询，依次运行 BM25、Dense、Rewrite 和两级 Router。主要检查实验结构和结果趋势，不与原实验逐项数值一致。

## 复现范围

- BM25 关键词检索；
- `nvidia/Nemotron-3-Embed-1B-BF16` 稠密检索；
- OpenAI 兼容接口生成查询改写；
- 原查询和改写查询的加权 RRF；
- Dense−BM25 和 Rewrite−Dense 两级 Router；
- 五折 Group OOF、检索指标、Oracle、动作比例和延迟估计。

## 环境

测试环境为 Python 3.12、CUDA GPU 和 PyTorch 2.13.0+cu132

先根据自己的 CUDA 版本安装 PyTorch，再安装其余依赖：

```bash
pip install -r requirements.txt
```

## 运行

### 1. 下载和整理 LitSearch

```bash
python scripts/prepare_data.py
```

程序会按共享 citation target 构造查询组，再使用固定种子生成五折。处理后的数据保存在 `data/`，不会进入 Git。

### 2. 运行 BM25 和 Dense

```bash
python scripts/run_actions.py --actions bm25 dense
```

第一次运行 Dense 时需要下载模型并编码全部语料，用时会比较长。语料向量和索引保存在 `cache/`。

### 3. 生成 Rewrite

接口使用 OpenAI Python SDK。至少需要设置 API key：

```bash
export LLM_API_KEY="your-key"
export LLM_BASE_URL="https://api.deepseek.com"
export LLM_MODEL="deepseek-v4-flash"
python scripts/generate_rewrites.py
```

并发数默认是8，可以通过 `LLM_WORKERS` 修改。生成结果会持续保存，失败后重新运行即可继续。

### 4. 运行 Rewrite 检索

```bash
python scripts/run_actions.py --actions rewrite
```

Rewrite 动作使用原查询 Dense 排名和改写查询 Dense 排名进行加权 RRF。

### 5. 训练和评估 Router

```bash
python scripts/run_router.py
```

最终汇总写入 `outputs/summary.json`。包括：

- Hit@10、nDCG@10、Recall@100 和 MRR@10；
- gain、loss、tie 和 Oracle；
- 两个 Gate 的 R²、Pearson、ROC-AUC 和 AP；
- 三个固定路由运行点的动作比例、质量和延迟；
- 与原实验的趋势对照。
