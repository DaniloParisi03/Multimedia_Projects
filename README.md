# Multimedia Projects

Course projects for **Information Retrieval and Language Models** (University of Pisa, A.Y. 2026/2027, Prof. Nicola Tonellotto).

Both systems are built from scratch in single self-contained Google Colab notebooks without high-level retrieval frameworks.

## Repository Structure

```text
Multimedia_Projects/
├── Project_1/
│   ├── Project_1_Building_a_Search_Engine_from_Scratch.ipynb
│   └── last_changes/
├── Project_2/
│   ├── Project_2_Dense_Retrieval.ipynb
│   ├── report_project2_last_committ.md
│   └── last_changes/
└── README.md
```

## Project 1 — Building a Search Engine from Scratch

Notebook: [`Project_1/Project_1_Building_a_Search_Engine_from_Scratch.ipynb`](Project_1/Project_1_Building_a_Search_Engine_from_Scratch.ipynb)

- **Collection & Evaluation:** MS MARCO passage collection (8.84M passages), evaluated on **TREC DL 2019**, **TREC DL 2020**, and **MS MARCO `dev (small)`**.
- **Core Components:**
  - **C1:** Configurable text normalisation, tokenisation, NLTK English stop-word removal, and cached Porter stemming.
  - **C2:** Memory-bounded Single-Pass In-Memory Indexing (SPIMI) with $K$-way min-heap merge and on-disk binary postings.
  - **C3:** Document-At-A-Time (DAAT) `AND` / `OR` ranked query processing with a fixed-size top-$k$ min-heap for **TF–IDF** and **BM25**.
  - **C4 & C5:** Official TREC evaluation runs (`R1`–`R4`), paired significance tests (`ir_measures`, `scipy.stats.ttest_rel`), and toy regression tests.
- **Extensions:**
  - **E1 — Index Compression:** $d$-gaps + Variable-Byte encoding, space–time trade-off on `dev (small)`, and optional human-readable text export.
  -  **E2 —S kipping and Dynamic Pruning:** $\lfloor\sqrt{\text{df}}\rfloor$ skip pointers (`nextGEQ`) for `AND` +
      safe BM25 MaxScore for `OR`, with latency and docs-scored analysis on `dev (small)` across $k \in \{10, 100,
      1000\}$ and query lengths.
  - **E7 — Parameter Tuning:** 5×5 BM25 $(k_1, b)$ grid search on TREC DL 2019 (`nDCG@10`), heatmap plot, and held-out evaluation.

## Project 2 — Building a Dense Retrieval System

Notebook: [`Project_2/Project_2_Dense_Retrieval.ipynb`](Project_2/Project_2_Dense_Retrieval.ipynb) · Notes: [`Project_2/report_project2_last_committ.md`](Project_2/report_project2_last_committ.md)

- **Collections & Encoder:** BEIR benchmarks (**SciFact**, **NFCorpus**, **FiQA-2018**, **TREC-COVID**) encoded with `intfloat/e5-small-v2` (384-d mean pooling and L2 normalisation).
- **Core Components:**
  - **C1:** Bi-encoder document and query encoding implemented directly with `transformers` and PyTorch (validated against `sentence-transformers`).
  - **C2:** Exact inner-product search via matrix multiplication on memory-mapped embeddings.
  - **C3:** Inverted File (IVF) ANN index built from scratch (custom $k$-means clustering and probed list search) on FiQA-2018 and TREC-COVID.
  - **C4:** Baseline comparison against `faiss-cpu` (`IndexFlatIP`, `IndexIVFFlat`, `IndexHNSWFlat`).
  - **C5:** Lexical **BM25** baseline using `bm25s` + `PyStemmer`.
  - **C6 & C7:** Unified `search()` interface, single-threaded CPU latency/recall trade-off evaluation, and toy regression tests.
- **Extensions:**
  - **E7 — Model and Embedding Compression:** three encoders (`all-MiniLM-L6-v2`, `e5-small-v2`, `bge-small-en-v1.5`) and five compressed forms of the main model (`float16`, `int8`, truncation to 256/128/64 dimensions), with effectiveness vs. index size and encoding throughput. The best encoder on `beir/fiqa/dev` is used by E5 and E6.
  - **E5 — Hybrid Retrieval:** Reciprocal Rank Fusion ($\eta = 60$) and min–max score fusion of BM25 and dense retrieval, with $\lambda$ tuned on `beir/fiqa/dev`.
  - **E6 — Cross-Encoder Re-Ranking:** the best first stage is re-ranked with `cross-encoder/ms-marco-MiniLM-L-6-v2` at depths $k \in \{10, 20, 50, 100\}$, with `nDCG@10` and single-thread CPU latency for each depth.

## Running the Notebooks

1. Open either notebook in **Google Colab** and review the single centralized **Configuration Cell** (`Config`).
2. Persistent artifacts (indexes, embeddings, and TREC `.run` files) are saved on **Google Drive** and synced to `/content` for fast local reads.
3. Both notebooks target **free Colab runtimes** (CPU for Project 1; GPU for Project 2 encoding, CPU for indexing and evaluation).
