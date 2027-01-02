# EXECUTION_SPEC.md — Agent-Executable Implementation Specification for Project 2

> **Purpose:** Self-contained, unambiguous implementation specification that an AI coding agent can execute step-by-step on `Project_2_Dense_Retrieval.ipynb` (**never edit `project_2_dense_retrieval.py`**) — aligned with **Project 1 coding style**, **`Project 2 Specifications.pdf` (v0.3)**, **highlighted NIR & LM lecture notes**, and **`/Labs`**.
>
> **Status:** **Phase 1 (`3.1`–`3.14` `[X]`) COMPLETE**; **Phase 2 Extensions E5/E6/E7 (`4.1`–`4.6` `[ ]`)** pending.

---

## 0. Agent Execution Contract & Non-Negotiable Rules

### 0.1 Target Files & Read-Only Files
- **EDIT:**
  - `Project_2_Dense_Retrieval.ipynb` (sole editable project file — authoritative notebook, Colab syntax, cell order)
- **UPDATE STATUS ONLY (after applying & verifying edits):**
  - `last_changes/changes_log.md` (flip status `Proposed` → `Applied` and record verification results)
- **DO NOT MODIFY:**
  - `project_2_dense_retrieval.py` (read-only Colab export snapshot — never edit)
  - `Project_1_Building_a_Search_Engine_from_Scratch.ipynb`
  - `Labs/` (all notebooks)
  - `Project 2 Specifications.pdf`, `02-Lecture Notes on Language Models-highlighted.pdf`, `03-Lecture Notes on Neural Information Retrieval-highlighted.pdf`
  - `report_project2_last_committ.md`

### 0.2 Phase 1 Hard Constraint
- **Phase 1 edits CODE CELLS ONLY.** Do **not** modify any markdown/text cell in `Project_2_Dense_Retrieval.ipynb` during Phase 1. (Only add new code/markdown cells when executing Phase 2 Extensions `E5`, `E6`, `E7`, or leave markdown edits for a separate user-approved pass.)

### 0.3 Hard Rules from `Project 2 Specifications.pdf` (v0.3, Sec. 3, 4, 6, 7)
1. **Allowed libraries:** `transformers` (`AutoModel`, `AutoTokenizer`, `AutoModelForSequenceClassification`), `ir_datasets`, `ir_measures`, `scipy.stats`, `sentence-transformers` (**C1 / E7 validation only**), `faiss-cpu` (**C4 comparison only**, never inside custom indexes), `bm25s` + `PyStemmer`, `threadpoolctl`, `numpy`, `torch`, `pandas`, `tqdm`, `psutil`, `matplotlib`.
2. **Forbidden libraries (NEVER import):**
   - `hnswlib`, `annoy`, `scann`, `usearch`, `pynndescent`, vector DBs (Chroma/Qdrant/Milvus/Weaviate)
   - `faiss.Kmeans`, or any `faiss` call inside custom IVF/compression indexes
   - `beir` retrieval module, `pyterrier` (**DO NOT COPY** from `Labs/60` or `Labs/70`), `pyserini` dense, `langchain`, `llama_index`, `haystack`
   - `scikit-learn` / `sklearn` for encoding, indexing, search, cosine similarity, or `KMeans` (**DO NOT COPY** `TfidfVectorizer`/`cosine_similarity` from `Labs/91`)
   - `sentence-transformers` for system encoding, training, or `CrossEncoder` in E6 (E6 **must** use `transformers.AutoModelForSequenceClassification`)
3. **GPU vs. CPU Split:**
   - **GPU only** for document encoding (`C1`, `E7`) and batched `E6` run scoring (Sec. 7.4 allows producing *runs* in batches on GPU).
   - **CPU, single-threaded only** for **all** search, query-encoding, and E6 re-ranking latency measurements: wrap in `threadpoolctl.threadpool_limits(1)`, `torch.set_num_threads(1)`, `faiss.omp_set_num_threads(1)`, warm up the full query set first, time with `time.perf_counter()`, report mean/median/p95 in ms.
4. **Data & Splits:**
   - Document text: `title + " " + text` (or `text` if title empty/whitespace), identical for dense and BM25.
   - TREC-COVID queries: `query.text` only.
   - **Never tune parameters on test splits.** Use `beir/fiqa/dev` strictly for E5 $\lambda$ selection and E6 Stage-1 selection.
   - TREC run format: `<qid> Q0 <doc_id> <rank> <score> <run-tag>` (ranks starting at 1, decreasing scores, `doc_id` not row index, no spaces in run tag, every test query present).
5. **Re-run Flag:** After executing Phase 1 and/or Phase 2, explicitly notify the user that `Project_2_Dense_Retrieval.ipynb` must be re-run in Google Colab (T4 GPU for encoding/E6 scoring, 1-thread CPU for latency & plots).

### 0.4 Pre-Flight Decision Gate
- **`Config.IVF_SINGLE_MATMUL = False` (Confirmed by user, 2026-12-28):** Uses zero-copy per-cell `np.matmul` (matching NIR Ch. 8 Alg. 8.1 and Sec. 10 FAQ), avoiding large per-query fancy-index copies. Both branches remain testable in C7 (`single_matmul=True/False`).

---

## 1. Coding, Comment & Structure Standard (Matched to Project 1)

Derived directly from `Project_1_Building_a_Search_Engine_from_Scratch.ipynb`:

1. **Imports (Cell `[05]`):** Organize into 4 exact commented blocks, direct imports (no `try/except ImportError` for Colab):
   ```python
   # Standard library modules
   ...
   # Third-party allowed libraries
   ...
   # Information Retrieval and NLP libraries
   ...
   # Notebook display & Google Colab support
   from IPython.display import display
   from google.colab import drive
   ```
2. **Colab Drive Setup (Cell `[07]`):** Direct `drive.mount("/content/drive")`, plain string Colab paths (`"/content/drive/MyDrive/mircv_project_2"` and `"/content/mircv_project_2"`), `os.makedirs(..., exist_ok=True)`. Keep **only** legitimate error-handling `try:` blocks (`_package_version`, `_load_valid_chunk`, `test_c6_search_interface`, and `try...finally` thread-count restoration).
3. **`Config` Dataclass (Cell `[09]`):** Single `@dataclass class Config` grouped by component (`# Reproducibility`, `# Paths & Filenames`, `# Collections`, `# Main Bi-Encoder`, `# C1..C6`, `# E5..E7`, `# Evaluation`), with filename constants and concise derived-path methods (mirroring Project 1's `index_folder_name(...)`).
4. **Style & Oral-Exam Explainability:**
   - Consistent double quotes (`"`).
   - PEP 484 type hints (`X | None`, `tuple[...]`, `list[...]`, `dict[...]`).
   - Concise 1-line action docstrings (`"""..."""`) on every public and helper function.
   - `_private_helper` prefix for internal single-purpose helpers; avoid functions >~60–80 lines doing multiple unrelated jobs.
   - Clear `# --- Sub-block ---` comments and `print("=== SECTION TITLE ===")` stdout headers matching Project 1.
   - Brief *why* comments on non-obvious math (masked mean pooling, denominator clamp, boundary tie-breaking, contiguous IVF offset slicing, min–max zero-range guard).
   - Read global `config` directly everywhere **except** the 5 multi-model encoding/caching functions used by E7, which take `cfg: Config | None = None`.
5. **Exact 7-Section Order (Project 1 & Project 2 Sec. 6):**
   1. Setup (`1.1` Install, `1.2` Imports, `1.3` Drive & Runtime, `1.4` Config)
   2. Data (`beir/{scifact,nfcorpus,fiqa}/test`, `beir/trec-covid`, plus `beir/fiqa/dev` in Phase 2)
   3. Implementation (Core `C1`–`C6`, then Phase 2: `E5`, `E6`, `E7`)
   4. Tests (`C7` core tests, then Phase 2: `test_e5_hybrid`, `test_e6_cross_encoder`, `test_e7_compression`)
   5. Encoding and Indexing Runs (Core, then Phase 2: E7 → E5 → E6)
   6. Evaluation and Experiments (Core `Sec. 7`, then Phase 2: `E5` → `E6` → `E7`)
   7. Report (markdown placeholder — out of scope for code edits)

---

## 2. Theory & `/Labs` Citation Map

When implementing or refactoring a component, cite the matching lecture note and/or `/Labs` notebook in a short inline comment (exact format: `# Adapted from Labs/80 - Evaluation.ipynb (cells 47-52)`).

| Component | Spec Ref | Theory Reference (Highlighted PDFs) | `/Labs` Reference & Reuse Rule |
| --- | --- | --- | --- |
| **Data Loading** | Sec. 4.1 | — | **REUSE & CITE:** `Labs/80 - Evaluation.ipynb` cells `[03]`–`[09]` (`ir_datasets` `docs_iter()`, `queries_iter()`, `qrels_iter()`). |
| **C1 — Encoding** | Sec. 5.1 C1 | **NIR** Ch. 4 Sec. 4.1 (Def. 4.1 pooling, $\ell_2$-norm, Alg. 4.1); **LM** Ch. 6 & Ch. 7 Sec. 7.1 (Masked LMs). | Cite conceptual cosine/unit-norm basis in `Labs/91 - Vector Space Model and Rocchio.ipynb` cells `[22]`–`[23]`. **DO NOT COPY** `sklearn` from Lab 91. |
| **C2 — Exact Search** | Sec. 5.1 C2 | **NIR** Ch. 4 Sec. 4.4 (Def. 4.4–4.5, Alg. 4.2) & Sec. 4.2 (Prop. 4.1 rank bound); **NIR** Ch. 8 Prop. 8.1 (MIPS $\Leftrightarrow$ cosine on unit sphere). | Conceptual basis: `Labs/91` cells `[22]`–`[23]` (dot product vs. cosine similarity). |
| **C3 — IVF from Scratch** | Sec. 5.1 C3 | **NIR** Ch. 8 Sec. 8.3 (Alg. 8.1 IVF search; spherical $k$-means; boundary misses). | Conceptual inverted-list contrast: `Labs/30 - Indexing.ipynb` & `Labs/50 - Query Processing.ipynb`. |
| **C4 — FAISS Baseline** | Sec. 5.1 C4 | **NIR** Ch. 8 Sec. 8.3, 8.5 (Alg. 8.4–8.5 HNSW), 8.6 (Table 8.1 trade-offs). | — |
| **C5 — BM25 Baseline** | Sec. 5.1 C5 | **NIR** Ch. 1 (lexical vs. semantic matching) & Ch. 4 Sec. 4.5. | Conceptual lexical pipeline: `Labs/01 - Text Processing.ipynb` (tokenisation, stopwords, stemming). **DO NOT COPY** `PyTerrier` from `Labs/60`–`70`. |
| **C6 — `search()`** | Sec. 5.1 C6 | **NIR** Ch. 4 Fig. 4.1 (offline/online split). | — |
| **C7 — Tests** | Sec. 5.1 C7 | **NIR** Ch. 4 Alg. 4.2 & Ch. 8 Sec. 8.3 (non-decreasing $k$-means objective). | — |
| **Sec. 7 — Evaluation & Significance** | Sec. 7.1–7.6 | **NIR** Ch. 8 Def. 8.1 (`RR@k` vs. classical `R@100`). | **REUSE & CITE:** `Labs/80 - Evaluation.ipynb` cells `[47]`–`[52]` (`ir_measures.calc_aggregate` and `iter_calc` for per-query scores + paired t-test). **REUSE & CITE** `Labs/91` cell `[43]` (`rank_diff` idea) for qualitative rank-shift comparison tables. |
| **E5 — Hybrid Retrieval** | Sec. 5.2 E5 | **NIR** Ch. 9 Sec. 9.2 (pp. 71–72: RRF & score fusion; complementary lexical + dense errors). | **REUSE & CITE** `Labs/80` cells `[47]`–`[52]` (`ir_measures` on `beir/fiqa/dev` for $\lambda$ selection) and `Labs/91` cell `[43]` (`rank_diff` for comparing hybrid vs. dense/BM25). |
| **E6 — Cross-Encoder Re-Ranking** | Sec. 5.2 E6 | **NIR** Ch. 3 Sec. 3.1 (Def. 3.2 linear head), Sec. 3.4 (depth $k$ saturation), Sec. 3.5 (Def. 3.5 pointwise BCE), Sec. 3.6 (512-token truncation), Sec. 3.7; **NIR** Ch. 9 Sec. 9.1 (multi-stage cascade, Table 9.1). | Cite `Labs/80` cells `[47]`–`[52]` for per-query `nDCG@10` + paired t-tests vs. Stage 1. |
| **E7 — Encoders & Compression** | Sec. 5.2 E7 | **NIR** Ch. 4 Sec. 4.1–4.2 (Prop. 4.1, pooling types, dim $n$) & Ch. 9 Sec. 9.5–9.6 (compact embeddings); **LM** Ch. 7 Sec. 7.1 (encoder variants). | Cite `Labs/80` cells `[47]`–`[52]` for `ir_measures` + paired t-tests vs. main `e5-small-v2` `float32`. |

---

## 3. Phase 1 — Core Fixes, Colab Cleanup, Helpers & Reordering (Code Cells ONLY)

Apply strictly in order to **`Project_2_Dense_Retrieval.ipynb` only** (do **not** edit `project_2_dense_retrieval.py`). **Touch zero markdown cells.**

### [X] 3.1 Cell `[05]` (`sec1_imports_code`) — Imports & Colab Cleanup
- [X] Regroup into Project 1's 4 blocks: `# Standard library modules`, `# Third-party allowed libraries`, `# Information Retrieval and NLP libraries`, `# Notebook display & Google Colab support`.
- [X] Add: `from dataclasses import dataclass, field, replace`, `import gc`, `from IPython.display import display`, `from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer`.
- [X] Replace `try: from google.colab import drive ... except ImportError: drive = None` with direct `from google.colab import drive`.
- [X] Keep `os.environ.setdefault("JAX_PLATFORMS", "cpu")` strictly **before** `import bm25s`.

### [X] 3.2 Cell `[07]` (`sec1_drive_code`) — Direct Mount & Complete Version Printout
- [X] Replace `if drive is not None: drive.mount("/content/drive")` with `drive.mount("/content/drive")`.
- [X] Keep `_package_version`'s `try...except PackageNotFoundError`.
- [X] Add `"matplotlib"`, `"tqdm"`, `"psutil"` to the printed package-version loop.

### [X] 3.3 Cell `[09]` (`sec1_config_code`) — Uniform `Config` & Path Helpers
- [X] Simplify paths to direct Colab constants:
  - `DRIVE_DIR: str = "/content/drive/MyDrive/mircv_project_2"`
  - `LOCAL_DIR: str = "/content/mircv_project_2"`
- [X] Add filename constants:
  - `DOC_EMB_FILENAME: str = "doc_embeddings.npy"`
  - `DOC_IDS_FILENAME: str = "doc_ids.json"`
  - `DOC_STATS_FILENAME: str = "encoding_stats.json"`
  - `QUERY_EMB_FILENAME: str = "query_embeddings.npy"`
  - `QUERY_IDS_FILENAME: str = "query_ids.json"`
  - `QUERY_STATS_FILENAME: str = "query_encoding.json"`
  - `C3_C4_EVAL_CSV: str = "c3_c4_eval_results_cpu.csv"`
  - `QUERY_ENC_CSV: str = "query_encode_latency_cpu.csv"`
- [X] Add 4 concise path-helper methods on `Config`:
  - `emb_paths(self, collection: str, filename: str) -> tuple[str, str]`
  - `index_paths(self, collection: str, filename: str) -> tuple[str, str]`
  - `run_paths(self, filename: str) -> tuple[str, str]`
  - `result_path(self, filename: str) -> str`
- [X] Add constants replacing magic literals:
  - `C1_VAL_BATCH_SIZE: int = 32`
  - `QUAL_SNIPPET_CHARS: int = 110`
  - `DEMO_TOP_K: int = 3`
- [X] Change `MTEB_NDCG10_REFERENCE` to be model-keyed (`MTEB_NDCG10_BY_MODEL` + backwards-compatible `MTEB_NDCG10_REFERENCE` `@property`):
  - `dict[str, dict[str, float]]` with `"intfloat/e5-small-v2": {...}` (prevents wrong sanity-check comparisons when switching `MODEL_NAME`).
- [X] Keep `os.makedirs(..., exist_ok=True)` loop using the base directories; `[X]` also add `os.makedirs(os.path.dirname(path), exist_ok=True)` inside atomic save helpers (applied in Cell `[14]`) so non-default `enc_cfg` directories in E7 are created automatically.

### [X] 3.4 Cell `[11]` (`sec2_load_code`) — Data Loading Guard
- [X] In `load_beir_collection`: change `title` handling to `title = (doc.title or "").strip(); full_text = f"{title} {doc.text}" if title else doc.text` so whitespace-only titles leave no leading space.
- [X] Add inline citation: `# Adapted from Labs/80 - Evaluation.ipynb (cells 03-09)`.
- *Optional (to be discussed later):* import `clear_output` alongside `display` and call `clear_output(wait=True)` after loading collections to strip the ~241 lines of `ir_datasets` download/docstore `stderr` progress spam in saved outputs (Sec. 6: *"keep outputs short"*).

### [X] 3.5 Cell `[14]` (C1 — Encoding & Persistence Helpers)
- [X] **`cfg` rule (E7-ready):** Change `cfg: Config = config` → `cfg: Config | None = None` (with `cfg = config if cfg is None else cfg` on line 1) on:
  - `encoder_fingerprint(cfg: Config | None = None) -> dict`
  - `check_encoder_fingerprint(stats: dict, cfg: Config | None = None, what: str = "embeddings") -> None`
  - `encode_and_cache_collection(col, cfg: Config | None = None, tokenizer=None, model=None, device=None)`
- [X] **Persistence helpers:**
  - Add `atomic_save_json(path: str, data: dict | list, indent: int | None = None) -> None` (temp file + `os.replace`, auto `os.makedirs`).
  - Upgrade `sync_file_to_local(drive_path: str, local_path: str) -> None` to use `atomic_copy` and re-copy if local file is missing or its byte size differs from Drive.
  - Use `atomic_save_npy` consistently for `local_emb_path` (with auto `os.makedirs`).
  - Keep `_load_valid_chunk`'s `try...except (ValueError, EOFError, OSError)`.
- [X] **Chunk fingerprint robustness:** Store `{"encoder": encoder_fingerprint(cfg), "chunk_size": chunk_size}` in `chunks/chunks_meta.json`. If an existing `chunks_meta.json` mismatches the current encoder or `chunk_size`, clear stale chunk files before re-encoding.
- [X] **Extract 3 single-purpose helpers from `encode_and_cache_collection` (129L → ~35L orchestrator):**
  1. `_try_load_cached_embeddings(col: CollectionData, cfg: Config) -> tuple[np.ndarray, list[str], dict] | None`
  2. `_encode_collection_chunks(col: CollectionData, tokenizer, model, device: torch.device, chunks_dir: str, cfg: Config) -> tuple[list[str], dict[str, float]]`
  3. `_save_cached_embeddings(embeddings: np.ndarray, doc_ids: list[str], stats: dict, col_name: str, cfg: Config) -> None`
- [X] Replace manual `os.path.join` calls with `cfg.emb_paths(...)`.

### [X] 3.6 Cell `[16]` (C2 — Exact Search, Query Caching & TREC Helpers)
- [X] **`encode_and_cache_queries`:** `cfg: Config | None = None` (`cfg = config if cfg is None else cfg`), **BUG FIX** `if device is None: device = next(model.parameters()).device`, uses `cfg.emb_paths(...)`, `atomic_save_npy`, and `atomic_save_json`.
- [X] **`batch_exact_search`:** guards `if int(k) < 0: raise ValueError(...)`.
- [X] **`verify_trec_run`:** strict `score <= last_score[qid]`, duplicate `doc_id` check via `seen_docs[qid]`, and unexpected-`qid` check.
- [X] Inline citation: `# Adapted from Labs/91 - Vector Space Model and Rocchio.ipynb (cells 22-23)`.

### [X] 3.7 Cell `[18]` (C3 — IVF & Spherical $k$-Means)
- [X] **Removed `cfg`** from `build_or_load_ivf_index` (reads global `config`, uses `config.index_paths(...)`).
- [X] **`train_kmeans_ip`:** extracted `_update_spherical_centroids` accumulating in **`float64`**, empty-cell re-init, L2-norm back to `float32`, kept `objective_history` comment.
- [X] **`ivf_search`:** explicit `single_matmul: bool | None = None` (default `config.IVF_SINGLE_MATMUL`), extracted `_gather_cell_positions` with example docstring.
- [X] **`build_or_load_ivf_index`:** extracted `_load_ivf_from_npz` and `_save_ivf_to_disk` using `atomic_save_json`.

### [X] 3.8 Cell `[20]` (C4 — FAISS Comparison)
- [X] **Removed `cfg`** from `build_or_load_faiss_index` (reads global `config`, uses `config.index_paths(...)` and `atomic_save_json`).

### [X] 3.9 Cell `[22]` (C5 — BM25 Baseline)
- [X] **Removed `cfg`** from `build_bm25_retriever` and `bm25_search_queries` (reads global `config`); added `Labs/01` citation.

### [X] 3.10 Cell `[24]` (C6 — `search()` Interface)
- [X] **Removed `cfg`** from `_get_search_encoder`, `_get_search_collection_vectors`, `_get_search_ivf_index`; uses `config.emb_paths(...)`.
- [X] Validation fixes in `search()`: `isinstance(query, str)` (`TypeError`) and `not isinstance(k, bool)` / `isinstance(k, (int, np.integer))` / `>= 0` (`ValueError`).
- [X] Fingerprint check on disk load via `check_encoder_fingerprint(stats, ...)`.
- [X] Cache keys include `config.MODEL_NAME`.

### [X] 3.11 Cells `[26]`–`[29]` (C7 — Regression Tests)
- [X] **Cell `[26]` (`test_c1`):** uses `config.C1_VAL_BATCH_SIZE`, tests internal `prefix=config.QUERY_PREFIX`, tests `sort_by_length=True` vs `False`.
- [X] **Cell `[27]` (`test_c2`, `test_c5`):** dropped `cfg=config`, added boundary tie-breaking for `batch_exact_search`, unsorted `row_ids`, `k=0`, `k > N`, `k < 0`.
- [X] **Cell `[28]` (`test_c3`, `test_c4`):** dropped `cfg=config` and unused `sf_ids`, strict row-order check for toy `ivf_search`, degenerate empty-cell k-means test, both `single_matmul=False/True` tested, replaced seed-fragile `< 20` check.
- [X] **Cell `[29]` (`test_c6`):** dropped `config` helper args, added `k > N`, `query=""`, `k=True`, and `query=None` checks.

### [X] 3.12 Cells `[31]`, `[33]`, `[35]` (Section 5 — Encoding & Indexing Runs)
- [X] Extracted `get_or_create_trec_run(...)` with config-fingerprinted `.meta.json` validation across Runs `B`, `D`, `I`, `F`.
- [X] Used `config.emb_paths(...)`, dropped `cfg=config`, removed dead `query_id_maps`, added raw `size_bytes`, printed total `zero_res_queries`.

### [X] 3.13 Cells `[37]`, `[39]`, `[40]`, `[42]` (Section 6 — Evaluation & Experiments)
- [X] **Cell `[37]`:** `# Adapted from Labs/80 - Evaluation.ipynb (cells 47-52)`, safe model-keyed MTEB lookup, TREC-COVID 50-query power note.
- [X] **Cells `[39]` & `[40]`:** extracted `load_trec_top_doc_ids`, `benchmark_ann_entry`, `select_operating_points`, and `plot_recall_latency_curves`; config-fingerprinted `C3_C4_EVAL_CSV` meta; added `index_size_bytes`.
- [X] **Cell `[42]`:** `benchmark_query_encoding_cpu` uses `cfg: Config | None = None`, config-fingerprinted `QUERY_ENC_CSV`, releases `q_cpu_model`/`q_tok`, reuses `op_points_df` and `load_trec_top_doc_ids`, consistent `I vs D` `np.mean(vals_*)`, replaced magic literals with `config.*`, cited `Labs/91` cell 43.

### [X] 3.14 Post-Review Hardening & Alignment (Before Phase 2)

#### Code Fixes (Must complete before Phase 2)
- [X] **C6 `search()` stale-globals guard (Cells `[24]`, `[31]`, `[35]`):** Tag notebook globals with active provenance (e.g., `doc_embeddings_model: str = config.MODEL_NAME` in Cell `[31]` and `c3_ivf_config_key: tuple = (config.MODEL_NAME, config.SEED, config.IVF_MAX_ITER, config.KMEANS_SAMPLE_FACTOR)` in Cell `[35]`), and check them in `_get_search_collection_vectors` (Cell `[24]` L20–23) and `_get_search_ivf_index` (Cell `[24]` L65–67) before reusing `globals()`. Prevents cross-model or stale-IVF mismatches when switching models in E7 or editing `Config`.
- [X] **Query encoding `float32` parity (Cell `[16]` L117):** In `encode_and_cache_queries`, change `use_fp16=cfg.USE_FP16_AUTOCAST` to `use_fp16=False` so cached test queries (`Runs D/I/F`) are always encoded in `float32`, matching `search()` (Cell `[24]` L102) and CPU query latency (Cell `[42]` L22), and keeping GPU `fp16` strictly for document encoding/training (Sec. 4.3).
- [X] **Complete CSV cache metadata & atomic CSV writes (Cells `[14]`, `[39]`, `[42]`):** Extend `c3_c4_expected_meta` (Cell `[39]` L120–128) with `"seed": config.SEED`, `"ivf_max_iter": config.IVF_MAX_ITER`, `"kmeans_sample_factor": config.KMEANS_SAMPLE_FACTOR`, `"ann_collections": list(config.ANN_COLLECTIONS)`, `"faiss_version": faiss.__version__`, and `"doc_matrices": {c: matrix_fingerprint(doc_embeddings[c]) for c in config.ANN_COLLECTIONS}`. Add `atomic_save_csv(path: str, df: pd.DataFrame) -> None` (`.tmp` + `os.replace`) in Cell `[14]` and use it for `c3_c4_df` (Cell `[39]` L185) and `q_encode_latency_df` (Cell `[42]` L72).
- [X] **Zero-result query enforcement in `verify_trec_run` (Cell `[16]` L189–196 & Cell `[35]`):** Add `allow_missing_queries: bool = False` to `verify_trec_run` so `allow_fewer_than_k=True` allows $1 \le c \le k$ hits per query while still asserting `not missing` (Sec. 7.2: every query must have results), catching empty ANN queries immediately in Section 5 instead of crashing later in Cell `[37]`.
- [X] **GPU VRAM release order in C1 test (Cell `[26]` L112–114):** Delete `model` and `tokenizer` alongside `st_model` (`del st_model, model, tokenizer`) **before** `torch.cuda.empty_cache()`.
- *(Note: Keep `replace` and `AutoModelForSequenceClassification` in Cell `[05]` — both are used immediately in Phase 2 E6/E7.)*

#### Markdown Alignment
- [X] **Cell `[17]` (C3 markdown):** Update `IVF_SINGLE_MATMUL=True` default wording to `IVF_SINGLE_MATMUL=False` with justification citing Sec. 10 FAQ and NIR Ch. 8 Alg. 8.1.
- [X] **Cell `[19]` (C4 markdown):** Verify or remove the unverified *"as in lab NIR20"* reference (not in `Labs/`).
- [X] **Cell `[36]` (Evaluation markdown):** Generalize hardcoded `e5-small-v2` prose to reference the active `Config` model (`MTEB_NDCG10_REFERENCE`).

#### Optional Style Polish (Non-blocking)
- [X] Extract short helpers from `test_c1_encoding_validation` (`_check_st_model_config`, `_sample_c1_validation_texts`, Cell `[26]`), `_encode_collection_chunks` (`_validate_or_reset_chunks_dir`, Cell `[14]`), Cell `[35]` (`_build_row_entry`, `_ann_run_entry`), and Cell `[42]` (`summarize_exact_vs_ann`, `build_qualitative_comparison`).

---

## 4. Phase 2 — Extensions E5, E6 & E7 (Add After Phase 1 Passes Verification)

Add cleanly as new cells following Project 1's modular layout. Zero test-split tuning anywhere.

### [ ] 4.1 `Config` Additions (Cell `[09]`)
```python
# E5: Hybrid retrieval (NIR Ch. 9.2)
FIQA_DEV_DATASET_ID: str = "beir/fiqa/dev"
E5_RRF_ETA: int = 60
E5_LAMBDA_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

# E6: Cross-encoder re-ranking (NIR Ch. 3 & Ch. 9.1)
E6_CE_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
E6_MAX_LENGTH: int = 512
E6_DEPTHS: tuple[int, ...] = (10, 20, 50, 100)
E6_GPU_BATCH_SIZE: int = 64

# E7: Model & embedding compression study (NIR Ch. 4 & Ch. 9.6)
E7_ENCODERS: tuple[dict, ...] = (
    {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "pooling": "mean",
        "query_prefix": "",
        "doc_prefix": "",
        "max_seq_length": 256,
    },
    {
        "model_name": "intfloat/e5-small-v2",
        "pooling": "mean",
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        "max_seq_length": 512,
    },
    {
        "model_name": "BAAI/bge-small-en-v1.5",
        "pooling": "cls",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
        "max_seq_length": 512,
    },
)
E7_TRUNCATION_DIMS: tuple[int, ...] = (64, 128, 256)
E7_EVAL_CSV: str = "e7_compression_results.csv"
E6_LATENCY_CSV: str = "e6_rerank_latency_cpu.csv"
```
*(Note: C1/E7 validation checks each encoder's `max_seq_length` against its Hugging Face `sentence_bert_config.json`.)*

### [ ] 4.2 Section 2 — Data Addition
- Load `fiqa_dev_queries` and `fiqa_dev_qrels` from `ir_datasets.load(config.FIQA_DEV_DATASET_ID)` (reuse `collections["fiqa"].doc_ids` and `doc_texts` — do not duplicate the 57,638 documents).
- Inline citation: `# Adapted from Labs/80 - Evaluation.ipynb (cells 03-09)`.

### [ ] 4.3 Section 3 — 3 New Implementation Cells (After C6)

#### `3.7 E5: Hybrid Retrieval` (~60 lines)
- `load_trec_run_scores(run_path: str) -> dict[str, dict[str, float]]` — reads `<qid> -> {doc_id: score}`.
- `fuse_rrf(bm25_run: dict, dense_run: dict, eta: int = 60, k: int = 100) -> dict[str, list[tuple[str, float]]]`
  - Formula (NIR Ch. 9.2): $\text{score}(d) = \sum_{r \in \{\text{bm25}, \text{dense}\},\, d \in r} \frac{1}{\eta + \text{rank}_r(d)}$ (1-indexed ranks). Break ties deterministically by increasing `doc_id`.
- `fuse_minmax(bm25_run: dict, dense_run: dict, lam: float, k: int = 100) -> dict[str, list[tuple[str, float]]]`
  - Per-query min–max normalisation on each list independently (`0.0` if missing from a list; if `max_s == min_s`, assign `1.0` to docs present in that list and `0.0` if absent). Combined score: $\lambda \cdot \tilde{s}_{\text{dense}}(d) + (1 - \lambda) \cdot \tilde{s}_{\text{bm25}}(d)$.
- `select_best_fusion_lambda(bm25_dev, dense_dev, qrels_dev, lambdas) -> tuple[float, pd.DataFrame]`
  - Sweeps `config.E5_LAMBDA_GRID` strictly on `beir/fiqa/dev` `nDCG@10` (`# Adapted from Labs/80 - Evaluation.ipynb (cells 47-52)`).

#### `3.8 E6: Cross-Encoder Re-Ranking` (~65 lines)
- `load_cross_encoder(model_name: str, device: torch.device)` — uses **`transformers.AutoTokenizer`** and **`transformers.AutoModelForSequenceClassification`**, sets `model.eval()` and moves to `device`. (**Forbidden:** `sentence_transformers.CrossEncoder`.)
- `score_ce_pairs(query_texts: list[str], doc_texts: list[str], tokenizer, model, device: torch.device, max_length: int = 512, batch_size: int = 64) -> np.ndarray`
  - `@torch.inference_mode()`; tokenises `(query_texts[i:j], doc_texts[i:j])` with `padding=True, truncation=True, max_length=max_length, return_tensors="pt"`; returns `model(**batch).logits.squeeze(-1).float().cpu().numpy()`.
  - Theory comment: `# NIR Ch. 3 Def. 3.2: linear scoring head W_1 * eta_[CLS] over joint attention [CLS] q [SEP] d [SEP].`
- `rerank_run_with_scores(first_stage_run: dict[str, list[str]], pair_scores: dict[tuple[str, str], float], k: int) -> dict[str, list[tuple[str, float]]]`
  - Slices `candidates = first_stage_run[qid][:k]`, attaches `pair_scores[(qid, doc_id)]`, sorts by decreasing score (ties broken by increasing `doc_id`).

#### `3.9 E7: Embedding Compression` (~75 lines)
- `compress_fp16(doc_matrix: np.ndarray) -> tuple[np.ndarray, int]` — returns `(doc_matrix.astype(np.float16), int(arr.nbytes))` (exact `N * D * 2` bytes).
- `search_fp16_batch(q_matrix: np.ndarray, doc_fp16: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]` — casts `doc_fp16` to `float32` for inner-product scoring via `batch_exact_search`.
- `compress_int8_minmax(doc_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]` — per-dimension `d_min`, `d_max` (`float32`), `scale = np.where(d_max > d_min, (d_max - d_min) / 255.0, 1.0)`, `codes = np.round((doc_matrix - d_min) / scale).clip(0, 255).astype(np.uint8)`. Exact bytes = `codes.nbytes + d_min.nbytes + scale.nbytes` (`N*D + 2*D*4`).
- `search_int8_minmax_batch(q_matrix, codes, d_min, scale, k)` — dequantises `d_min + codes.astype(np.float32) * scale` and scores with `batch_exact_search`.
- `compress_truncate(doc_matrix: np.ndarray, query_matrix: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, int]` — slices `[:, :dim]` and re-L2-normalises both in `float32` (`clamp(min=1e-9)`). Exact bytes = `N * dim * 4`.

### [ ] 4.4 Section 4 — 3 New Extension Regression Tests
- `test_e5_hybrid()`: 2-query toy example verifying exact RRF scores ($\eta=60$), min–max scaling with missing docs & constant-score edge case, decreasing score order, and length $\le k$.
- `test_e6_cross_encoder()`: toy query + 5 docs checking `score_ce_pairs` outputs 5 finite `float32` values, and `rerank_run_with_scores(..., k=3)` never returns docs ranked 4 or 5 in Stage 1.
- `test_e7_compression()`: toy matrix checking exact byte sizes, `fp16` and `int8` max reconstruction error bounds, unit norms after truncation, plus `sentence-transformers` parity (`cos > 0.9999`) for `all-MiniLM-L6-v2` (`mean`) and `BAAI/bge-small-en-v1.5` (`cls`).

### [ ] 4.5 Section 5 — Runs (Drive-Cached; GPU Skipped on CPU)
1. **E7 Runs:** For each encoder in `config.E7_ENCODERS`, build `enc_cfg = replace(config, MODEL_NAME=..., POOLING=..., QUERY_PREFIX=..., DOC_PREFIX=..., MAX_SEQ_LENGTH=...)`; call `encode_and_cache_collection(col, cfg=enc_cfg)` and `encode_and_cache_queries(col, cfg=enc_cfg)` (skipping the main model already encoded in Core). Save exact runs (`k=100`) on all 4 collections for all 3 encoders and all compressed variants of the main model (`fp16`, `int8`, `trunc_64`, `trunc_128`, `trunc_256`).
2. **E5 Runs:** Produce BM25 and Dense Exact runs on `beir/fiqa/dev` (using `fiqa` corpus vectors/index). Select `best_lambda` strictly on `beir/fiqa/dev`. Produce RRF (`eta=60`) and Min–Max (`best_lambda`) TREC runs (`k=100`) on all 4 test collections.
3. **E6 Runs:** Select best Stage 1 objectively on `beir/fiqa/dev` (comparing Run `D`, E5 RRF, E5 Min–Max). Score the top-100 Stage-1 `(query, doc)` pairs **once** per collection on GPU (`E6_GPU_BATCH_SIZE=64`), cache scores JSON/CSV to Drive, and derive + verify TREC runs for `k ∈ (10, 20, 50, 100)` across all 4 collections (16 runs total).

### [ ] 4.6 Section 6 — Evaluation, Single-Thread CPU Latency & Plots
- **E5 Eval:** Table of `nDCG@10` and `R@100` across all 4 collections (BM25, Dense, RRF, Min–Max), `fiqa/dev` $\lambda$ sweep table/plot, paired t-tests (`scipy.stats.ttest_rel`) vs. Run `B` and Run `D` (`# Adapted from Labs/80 - Evaluation.ipynb (cells 47-52)`).
- **E6 Eval:** Table of `nDCG@10` & `R@100` for `k ∈ {10, 20, 50, 100}`, paired t-tests vs. Stage 1, **single-thread CPU re-ranking latency** (`threadpoolctl.threadpool_limits(1)`, `torch.set_num_threads(1)`, warm-up, `time.perf_counter()`, mean/median/p95 ms per query) checkpointed per `(collection, k)` row to `config.result_path(config.E6_LATENCY_CSV)`. Plots: **`nDCG@10` vs. $k$** and **`nDCG@10` vs. CPU latency (ms)**.
- **E7 Eval:** Table of `nDCG@10`, `R@100`, `size_bytes`, `size_MB`, GPU `docs_per_sec`, paired t-tests vs. main `e5-small-v2` `float32`. Two required plots: **`nDCG@10` vs. index size** (all 3 encoders + compressed main model) and **`nDCG@10` vs. encoding throughput (`docs/s`)** (the 3 encoders).

---

## 5. Deterministic Verification & Colab Execution Protocol

After completing Phase 1 (and again after Phase 2), run these read-only checks (PowerShell / Python):

1. **Forbidden-import check:** grep `Project_2_Dense_Retrieval.ipynb` for `sklearn|scikit-learn|hnswlib|annoy|scann|usearch|pynndescent|pyterrier|pyserini|langchain|llama_index|haystack|faiss\.Kmeans|CrossEncoder`. Expected: **0** imports. (`sentence_transformers` only inside C1/E7 validation tests; `faiss` only in C4.)
2. **Syntax check:** parse every code cell in `Project_2_Dense_Retrieval.ipynb` (stripping `!pip` magic line) with `ast.parse` — confirm **0** errors.
3. **Update `last_changes/changes_log.md`:** mark completed phase as `Applied` with verification summary.
4. **Colab Execution Sequence (user runs in Colab):**
   - **GPU runtime (T4):** Run Sections 1–5 once to cache all Core + E7 embeddings (`embeddings/<MODEL_TAG>/`) and E6 batched top-100 scores to Drive.
   - **CPU runtime (1 thread):** Restart and run top-to-bottom so every test (C7 + E5/E6/E7) passes and every latency table/CSV/plot is generated strictly on a single-threaded CPU runtime.
