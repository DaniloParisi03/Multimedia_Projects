# Project 2 — Changes Log & Master Implementation SPEC

> **Agent-executable spec:** See [EXECUTION_SPEC.md](EXECUTION_SPEC.md) for the complete, step-by-step execution specification (Project 1 style standard, NIR/LM theory & `/Labs` citation map, Phase 1 code-only fixes/helpers, Phase 2 E5/E6/E7 implementation, and verification checklist).

Single cumulative log collecting every proposed and applied edit to `Project_2_Dense_Retrieval.ipynb` (**do not edit `project_2_dense_retrieval.py`**), each with a **simple, plain-English explanation**, **Problem / Fix / Tag**, target cells/lines, status, and verification plan.

**Tags:** `[Bug]` wrong result/crash · `[Spec]` mismatch with `Project 2 Specifications.pdf` · `[Hardcoded]` literal that belongs in `Config` · `[Robustness]` breaks on disconnect, re-run, or config change · `[Style]` readability, consistency, or modularity.

**Edit target:** Apply all approved edits **only** to `Project_2_Dense_Retrieval.ipynb` (`project_2_dense_retrieval.py` is read-only — do not edit).  
**Phase 1 constraint:** **Code cells ONLY** — zero markdown/text cells are modified until Phase 1 is complete and approved.

---

## Summary Index

| # | Date | Change | Tags | Status |
| --- | --- | --- | --- | --- |
| 1 | 2026-12-28 | Remove `cfg: Config = config` from all 12 functions | `[Robustness]` `[Style]` | Superseded by Phase 1C (E7 needs `cfg: Config | None = None` on 5 multi-model functions) |
| **Phase 1 — COMPLETE (3.1–3.13)** | 2026-12-28 | **All Core Fixes, Colab cleanup, `Config` path helpers, `IVF_SINGLE_MATMUL = False`, `cfg` cleanup, 12+ helpers, C7 test tightening, config-fingerprinted `.trec`/`.csv` caches (21 code cells; 0 markdown edits)** | `[Bug]` `[Spec]` `[Hardcoded]` `[Robustness]` `[Style]` | **Applied (2026-12-28)** |
| **Phase 2** | 2026-12-28 | **Add Extensions E5 (Hybrid), E6 (Cross-Encoder Re-Ranking) & E7 (3 Encoders + Compression)** | `[Spec]` `[Style]` | Written 2026-12-29 (see *Phase 2 — What Was Implemented*); **run on Colab 2026-12-30** |
| **2.0** | 2026-12-29 | **Faster k-means update, `float32` query cache check, markdown in Project 1 style** | `[Robustness]` `[Style]` | **Run on Colab 2026-12-30** (k-means gain on Colab is small, see the note in *Core changes*) |
| **2.1** | 2026-12-30 | **Main model changed to `BAAI/bge-small-en-v1.5` (choice of E7); Section 7 Report written from the saved outputs** | `[Spec]` | Written; fields marked `[TO COMPLETE]` are for the team |
| **2.2** | 2026-12-30 | **Update Section 7 Report (`Cells [77]`–`[82]`) to fresh free-tier Tesla T4 + CPU outputs, fix minor rounding/consistency slips, and add Section `7.7` (Team Contributions & AI Assistance)** | `[Spec]` | **Applied (2026-12-30)** |

---

## 0. Project 1 Style & Structure Blueprint

Extracted from `Project_1_Building_a_Search_Engine_from_Scratch.ipynb` (73 cells: 33 code, 40 markdown) so Project 2 shares the same clean, student-level, oral-exam-ready conventions:

| Aspect | Project 1 Convention to Adopt in Project 2 |
| --- | --- |
| **Imports** | Grouped cleanly under `# Standard library modules`, `# Third-party allowed libraries`, `# Information Retrieval and NLP libraries`, `# Notebook display & Google Colab support`. Direct `from IPython.display import display` and direct `from google.colab import drive` (no `try/except ImportError` fallback). |
| **Colab Setup** | Direct `drive.mount('/content/drive')`, plain string constants for Drive and `/content` paths, `os.makedirs(..., exist_ok=True)`, concise printout of active paths. |
| **`Config` Class** | Single `@dataclass class Config` grouped by component (`# Flags`, `# C1..C6`, `# E5..E7`, `# Paths`, `# Filenames`). Uses filename constants and concise derived-path methods (like Project 1's `index_folder_name(...)`). |
| **Code & Comment Style** | PEP 484 type hints (`X | None`, `tuple[...]`), concise 1-line action docstrings (`"""..."""`), `_private_helper` prefix for internal helpers, `# --- Sub-block ---` banners and `print("=== SECTION ===")` headers, brief *why* comments, consistent double quotes (`"`), and reading global `config` directly except where multi-model E7 explicitly passes `cfg: Config | None = None`. |
| **Code Order** | Exact 7-section layout matching Project 1 & Project 2 Sec. 6: **`1. Setup`** → **`2. Data`** → **`3. Implementation`** (Core `C1–C6`, then Extensions `E5, E6, E7`) → **`4. Tests`** (`C7` + extension tests) → **`5. Encoding & Indexing Runs`** (Core, then Extensions) → **`6. Evaluation & Experiments`** (Core, then Extensions) → **`7. Report`**. |
| **Persistence Pattern** | Single dedicated build/load helper (like Project 1's `build_or_load_index`) that checks Drive, builds on local SSD if missing, syncs Drive ↔ local atomically, and validates metadata/flags loudly on load. |

---

## Entry #1 (Superseded) — Remove `cfg: Config = config` Everywhere

- **Status:** Superseded by **Phase 1C** below.
- **Why changed:** Adding **Extension E7** (comparing 3 encoders) means the 5 encoding/caching functions benefit from `cfg: Config | None = None` (`cfg = config if cfg is None else cfg`) so `dataclasses.replace(config, ...)` can reuse the exact same pipeline for all 3 models without duplicating code or hitting Python's default-argument trap. All other 7 functions never vary by encoder and drop `cfg` completely.

---

## Phase 1 — Core Fixes, Colab Cleanup, Helper Refactoring & Code Reordering

- **Date:** 2026-12-28
- **Status:** **COMPLETE — All of Phase 1 (`3.1`–`3.13`) Applied (2026-12-28)**. Ready for Phase 2 (E5, E6, E7).
- **Tags:** `[Bug]` `[Spec]` `[Hardcoded]` `[Robustness]` `[Style]`
- **Markdown/text cells touched:** **NONE (code cells only)**.
- **Edit target:** `Project_2_Dense_Retrieval.ipynb` **only** (do **not** edit `project_2_dense_retrieval.py`).
- **Decision confirmed (2026-12-28):** **`Config.IVF_SINGLE_MATMUL = False`** (zero-copy per-cell matrix product per NIR Ch. 8 Alg. 8.1 and Sec. 10 FAQ).

### Simple Explanation
Before adding Extensions E5, E6, and E7, Phase 1 cleans up the Core codebase so it is bug-free, matches Project 1's clean coding style, is strictly Colab-only (no dead fallback guards), fixes all C7 test blind spots, adds config fingerprints so changing `Config` never silently reuses old cached files, and breaks oversized 100–187 line functions/cells into small, single-purpose helper functions that any team member can easily explain at the oral exam.

---

### 1A. Setup & Colab-Only Cleanup (`[Style]` `[Robustness]`)
- **Cells:** `[05]` (`sec1_imports_code`), `[07]` (`sec1_drive_code`), `[09]` (`sec1_config_code`).
- **Problem:** Non-Colab fallback code (`try: from google.colab import drive except ImportError: drive = None`, `if drive is not None`, conditional `DRIVE_DIR`/`LOCAL_DIR`) adds clutter even though Project 2 runs only on Colab; `display` is used without importing it; `matplotlib`, `tqdm`, and `psutil` are missing from the version printout.
- **Fix:**
  - Replace `try: from google.colab import drive ...` with direct `from google.colab import drive` (keep the other 4 legitimate `try:` blocks in `_package_version`, `_load_valid_chunk`, `test_c6_search_interface`, and `try...finally` thread-count restoration).
  - Add `from dataclasses import replace`, `from IPython.display import display`, and `AutoModelForSequenceClassification` (preparing imports cleanly for E6/E7 without touching E6/E7 logic yet).
  - Re-group imports to match Project 1's 4 blocks (`# Standard library modules`, `# Third-party allowed libraries`, `# Information Retrieval and NLP libraries`, `# Notebook display & Google Colab support`).
  - Replace `if drive is not None: drive.mount(...)` with direct `drive.mount("/content/drive")`, and simplify `DRIVE_DIR = "/content/drive/MyDrive/mircv_project_2"` and `LOCAL_DIR = "/content/mircv_project_2"`.
  - Add `matplotlib`, `tqdm`, and `psutil` to the runtime version printout loop.

### 1B. `Config` Refactoring & Path Uniformity (`[Style]` `[Hardcoded]` `[Robustness]`)
- **Cell:** `[09]` (`sec1_config_code`).
- **Problem:** File names and `(local_path, drive_path)` pairs are rebuilt manually with `os.path.join` across 7+ places; `MTEB_NDCG10_REFERENCE` is hardcoded only for `intfloat/e5-small-v2`; several test/display literals sit outside `Config`.
- **Fix:**
  - Reorganize `Config` sections in Project 1 order (`# Reproducibility & Runtime`, `# Paths & Filenames`, `# Collections`, `# Main Bi-Encoder`, `# C1..C6`, `# Evaluation (Sec. 7)`).
  - Add filename constants:
    - `DOC_EMB_FILENAME = "doc_embeddings.npy"`, `DOC_IDS_FILENAME = "doc_ids.json"`, `DOC_STATS_FILENAME = "encoding_stats.json"`
    - `QUERY_EMB_FILENAME = "query_embeddings.npy"`, `QUERY_IDS_FILENAME = "query_ids.json"`, `QUERY_STATS_FILENAME = "query_encoding.json"`
    - `C3_C4_EVAL_CSV = "c3_c4_eval_results_cpu.csv"`, `QUERY_ENC_CSV = "query_encode_latency_cpu.csv"`
  - Add 4 concise path-helper methods on `Config`:
    - `emb_paths(self, collection: str, filename: str) -> tuple[str, str]`
    - `index_paths(self, collection: str, filename: str) -> tuple[str, str]`
    - `run_paths(self, filename: str) -> tuple[str, str]`
    - `result_path(self, filename: str) -> str`
  - Change `MTEB_NDCG10_REFERENCE` from a flat dict to a model-keyed dict (`dict[str, dict[str, float]]`) so Sec. 7.6 sanity checks never use `e5-small-v2` numbers for another encoder (when E7 runs `MiniLM`/`BGE`).
  - Add `C1_VAL_BATCH_SIZE: int = 32`, `QUAL_SNIPPET_CHARS: int = 110`, `DEMO_TOP_K: int = 3` (removes remaining magic literals).

### 1C. `cfg` Parameter Cleanup — E7-Ready (`[Robustness]` `[Style]`)
- **Problem:** All 12 functions bind `cfg: Config = config` at `def` time (freezing the old `config` if the `Config` cell is re-run without re-running Sec. 3), even though 7 of them never vary by encoder.
- **Fix:**
  - **Keep as `cfg: Config | None = None`** (`cfg = config if cfg is None else cfg` inside the body, plus `os.makedirs` for model-specific dirs when called with a non-default `enc_cfg`) on the **5 functions E7 will call per encoder**:
    1. `[14]` `encoder_fingerprint`
    2. `[14]` `check_encoder_fingerprint`
    3. `[14]` `encode_and_cache_collection`
    4. `[16]` `encode_and_cache_queries`
    5. `[42]` `benchmark_query_encoding_cpu`
  - **Remove `cfg` completely (read global `config` directly)** on the **7 functions that never vary by encoder**:
    1. `[18]` `build_or_load_ivf_index`
    2. `[20]` `build_or_load_faiss_index`
    3. `[22]` `build_bm25_retriever`
    4. `[22]` `bm25_search_queries`
    5. `[24]` `_get_search_encoder`
    6. `[24]` `_get_search_collection_vectors`
    7. `[24]` `_get_search_ivf_index`
  - Drop redundant `cfg=config` arguments at all Core call sites across `[24]`, `[27]`, `[28]`, `[31]`, `[33]`, `[35]`, `[42]`.

### 1D. Bug & Robustness Fixes (`[Bug]` `[Robustness]` `[Spec]`)
- **`encode_and_cache_queries` (`[16]`, `.py` L708–715) `[Bug]`:** Add `if device is None: device = next(model.parameters()).device` so passing a pre-loaded `(tokenizer, model)` with `device=None` cannot crash on `device.type`.
- **Atomic local & JSON persistence (`[14]`, `[16]`, `[18]`, `[20]`) `[Robustness]`:**
  - Add `atomic_save_json(path: str, data: dict | list) -> None` (alongside `atomic_save_npy` and `atomic_copy`).
  - Use `atomic_save_npy` consistently for `local_emb_path` and `local_q_path`.
  - Upgrade `sync_file_to_local` to use `atomic_copy` and re-copy if the local file size does not match Drive.
- **Restartable chunk validation (`[14]`, `_load_valid_chunk` / `_encode_collection_chunks`) `[Robustness]`:** Save `encoder_fingerprint(cfg)` + `chunk_size` in `chunks_meta.json` and invalidate `chunks/` if settings changed (same `MODEL_NAME`).
- **C2 & `verify_trec_run` (`[16]`) `[Bug]` `[Spec]`:**
  - Guard `if k < 0: raise ValueError(...)` in `batch_exact_search`.
  - In `verify_trec_run`: require strict `score <= last_score[qid]` on parsed 8-decimal scores (no `+ 1e-6` upward tolerance), reject duplicate `doc_id`s per query, and optionally verify no unexpected extra `qid`s.
- **Data loading (`[11]`, `load_beir_collection`) `[Robustness]`:** Use `title = (doc.title or "").strip()` so whitespace-only titles do not leave a leading space.
- **C3 `ivf_search` (`[18]`) `[Style]` `[Spec]`:** Accept `single_matmul: bool | None = None` (defaulting to `config.IVF_SINGLE_MATMUL`) instead of reading global `config` silently inside the search function.
- **C6 `search()` (`[24]`) `[Bug]` `[Robustness]`:**
  - Validate `isinstance(query, str)` and `isinstance(k, (int, np.integer)) and not isinstance(k, bool)`.
  - Run `check_encoder_fingerprint` when `_get_search_collection_vectors` loads embeddings from disk.
  - Key `_SEARCH_CACHE["embeddings"]` by `(config.MODEL_NAME, collection)` and `_SEARCH_CACHE["ivf"]` by `(config.MODEL_NAME, collection, n_list)`.
- **Config-fingerprinted `.trec` runs & CPU `.csv` caches (`[33]`, `[35]`, `[39]`, `[42]`) `[Robustness]`:** Store a small `<artifact>.meta.json` fingerprint (`BM25_K1/B/METHOD/STOPWORDS/STEMMER`, `SEED/IVF_MAX_ITER/KMEANS_SAMPLE_FACTOR/IVF_SINGLE_MATMUL`, `TOP_K`, grids) next to cached `.trec` runs and CPU `.csv` files so editing `Config` automatically triggers clean rebuilds.
- **Sec. 7 minor fixes (`[35]`, `[39]`, `[42]`) `[Spec]` `[Style]`:**
  - Display raw `size_bytes` alongside `size_MB` in indexing and evaluation tables (Sec. 7.4).
  - Use a single consistent per-query mean source in the `I vs D` table (`np.mean(vals_d)` and `np.mean(vals_i)` over `common_qids`).
  - Release `q_cpu_model` (`del q_cpu_model, q_tok; gc.collect()`) after CPU query-encoding benchmarking.
  - Add a brief printout note on TREC-COVID's 50-query statistical power limit (Sec. 7.5).
  - Pass `config.TIE_TOLERANCE` instead of hardcoded `1e-6` in qualitative win/loss classification.

### 1E. C7 Regression Test Tightening (`[Spec]` `[Robustness]`)
- **Cells:** `[26]` (`test_c1`), `[27]` (`test_c2`, `test_c5`), `[28]` (`test_c3`, `test_c4`), `[29]` (`test_c6`).
- **Fixes:**
  - `test_c1`: test `encode_texts` with a non-empty `prefix` (do not only pass `prefix=""`), plus verify `sort_by_length=True` matches `sort_by_length=False` within float tolerance.
  - `test_c2`: add boundary tie-breaking test for `batch_exact_search`, unsorted `row_ids`, `k=0`, and `k > N`.
  - `test_c3`: enforce **strict increasing-row tie-breaking** (not `assert_same_up_to_ties`) when comparing `ivf_search` against `reference_ivf_search`; keep `assert_same_up_to_ties` for C4 FAISS only; add a small degenerate-input test that forces at least one empty cell (`n_empty > 0`) to exercise re-initialisation; test `single_matmul=False` explicitly (if kept); remove seed-fragile `assert len(ivf_toy.objective_history) < 20`.
  - `test_c6`: add assertions for `k > N`, `query=""`, `k=True` (must raise `ValueError`), and `query=None` (must raise `TypeError`/`ValueError`).

### 1F. Helper Function Extractions & Code Cleanup (`[Style]` — Oral-Exam Explainability)
Extract clean, single-purpose helpers matching Project 1's naming/docstring style, and remove dead variables (`sf_ids`, `query_id_maps`, unused `'zero_res_queries'` key):

| Helper Name | Cell / Replaces | Single Responsibility |
| --- | --- | --- |
| `atomic_save_json(path, data)` | `[14]`, `[16]`, `[18]`, `[20]` | Write JSON safely via temp file + `os.replace`. |
| `_try_load_cached_embeddings(col, cfg)` | `[14]` (`encode_and_cache_collection`) | Sync & validate cached doc embeddings from Drive. |
| `_encode_collection_chunks(col, tokenizer, model, device, chunks_dir, cfg)` | `[14]` (`encode_and_cache_collection`) | Run restartable chunk loop + `chunks_meta.json` check. |
| `_save_cached_embeddings(...)` | `[14]` (`encode_and_cache_collection`) | Atomically write embeddings, `doc_ids`, and stats to local + Drive. |
| `_update_spherical_centroids(train_vecs, assign, n_list, rng)` | `[18]` (`train_kmeans_ip`) | Mean update (in `float64` for accuracy/stability), empty-cell re-init, L2-normalise. |
| `_gather_cell_positions(starts, sizes)` | `[18]` (`ivf_search`) | Replace dense `np.repeat(starts - (np.cumsum(sizes) - sizes), sizes)` one-liner with a clear helper + example docstring. |
| `_load_ivf_from_npz` / `_save_ivf_to_disk` | `[18]` (`build_or_load_ivf_index`) | Separate IVF `.npz`/`.json` serialization from cache orchestration. |
| `get_or_create_trec_run(...)` | `[33]`, `[35]` | Unified cache check, run generation, TREC write & verify across Runs B, D, I, F (removes 6× duplication). |
| `select_operating_points(eval_df, rr_target, families)` | `[39]`, `[42]` | Single source of truth for Sec. 7.3 operating points (removes duplication). |
| `benchmark_ann_entry(entry, query_matrix, k, indexes)` | `[39]` | Clean single-query timing dispatch for one ANN/FAISS config. |
| `plot_recall_latency_curves(eval_df)` | `[40]` | Separate Matplotlib plotting cleanly from timing loops. |
| `load_trec_top_doc_ids(run_path, query_ids, top_n=None)` | `[39]`, `[42]` | Single TREC reader for both `RR@k` and qualitative examples. |

---

## Phase 1.5 — Post-Review Hardening (Section 3.14 Code Fixes)

- **Date:** 2026-12-28
- **Status:** Applied (code cells `[14]`, `[16]`, `[24]`, `[26]`, `[31]`, `[35]`, `[39]`, `[42]` and markdown cells `[17]`, `[19]`, `[36]`; `project_2_dense_retrieval.py` untouched)
- **Tags:** `[Bug]` `[Spec]` `[Robustness]` `[Style]`
- **Note:** Notebook must be re-run in Google Colab (GPU for encoding/query cache, single-threaded CPU for latency CSVs) to regenerate saved outputs and confirm Python runtime execution.

1. **C6 `search()` stale-globals guard — `[Bug]` `[Robustness]`**
   - **Problem:** `_get_search_collection_vectors` and `_get_search_ivf_index` (Cell `[24]`) returned unkeyed notebook globals (`doc_embeddings`, `c3_ivf_indexes`) before checking the model-keyed `_SEARCH_CACHE`, risking silent cross-model or stale-IVF mismatches when changing `Config` or adding E7.
   - **Fix:** Tagged `doc_embeddings_model: str = config.MODEL_NAME` (Cell `[31]`) and `c3_ivf_config_key: tuple = (config.MODEL_NAME, config.SEED, config.IVF_MAX_ITER, config.KMEANS_SAMPLE_FACTOR)` (Cell `[35]`); guarded `globals()` lookups and keyed `_SEARCH_CACHE["ivf"]` with `ivf_cfg_key` in Cell `[24]`.

2. **Query encoding `float32` parity — `[Spec]` `[Bug]`**
   - **Problem:** `encode_and_cache_queries` (Cell `[16]`) used `use_fp16=cfg.USE_FP16_AUTOCAST` (`True`), whereas `search()` (Cell `[24]`) and CPU query latency (Cell `[42]`) always encode queries in `float32`.
   - **Fix:** Set `use_fp16=False` in `encode_and_cache_queries` with an inline Sec. 4.3 comment so saved Runs `D`/`I`/`F` match `search()` and CPU latency exactly.

3. **Complete CSV cache metadata & atomic CSV writes — `[Robustness]`**
   - **Problem:** `c3_c4_expected_meta` (Cell `[39]`) omitted `SEED`, `IVF_MAX_ITER`, `KMEANS_SAMPLE_FACTOR`, `ANN_COLLECTIONS`, `faiss_version`, and `doc_matrices`; both CPU CSVs used non-atomic `.to_csv(...)`.
   - **Fix:** Added `atomic_save_csv(path, df)` in Cell `[14]`, added all 6 missing fields to `c3_c4_expected_meta` in Cell `[39]`, and replaced `.to_csv(...)` in Cells `[39]` and `[42]` with `atomic_save_csv(...)`.

4. **Zero-result query enforcement in `verify_trec_run` — `[Spec]` `[Robustness]`**
   - **Problem:** Passing `allow_fewer_than_k=True` skipped `assert not missing`, allowing 0-result ANN queries to pass Section 5 and fail later in Cell `[37]`.
   - **Fix:** Added `allow_missing_queries: bool = False` to `verify_trec_run` (Cell `[16]`), so `allow_fewer_than_k=True` permits `1..k` results per query while still asserting every expected query is present.

5. **GPU VRAM release order in C1 test — `[Robustness]`**
   - **Problem:** `test_c1_encoding_validation` (Cell `[26]`) called `torch.cuda.empty_cache()` while `model` and `tokenizer` were still referenced locally.
   - **Fix:** Changed `del st_model` to `del st_model, model, tokenizer` before `torch.cuda.empty_cache()`.

6. **Markdown alignment — `[Spec]`**
   - **Problem:** Cell `[17]` described `IVF_SINGLE_MATMUL=True` as default (contradicting `Config`), Cell `[19]` cited an unverified `lab NIR20` reference, and Cell `[36]` hardcoded `e5-small-v2` in prose.
   - **Fix:** Updated Cell `[17]` to describe `IVF_SINGLE_MATMUL=False` as default (citing NIR Ch. 8 Alg. 8.1 and Sec. 10 FAQ), removed `(as in lab NIR20)` from Cell `[19]`, and generalized Cell `[36]` to "the active `Config` model".

7. **Short helper extractions — `[Style]`**
   - **Problem:** `_encode_collection_chunks` (Cell `[14]`), `test_c1_encoding_validation` (Cell `[26]`), Cell `[35]`, and Cell `[42]` mixed setup/formatting boilerplate with main logic.
   - **Fix:** Extracted `_validate_or_reset_chunks_dir` (Cell `[14]`), `_check_st_model_config` and `_sample_c1_validation_texts` (Cell `[26]`, E7-reusable), `_build_row_entry` and `_ann_run_entry` (Cell `[35]`), and `summarize_exact_vs_ann` and `build_qualitative_comparison` (Cell `[42]`).

- **Kept intentionally:** `replace` and `AutoModelForSequenceClassification` in Cell `[05]` (used immediately in Phase 2 E6/E7).

---

## Phase 2 — Adding Extensions E5, E6 & E7 (Clean Modular Additions)

- **Date:** 2026-12-28
- **Status:** Written on 2026-12-29, to be run on Colab. The plan below is kept as it was; the differences are listed in *Phase 2 — What Was Implemented*.
- **Tags:** `[Spec]` `[Style]`
- **Design Synergy:**
  - **E7** reuses `C1`/`C2` directly via `dataclasses.replace(config, ...)` + `cfg=enc_cfg`.
  - **E5** fuses existing Runs `B` (BM25) and `D` (Dense Exact), tuned strictly on `beir/fiqa/dev`.
  - **E6** re-ranks the top-$k$ of the **best first stage** (**E5 Hybrid** if stronger than Run `D` on `fiqa/dev`, else Run `D`) with `cross-encoder/ms-marco-MiniLM-L-6-v2` via `transformers.AutoModelForSequenceClassification`.

### 2A. `Config` Additions (Sec. 1)
```python
# E5: Hybrid retrieval (Chapter 9.2)
FIQA_DEV_DATASET_ID: str = "beir/fiqa/dev"
E5_RRF_ETA: int = 60
E5_LAMBDA_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

# E6: Cross-encoder re-ranking (Chapters 3 & 9.1)
E6_CE_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
E6_MAX_LENGTH: int = 512
E6_DEPTHS: tuple[int, ...] = (10, 20, 50, 100)
E6_GPU_BATCH_SIZE: int = 64

# E7: Model & embedding compression study (Chapters 4 & 9.6)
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
```
*(Verify each model's exact `max_seq_length` against its `sentence_bert_config.json` on Hugging Face during E7 validation.)*

### 2B. Section 2 — Data Additions
- Load **`beir/fiqa/dev`** queries and qrels (reusing the `fiqa` corpus documents already loaded — zero duplicate doc storage) strictly for **E5 $\lambda$ tuning** (and selecting E6's best first stage without peeking at test splits).

### 2C. Section 3 — Implementation (3 New Modular Code Cells After C6)
1. **`## 3.7 E5: Hybrid Retrieval`** (~55–65 lines):
   - `load_trec_run_scores(run_path: str) -> dict[str, dict[str, float]]`
   - `fuse_rrf(bm25_run, dense_run, eta: int = 60, k: int = 100)` — $\sum 1 / (\eta + \text{rank})$, deterministic tie-breaking by `doc_id`.
   - `fuse_minmax(bm25_run, dense_run, lam: float, k: int = 100)` — per-query min–max normalisation (0 for missing docs, safe `max == min` handling), score $\lambda \cdot \tilde{s}_{\text{dense}} + (1 - \lambda) \cdot \tilde{s}_{\text{bm25}}$.
   - `select_best_fusion_lambda(bm25_dev, dense_dev, qrels_dev, lambdas) -> tuple[float, pd.DataFrame]` — tunes $\lambda$ strictly on `beir/fiqa/dev` `nDCG@10`.
2. **`## 3.8 E6: Cross-Encoder Re-Ranking`** (~60–70 lines):
   - `load_cross_encoder(model_name: str, device: torch.device)` — `AutoTokenizer` + `AutoModelForSequenceClassification` in `eval()` mode.
   - `score_ce_pairs(query_texts, doc_texts, tokenizer, model, device, max_length=512, batch_size=64) -> np.ndarray` — `@torch.inference_mode()`, returns finite `float32` logits via `model(**batch).logits.squeeze(-1)`.
   - `rerank_run_with_scores(first_stage_run, pair_scores, k: int) -> dict[str, list[tuple[str, float]]]` — reorders **only** the first `k` Stage-1 candidates by decreasing cross-encoder logit.
3. **`## 3.9 E7: Embedding Compression`** (~65–80 lines):
   - `compress_fp16(doc_matrix)` + `search_fp16(q_mat, doc_fp16, k)` (exact bytes = `N * D * 2`).
   - `compress_int8_minmax(doc_matrix)` + `search_int8_minmax(q_mat, q_codes, d_min, scale, k)` (per-dimension min–max `uint8`/`int8`; exact bytes = `N * D + 2 * D * 4`).
   - `compress_truncate(doc_matrix, query_matrix, dim)` — slice `[:, :dim]` and re-L2-normalise in `float32` (exact bytes = `N * dim * 4`).
   - Returns `(compressed_size_bytes, run_rows, run_scores)` using `topk_from_scores` so tie-breaking matches C2.

### 2D. Section 4 — Tests (3 New Regression Tests)
- `test_e5_hybrid()`: verifies RRF formula on a 2-query toy example, min–max scaling handles constant-score and missing-doc edge cases, and output is sorted decreasing with $\le k$ docs.
- `test_e6_cross_encoder()`: verifies `score_ce_pairs` outputs finite `float32` logits on a toy query + 5 docs, and `rerank_run_with_scores` never pulls in docs ranked $> k$ in Stage 1.
- `test_e7_compression()`: verifies shapes, exact byte counts, `fp16`/`int8` reconstruction error bounds, unit norms after truncation, and `cls` pooling parity against `sentence-transformers` for `BAAI/bge-small-en-v1.5` (and `mean` parity for `all-MiniLM-L6-v2`).

### 2E. Section 5 — Runs (Drive-Cached; GPU Work Skipped on CPU)
1. **E7 Runs (GPU once, cached per `MODEL_TAG`):**
   - For each encoder in `config.E7_ENCODERS` (skipping main model already encoded in Core): build `enc_cfg = replace(config, MODEL_NAME=..., POOLING=..., QUERY_PREFIX=..., DOC_PREFIX=..., MAX_SEQ_LENGTH=...)`, call `encode_and_cache_collection(col, cfg=enc_cfg)` and `encode_and_cache_queries(col, cfg=enc_cfg)`, record GPU throughput (`docs/s`) and total time.
   - Generate exact-search TREC runs (`k=100`) on all 4 collections for all 3 encoders and for `e5-small-v2` compressed variants (`fp16`, `int8`, `trunc_64`, `trunc_128`, `trunc_256`).
2. **E5 Runs (CPU):**
   - Generate BM25 + Dense Exact runs on `beir/fiqa/dev`, choose best $\lambda$ on dev (never on test), then produce RRF (`eta=60`) and Min–Max (`best_lambda`) TREC runs (`k=100`) on all 4 test collections.
3. **E6 Runs (GPU batched scoring once, cached to Drive):**
   - Pick Stage 1 objectively on `beir/fiqa/dev` (best of Run `D`, E5 RRF, E5 Min–Max).
   - Score top-100 `(query, doc)` pairs once per collection on GPU, save scores CSV/JSON to Drive.
   - Derive and verify TREC runs for `k ∈ (10, 20, 50, 100)` across all 4 collections (16 runs).

### 2F. Section 6 — Evaluation, Single-Thread CPU Latency & Plots
- **E5 Evaluation:** `nDCG@10` & `R@100` table across all 4 collections, dev $\lambda$ sweep table/curve, and paired t-tests (`scipy.stats.ttest_rel`) vs. Run `B` and Run `D`.
- **E6 Evaluation:** `nDCG@10` & `R@100` for `k ∈ {10, 20, 50, 100}`, paired t-tests vs. Stage 1, **single-thread CPU re-ranking latency** (mean / median / p95 ms per query, with warm-up, cached to Drive CSV), and plots of **`nDCG@10` vs. $k$** and **`nDCG@10` vs. CPU latency (ms)**.
  - *(Colab runtime note: scoring `k=100` × 648 FiQA queries on 1 CPU thread is heavy — verify 1-query speed first and checkpoint per `(collection, k)` row to Drive CSV so disconnects never lose work.)*
- **E7 Evaluation:** Table with `nDCG@10`, `R@100`, index size (`bytes` & `MB`), encoding throughput (`docs/s`), paired t-tests vs. main `e5-small-v2` `float32`, plus the two required plots: **`nDCG@10` vs. index size** and **`nDCG@10` vs. encoding throughput**.

---

## Phase 2 — What Was Implemented (2026-12-29)

### Core changes
1. **k-means update (`_update_spherical_centroids`, Sec. 3.3)** `[Robustness]`
   - **Problem:** `np.add.at(sums, assign, train_vecs)` adds `float32` values into a `float64` array. With mixed dtypes NumPy leaves its fast path, so the update took most of the training time.
   - **Fix:** the vectors are converted to `float64` first. On random data of the size of FiQA (57,638 x 384, 1024 cells, 3 iterations) the time went from 9.5 s to 1.4 s on a Windows PC, with identical centroids and objectives.
   - **On Colab the gain is small:** with 4096 cells on TREC-COVID, training took 268.8 s before (`e5-small-v2`) and 248.8 s after (`bge-small-en-v1.5`); with 256 and 1024 cells the times are about the same or slightly higher. Most of the time is the matrix product of the assignment step. FAISS needs 108.3 s because its IVF training runs 10 iterations, while the specification asks for 20.
2. **Query embeddings (`encode_and_cache_queries`, Sec. 3.2)** `[Robustness]`
   - **Problem:** queries are now encoded in `float32`, but embeddings saved on Drive by an older version in `float16` autocast were still accepted, and the runs made from them too.
   - **Fix:** the statistics file stores `"precision": "fp32"`; files without it are encoded again. The metadata of every dense run and of the ANN latency table also contains the fingerprint of the query matrix, so the old runs and latencies are produced again once.
3. **One field to switch encoder (`Config`, Sec. 1.4)** `[Hardcoded]`: `ENCODERS` holds pooling, prefixes, maximum length and dimension of the three encoders; `MODEL_NAME` selects one of them.
4. **Markdown** `[Style]`: numbered headings and short bullets, as in Project 1.

### Extensions, in the order E7, E5, E6
| | Code | Tests | Runs | Evaluation |
| --- | --- | --- | --- | --- |
| **E7** | 3.7 | 4.5 | 5.4 | 6.5 |
| **E5** | 3.8 | 4.6 | 5.5 | 6.6 |
| **E6** | 3.9 | 4.7 | 5.6 | 6.7 |

### Differences from the plan (2A-2F)
- **Order:** E7 comes first because it chooses the encoder (best `nDCG@10` on `beir/fiqa/dev`) used by E5 and E6. If it is not `MODEL_NAME`, Sec. 5.4 prints a note: Sec. 4.2 of the specification asks for one main model in the core and in the extensions.
- **E5:** documents with BM25 score 0 are removed before the fusion, because they contain no query term and RRF would reward them for their rank.
- **E6:** BM25 alone is also a candidate first stage. The CPU latency is measured on `E6_LATENCY_QUERIES = 20` queries per collection, because all the 648 FiQA queries would take hours on one thread (deviation from Sec. 7.4, stated in the report). It is saved after every collection.
- **E7:** compressed vectors are decoded to `float32` and searched with `batch_exact_search`, so C2 is reused and the loss comes only from the compression.

---

## Optional / To Be Discussed Later

- **Cell `[11]` (`2. Data`) — `clear_output(wait=True)` (`[Style]`):** Import `clear_output` alongside `display` (`from IPython.display import clear_output, display`) and call `clear_output(wait=True)` right after the `ir_datasets` loading loop before printing the summary table and sample doc/query. Strips the ~241 lines of `ir_datasets` download/docstore `stderr` progress spam from saved outputs (Sec. 6: *"keep outputs short"*) while keeping live progress visible during execution and preserving errors if a download fails. **Status:** Deferred — to be discussed later.

---

## Verification Plan (Both Phases)
1. Parse every `.ipynb` code cell (stripping `!pip` magic) with `ast.parse` — confirm zero syntax errors.
2. Confirm zero forbidden library imports (`sklearn`, `hnswlib`, `pyterrier`, `faiss.Kmeans`, `sentence-transformers` outside C1/E7 validation) in `Project_2_Dense_Retrieval.ipynb`.
3. **Colab Execution Checklist:**
   - **GPU runtime (T4):** run Sec. 5 Core + E7 encoding + E6 batched scoring once (saves all embeddings/scores to Drive).
   - **CPU runtime (1 thread):** run top-to-bottom so every test (C7 + E5/E6/E7) passes and every latency benchmark/CSV/plot is generated cleanly under single-thread CPU rules.

---

## Entry 2.2 — Update Section 7 Report to Fresh Tesla T4 + CPU Outputs & Add Section `7.7`

- **Date:** 2026-12-30
- **Status:** **Applied (2026-12-30)** — verified against saved T4 + CPU outputs (`[TO COMPLETE]` placeholders remain in Cell `[83]` for team names/roles and AI declaration)
- **Tags:** `[Spec]`
- **Target cells:** Markdown cells `[77]` (`7.1`), `[78]` (`7.2`), `[79]` (`7.3`), `[80]` (`7.4`), `[81]` (`7.5`), `[82]` (`7.6`), plus new markdown cell `[83]` (`7.7`).
- **Code cells / helper functions modified:** **None** (0 code cells touched, 0 saved outputs altered, 0 helper functions introduced).
- **Edit target:** `Project_2_Dense_Retrieval.ipynb` **only** (`project_2_dense_retrieval.py` remains untouched).

### Simple Explanation
The notebook was re-run end to end on a **free Google Colab Tesla T4 GPU** (Sections 1–5) followed by a **CPU runtime** (all tests, evaluations, and single-thread latencies). Section 7 (`Cells [77]`–`[82]`) still contains numbers from the earlier `NVIDIA L4` run, an unfinished `[TO COMPLETE]` paid-Colab placeholder, a few minor rounding/consistency slips flagged in `review_project_2.md`, and is missing the mandatory Section `7.7` (team member contributions & AI assistant declaration). This edit updates every number verbatim to match the latest saved outputs and resolves both submission blockers.

### Problem / Fix Breakdown

1. **`7.1` (`Cell [77]`) — `[Spec]`**
   - **Problem:** Main findings still report the old `L4`/previous-CPU IVF speed-ups (`8.8x` / `13.1x`).
   - **Fix:** Update to **`9.0x` on FiQA-2018** (`8.97x`) and **`10.0x` on TREC-COVID** (`10.05x`).

2. **`7.2` (`Cell [78]`) — `[Spec]`**
   - **Problem:** `all-MiniLM-L6-v2` `beir/fiqa/dev` `nDCG@10` is listed as `0.3879`.
   - **Fix:** Update to **`0.3874`** (keeping `0.4093` for `bge-small-en-v1.5` and `0.3823` for `e5-small-v2`).

3. **`7.3` (`Cell [79]`) — `[Spec]` (Submission Blocker)**
   - **Problem:** Runtime table lists `NVIDIA L4` and leaves `**[TO COMPLETE: state whether a paid Colab plan was used.]**`.
   - **Fix:** Replace with **`NVIDIA Tesla T4` (free Google Colab GPU runtime)** and confirm 100% free-runtime reproducibility (~10.9 min total encoding time for the main model).

4. **`7.4` (`Cell [80]`) — `[Spec]`**
   - **Problem:** All encoding, build-time, query-latency, IVF grid, operating-point, and FAISS tables still reflect the previous run; qualitative prose includes 3 unprinted corpus term-frequency counts.
   - **Fix:**
     - **Encoding cost & CPU query encoding table:** Update T4 times/throughputs (`17.9 s / 289`, `13.6 s / 267`, `126.8 s / 455`, `494.7 s / 346` docs/s), CPU query encoding latencies (`55.7 / 52.3 / 86.1`, `35.9 / 33.8 / 49.7`, `45.6 / 41.9 / 66.4`, `61.9 / 60.5 / 75.0` ms; mean range `36–62 ms`), and end-to-end totals (FiQA `56.0 ms` → `46.7 ms`; TREC-COVID `88.7 ms` → `64.5 ms`).
     - **Index size & build time table:** Update all 8 rows to the uniform cached timings (`FiQA`: Flat `0.1`, C3 IVF `4.3/0.2`, `23.2/1.0`, `49.9/1.9` [converged in 18 iters], FAISS IVF `1.7/0.2`, `6.0/0.5`, `20.8/2.8`, HNSW `14.2`; `TREC-COVID`: Flat `0.2`, C3 IVF `4.3/0.6`, `27.6/1.7`, `162.0/7.1`, FAISS IVF `2.8/0.8`, `17.4/1.7`, `64.8/6.3`, HNSW `49.4`); update TREC-COVID `4096` per-iteration note to **`8.1 s` vs. `6.5 s`**.
     - **Comparison 1 (`D vs B`):** Update TREC-COVID Dense `nDCG@10` to **`0.7575`** (max MTEB diff **`0.0015`**) and remove unprinted corpus term-frequency counts in qualitative prose (L54–55) so every number comes strictly from Sections 4–6 outputs.
     - **Comparison 2 (`I vs D`):** Update all 48 grid entries verbatim from `Cell [65]` out[4], update TREC-COVID `4096/16` prose (`RR@10 = 0.842`, `nDCG@10 = 0.7540` vs. exact `0.7575`, and `4096/32` `0.7692`), and update operating-point table + t-tests (FiQA Exact `10.46 / 10.36 / 12.71`, IVF `1024/64` `0.3974* / 0.6776 / 0.971 / 0.929 / 1.17 / 1.14 / 1.51 / 9.0x`, `p = 0.008`; TREC-COVID Exact `0.7575 / 26.87 / 26.37 / 30.44`, IVF `4096/128` `0.7602 / 0.1293 / 0.962 / 0.918 / 2.67 / 2.44 / 3.44 / 10.0x`, `p = 0.699`).
     - **Comparison 3 (`I vs F`):** Update all 10 operating-point rows (FiQA FlatIP `8.64 / 1.2x`, Our IVF `1.17 / 9.0x`, FAISS IVF `0.84 / 12.5x`, HNSW `0.50 / 20.9x`; TREC-COVID FlatIP `RR@10=0.998 / 25.66 / 1.0x`, Our IVF `2.67 / 10.0x`, FAISS IVF `2.05 / 13.1x`, HNSW `0.49 / 54.5x`) and ratios (FAISS IVF `1.40x` / `0.33 ms` faster on FiQA and `1.31x` / `0.63 ms` faster on TREC-COVID; HNSW `2.3x` / `5.4x` faster than our IVF).

5. **`7.5` (`Cell [81]`) — `[Spec]`**
   - **Problem:** Extension tables and prose still reflect the earlier `L4`/CPU run and contain minor rounding slips (`384` vs `384.1` bytes/vector for `int8`, `0.107` vs `0.108` for TREC-COVID BM25 `R@100`).
   - **Fix:**
     - **E7 Encoders:** Update `e5-small-v2` FiQA `0.3748`, `all-MiniLM-L6-v2` TREC-COVID `0.4725`, `bge-small-en-v1.5` TREC-COVID `0.7575`, FiQA T4 throughputs (`927`, `447`, `455` docs/s), and speedup range (`1.7–2.2x` on T4).
     - **E7 Compression:** Update `FiQA int8` `0.4035`, `TREC-COVID` `float32` `0.7575`, `float16` `0.7582`, `int8` **`0.7620*`** (`p = 0.028`, tiny significant *gain* on 50 queries, no significant loss anywhere, `RR@10 >= 98.8%`), `trunc256` `0.7192*`, `trunc128` `0.6717*`, `trunc64` `0.5332*`, and note `384.1` bytes/vector on FiQA for `int8` (3,072 B metadata).
     - **E5 Hybrid:** Update `beir/fiqa/dev` `lambda=0.7` `nDCG@10` to **`0.4209`**, FiQA RRF to **`0.3645*`**, TREC-COVID Dense to **`0.7575`**, TREC-COVID BM25 `R@100` to **`0.108`** (`0.1075`).
     - **E6 Cross-Encoder:** Update CPU latency ranges (`1.8–2.5`, `3.7–5.1`, `8.5–12.3`, `17.4–24.0` s) and per-document cost (`0.17–0.25 s`).

6. **`7.6` (`Cell [82]`) — `[Spec]`**
   - **Problem:** Latency-inversion example in item 2 references the old run.
   - **Fix:** Update example to match the new saved run (FiQA `N_list=4096`: `N_probe=4` at `0.42 ms` appears faster than `N_probe=2` at `0.62 ms`; TREC-COVID `N_list=4096`: `N_probe=32` at `0.90 ms` < `N_probe=16` at `1.19 ms`).

7. **New `7.7` (`Cell [83]`) — `[Spec]` (Submission Blocker)**
   - **Problem:** Mandatory Section `7.7` (team member contributions and declared use of AI assistants, Spec Sec. 3 & Sec. 8 item 7) is missing.
   - **Fix:** Append `## 7.7 Team Contributions and AI Assistance` with the team's provided names/roles and AI declaration (or clean `[TO COMPLETE]` placeholders if not yet provided).

### Verification Results (2026-12-30)
- `Project_2_Dense_Retrieval.ipynb` parses cleanly via `ConvertFrom-Json`: **84 cells total** (`35` code cells, `49` markdown cells).
- **Zero code cells or saved outputs altered:** `24 / 35` code cells retain all `119` saved output items.
- **Stale-value scan across `Cells [77]`–`[83]`:** `0` stale `NVIDIA L4` / old-run values remain (`0.5332` for `trec-covid trunc64` is identical in the new T4 saved output, Cell `[71]` out[3] row 23).
- `Cell [83]` (`id: "sec7_contrib_md"`) added with `## 7.7 Team Contributions and AI Assistance` and clean `[TO COMPLETE]` placeholders for the team to fill in before submission.
- `project_2_dense_retrieval.py` untouched (`2026-12-28`).
- **No Colab re-run needed:** only markdown cells were modified.
