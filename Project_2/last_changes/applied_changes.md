# Project 2 — Applied Changes

Short log of **only the edits already applied** to `Project_2_Dense_Retrieval.ipynb` (branch `project-2-refactor`).

---

## Section 1 — Setup (`2026-12-28`, commit `4edc9b5`)

- **Cell `[05]` — Imports (`[Style]` `[Robustness]`):**
  - Regrouped imports into Project 1's 4 blocks (Standard library, Third-party, IR/NLP, Display & Colab).
  - Removed the non-Colab `try/except ImportError` fallback for `google.colab.drive` since the project runs on Colab only.
  - Added `replace`, `gc`, `display`, and `AutoModelForSequenceClassification` (ready for E6/E7) and switched to double quotes.
- **Cell `[07]` — Drive & Runtime (`[Style]`):**
  - Removed `if drive is not None:` and mounted Drive directly with `drive.mount("/content/drive")`.
  - Added `matplotlib`, `tqdm`, and `psutil` to the printed package-version table.
- **Cell `[09]` — `Config` (`[Spec]` `[Hardcoded]` `[Style]`):**
  - Set `IVF_SINGLE_MATMUL = False` to use the zero-copy per-cell matrix product (matches NIR Ch. 8 Alg. 8.1 and Sec. 10 FAQ, avoiding large per-query vector copies).
  - Simplified `DRIVE_DIR` and `LOCAL_DIR` to plain Colab paths.
  - Added filename constants and 4 small path helpers (`emb_paths`, `index_paths`, `run_paths`, `result_path`) to avoid repeating `os.path.join` across cells.
  - Moved magic literals (`C1_VAL_BATCH_SIZE = 32`, `QUAL_SNIPPET_CHARS = 110`, `DEMO_TOP_K = 3`) into `Config`.
  - Keyed MTEB reference scores by model name (`MTEB_NDCG10_BY_MODEL` + backwards-compatible `MTEB_NDCG10_REFERENCE` property) so switching encoders never compares against the wrong numbers.

## Section 2 & Section 3 (C1) — Data & Encoding Helpers (`2026-12-28`)

- **Cell `[11]` — Data Loading (`[Robustness]` `[Style]`):**
  - Stripped whitespace-only titles (`(getattr(doc, "title", "") or "").strip()`) so empty/whitespace titles don't add a leading space.
  - Added `# Adapted from Labs/80 - Evaluation.ipynb (cells 03-09)` citation and switched to double quotes.
  - Left `clear_output(wait=True)` out for now (deferred).
- **Cell `[14]` — C1 Encoding & Persistence (`[Robustness]` `[Style]`):**
  - Added `atomic_save_json(...)`, ensured `atomic_save_npy(...)` creates parent folders, and upgraded `sync_file_to_local(...)` to copy atomically and re-copy if the local file size doesn't match Drive.
  - Changed `cfg: Config = config` to `cfg: Config | None = None` (resolving global `config` at call time) on `encoder_fingerprint`, `check_encoder_fingerprint`, and `encode_and_cache_collection` — avoids the Python default-argument trap while keeping E7 multi-model support.
  - Added `chunks/chunks_meta.json` validation so changing encoder settings or `ENCODE_CHUNK_SIZE` clears incompatible partial chunks automatically.
  - Split the 129-line `encode_and_cache_collection` into 3 short helpers (`_try_load_cached_embeddings`, `_encode_collection_chunks`, `_save_cached_embeddings`) using `cfg.emb_paths(...)`, leaving a concise ~35-line orchestrator.
  - Added concise NIR Ch. 4 Sec. 4.1 (Def. 4.1) theory comment on `pool_and_normalise` and standardized double quotes.

## Section 3 (C2–C6) — Core Implementation Fixes & Helpers (`2026-12-28`)

- **Cell `[16]` — C2 Exact Search & TREC (`[Bug]` `[Spec]` `[Style]`):**
  - Fixed `encode_and_cache_queries` crash when `(tokenizer, model)` is passed with `device=None`; changed `cfg: Config = config` → `cfg: Config | None = None`; switched to `cfg.emb_paths(...)`, `atomic_save_npy`, and `atomic_save_json`.
  - Added `k < 0` guard in `batch_exact_search` and cited `Labs/91` cells 22–23.
  - Tightened `verify_trec_run` (strict `<=` on 8-decimal scores, duplicate `doc_id` check, unexpected `qid` check).
- **Cell `[18]` — C3 IVF & k-means (`[Style]` `[Robustness]`):**
  - Removed `cfg` from `build_or_load_ivf_index` (reads global `config` + `config.index_paths(...)`).
  - Extracted `_update_spherical_centroids` (`float64` cluster sums), `_load_ivf_from_npz`, `_save_ivf_to_disk`, and `_gather_cell_positions` (replacing opaque `np.repeat`/`np.cumsum` line).
  - Added explicit `single_matmul: bool | None = None` to `ivf_search`.
- **Cells `[20]` & `[22]` — C4 FAISS & C5 BM25 (`[Style]`):**
  - Removed `cfg` from `build_or_load_faiss_index`, `build_bm25_retriever`, and `bm25_search_queries`; switched FAISS persistence to `config.index_paths(...)` and `atomic_save_json`; cited `Labs/01` on BM25.
- **Cell `[24]` — C6 `search()` (`[Bug]` `[Robustness]` `[Style]`):**
  - Removed `cfg` from internal helpers; keyed `_SEARCH_CACHE` by `config.MODEL_NAME`; added `check_encoder_fingerprint` on disk load; rejected non-string `query` (`TypeError`) and `bool`/negative `k` (`ValueError`).

## Section 4 (C7) — Regression Tests (`2026-12-28`)

- **Cells `[26]`–`[29]` (`[Spec]` `[Robustness]` `[Hardcoded]`):**
  - `test_c1`: uses `config.C1_VAL_BATCH_SIZE`; checks internal `prefix` handling and `sort_by_length` order restoration.
  - `test_c2`: tests `batch_exact_search` ties, unsorted `row_ids`, `k=0`, `k > N`, and `k < 0`.
  - `test_c3` / `test_c4`: added degenerate empty-cell k-means test, strict row-order checks for custom `ivf_search`, both `single_matmul=False/True` modes, replaced seed-fragile `< 20` check, dropped unused `sf_ids`.
  - `test_c6`: added `k > N`, `query=""`, `k=True`, and `query=None` checks.

## Sections 5 & 6 — Runs, Evaluation & Plots (`2026-12-28`)

- **Cells `[31]`, `[33]`, `[35]` (Section 5, `[Robustness]` `[Style]`):**
  - Extracted `get_or_create_trec_run(...)` with config-fingerprinted `.meta.json` validation, replacing 6× duplicated run-cache boilerplate.
  - Added raw `size_bytes`, removed dead `query_id_maps`, and printed total `zero_res_queries`.
- **Cells `[37]`, `[39]`, `[40]`, `[42]` (Section 6, `[Spec]` `[Hardcoded]` `[Robustness]` `[Style]`):**
  - Extracted `load_trec_top_doc_ids`, `benchmark_ann_entry`, `select_operating_points`, and `plot_recall_latency_curves`.
  - Added config-fingerprinted `.meta.json` checks to both CPU latency CSVs, changed `benchmark_query_encoding_cpu` to `cfg: Config | None = None`, freed `q_cpu_model`/`q_tok` after timing, used consistent `np.mean(vals_*)` in `I vs D`, safe model-keyed MTEB lookup, TREC-COVID 50-query power note, replaced magic literals with `config.*`, and cited `Labs/80` (cells 47–52) and `Labs/91` (cell 43).

## Section 3.14 — Post-Review Hardening (`2026-12-28`)

- **Cell `[14]` (`[Robustness]`):** Added `atomic_save_csv(path, df)` (`.tmp` + `os.replace`, auto `os.makedirs`).
- **Cell `[16]` (`[Spec]` `[Bug]` `[Robustness]`):** Set `use_fp16=False` in `encode_and_cache_queries` for exact `float32` query parity with `search()` and CPU latency; added `allow_missing_queries: bool = False` to `verify_trec_run` so `allow_fewer_than_k=True` still requires every expected query to have at least 1 result.
- **Cells `[24]`, `[31]`, `[35]` (`[Bug]` `[Robustness]`):** Guarded C6 `globals()` shortcuts with `doc_embeddings_model` and `c3_ivf_config_key = (MODEL_NAME, SEED, IVF_MAX_ITER, KMEANS_SAMPLE_FACTOR)`, and keyed `_SEARCH_CACHE["ivf"]` by `ivf_cfg_key`.
- **Cell `[26]` (`[Robustness]`):** Released `model` and `tokenizer` alongside `st_model` before `torch.cuda.empty_cache()`.
- **Cells `[39]` & `[42]` (`[Robustness]`):** Added `seed`, `ivf_max_iter`, `kmeans_sample_factor`, `ann_collections`, `faiss_version`, and `doc_matrices` to `c3_c4_expected_meta`; switched both CPU cache CSV writes to `atomic_save_csv(...)`.
- **Markdown Cells `[17]`, `[19]`, `[36]` (`[Spec]`):** Updated C3 search description to `IVF_SINGLE_MATMUL=False` default (citing NIR Ch. 8 Alg. 8.1 and Sec. 10 FAQ); removed unverified `(as in lab NIR20)` note; generalized Cell `[36]` prose from `e5-small-v2` to the active `Config` model.
- **Helper Extractions — Cells `[14]`, `[26]`, `[35]`, `[42]` (`[Style]`):** Extracted `_validate_or_reset_chunks_dir`, `_check_st_model_config`, `_sample_c1_validation_texts`, `_build_row_entry`, `_ann_run_entry`, `summarize_exact_vs_ann`, and `build_qualitative_comparison`.

*Phase 1 (`3.1`–`3.14`) complete — `project_2_dense_retrieval.py` untouched.*
