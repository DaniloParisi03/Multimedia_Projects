# Project 2 — Change report for `Project_2_Dense_Retrieval.ipynb`

**Date:** 14 December 2026
**Scope:** 19 code cells and 13 markdown cells of `Project_2_Dense_Retrieval.ipynb`. No cell was added or removed.

Every change below says what was wrong before (**Problem**) and what the notebook does now (**Fix**). The tag in brackets gives the kind of problem:

- **[Bug]**: wrong result or crash.
- **[Spec]**: mismatch with `Project 2 Specifications.md`.
- **[Hardcoded]**: a value that belongs in the configuration cell.
- **[Robustness]**: breaks after a Colab disconnect, a re-run, or a change of setting.

The outputs saved in the notebook were not touched. They still come from the previous version of the code until the notebook is run again.

---

## 0. Read this before the next run

- **Existing embeddings are reused.** The document and query embeddings already on Drive are loaded as before.
  - They were written before encoder fingerprints existed, so each collection prints a one-line note.
  - The only setting that can be checked on them is `max_length`.
  - To check them fully, delete them and encode again.
- **New folders for runs and results**, keyed by model:
  - Runs now go to `runs/e5-small-v2/` (was `runs/`).
  - Result CSVs go to `results/e5-small-v2/` (were in the Drive root).
  - So runs D, B, I and F, and the latency CSVs, are computed once more. The old files are no longer read and can be deleted.
- **C3 IVF indexes are rebuilt once.** Their file names now include seed, iterations and sample factor: `ivf_nlist{N}_seed42_iter20_sample64.npz` (was `ivf_nlist_{N}.npz`).
- **FAISS IVF and HNSW indexes are now saved to Drive.**
  - They take about 1.5 GB in total for FiQA and TREC-COVID.
  - Set `PERSIST_FAISS_INDEXES = False` to keep them in RAM only, as before.
- **Run files now keep 8 decimals.** nDCG values can change in the last digits where 6-decimal rounding used to create ties (see 3.2).
- **The runtime plan is unchanged:**
  - Section 5 document encoding on a GPU runtime.
  - Everything else, latency in particular, on a CPU runtime.

---

## 1. Set-up

### 1.1 Imports (`sec1_imports_code`) — [Robustness]
- **Problem:** Colab ships JAX, and `bm25s` uses JAX when it is installed. On a GPU runtime JAX can reserve most of the GPU memory for itself, leaving less for the PyTorch encoder.
- **Fix:**
  - `os.environ.setdefault('JAX_PLATFORMS', 'cpu')` is set before `import bm25s`.
  - `import importlib.metadata` is added for the version printout (1.2).

### 1.2 Drive mount and runtime (`sec1_drive_code`) — [Spec] [Robustness]
- **Problem:**
  - The Drive path was defined here as `DRIVE_PROJECT_DIR` and then read by the configuration cell. So a path lived outside the single configuration cell (Section 6), and the configuration cell depended on this cell having run.
  - Only the PyTorch version was printed. The pre-installed Colab libraries (transformers, sentence-transformers, numpy, …) are not pinned by the install cell, so their versions were recorded nowhere (Section 6: pinned versions).
- **Fix:**
  - The Drive path moved to `Config.DRIVE_DIR`.
  - The cell prints the installed version of the 12 libraries the notebook uses, so the run can be reproduced with `pip install package==x.y.z`.

### 1.3 Configuration cell (`sec1_config_code`) — [Hardcoded] [Spec] [Robustness]
- **Problem:**
  - `MODEL_TAG` was typed separately from `MODEL_NAME`. Changing the model without changing the tag would make the new model read the old model's cached artifacts.
  - Many parameters were written inside later cells, while Section 6 asks for one configuration cell holding all parameters. Examples:
    - relative-recall target 0.95 and significance level 0.05;
    - k-means sample factor 64 and assignment chunk 8192;
    - batch size 64 for run D;
    - BM25 method, stopwords and stemmer;
    - number of C1 validation texts;
    - the demo query and collection;
    - the Section 7.6 target values.
  - The comment called `IVF_DEFAULT_N_LIST/N_PROBE` "the operating point", but they are fixed values. The operating point is measured later and can differ.
  - Runs and results were stored in folders that did not depend on the model.
  - There were no reference values for the Section 7.6 check of run D against MTEB.
- **Fix:**
  - `MODEL_TAG` is now derived from `MODEL_NAME`.
  - New parameters: `C1_TEXTS_PER_SPLIT`, `EXACT_SEARCH_BATCH_SIZE`, `KMEANS_SAMPLE_FACTOR`, `KMEANS_ASSIGN_CHUNK`, `IVF_SINGLE_MATMUL`, `PERSIST_FAISS_INDEXES`, `BM25_METHOD`, `BM25_STOPWORDS`, `BM25_STEMMER_LANGUAGE`, `RELATIVE_RECALL_TARGET`, `SIGNIFICANCE_ALPHA`, `TIE_TOLERANCE`, `SANITY_TOLERANCE`, `BM25_NDCG10_TARGETS`, `DEMO_COLLECTION`, `DEMO_QUERY`.
  - `MTEB_NDCG10_REFERENCE` holds the nDCG@10 of `intfloat/e5-small-v2` from the model card (MTEB, test split):

    | Collection | nDCG@10 |
    |---|---|
    | SciFact | 0.68854 |
    | NFCorpus | 0.32449 |
    | FiQA-2018 | 0.37434 |
    | TREC-COVID | 0.74533 |

  - Runs and results now live in `runs/<model>/` and `results/<model>/`.
  - The comment on the IVF parameters is corrected.

---

## 2. Implementation — C1 encoding (`sec3_c1_code`)

### 2.1 Cached embeddings reused without checking how they were made — [Robustness]
- **Problem:** If the model, pooling, prefixes or max length changed in the configuration, the old embeddings on Drive were still loaded, without any warning.
- **Fix:** `encoder_fingerprint()` (model, pooling, prefixes, max length, dimension) is stored with the embeddings. `check_encoder_fingerprint()` stops the notebook with a clear message if it does not match the configuration.

### 2.2 `doc_id` mapping checked only by length — [Bug]
- **Problem:** The cache check compared `len(doc_ids)`. If `docs_iter()` returned the same documents in another order, every row would get the wrong `doc_id` without any error.
- **Fix:** `assert doc_ids == col.doc_ids`.

### 2.3 Truncated chunk after a disconnect — [Robustness]
- **Problem:**
  - A chunk was skipped whenever its file existed. If Colab disconnected during `np.save`, the truncated file was skipped next time, and the run crashed when the chunks were loaded and assembled.
  - The final copies to Drive used `shutil.copy2`, so an interrupted copy also left a truncated file. The fast path would load that file in the next session.
- **Fix:**
  - A chunk is skipped only if it loads with the expected `(rows, dim)` shape and `float32` type; otherwise it is encoded again.
  - Chunks and final files are written to a temporary name and renamed (`atomic_save_npy`, `atomic_copy`).
  - The `doc_ids` file is copied last, because the fast path needs both files.

### 2.4 Encoding throughput wrong after a restart — [Bug] [Spec]
- **Problem:** Time and throughput were measured only for the chunks encoded in the current session. After a restart, the Section 7.4 table reported the time of part of the collection.
- **Fix:**
  - The time of every chunk is saved in `chunks/chunk_times.json` on Drive.
  - The total time covers all chunks.
  - Throughput is reported only when every chunk has a recorded time; the `timed_chunks` column shows how many do.

### 2.5 Crash when a model is passed without a device — [Bug]
- **Problem:** `device.type` was read when `device` was `None`.
- **Fix:** The device is taken from the model's parameters.

---

## 3. Implementation — C2 exact search and run files (`Bo4f_Cv7OxRu`)

### 3.1 Query embedding cache not checked — [Robustness]
- **Problem:** Same as 2.1, for query embeddings.
- **Fix:** The fingerprint is stored in `query_encoding.json` and checked. Copies to Drive are atomic.

### 3.2 Run files rounded scores to 6 decimals — [Bug]
- **Problem:**
  - Two different `float32` scores that round to the same 6-decimal value become a tie in the TREC file.
  - The evaluator then orders them by document id, not by our rank.
  - So the ranking that was evaluated was not exactly the one that was produced, and ties were not broken by row (C2, C7).
- **Fix:** Scores are written with 8 decimals. The file is written to a temporary name and renamed.

---

## 4. Implementation — C3 IVF (`iHmL1ATDOxRu`)

### 4.1 The k-means objective did not look at the stored centroids — [Bug] [Spec]
- **Problem:**
  - The recorded objective was computed with a closed formula from the cluster sums (`sum ||S_j||`). That is the value the objective would have if the centroid update were right.
  - It never used the centroids actually stored. So the C7 test "the objective must not decrease" checked a formula, not the algorithm.
  - A bug in the update would not show, for example centroids that are not normalised.
- **Fix:**
  - The objective `J = sum_i <x_i, c_a(i)>` is now measured in each assignment step, with the stored centroids: the sum of the best inner products.
  - The docstring explains why `J` cannot decrease.

### 4.2 Empty cells could be re-initialised with the same vector — [Bug]
- **Problem:** Empty cells were re-initialised with `rng.integers` (with replacement). Two empty cells could get the same vector, giving duplicate centroids, one of which stays empty.
- **Fix:** `rng.choice(..., replace=False)`.

### 4.3 Search: one matrix product per cell instead of one in total — [Spec]
- **Problem:**
  - C3 says: *"score all the vectors of those cells with one matrix product"*. The code looped over the probed cells, with one product per cell.
  - Section 10 (FAQ) accepts one product per cell, so the specification is not fully consistent here.
- **Fix:**
  - By default (`IVF_SINGLE_MATMUL = True`) the positions of all probed vectors are gathered and scored with one matrix product, as C3 says.
  - `IVF_SINGLE_MATMUL = False` restores the per-cell loop. Both modes return identical results (checked on 500 query and `N_probe` combinations).
  - When `N_probe >= N_list` the contiguous matrix is scored directly, with nothing to gather.
- **Trade-off to discuss in the report:** gathering copies the probed vectors, so it is slower for large `N_probe`. Mean ms per query, loop vs single product, measured on random data on a laptop with several threads (indicative only; the real numbers come from the Colab CPU run):

  | N docs | N_list | N_probe=8 | N_probe=32 | N_probe=128 |
  |---|---|---|---|---|
  | 57k | 1024 | 0.26 vs 0.23 | 0.42 vs 1.12 | 1.40 vs 4.45 |
  | 171k | 1024 | 0.29 vs 0.78 | 0.71 vs 2.51 | 2.74 vs 12.34 |
  | 171k | 4096 | 0.78 vs 0.72 | 1.07 vs 1.68 | 1.78 vs 3.86 |

### 4.4 IVF cache keyed only by `N_list` — [Robustness]
- **Problem:** If the seed, the number of iterations, the sample factor, or the embeddings themselves changed, the old index on Drive was loaded anyway.
- **Fix:**
  - The cache name holds all training parameters.
  - The metadata stores a fingerprint of the embedding matrix (shape plus a checksum of sampled rows).
  - A mismatch rebuilds the index with a message.
  - Copies to Drive are atomic.

### 4.5 Sample factor and chunk size hardcoded — [Hardcoded]
- **Fix:** Both are read from the configuration cell, with an assertion that the sample factor is at least 64 (C3).

---

## 5. Implementation — C4 FAISS (`CSD5qnd0OxRv`, `VN-pwhZ9OxRw`)

### 5.1 FAISS indexes rebuilt in every session — [Spec] [Robustness]
- **Problem:** `IndexIVFFlat` and `IndexHNSWFlat` were built in RAM every time; HNSW on TREC-COVID takes minutes. Section 4.3 asks to store indexes on Drive, and lab NIR20 uses `faiss.write_index` / `faiss.read_index`.
- **Fix:**
  - `build_or_load_faiss_index()` saves each index with its build times, the matrix fingerprint and the FAISS version.
  - It reloads the index when all of them match.
  - The status column now shows `built` or `cached`.
  - `IndexFlatIP` stays in RAM: it is a copy of the embedding matrix and builds in about a second.

---

## 6. Implementation — C5 BM25 (`Yx3k8l1yX1pc`)

### 6.1 BM25 settings hardcoded — [Hardcoded]
- **Problem:** `method='lucene'`, `stopwords='en'` and the stemmer language were written in the function bodies.
- **Fix:** All are read from the configuration cell (`bm25_search_queries` now takes `cfg`).

---

## 7. Implementation — C6 `search()` (`6488e9358718`)

### 7.1 `search()` used whatever encoder was in the notebook globals — [Bug] [Spec]
- **Problem:**
  - `search()` took `tokenizer`, `model` and `device` from the notebook globals. On a GPU runtime those were the GPU encoder of Section 5, and with `use_fp16=config.USE_FP16_AUTOCAST` the queries were encoded in fp16.
  - So the result of `search()` depended on the runtime and on which cells had run, and could differ from the fp32 query embeddings used for the runs.
  - Any later cell that rebinds `model` would also change `search()`.
  - Section 4.3: the GPU is only for document encoding and training.
- **Fix:** `search()` keeps its own cached encoder on the CPU in `float32` (`use_fp16=False`).

---

## 8. Tests — C7

### 8.1 C1 test (`sec4_c1_test_code`) — [Spec] [Bug]
- **Problem:**
  - The test did not check that the maximum length and pooling in the configuration are those of the model's sentence-transformers configuration (Section 4.2).
  - It also asserted the 0.9999 threshold on the fp16-autocast embeddings. C1 requires 0.9999 in `float32`; fp16 can fall below it and stop the notebook on a GPU runtime although C1 is satisfied.
  - The number of texts per collection was hardcoded.
- **Fix:**
  - The test reads `max_seq_length` and the pooling mode from the sentence-transformers model and asserts both.
  - The fp16 comparison is printed for information only.
  - The embedding shapes are asserted.
  - The number of texts comes from `C1_TEXTS_PER_SPLIT`.
- **Note:** the sentence-transformers attribute names were not checked against the installed version. If one is missing, the test prints `None` and skips that check instead of failing.

### 8.2 C3 / C4 tests (`7frVIJA8OxRw`) — [Bug] [Spec]
- **Problem:**
  - IVF was tested only with `N_probe = N_list`, where IVF is exact search and the centroids do not matter. The real ANN path, `N_probe < N_list` (cell selection, offsets, gathering), had no test.
  - The k-means test checked only that the recorded objective did not decrease, and that value could not fail (4.1).
  - The FAISS test accepted a different document at a rank when its score was within `1e-5` of the exact score. `1e-5` is the C7 tolerance for equal scores; a tie should mean equal up to `float32` rounding. With `1e-5`, two genuinely different documents could be swapped.
- **Fix:**
  - `reference_ivf_search()` is an independent reference (full sorts, no shared code). The IVF search is compared with it for `N_probe` ∈ {1, 3, 8} on the toy set and {1, 4, 16} on SciFact.
  - `check_kmeans_objective()` checks that the objective does not decrease and that the centroids have unit norm.
  - On the toy set, the test also checks that:
    - k-means converges;
    - each centroid equals the normalised mean of its vectors;
    - the recomputed final objective is not below the last recorded value.
  - `assert_same_up_to_ties()` requires identical rows in identical order, except swaps between documents whose recomputed scores differ by at most `TIE_TOLERANCE = 1e-6`.
  - The new tests fail on four deliberately broken versions of the code: probing the worst cells, probing one cell too few, centroids not normalised, and stale centroids.

### 8.3 C6 test (`8a735e6ca71f`) — [Bug]
- **Problem:**
  - The test had the same fp16 query encoding as 7.1.
  - It did not check that `search(index='ivf')` uses the IVF parameters of the configuration cell.
- **Fix:**
  - The test encodes in `float32`.
  - It asserts that `search(index='ivf')` returns the same doc_ids and scores as `ivf_search` with `IVF_DEFAULT_N_LIST` and `IVF_DEFAULT_N_PROBE`.

---

## 9. Encoding and indexing runs

### 9.1 Document encoding (`sec5_encode_code`) — [Robustness] [Spec]
- **Problem:**
  - The encoder was always loaded, even when every collection was already on Drive. On the CPU runtime used for latency this cost time and RAM for nothing.
  - It was stored in the globals `tokenizer`, `model` and `device`, which `search()` then picked up (7.1).
  - The summary table printed `'cached'` instead of numbers.
  - It did not report batch size and max length, which Section 7.4 asks for together with precision.
- **Fix:**
  - The encoder is loaded only if some collection still needs encoding, as `enc_tokenizer`, `enc_model` and `enc_device`.
  - A warning is printed if that happens on a CPU.
  - The table reports device, precision, batch size, max length, time, timed chunks and throughput.

### 9.2 Query encoding and runs D/B (`vmJkrYrcX1pd`) — [Robustness] [Hardcoded]
- **Fix:**
  - The cell uses the `enc_*` encoder and releases it, with its GPU memory, once the queries are encoded.
  - The run D batch size comes from `EXACT_SEARCH_BATCH_SIZE`.

### 9.3 Runs I/F (`VN-pwhZ9OxRw`)
- **Fix:** FAISS IVF and HNSW indexes go through `build_or_load_faiss_index()` (see 5.1).

---

## 10. Evaluation and experiments

### 10.1 D vs B and sanity check (`LKhEFlVLX1pe`) — [Bug] [Spec]
- **Problem:**
  - `ir_measures` averages only over the queries found in the run. A judged query missing from a run would silently drop out of the average. Section 7.2 asks to average over all test queries and to check that every query has results.
  - `scipy.stats.ttest_rel` returns `NaN` when both systems have identical per-query values, for example IVF with all cells probed. The table then showed `p = NaN` and "not significant".
  - Section 7.6 asks that run D be within a few hundredths of the MTEB nDCG@10; this was not checked.
  - The BM25 targets were shown as text, with no pass/fail.
  - The significance column was hardcoded as `sig_0.05`.
- **Fix:**
  - An assertion checks that every judged query has a value.
  - `paired_ttest()` returns `t = 0, p = 1` for identical values.
  - A new sanity table compares BM25 with the Section 7.6 targets and run D with MTEB, each with an OK flag, and prints a warning if one fails.
  - The significance level comes from `SIGNIFICANCE_ALPHA`.

### 10.2 C3/C4 evaluation (`JjkTq80xOxRx`) — [Bug] [Robustness] [Hardcoded]
- **Problem:**
  - The latency benchmark set PyTorch and FAISS to 1 thread and never restored them, so every later cell ran single-threaded.
  - The CPU results CSV sat in the Drive root, not keyed by model, so results of another model could be reloaded.
  - 0.95 was hardcoded.
  - If no configuration reached it, displaying the empty operating-point table raised a `KeyError`.
- **Fix:**
  - Thread counts are restored in a `finally` block.
  - The CSV is in `results/<model>/`.
  - The target comes from `RELATIVE_RECALL_TARGET`, with a message when no configuration reaches it and a guard on the display.

### 10.3 Trade-off plot (`J_YNKphYOxRx`) — [Bug] [Hardcoded]
- **Problem:** Colours were a dict for `N_list` = 256, 1024 and 4096 only, so any other grid raised a `KeyError`. The 0.95 line was hardcoded.
- **Fix:** One colour per value of `IVF_N_LIST_GRID`, and the threshold line uses `RELATIVE_RECALL_TARGET`.

### 10.4 Summary, I vs D, qualitative analysis, demo (`a855709dd44b`) — [Bug] [Spec] [Hardcoded]
- **Problem:**
  - I vs D took `.iloc[0]` of the operating points and raised `IndexError` when a collection had none.
  - The text assumed the operating point was `N_list = 1024, N_probe = 128`, but the measured one can differ from the values `search()` uses.
  - The t-test had the `NaN` issue of 10.1.
  - The CSV path, the 0.95 target and the demo query were hardcoded.
- **Fix:**
  - A collection without an operating point is skipped with a message.
  - A line is printed when the measured operating point differs from the configuration values.
  - The cell uses `paired_ttest()`, `SIGNIFICANCE_ALPHA`, `results/<model>/`, `RELATIVE_RECALL_TARGET`, `DEMO_QUERY` and `DEMO_COLLECTION`.

---

## 11. Markdown cells

The text was updated to describe the code as it is now:

| Cell | Change |
|---|---|
| `sec1_install_md` | Says where the versions of the pre-installed libraries are printed. |
| `sec3_c1_md` | Atomic chunks, resume checks, encoder fingerprint. |
| `3OoHkvcPX1pb` (C2) | Run files keep 8 decimals. |
| `HpYw3g5nOxRu` (C3) | Sample factor, distinct re-initialisation, how the objective is measured, cache key, single matrix product and the `IVF_SINGLE_MATMUL` switch. |
| `YiZ8zYmVOxRv` (C4) | FAISS indexes saved to and read from Drive. |
| `XjrQTFWuX1pc` (C5) | BM25 settings come from the configuration cell. |
| `NZghrEYCX1pc` (C6) | Removed the claim that `1024/128` is the operating point; the query encoder is CPU `float32`. |
| `sec4_title` | Tests cover C1–C6, not C1–C5. |
| `sec5_title` | Lists the reported encoding figures; the encoder is loaded only when needed. |
| `2MsJSS73OxRw` | Indexes are cached on Drive. |
| `yrE1W8ZPX1pe` | Run D is compared with MTEB. |
| `2u7lIEbAOxRx` | Thread counts are restored; operating point defined by `RELATIVE_RECALL_TARGET`. |
| `40687bbf1b1e` | Removed the hardcoded `N_list=1024, N_probe=128`; the demo uses the configuration cell. |

---

## 12. How the changes were checked

- All code cells parse. The notebook passes `nbformat` validation, and only cell sources changed (outputs and metadata are identical).
- **End-to-end run of every code cell on synthetic data**, outside Colab. The run used small clustered collections, a stub in place of the transformer, and no GPU. Every cell ran, and the C2, C3, C4, C5 and C6 tests passed. The run also confirmed that:
  - encoding resumes after a truncated chunk;
  - a fingerprint mismatch is detected;
  - a second run loads every cache;
  - the IVF cache is rebuilt for a different matrix;
  - thread counts are restored after the benchmark.
- **k-means objective** on a FiQA-sized random matrix (57,638 × 384) with `N_list` = 1024 and 4096: it never decreases, and the centroids have unit norm.
- **Not run yet:** nothing has been run on Colab with the real collections and model. The import, Drive, data-loading and C1 test cells were not executed. The first Colab run is the real test.

## 13. Still to do

- Run the notebook on Colab:
  - Section 5 on a GPU runtime (the embeddings are reused, so this is quick);
  - then everything on a CPU runtime.
- Check the new Section 7.6 sanity table, in particular run D against MTEB.
- Decide whether to keep `IVF_SINGLE_MATMUL = True` (literal C3) or `False` (faster at large `N_probe`), and explain the choice in the report.
- Write Section 7, the report.
- Optionally delete the old files on Drive: run files directly in `runs/`, `ivf_nlist_*.npz`, and the CSVs in the Drive root.
