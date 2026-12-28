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

*Note: Only code cells `[05]`, `[07]`, and `[09]` were edited; no markdown cells and no `project_2_dense_retrieval.py` edits.*
