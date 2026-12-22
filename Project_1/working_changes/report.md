# Change Report

## Fix DAAT Return Tuple, Clean Stale Docs, Document E1 Flag & Memory Restart Protocol

- **Modified Cells**:
  - Cell 30 (`code`, Section 3 — C3): `daat_and()`, `daat_or()`
  - Cell 31 (`markdown`, Section 3 — C3): `search()` API description
  - Cell 46 (`markdown`, Section 5 — Indexing Runs): Section 7.3 peak memory restart protocol
  - Cell 48 (`markdown`, Section 6 — Evaluation and Experiments): section heading and comparison bullet 4
  - Cell 54 (`code`, Section 6 — E7): removed leftover Italian comment and 3 commented-out `run_significance_test` calls
- **Objective Summary**:
  - Restored `docs_scored` counting and 4-tuple returns `(h_scores, h_docids, h_size, docs_scored)` on every return path of `daat_and()` and `daat_or()` in Cell 30 to match the 4-tuple unpacking in `search()` (Cell 32), resolving the top-to-bottom runtime `ValueError` at Cell 45.
  - Replaced stale references in Cell 31 (`HAS_NUMBA`, `config.USE_NUMBA`, `PostingListIterator`, `TopQueue`) with an accurate description of the single-threaded `@njit` DAAT kernels, heap helpers, and `_brute_force_search()` C5 check.
  - Expanded the Section 7.3 note in Cell 46 with step-by-step instructions on when and how to restart the Colab runtime before measuring Primary and R4 peak resident memory (`ru_maxrss`).
  - Updated Cell 48 header and bullet 4 to include **E2** alongside **E1** and **E7**.
  - Removed the leftover Italian scratch comment and three dead commented-out `run_significance_test` lines in Cell 54.
- **Theory & Requirements Alignment**:
  - Requirements: `Project 1 Requirements.md` — Section 5.1 C3 (DAAT `AND`/`OR` & `search()` API), Section 5.2 E1 (`E1_INDEX_FORMAT` flag behavior), Section 5.2 E2 (`docs_scored` telemetry), Section 6 (clean top-to-bottom execution & English documentation), Section 7.3 (restarting the Colab runtime before indexing so earlier cells do not inflate `ru_maxrss`).
  - Lecture Notes: `01-Lecture Notes on Information Retrieval.pdf` — Ch. 4 (§4.2–§4.3, pp. 41–43; §4.9, p. 47), Ch. 5 (§5.2 Def. 5.5 & Alg. 5.4, pp. 54–56; §5.3, pp. 56–60), Ch. 9 (§9.6, pp. 109–111).
  - Labs: `Labs/40 - Index Compression.ipynb` (Cells 28–45), `Labs/50 - Query Processing.ipynb` (Cells 14–33).
- **Verification & Re-run Status**:
  - Verified locally: valid `.ipynb` JSON (`56` cells preserved); Cell 30 `daat_and()` and `daat_or()` return 4-tuples on all return paths matching `search()`; Cells 31, 46, 48, and 54 match the approved spec; zero stale matches for `HAS_NUMBA`, `USE_NUMBA`, `PostingListIterator`, `TopQueue`, or `Qua dice` in Cells 0–54 (Cell 55, the report section, was intentionally not modified and still references `PostingListIterator` and `TopQueue`).
  - Google Colab re-run required: **Yes** — run the notebook top-to-bottom on a fresh Colab runtime to verify Cell 45 (C5/E1/E2 tests) passes and Cell 53 (`Base Mean Docs`) remains non-zero and consistent. Rebuild Primary and R4 indexes in separate restarted runtimes if updating Section 7.3 `ru_maxrss` values.

### E1 Flag Behavior (`config.E1_INDEX_FORMAT`)

- **`"binary"` (default)**: Builds or loads only the Variable-Byte + d-gap compressed binary index (`postings_compressed.bin` and compressed `lexicon.pkl`).
- **`"text"`**: Keeps the compressed binary index available so E1 benchmarks still run cleanly, and **additionally** exports a human-readable text dump (`postings_readable.txt`, line format `term \t df \t cf \t docid:tf ...`) via `export_index_to_text()`.
  - When `config.DEBUG_FLAG = True`: exports the full development-subset index.
  - When `config.DEBUG_FLAG = False`: exports only the first `config.E1_TEXT_PREVIEW_TERMS` (`100`) terms to avoid writing a multi-gigabyte text file for the full collection.

### Colab Runtime-Restart Protocol for Uninflated `ru_maxrss`

- **When to restart**: Whenever building an index from scratch to record its Section 7.3 peak resident memory (`ru_maxrss`). Restart **before building the Primary Index** and restart **again before building the R4 (`NoStem+NoStop`) Index**, so earlier query datasets, exploratory cells, C5 tests, and the other index do not remain resident in RAM (in the previous single-session build, R4 reported `ru_maxrss = 3234.71 MB` vs. `1512.45 MB` for Primary).
- **How to measure the Primary Index (`ru_maxrss`)**:
  1. Ensure `/content/collection.tsv` is already on local disk (from Section 2). Delete any cached Primary index on Drive if you want a fresh rebuild.
  2. Click **`Runtime -> Restart session`** (do **not** disconnect/delete the runtime, so `/content/collection.tsv` stays on disk).
  3. Run **only** Section 1 (imports, Drive mount, `Config`) and the **definition** cells of Section 3 (skip Section 2 query loading, exploratory Cells 18 & 20, and Section 4 C5 tests).
  4. Run **5.0** (indexing helper) and **5.1** (Primary Index — Stem+Stop) to build the Primary Index and record its uninflated `ru_maxrss`.
- **How to measure the R4 (`NoStem+NoStop`) Index (`ru_maxrss`)**:
  1. Once the Primary Index is saved on Drive, click **`Runtime -> Restart session`** again.
  2. Run **only** Section 1 (imports, Drive mount, `Config`) and the **definition** cells of Section 3 (skip Section 2 query loading, exploratory Cells 18 & 20, and Section 4 C5 tests).
  3. Run **5.0** (indexing helper) and **5.2** (R4 Index — NoStem+NoStop) directly — skip **5.1** so the Primary Index is never loaded into RAM. **No `Config` edits are required.** Record the printed `ru_maxrss`.
- **After building R4 (no third restart required)**: Because R4's `ru_maxrss` is already saved in `stats.pkl`, you do **not** need to restart again. From the same session, run **5.1** to load the cached Primary Index, **5.3** to build/load E1 compression & E2 skipping/MaxScore artifacts, and **5.4** to display the Section 7.3 summary table, then run Section 2 query loading and Section 6 evaluation. (Optionally, you can do a fresh top-to-bottom **`Run all`** once both indexes are persisted on Drive to verify clean end-to-end execution.)
- Once all indexes are persisted on Drive, normal notebook runs skip rebuilding and can execute straight through from top to bottom (**5.0 → 5.1 → 5.2 → 5.3 → 5.4**).

---

## [2026-12-21] Split Section 5 Indexing Runs & Standardize Notebook Headings

- **Modified Files / Cells**:
  - `Project_1_Building_a_Search_Engine_from_Scratch.ipynb` (Section 1 Cell 9, Section 2 Cell 12, Section 3 Cell 37, Section 5 Cells 47–56, Section 6 Cells 58–69; total `71` cells)
  - `working_changes/report.md`
- **Objective Summary**:
  - Split Section 5 (`# 5. Indexing Runs`) into separate code cells for the indexing helper, Primary Index (`5.1`), standalone R4 `NoStem+NoStop` Index (`5.2`, with a guarded reuse check so it runs cleanly after a restart without editing `Config`), E1/E2 artifacts (`5.3`), and Section 7.3 summary table (`5.4`), and updated Cell 47's restart protocol accordingly.
  - Added `##` markdown subheading cells across Section 2 (`## Collection Download and Extraction`), Section 5 (`## 5.1`–`## 5.4`), and Section 6 (all 6 evaluation/extension cells, replacing `# === ... ===` banner comments).
  - Removed bold formatting from `## Configuration Cell` (Section 1) and removed the stray leading space before `### E2.1` (Section 3).
- **Theory & Requirements Alignment**:
  - Requirements: `Project 1 Requirements.md` — Section 6 (clean 7-section notebook structure and readability) and Section 7.3 (measuring uninflated `ru_maxrss` via clean Colab runtime restarts).
- **Verification & Re-run Status**:
  - Verified locally via PowerShell `ConvertFrom-Json` (`71` cells, `71` unique cell IDs, UTF-8 without BOM, LF line endings, `0` markdown headings with leading spaces).
  - Google Colab re-run required: **Yes** — Section 5 saved outputs were cleared across the split cells, and Primary/R4 must be run in separate restarted sessions if recording fresh uninflated `ru_maxrss` values.
- **Suggested Git Commit Message**: `refactor(notebook): split Section 5 indexing runs and standardize section headings`

## [2026-12-21] SPEC_001 — E2 Edge-Case Tests & `df_index_summary` Display Fix

- **Spec**: [`specs/SPEC_001_e2_edge_tests_and_summary_display.md`](../specs/SPEC_001_e2_edge_tests_and_summary_display.md)
- **Modified Files / Cells**: `Project_1_Building_a_Search_Engine_from_Scratch.ipynb` — Cell 46 (`test_e2_skipping_and_maxscore`) and Cell 57 (`display(df_index_summary)`)
- **Objective Summary**: Added two E2 edge-case regression checks in Cell 46 (`E2_MIN_SKIP_LEN` boundary `df=63` vs `df=64`, and 3-term `daat_and_skip` leapfrogging where all three lists have `df >= 64`) and wrapped `display(df_index_summary)` in `pd.option_context("display.max_columns", None, "display.width", 200)` in Cell 57 so all 21 columns (including `PeakRSS (MB)`) render without `...` truncation.
- **Theory & Requirements Alignment**:
  - Requirements: `Project 1 Requirements.md` — Section 5.1 C5 (regression testing), Section 5.2 E2 (skip pointers & `nextGEQ`), Section 7.3 (reporting peak memory and component sizes clearly)
  - Lecture Notes: `01-Lecture Notes on Information Retrieval.pdf` — Ch. 5 §5.1 Def. 5.2 & Thm. 5.1 ($s = \lfloor\sqrt{n}\rfloor$, `nextGEQ` leapfrogging)
  - Labs: `Labs/50 - Query Processing.ipynb` (DAAT conjunctive intersection with skip pointers)
- **Verification & Re-run Status**: Verified locally via PowerShell `ConvertFrom-Json` (`72` cells, `72` unique IDs, UTF-8 without BOM, LF line endings) and inspected updated lines of Cells 46 and 57. Re-run **only Cell 46 and Cell 57** in Google Colab to refresh their saved outputs (no indexing, R1–R4, E1, E2, or E7 evaluation cells are affected).
- **Suggested Git Commit Message**: `test(e2): add skip boundary and 3-term leapfrog tests and un-truncate summary table`

## [2026-12-21] SPEC_002 — Clean Section Markdown Summaries & Consistent Subsection Numbering

- **Spec**: [`specs/SPEC_002_clean_section_markdown_summaries.md`](../specs/SPEC_002_clean_section_markdown_summaries.md)
- **Modified Files / Cells**: `Project_1_Building_a_Search_Engine_from_Scratch.ipynb` — 38 existing markdown cells in Sections 1–6 plus 1 new split markdown cell (`md31C1Pipe00`, `## 3.1 C1 — Document Processing Pipeline`); total cells `72` → `73`. Zero code cells, outputs, or `# 7. Report` modified.
- **Objective Summary**: Deleted all verbatim `Project 1 Requirements.md` blockquotes (`**(Section ...)**` + `> "..."`) across Sections 1–6, replaced them with compact structured bullet summaries citing requirement tags (`C1`–`C5`, `E1`, `E2`, `E7`, `Sec. 6`, `Sec. 7.x`) and relevant lecture-note / `Labs/` references, and added consistent numeric prefixes to all `##` headings (`1.1–1.5`, `2.1–2.2`, `3.1–3.6`, `5.0–5.4`, `6.1–6.6`). Kept `###` subheadings unnumbered (except `E2.1–E2.3`) and kept a compact restart note in `# 5. Indexing Runs`.
- **Theory & Requirements Alignment**:
  - Requirements: `Project 1 Requirements.md` — Sec. 3, Sec. 4, Sec. 5.1 (C1–C5), Sec. 5.2 (E1, E2, E7), Sec. 6, Sec. 7.1–7.5
  - Lecture Notes: `01-Lecture Notes on Information Retrieval.pdf` — Ch. 2, Ch. 3 (§3.3), Ch. 4 (§4.2–§4.3, §4.9), Ch. 5 (§5.1–§5.3), Ch. 6 & Ch. 8, Ch. 9 (§9.6)
  - Labs: `Labs/01`, `Labs/20`, `Labs/30`, `Labs/40`, `Labs/50`, `Labs/80` (PyTerrier labs 60/70 not used)
- **Verification & Re-run Status**: Verified locally via PowerShell `ConvertFrom-Json` (`73` cells, `73` unique IDs, UTF-8 without BOM, LF line endings) and SHA-256 verification confirming all 33 code cells (source + outputs) and `# 7. Report` are byte-for-byte unchanged. Zero Google Colab re-run required (markdown-only edit).
- **Suggested Git Commit Message**: `docs(notebook): replace requirement quotes with structured summaries and number subsections`

## [2026-12-21] SPEC_003 — Plain ASCII, Student-Style Markdown Cells (Sections 1–6)

- **Spec**: [`specs/SPEC_003_plain_student_style_markdown.md`](../specs/SPEC_003_plain_student_style_markdown.md)
- **Modified Files / Cells**: `Project_1_Building_a_Search_Engine_from_Scratch.ipynb` — all 39 markdown cells in Sections 1–6 (`0..70`). Zero code cells, saved outputs, or `# 7. Report` (Cell 72) modified.
- **Objective Summary**: Removed all 51 non-ASCII typographic characters (`—`, `–`, `§`, `→`, `↔`, `×`) from Sections 1–6 markdown cells, replaced the repetitive `- **Requirements**: ... | **Theory / Lab**: ...` badge template with plain student-style bullets, and omitted redundant requirement tags whenever the tag (`C1`–`C5`, `E1`, `E2`, `E7`, `Sec. 7.3`, `Sec. 7.4`) is already present in the heading.
- **Theory & Requirements Alignment**:
  - Requirements: `Project 1 Requirements.md` — Sec. 6 (clean English documentation and 7-section structure)
  - Style: `AGENTS.md` — Sec. 4 (simple, student-style, explainable notebook)
- **Verification & Re-run Status**: Verified locally via PowerShell `ConvertFrom-Json` (`73` cells, `73` unique IDs, UTF-8 without BOM, LF line endings), `0` non-ASCII chars, `0` badge templates, `0` redundant `Covers` labels across Sections 1–6, and SHA-256 verification confirming all 33 code cells (source + outputs) and `# 7. Report` are byte-for-byte unchanged. Zero Google Colab re-run required.
- **Suggested Git Commit Message**: `docs(notebook): simplify section markdown to plain ASCII student style`

## [2026-12-21] SPEC_004 — Fix `flush_spimi_block()` Typo, Replace `how_to_run.md` Reference, and Add `k=100` to E2 Query-Length Table

- **Spec**: [`specs/SPEC_004_fix_md_typos_and_e2_qlen_k100.md`](../specs/SPEC_004_fix_md_typos_and_e2_qlen_k100.md)
- **Modified Files / Cells**: `Project_1_Building_a_Search_Engine_from_Scratch.ipynb` — Cell 23 (`markdown`, `a_ZUDydZdwvC`), Cell 48 (`markdown`, `US9voZL6dwvJ`), Cell 68 (`markdown`, `md65EvalE200`), and Cell 69 (`code`, `q1rCbxUjHCFT`, `df_e2_qlen` loop and display)
- **Objective Summary**: Replaced phantom function name `flush_spimi_block()` in Cell 23 with the actual Cell 24 definitions (`LexiconEntry`, `write_block_to_disk()`, `BlockIterator`); removed the external `how_to_run.md` reference in Cell 48 and replaced it with a brief self-contained **How to run** explanation covering both cached `Runtime -> Run all` and clean `ru_maxrss` first-build runs; updated Cell 68 markdown to `($k = 10, 100, 1000$)`; and updated Cell 69 to iterate `for k_val in config.E2_K_VALUES:` (instead of `(10, 1000)`), update the print header, and wrap `display(df_e2_qlen)` in `pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 200)` so all 36 rows render without truncation.
- **Theory & Requirements Alignment**:
  - Requirements: `Project 1 Requirements.md` — Sec. 5.1 C2 (accurate SPIMI component documentation), Sec. 5.2 E2 (`k ∈ {10, 100, 1000}` and query-length breakdown), Sec. 6 (single `Config` source of truth, self-contained runnable notebook), Sec. 7.3 (clean `ru_maxrss` restart protocol), Sec. 8 (single submitted notebook, no external `how_to_run.md`)
  - Lecture Notes: `01-Lecture Notes on Information Retrieval.pdf` — Ch. 3 §3.3 (SPIMI block flushing & merging), Ch. 5 §5.1 & §5.3 (skip pointers, `nextGEQ`, MaxScore pruning vs. top-`k` and query length)
  - Labs: `Labs/30 - Indexing.ipynb`, `Labs/50 - Query Processing.ipynb`
- **Verification & Re-run Status**: Verified locally via PowerShell `ConvertFrom-Json` (`73` cells, `73` unique IDs, `0` occurrences of `flush_spimi_block` and `how_to_run.md` across all notebook source cells, `config.E2_K_VALUES = (10, 100, 1000)` confirmed in Cell 10, and exact edited lines inspected in Cells 23, 48, 68, and 69). Google Colab Python AST execution was not available locally (`python.exe` blocked in sandbox). **Google Colab re-run required**: re-run Cell 69 (or a full clean `Runtime -> Restart session` + `Runtime -> Run all`) to refresh the saved `df_e2_qlen` output with `k = 10, 100, 1000` (adds zero extra query-timing work because `e2_records_by_key` already stores `k = 100`).
- **Suggested Git Commit Message**: `fix(docs,e2): fix Cell 23 function name, inline run instructions, and add k=100 to E2 query-length table`

## [2026-12-21] SPEC_005 — Simplify Section 5 Restart Guide (Restart and Run All)

- **Spec**: [`specs/SPEC_005_clarify_sec5_restart_instructions.md`](../specs/SPEC_005_clarify_sec5_restart_instructions.md)
- **Modified Files / Cells**: `Project_1_Building_a_Search_Engine_from_Scratch.ipynb` — Cell 48 (`markdown`, `US9voZL6dwvJ`, `# 5. Indexing Runs`)
- **Objective Summary**: Noted in Cell 48 that `collection.tsv` must already be on `/content` via Sec. 2.1 before rebuilding from scratch, and simplified step 3 to instruct restarting the session and clicking `Runtime -> Run all` after completing both clean `ru_maxrss` indexing runs (Primary in 5.1 and R4 in 5.2), ensuring Sec. 2.2 query sets and all Sec. 3–6 cells execute cleanly in order while preserving the clean `ru_maxrss` saved in `stats.pkl`.
- **Theory & Requirements Alignment**:
  - Requirements: `Project 1 Requirements.md` — Sec. 4.2 (`ir_datasets` loading in Sec. 2.2), Sec. 6 (reproducible Colab execution), Sec. 7.3 (clean `ru_maxrss` via runtime restart)
  - Lecture Notes: N/A (documentation-only execution guide update)
  - Labs: N/A (documentation-only execution guide update)
- **Verification & Re-run Status**: Verified locally via PowerShell `ConvertFrom-Json` (`73` cells, `73` unique IDs, Cell 48 matches verbatim). No Google Colab re-run required for this markdown-only edit (Cell 69 from `SPEC_004` still awaits Colab execution).
- **Suggested Git Commit Message**: `docs(sec5): simplify post-indexing restart instructions to Restart and Run all`

## [2026-12-22] SPEC_006 — Print Full Index Construction Summary on Cached Drive Load

- **Spec**: [`specs/SPEC_006_print_index_summary_on_cached_load.md`](../specs/SPEC_006_print_index_summary_on_cached_load.md)
- **Modified Files / Cells**: `Project_1_Building_a_Search_Engine_from_Scratch.ipynb` — Cell 28 (`print_index_summary()`, `spimi_build_index()`), Cell 50 (`build_or_load_index()`), and Cell 56 (E2 cached-load branch)
- **Objective Summary**: Extracted `print_index_summary(stats, show_expected_delta=False)` in Cell 28 (gracefully rendering missing/`None` legacy fields as `"N/A"`), called it from both `spimi_build_index()` and the cached Drive-load branch of `build_or_load_index()` (Cell 50), and called the existing `_print_e2_build_summary()` in Cell 56's E2 cached-load branch when `build_time_seconds` is present in `e2_meta.pkl`. This lets a single cached `Runtime -> Restart session` + `Runtime -> Run all` print the full Section 7.3 indexing stats (phase times, `Peak RSS`, `ru_maxrss`, component sizes, and E2 build summary) without rebuilding. *(E1 does not persist build time to disk and was left unchanged to avoid rebuilding it.)*
- **Theory & Requirements Alignment**:
  - Requirements: `Project 1 Requirements.md` — Sec. 6 (skip long builds when cached on Drive; reproducible top-to-bottom outputs), Sec. 7.3 (indexing time split, `ru_maxrss`, and component sizes in bytes)
  - Lecture Notes: `01-Lecture Notes on Information Retrieval.pdf` — Ch. 3 §3.3 (SPIMI phases), Ch. 9 §9.6 (efficiency reporting)
  - Labs: `Labs/30 - Indexing.ipynb`
- **Verification & Re-run Status**: Verified locally via PowerShell `ConvertFrom-Json` (`73` cells, `73` unique IDs, `print_index_summary` defined in Cell 28 and called in Cells 28 and 50, `_print_e2_build_summary` called in Cell 56's E2 cached-load branch). **Google Colab re-run required**: no re-indexing needed — run one clean `Runtime -> Restart session` + `Runtime -> Run all` against the existing Drive indexes so Cells 52, 54, and 56 display the full cached summaries.
- **Suggested Git Commit Message**: `feat(indexing): print full stats summary when loading cached indexes from Drive`
