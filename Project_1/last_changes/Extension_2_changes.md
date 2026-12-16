# 1. Summary of Latest Changes

| Area                                 |What Changed                                                                                                                                                                                                                                                                                                                            |
| :----------------------------------  |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`Config` & Paths**                 |Added `E2_MIN_SKIP_LEN=64`, `E2_SKIPS_FILENAME="skips.bin"`, `E2_META_FILENAME="e2_meta.pkl"`, `E2_K_VALUES=(10, 100, 1000)`, `E2_SCORE_EPS=1e-12`, and `LOCAL_E2_SKIPS_PATH`.                                                                                                                                                          |
| **`LexiconEntry`**                   |Added 4 backwards-compatible default fields: `max_score=0.0`, `skip_offset=0`, `skip_count=0`, `skip_step=0`.                                                                                                                                                                                                                           |
| **Core DAAT `docs_scored`**          |Updated `daat_and()` and `daat_or()` to return `docs_scored` as a 4th tuple element for apples-to-apples comparisons.                                                                                                                                                                                                                   |
| **`search()` Wiring**                |Added optional kwargs (`use_skipping=False`, `pruning=None`, `skips_path=None`, `metrics_out=None`, `e2_meta=None`), validation guards (`ValueError` on TF–IDF, `(k1, b)` mismatch, or `compressed=True` + E2), on-demand `skips.bin` reading, and E2 dispatch.                                                                         |
| **Singular E2 Implementation Area**  |Dedicated section between E1 and E7 with Jupyter Markdown box and helper/kernel functions: `_compute_term_max_bm25`, `_build_term_skips`, `_print_e2_build_summary`, `build_e2_index`, `read_skip_list`, `@njit _next_geq`, `@njit daat_and_skip`, `_min_essential_docid`, `_advance_non_essential_boundary`, `@njit daat_or_maxscore`. |
| **Dedicated E2 Testing Area**        |Added `test_e2_skipping_and_maxscore()` inside Section 4 (`run_c5_regression_tests()`).                                                                                                                                                                                                                                                 |
| **Section 5 (Indexing Runs)**        |Builds or syncs `e2/` (`skips.bin`, `lexicon.pkl`, `e2_meta.pkl`) between Google Drive and `/content` local SSD, mirroring E1.                                                                                                                                                                                                          |
| **Section 6 (Evaluation & Plots)**   |Added `benchmark_e2_queries()`, 50-query `1e-6` equivalence check, symmetric `k in {10, 100, 1000}` sweep for `OR` and `AND` on `dev (small)`, query-length breakdown (`1..5, 6+`), and `e2_k_sweep.png` plot.                                                                                                                          |

> **E1 Isolation**: `vb_encode`, `vb_decode`, `compress_index`, `export_index_to_text`, `test_e1_compression`, and the E1 evaluation block were **not modified**.

---

# 2. Design Choices 

1. **MaxScore Now, WAND-Ready Interface (`pruning="maxscore"`)**
   - _Choice_: Implemented **MaxScore** (Lecture Notes Ch. 5 §5.3 Def. 5.8, Alg. 5.5) for disjunctive BM25 pruning, while keeping `pruning: str | None` in `search()` so **WAND** (Alg. 5.6) can be plugged in later without changing the index format (`skips.bin` + `max_score` in `LexiconEntry`).
   - _Why_: MaxScore partitions query terms once per threshold update using prefix sums of $\text{UB}_t$ and avoids sorting all cursors by `docid` at every step. This maps cleanly onto flat NumPy arrays inside `@njit` and is straightforward to explain at the oral exam.

2. **Post-Processing Pass (`build_e2_index`) Over Uncompressed `postings.bin` (Mirroring E1)**
   - _Choice_: Built E2 as a post-processing step over the existing uncompressed `postings.bin`, writing `e2/skips.bin`, `e2/lexicon.pkl`, and `e2/e2_meta.pkl` while reusing `postings.bin`, `doc_table.pkl`, and `stats.pkl`.
   - _Why_: Avoids rebuilding the 8.8M-passage SPIMI index on Colab, preserves Google Drive's 15 GB quota, keeps Core `R1`/`R3` artifacts untouched, and ensures an apples-to-apples latency comparison against Core BM25 over the exact same `postings.bin`. Keeping E1 (`compressed=True`) separate avoids complex block-aligned VByte + byte-offset skip pointers (trying `compressed=True` with E2 raises `ValueError`).

3. **Optimal $\lfloor\sqrt{\text{df}}\rfloor$ Skip Distance (`E2_MIN_SKIP_LEN = 64`)**
   - _Choice_: Sample every $s = \lfloor\sqrt{\text{df}}\rfloor$-th `docid` into `skips.bin` for posting lists with $\text{df} \ge 64$, and omit skips (`skip_step = 0`) for shorter lists.
   - _Why_: By Lecture Notes Ch. 5 Theorem 5.1, $s = \sqrt{n}$ minimizes worst-case comparisons per `nextGEQ` probe ($n/s + s - 1 \implies O(\sqrt{n})$). Storing only sampled `uint32` docids (4 bytes each, implicit posting offset $i \cdot s$) keeps `skips.bin` tiny, and skipping lists with $\text{df} < 64$ avoids extra I/O where linear scanning is already faster.

4. **Exact Per-Term Upper Bounds ($\text{UB}_t$) & Safety Guards (`ValueError` + $\varepsilon = 10^{-12}$)**
   - _Choice_: Precompute exact $\text{UB}_t = \max_{d \in L_t} \text{BM25}_t(d; k_1, b)$ in a single scan over `postings.bin` and persist `(ub_k1, ub_b)` in `e2_meta.pkl`. Reject TF–IDF or mismatched `(k1, b)` with `ValueError`. Use `E2_SCORE_EPS = 1e-12` in MaxScore threshold checks.
   - _Why_: Exact $\text{UB}_t$ yields the tightest safe pruning bounds for $(k_1=0.9, b=0.4)$ (Theorem 5.2). Because IEEE-754 addition is not strictly associative (MaxScore sums essential terms before non-essential terms, unlike `daat_or`), $\varepsilon = 10^{-12}$ prevents floating-point rounding from ever falsely pruning a borderline top-$k$ document or tie. Traversing candidates in strictly increasing `docid` order preserves exact `(-score, docid)` tie-breaking.

5. **Symmetric `k in {10, 100, 1000}` Sweep for Both `OR` and `AND` on `dev (small)`**
   - _Choice_: Benchmark both `OR` (Unpruned vs MaxScore) and `AND` (Unpruned vs Skip-Pointer `nextGEQ`) across all $k \in \{10, 100, 1000\}$, plus query-length buckets (`1..5, 6+`).
   - _Why_: Satisfies all Section 5.2 E2 requirements symmetrically. Note for analysis: single-term queries (`query_len == 1`) cannot prune under MaxScore (`m = 1` has no non-essential set), while multi-term queries at smaller $k$ (e.g., $k=10$) achieve higher threshold $\theta$ faster and skip more non-essential postings.
