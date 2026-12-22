# Review Report — Project 1: Building a Search Engine from Scratch

*(Updated from the latest 72-cell full-run notebook outputs.)*

## 1. Critical Blockers

### Previously Reported Blockers — Resolved
- **Stale outputs & `daat_and` / `daat_or` return-tuple crash**: **Resolved.** All code cells executed on the current code revision; Cell 46 (`C5` regression suite) passes 7/7, and Cell 68 reports non-zero `Base Mean Docs = 394,170.67`.
- **Inflated `ru_maxrss` for R4 Index (Section 7.3)**: **Resolved.** Using the clean-restart Section 5 split, Primary records `ru_maxrss = 1484.35 MB` (was `1512.45 MB`) and R4 (`NoStem+NoStop`) drops from `3234.71 MB` to **`1230.49 MB`**.

### Remaining Pre-Submission Issues
1. **Section 7 (`# 7. Report`, Cell 71) Is Stale / Incomplete Relative to the New Run**
   - **Where**: Cell 71 (`# 7. Report (Section 8 Documentation)`).
   - **Evidence**: Cell 71 contains `0` mentions of the new saved metrics (`1484.35`, `1230.49`, `0.5059`, `0.5080`, `0.1912`, `394170`, `12.25`) and still contains 2 stale references each to removed classes `PostingListIterator` and `TopQueue`.
   - **Severity**: **High (Submission Blocker).** Section 8 requires the embedded report to match the actual implementation and saved outputs.

2. **Non-Sequential `execution_count` in Saved Notebook (Section 6 Hygiene)**
   - **Where**: Cells 2–70.
   - **Evidence**: Section 1 (Cells 2–10) has `exec = 1..5`, Section 2 (Cells 13, 15) has `exec = 28, 29`, Sections 3–4 (Cells 17–46) have `exec = 6..20`, and Sections 5–6 (Cells 49–70) have `exec = 30..40` (gap `21..27`).
   - **Severity**: **Minor / Hygiene.** Because both full indexes are already persisted on Drive, run one clean top-to-bottom `Runtime -> Restart session` + `Runtime -> Run all` before final submission so execution counts run strictly `1..N` (loading cached indexes preserves the clean `ru_maxrss` saved inside `stats.pkl`).

---

## 2. Quantitative Anomalies & Strange Results

| Observation / Numbers | Why Suspicious | Root Cause (Code / Theory) | Suggested Investigation or Fix |
| :--- | :--- | :--- | :--- |
| **E7 `Tuned (0.6, 0.6)` is 55% slower than `Baseline (0.9, 0.4)` on DL 2019 (`51.60 ms` vs `33.21 ms`), 32% slower on DL 2020 (`48.19 ms` vs `36.46 ms`), and 10% slower on Dev Small (`48.75 ms` vs `44.26 ms`)** (Cell 70) | Changing `(k1, b)` in exhaustive `daat_or` executes the exact same loop and arithmetic on the exact same documents; moreover, this delta flipped *opposite* in sign compared to the previous run (where Tuned was 32–37% *faster* on DL19/DL20). | Colab VM CPU throttling / timing separation: `Baseline` latencies are copied from R1 (Cell 62, `exec = 36`), whereas `Tuned` ran at the end of the session (Cell 70, `exec = 40`) after 25 grid-search passes and all E1/E2 sweeps. | Do not interpret latency deltas across runs separated by long intervals; explain honestly as VM throttling / timing noise in the report, or time Baseline and Tuned back-to-back. |
| **`AND Skip (nextGEQ)` improved to `1.02×–1.05×` overall (`4.05 → 3.97 ms` at `k=10`, `4.12 → 3.93 ms` at `k=100`, `4.45 → 4.32 ms` at `k=1000`), but still regresses on short queries (`len=1`: `0.93×` at `k=10`; `len=2`: `0.91×` at `k=10`, `0.97×` at `k=1000`)** (Cell 68) | Skip pointers + `nextGEQ` are designed to accelerate conjunctive queries (Ch. 5 §5.1, Thm. 5.1), yet `Docs Red. = 0.0%` and 1–2 term queries run slower than unskipped `AND`. | Three causes in Cells 33 (`search`) & 40 (`daat_and_skip`): (1) `need_e2=True` opens `skips.bin`, performs extra seeks/reads, and packs skip arrays **even for 1-term queries** (`len=1` has no intersection to accelerate); (2) `search()` reads full uncompressed posting lists into contiguous RAM before intersecting, so Numba's linear scan runs at hardware-prefetcher speed; (3) total `AND` time is only `2–8 ms`, so I/O + packing overhead offsets savings on short queries. On 4–6+ term queries, skips consistently help (`1.04×–1.06×`). | Guard E2 skip loading/packing so `m == 1` bypasses `skips.bin` entirely and `mode == "and"` skips packing `max_scores` / `orig_order`. Explain why `Docs Red. = 0.0%` is expected for `AND` (exact intersection hits only). |
| **`OR MaxScore` on `Query Len = 1` shows `1.07×` at `k=10` (`1.35 → 1.26 ms`) and `0.93×` at `k=1000` (`2.49 → 2.69 ms`) with `0.0%` docs reduction (`4883.9` docs)** (Cell 68) | For a 1-term query, `max_scores[0] >= theta` always, so **zero** documents can be pruned (`Base Mean Docs = E2 Mean Docs = 4883.9`). A `1.07×` speedup or `0.93×` slowdown is not algorithmic. | Colab VM measurement noise / OS page-cache variance on sub-3 ms queries (Ch. 9 §9.6, pp. 110–111). Note that `OR Unpruned` itself shifted from `1.35 ms` (`k=10`) to `2.49 ms` (`k=1000`) on the exact same `4883.9` docs. | Report this honestly as VM/cache noise, and bypass `daat_or_maxscore` / `skips.bin` when `m == 1`. |
| **`R2 (TF-IDF OR)` is 27–79% slower than `R1 (BM25 OR)`: `43.64 vs 33.21 ms` (DL19), `65.12 vs 36.46 ms` (DL20), `56.20 vs 44.26 ms` (Dev Small)** (Cell 62) | Counter-intuitive at first glance because BM25's formula looks more complex than TF-IDF. | Real CPU-level cause in Cell 31: `compute_tfidf` evaluates transcendental `math.log10(tf)` on **every posting**, whereas `compute_bm25` uses only add/mul/div (`idf` is precomputed once per query term). | Valid, genuine finding — explain it explicitly in Section 7. |
| **E7 grid optimum `(k1=0.6, b=0.6)` hits the lower `k1` boundary (`0.6`), ties `(0.6, 0.4)` at 4 decimals (`0.5183`), drops slightly on DL 2020 (`0.5080 → 0.5055`, `p = 0.7857`), and significantly improves Dev Small (`0.1912 → 0.1978`, `t = +4.9039`, `p = 9.61e-7`)** (Cell 70) | `nDCG@10` climbs monotonically as `k1` decreases from `2.0 → 0.6`, suggesting the true optimum may lie at `k1 < 0.6`. Two cells tie at `0.5183`, and the training gain on 43 DL19 queries is not significant (`p = 0.1336`). | Grid starts at the required minimum `k1 = 0.6` (Section 5.2 E7). Short MS MARCO passages favor stronger TF saturation (lower `k1`). Small query counts (43/54) on DL19/DL20 have low statistical power, whereas 6,980 `dev (small)` queries confirm a statistically significant gain. | Discuss the lower-boundary effect, the `(0.6, 0.4)` vs `(0.6, 0.6)` tie, and low DL19/DL20 power explicitly in Section 7. |
| **E1 Compressed VByte OR (`45.53 ms` mean, `38.82 ms` median, `105.99 ms` p95) is slightly *faster* than Uncompressed (`46.29 ms` mean, `38.95 ms` median, `105.54 ms` p95) with `70.2%` space savings (`520.43 MB` vs `1747.80 MB`)** (Cell 66) | Flipped from `+3.0%` *slower* in the previous run to `-1.6%` *faster* in this run. | Classic Ch. 4 §4.9 space–time trade-off on warm OS page cache / local SSD: 3.36× fewer bytes read roughly cancels out Numba `vb_decode` CPU cost, leaving the two variants within normal ~2% VM run-to-run noise (`p = 1.0000` effectiveness equivalence). | Highlight that Variable-Byte + d-gaps cuts postings by 70.2% with essentially **no latency penalty** in this setup. |
| **R4 (`NoStem+NoStop`) has both faster Phase 1 (`1127.32 s` vs `1212.49 s`) AND lower `ru_maxrss` (`1230.49 MB` vs `1484.35 MB`, `-254 MB`) despite `+67.7%` more tokens (`512.1M` vs `305.4M`)** (Cell 57) | Indexing 207M more tokens took 85 seconds *less* and **254 MB less RAM** in Phase 1 (though Merge was slower: `53.76 s` vs `41.55 s`). | In Cell 17, `STEMMER = cache(PorterStemmer().stem)` uses an **unbounded** `functools.cache`. During Standard indexing, it retains every distinct raw token → stem mapping in Python heap memory (~1.49M+ string entries), adding both ~250 MB of RAM and pure-Python stemming CPU overhead. R4 skips both stemming and stopword filtering. | Genuine, insightful finding — mention it explicitly in Section 7 (and note `lru_cache(maxsize=...)` as a simple future improvement if ever needed). |

---

## 3. Design & Theory Critiques

1. **C1 — ASCII-only Regex (`[^a-z0-9]+`), Mojibake Table & Unbounded Stemmer Cache (Cell 17)**:
   - Dropping non-ASCII characters after NFD diacritic stripping discards non-Latin scripts (Greek, Cyrillic, CJK, Arabic), unlike C1's suggested default `not c.isalnum()`. Acceptable under Section 5.1 C1 **only if justified** in Section 7.
   - `clean_mojibake` is not required by Section 4.1 (*"you are not required to repair mis-encoded text"*); keep the justification concise (keys length ≥ 2, runs before `.lower()` and NFD, applied symmetrically to passages and queries).
   - `STEMMER = cache(PorterStemmer().stem)` is unbounded, which directly explains Standard's higher `ru_maxrss` (`1484.35 MB`) compared to R4 (`1230.49 MB`).
2. **C2 — Document-Count Buffer vs. True Memory-Byte Bound (Cell 27)**:
   - Ch. 3 (§3.3) flushes SPIMI blocks at a memory byte budget; here `spimi_build_index` flushes every `BUFFER_SIZE_DOCS = 500,000` documents. On uniform MS MARCO passages this stays bounded (~1.2–1.5 GB), but on long-document collections memory grows linearly with average document length.
   - Storing 1.29M `LexiconEntry` dataclass instances via `pickle` takes `95.13 MB` (`90.72 MB` MiB) on disk and substantially more in Python heap RAM compared to parallel NumPy arrays. (Allowed by C2, but a likely oral-exam point.)
3. **C3 — `score <= 0.0` Guard & `log10` Base (Cells 31 & 33)**:
   - `top_queue_insert` ignores candidates with `score <= 0.0`. For BM25, `idf > 0` always; for TF-IDF, a single-term query with `df == N` yields `idf = 0.0` and drops matching docs (consistent with `_brute_force_search` in Cell 46).
   - `math.log10` is used consistently everywhere. For BM25, log base is a positive scalar that does not affect rankings; for TF-IDF, `1 + log10(tf)` scales `tf > 1` differently than `1 + ln(tf)`.
4. **E1 — `E1_INDEX_FORMAT` Flag Semantics (Cell 55)**:
   - Section 5.2 E1 describes a flag writing the index either in human-readable text or compressed binary format. Currently Cell 55 *always* builds/loads compressed binary and, when `E1_INDEX_FORMAT == "text"`, *additionally* exports `postings_readable.txt` from uncompressed `postings.bin` (capped at `100` terms when `DEBUG_FLAG=False`). Practical, and documented in `working_changes/report.md`.
5. **E2 — Skip Pointers & MaxScore Details (Cells 38, 40, 42)**:
   - `_next_geq` scans skip pointers linearly ($O(\sqrt{n})$), matching Ch. 5 Def. 5.2 / Thm. 5.1.
   - `daat_or_maxscore` uses strict `<` with `eps = 1e-12` and re-sums term scores in `orig_order`, guaranteeing exact IEEE-754 rank and tie-breaking equivalence (`t = 0.0000`, `p = 1.0000` on all 6,980 `dev (small)` queries).
   - E1 and E2 remain decoupled (`compressed=True` + E2 raises `ValueError` in Cell 33).
6. **C5 — Test Coverage Blind Spots (Cell 46)**:
   - No test right at the `E2_MIN_SKIP_LEN` boundary (`63` vs `64`).
   - No test for `daat_and_skip` leapfrogging on a multi-term (`m >= 3`) query where the shortest list also has skip pointers (`df >= 64`).
   - No test for `df == N` under TF-IDF or for an empty/all-malformed input TSV.
   - No test exercising the `E1_INDEX_FORMAT == "text"` branch in Cell 55.

---

## 4. Cross-Table & Documentation Inconsistencies

- **R1 vs. E1 Uncompressed vs. E2 OR Unpruned (`k=1000`) on `dev (small)`**: Effectiveness is 100% consistent (`RR@10 = 0.1912`, `R@1000 = 0.8733`). Mean latencies show normal ~5% run-to-run VM drift: `44.26 ms` (Cell 62 R1), `46.29 ms` (Cell 66 E1 Uncompressed), `44.02 ms` (Cell 68 E2 OR Unpruned `k=1000`).
- **E2 Query-Length Table Omits `k = 100`** (Cell 68): `df_e2_k` and the saved plot cover `k ∈ {10, 100, 1000}`, while `df_e2_qlen` only tabulates `k = 10` and `k = 1000`.
- **Cell 57 `df_index_summary` Truncation**: Pandas truncates middle columns with `...`, hiding `PeakRSS (MB)` in the summary DataFrame.
- **Cell 71 (`# 7. Report`) Stale**: Does not reflect any of the new full-run numbers (`1484.35 / 1230.49 MB`, R1–R4, E1, E2, E7) and still contains 2 stale references each to `PostingListIterator` and `TopQueue`.

---

## 5. Likely Oral-Exam Questions

1. **Why did `R4 (NoStem+NoStop)` use *less* peak memory (`1230.49 MB` vs `1484.35 MB`) and *less* Phase 1 time (`1127.32 s` vs `1212.49 s`) than Standard despite 67.7% more tokens?** *(Expect: unbounded `functools.cache` on `PorterStemmer().stem` retaining ~1.49M+ token→stem entries in RAM, plus pure-Python stemming CPU cost.)*
2. **Why did `AND Skip (nextGEQ)` show `Docs Red. = 0.0%` and run slightly slower than plain `AND` on 1–2 term queries (`0.91×–0.93×`), yet slightly faster on 4–6+ term queries (`1.04×–1.06×`)?** *(Expect: AND scores only exact intersection hits; extra `skips.bin` seek/read + array packing hurts short queries, while longer queries save cursor steps.)*
3. **Why is `R2 (TF-IDF OR)` 27–79% slower than `R1 (BM25 OR)` (`56.20 ms` vs `44.26 ms` on `dev (small)`, `65.12 ms` vs `36.46 ms` on DL20) even though BM25 looks more complex?** *(Expect: per-posting `math.log10(tf)` in `compute_tfidf` vs pure algebraic ops in `compute_bm25`.)*
4. **In E7, why was `Tuned (0.6, 0.6)` 55% *slower* than `Baseline (0.9, 0.4)` on DL 2019 (`51.60 ms` vs `33.21 ms`) even though `(k1, b)` does not change the work performed?** *(Expect: timing separation / Colab VM throttling between Cell 62 and Cell 70 — the delta even flipped sign relative to an earlier run.)*
5. **In `daat_or_maxscore`, why did you add `eps = 1e-12` and re-sum `term_scores` in `orig_order`?** *(Expect: sorting terms by `UB_t` changes floating-point addition order; non-associativity of IEEE-754 floats could flip tie-breaking or prune a boundary document.)*
6. **Why does MaxScore's speedup drop from `3.29×` at `k=10` (`87.9%` docs reduced) to `1.36×` at `k=1000` (`63.3%` docs reduced), and why can't it prune anything on 1-term queries?** *(Expect: larger `k` keeps the `k`-th heap threshold $\theta$ lower, shrinking the non-essential term set; for `m=1`, $\theta \le \text{UB}_{t_1}$ always.)*
7. **In E7, `k1 = 0.6` hits the lower edge of the grid, ties `(0.6, 0.4)` on DL19 (`0.5183`), and drops slightly on DL20 (`0.5080 → 0.5055`, `p = 0.786`), yet significantly improves `dev (small)` (`0.1912 → 0.1978`, `p = 9.61e-7`). Did tuning generalize?** *(Expect: short MS MARCO passages favor stronger TF saturation/lower `k1`; 43/54 DL queries have low statistical power, while 6,980 `dev (small)` queries confirm a significant gain.)*
8. **Your SPIMI buffer flushes every `500,000` documents rather than at a fixed byte limit. What happens if you index book-length documents instead of 50-word passages?** *(Expect: RAM grows linearly with average document length, so a production SPIMI tracks memory/postings bytes instead of doc count.)*
