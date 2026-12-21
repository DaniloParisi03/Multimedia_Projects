# How to Run

## Rebuild indexes from scratch (clean ru_maxrss)

1. Prep (before the first restart)
   - Run Section 1 (`Package Installation` through `Configuration Cell`).
   - Run Section 2 -> `Collection Download and Extraction`.
   - Delete existing index folders on Google Drive if you want a full rebuild.

2. **Restart 1**: build Primary index (5.1)
   - Click `Runtime -> Restart session`.
   - Run Section 1: Imports, Drive Mounting, and `Configuration Cell` (skip `Package Installation`).
   - Run Section 3 definition cells: C1 and the four C2 cells. Skip Section 2 query loading, the exploratory cells, and Section 4 (`Tests`).
   - Run the Section 5 helper cell (`INDEX_FILES = [...]`) and `5.1 Primary Index (Stem + Stopwords)`.
   - Wait until it finishes saving to Drive.

3. **Restart 2**: build R4 index (5.2)
   - Click `Runtime -> Restart session`.
   - Run Section 1: Imports, Drive Mounting, and `Configuration Cell`.
   - Run Section 3 definition cells: C1 and the four C2 cells. Skip Section 2 query loading, the exploratory cells, and Section 4 (`Tests`).
   - Run the Section 5 helper cell (`INDEX_FILES = [...]`).
   - Skip 5.1 and run `5.2 R4 Index (NoStem + NoStop)`
   - Wait until it finishes saving to Drive.

4. Finish (no third restart needed)
   - Same session: run the remaining Section 3 cells (C3, E1, E2, E7), then Section 5 (`5.1`, `5.3`, `5.4`), then Section 2 -> `Development Subset and Benchmark Query Sets`, then Section 4 (`Tests`) and Section 6 (`Evaluation and Experiments`).
   - Or, for clean top-to-bottom outputs: click `Runtime -> Restart session`, then `Runtime -> Run all` (cached indexes will be loaded, not rebuilt).

## Indexes already saved on Drive

Click `Runtime -> Run all`. No restarts needed.
