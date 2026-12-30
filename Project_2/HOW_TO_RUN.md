# How to Run Project 2

Course: Information Retrieval and Language Models (University of Pisa, A.Y. 2026/2027).

The notebook `Project_2_Dense_Retrieval.ipynb` runs on a free Google Colab account, in two passes:

| Pass | Runtime | Cells | Purpose |
| --- | --- | --- | --- |
| 1 | GPU (T4) | Sections 1-5 | Encode the documents with the three encoders and score the re-ranking candidates |
| 2 | CPU | All | Load the saved files, measure the latencies, produce tables and plots |

The notebook is opened from GitHub and saved back to GitHub: **no copy of the notebook on Google Drive is needed**. Google Drive only stores the heavy files (embeddings, indexes, runs, latency tables), so that the slow steps are skipped the next time and pass 2 can use the results of pass 1.

## 1. Before Starting

- Open the notebook **from the branch**: [Project_2_Dense_Retrieval.ipynb](https://colab.research.google.com/github/DaniloParisi03/Multimedia_Projects/blob/project-2-refactor/Project_2/Project_2_Dense_Retrieval.ipynb). The "Open in Colab" badge inside the notebook opens the version on `main`.
- Do not click `Save a copy in Drive`. Edits and outputs stay in the browser tab until you save them on GitHub (step 6), so **keep the same tab open** for both passes. Changing the runtime type does not delete them.
- Keep about **5 GB** free on Google Drive, or 8 GB if you change the main model (step 3).
- Use the same Google account as in the previous runs: files are saved in `MyDrive/mircv_project_2`.

## 2. Pass 1: GPU Runtime

1. `Runtime -> Change runtime type -> T4 GPU`.
2. Click the heading **"6. Evaluation and Experiments"**, then `Runtime -> Run before`. This runs Sections 1-5 only.
3. Allow the access to Google Drive when Colab asks for it.

Expected time: about half an hour (estimate). With `e5-small-v2`, encoding the four collections took about 10 minutes on a T4.

## 3. Check the Main Model

Read the output of **Section 5.4**. E7 chooses the encoder with the best `nDCG@10` on `beir/fiqa/dev`.

- **No `NOTE` is printed:** the best encoder is already the main model. Go to pass 2.
- **A `NOTE` is printed:** copy the suggested name into the configuration cell (Section 1.4), then go to pass 2. For example:

```python
MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
```

This is the only line to edit: pooling, prefixes, and maximum length follow from it. A second GPU pass is not needed.

Optional but recommended: save on GitHub now as well (step 6), so that this edit is not lost if the tab closes during pass 2. Then continue in the original tab.

## 4. Pass 2: CPU Runtime

1. `Runtime -> Change runtime type -> CPU`.
2. `Runtime -> Run all`.

- The re-ranking latency of E6 takes about 30-40 minutes the first time (estimate). It is saved after every collection.
- Keep the tab open and do not run other notebooks at the same time, because they can change the measured latencies.

## 5. Check the Results

- [ ] All the tests of Section 4 print `PASSED!`.
- [ ] Section 5.4 prints no `NOTE`.
- [ ] Section 6.1: `BM25_ok` and `Dense_ok` are `True`. BM25 on TREC-COVID was 0.5887 in the last saved run, just below the expected 0.60-0.66, so one warning there is already known.
- [ ] Section 6.5 shows the encoder table, the compression table, and the two rows of plots.
- [ ] Section 6.6 shows the fusion table, the t-tests, and the plot of lambda.
- [ ] Section 6.7 shows a latency for every depth (no `NaN`).

## 6. Save the Notebook on GitHub

`File -> Save a copy in GitHub`, then:

- Repository: `DaniloParisi03/Multimedia_Projects`
- Branch: `project-2-refactor`
- File path: `Project_2/Project_2_Dense_Retrieval.ipynb` (do not change it, otherwise a second file is created)
- Commit message: for example `Project 2: results of the full run`

This creates the commit and pushes it with your GitHub account: no `git push` is needed. The first time, Colab asks for the access to GitHub.

Then update the local copy, from the repository folder:

```powershell
git pull
```

## 7. If Something Goes Wrong

| Message or problem | What to do |
| --- | --- |
| Colab disconnects | Reconnect in the same tab and run the same pass again. Finished chunks (10,000 documents each), runs, and scores are loaded from Drive. |
| The tab was closed before saving on GitHub | The outputs in the notebook are lost, the files on Drive are not. Open the link of step 1 again, set `MODEL_NAME` again if needed, and run pass 2. |
| Colab cannot save on GitHub | Click `File -> Download -> Download .ipynb`, replace the file in the local repository, then commit and push it. |
| `WARNING: encoding documents on the CPU` or `scoring ... pairs ... on the CPU` | Stop and switch to a GPU runtime. On the CPU this takes hours. |
| `NOTE: re-ranking latency ... not measured` | Normal on a GPU runtime. Pass 2 measures it. |
| `Note: cached ... query embeddings are not marked as float32` | Normal the first time. The queries are encoded again and the old runs are replaced. |
| `Cached ... were encoded with other settings` | Delete the folder of that collection in `embeddings/<model>/` on Drive, then repeat pass 1. |
| CUDA out of memory | `Runtime -> Restart session`, then lower `ENCODE_BATCH_SIZE` (encoding) or `E6_BATCH_SIZE` (re-ranking) in Section 1.4. |
| Google Drive is full | Delete `indexes/<model>/` of a model that is no longer the main one, or the `chunks` folders of finished collections. |

**k-means training time.** Indexes already on Drive are loaded with the time measured when they were built. To see the time of the faster version, delete the `ivf_nlist*` files in `indexes/<model>/fiqa` and `indexes/<model>/trec-covid`, then run pass 2.

## 8. Files on Google Drive

```text
MyDrive/mircv_project_2/
├── embeddings/<model>/<collection>/   document and query vectors, statistics
├── indexes/<model>/<collection>/      IVF and FAISS indexes
├── runs/<model>/                      TREC runs (D, B, I, F, E5, E6, E7) and cross-encoder scores
└── results/<model>/                   latency tables (CSV)
```

The runs of E5 and E6 are in the folder of the encoder chosen by E7.

## 9. Final Submission

The specification (Sections 8 and 9) asks for the link to a **Colab notebook**, and its Colab revision history is used to check the deadline. A notebook opened from GitHub has no Colab revision history, so make one copy with `File -> Save a copy in Drive` when the project is finished, and share it with "Anyone with the link".
