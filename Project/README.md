# PARLO: HC / MCI / AD with XGBoost (speech + transcripts)

| Notebook | Purpose |
|---|---|
| `Notebooks/1_textfeature_extraction.ipynb` | **text features:** transcripts → words, lemmas, stopword variants, POS tags, UD → `cache/text.pkl` |
| `Notebooks/2_audioft_extraction.ipynb` | **audio features:** segments (participant only, via the `.cha` time marks) and eGeMAPSv2 → `~/parlo_results/egemaps_segments.csv` |
| `Notebooks/3_training.ipynb` | all variants, chain of steps (each step builds on the winner of the last, chosen on training participants only), late fusion, SHAP, UAR, confusion matrices, hyperparameters → `results/` |

All settings are in `config.yaml`.

## Setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m jupyter lab
```

`PARLO_ROOT` must point to the folder with `HC/`, `MCI/` and `AD/`. Expected are `.wav` files named
`PatientNR_TASK`, e.g. `887_pictdes.wav`:

| File name | Task in the code |
|---|---|
| `_pictdes` | `pictdesc` (Picture Description) |
| `_animal` | `aninam` (Animal Naming) |
| `_pictrecall` | `pictre` (Picture Recall) |
| `_recall` | `store` (Story Recall) |

Other files are ignored. The accepted names are in `config.yaml` under `data.tasks`.

The transcripts are read from `transcripts.xlsx` in this folder (`target`, `!PAR`, `!UD`). The file has
no patient numbers, so notebook 1 matches each row with the `.cha` file in `PARLO_ROOT` that has the
same text. A column with the file name (`887_pictdes`) in the Excel file would make this unnecessary;
it is recognised automatically.
To read `.cha` files from `PARLO_ROOT` instead, set `data.transcripts_excel: null`.

Notebook 3 reads `egemaps_segments.csv` and `cache/text.pkl` directly. Run `2_audioft_extraction.ipynb`
again when the segmentation changes, notebook 1 again when `data`, `subject_speaker` or
`keep_pauses` changes. The methodological decisions are explained in the notebooks.

Tests (artificial data only): `.venv\Scripts\python -m pytest`

## Data protection

`cache/`, `results/`, `*.xlsx` and `*.wav` are git-ignored. Notebook outputs are **not**: the SHAP plots
show words from the transcripts. Clear the outputs of notebook 3 before committing.
