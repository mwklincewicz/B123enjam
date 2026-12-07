# SEO Top-5 ranking thesis

The final modelling specification is locked: a 37-feature Random Forest with a fixed query-grouped training-data/test-data split and fixed hyperparameters.

## Environment

The analysis was conducted using Python 3.13.9 on Windows within a project-specific virtual environment. The main package versions are specified in `requirements.txt`. The complete software environment is documented in Appendix E of the thesis.

## Dataset

The original dataset, German Search Results with SEO Data (May 2025), is publicly available on Kaggle:

https://www.kaggle.com/datasets/searchstudies/german-search-results-with-seo-data-may-2025

Download the original CSV and place it at:

`data/RAT_Search_Results_Trends_SEO_2025.csv`

The dataset is kept locally and excluded from Git.

## Installation

From the repository root, create a virtual environment using Python 3.13.9 and install the dependencies.

For Windows:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Ensure that the Python version is 3.13.9.

## Workflow

From the repository root, run:

```bash
python main.py
python rq_analysis.py
python thesis_outputs.py
python src/eda.py
```

`main.py` reproduces the locked model comparison and final Random Forest, writing to `outputs/final_model/`.

`rq_analysis.py` uses the final-model outputs and writes the RQ1–RQ5 analyses to `outputs/research_questions/`. Its permutation-importance work can be slow.

The saved tuning summaries in `outputs/final_model/tuning/` document the earlier parameter selection; neither final script reruns tuning.

`thesis_outputs.py` exports thesis figures and tables from the saved model and research-question results. Run it after the first two scripts.

`src/eda.py` regenerates exploratory figures and tables independently.

## Layout

- `src/`: model, research-question, thesis-export, and EDA implementations. The root scripts keep the existing command names and import paths.
- `data/`: local input dataset.
- `outputs/final_model/`: trained model, split summary, predictions, and model comparison.
- `outputs/research_questions/`: RQ1–RQ5 results.
- `outputs/thesis/`: presentation exports generated from saved results.
- `eda/`: exploratory figures, tables, and feature-audit reports.
- `reproducibility/`: archived tuning workflow.