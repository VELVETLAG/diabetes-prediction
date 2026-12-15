# Diabetes Prediction (Classification)

A Streamlit dashboard that trains a Logistic Regression classifier from `diabetes.csv`
and presents predictions, test-set metrics, and dataset visualizations. The prediction
is an educational estimate only, not a medical diagnosis.

## Project files

- `app.py` — Streamlit pages and dashboard UI
- `model.py` — CSV validation, preprocessing, model training, and evaluation
- `diabetes.csv` — included dataset (the app can also use a local replacement)
- `requirements.txt` — Python dependencies

## Run from the VS Code terminal

Open this project folder in VS Code, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, use the virtual environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`) to open in your browser.

## Dataset

The included CSV was downloaded from
<https://orangewebsupport.co.in/AI/diabetes.csv>. If that source is unavailable,
place a compatible file named `diabetes.csv` next to `app.py`. The app uses the
`Outcome` column when present; otherwise, it infers a target only if exactly one
binary column is found. All remaining columns are used as model inputs. Missing
feature values are imputed (median for numeric features and most frequent value for
categorical features); rows without a target value are excluded from training.

The model uses a stratified 70% training / 30% test split with `random_state=42`.

## Health notice

This application is for learning and demonstration purposes only. Its predictions
are not diagnoses and should not guide treatment or other health decisions. Consult
a qualified healthcare professional for medical interpretation.
