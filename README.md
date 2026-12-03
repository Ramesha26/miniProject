# Heart Disease Prediction Using Explainable AI

A research and education web application built with plain HTML, CSS, and
JavaScript; Python Flask; SQLite; scikit-learn; SHAP; Chart.js; and ReportLab.
It supports accounts, saved model predictions, per-prediction explanations,
history, and downloadable PDF reports.

> **Medical disclaimer:** This project is not a medical device and has not been
> clinically validated. It must not be used to diagnose disease, screen
> patients, or guide treatment. A model output is not medical advice. Contact a
> qualified healthcare professional with health concerns.

## Project structure

```text
heart-disease-xai/
├── .gitignore
├── README.md
├── frontend/
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── forgot-password.html
│   ├── reset-password.html
│   ├── dashboard.html
│   ├── prediction.html
│   ├── result.html
│   ├── explain.html
│   ├── about.html
│   ├── history.html
│   ├── css/style.css
│   └── js/script.js
└── backend/
    ├── app.py
    ├── database.py
    ├── model.py
    ├── train_model.py
    ├── explainability.py
    ├── reports.py
    ├── download_dataset.py
    ├── requirements.txt
    ├── test_app.py
    ├── dataset/processed.cleveland.data
    ├── model/evaluation.json
    └── data/                 # SQLite database created at runtime
```

The trained Joblib artifact is generated as
`backend/model/heart_model.joblib` and intentionally excluded from source
control. Train it locally before using prediction routes.

## Dataset

The application uses the Cleveland processed subset of the
[UCI Heart Disease dataset (ID 45)](https://archive.ics.uci.edu/dataset/45/heart+disease),
specifically UCI's `processed.cleveland.data` file. It has 303 records and 13
input features plus the original target `num`.

- Target mapping: `num == 0` becomes class `0` (absence); `num` in `1..4`
  becomes class `1` (presence).
- The dataset's original encodings are preserved in the form. For example,
  chest pain type is `1..4`, slope is `1..3`, and thal codes are `3`, `6`, and
  `7`.
- `?` entries are parsed as missing values. Numeric values are median-imputed,
  categorical values are most-frequent-imputed, and categorical features are
  one-hot encoded inside the training pipeline. No missing health values are
  replaced with zero.
- Exact duplicate rows are removed before splitting. The training report
  includes the missing-value counts and records removed.
- All 13 requested form inputs are selected as model features.

The source dataset is included in `backend/dataset/processed.cleveland.data`.
To fetch a fresh copy from UCI, run `python backend\download_dataset.py`.

## Install and run on Windows

From the project directory in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python backend\download_dataset.py
python backend\train_model.py
$env:SECRET_KEY = python -c "import secrets; print(secrets.token_urlsafe(48))"
$env:COOKIE_SECURE = "false"
python backend\app.py
```

Open **http://127.0.0.1:5000/**. `COOKIE_SECURE=false` is only for local
plain-HTTP development. For an HTTPS deployment, set `COOKIE_SECURE=true`, use
a persistent private `SECRET_KEY`, configure a production WSGI server, and
follow the security checklist below.

Run the focused backend and end-to-end tests after training:

```powershell
python backend\test_app.py
```

## Implemented features

- Password-hashed registration, login/logout, session cookies, CSRF protection,
  and ownership-scoped dashboard, predictions, explanations, and history.
- Password reset endpoints with one-time expiring tokens. Email delivery
  requires `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, and
  `SMTP_FROM`. Requests return an explicit configuration error if SMTP is not
  configured.
- An evaluated scikit-learn pipeline comparing logistic regression, decision
  tree, random forest, and calibrated SVM. Each is evaluated on the same
  stratified 80/20 split; five-fold stratified cross-validation F1 on the
  training partition determines the selected model. The pipeline, class
  mapping, and evaluation JSON are saved under `backend/model/`.
- Individual SHAP explanations and grouped importance values for the original
  13 features. Explanation output is matched to the prediction and saved with
  its account-scoped history record.
- A Chart.js explainability view, prediction summary, protected delete action,
  and generated PDF report with feature summary, model output, SHAP chart,
  date, and medical disclaimer.
- JSON APIs: `GET /api/health`, `GET /api/csrf`, `POST /api/register`,
  `POST /api/login`, `POST /api/logout`, `POST /api/forgot-password`,
  `POST /api/reset-password`, `GET /api/dashboard`, `POST /api/predict`,
  `POST /api/explain`, `GET /api/history`, `GET /api/history/<id>`,
  `DELETE /api/history/<id>`, and `POST /api/report`.

All browser requests use the same origin; CORS is not enabled. Mutating API
requests require the CSRF token returned by `GET /api/csrf`.

## Evaluation from this dataset

Generated by `backend/train_model.py` with random seed 42. The held-out test
set has 61 rows; the confusion matrix format is true rows `[0, 1]` and
predicted columns `[0, 1]`.

| Model | 5-fold CV F1 (mean +/- std) | Holdout accuracy | Precision | Recall | F1 | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| Logistic regression (selected) | 0.837 +/- 0.026 | 0.869 | 0.813 | 0.929 | 0.867 | `[[27, 6], [2, 26]]` |
| Decision tree | 0.685 +/- 0.036 | 0.820 | 0.774 | 0.857 | 0.814 | `[[26, 7], [4, 24]]` |
| Random forest | 0.783 +/- 0.036 | 0.885 | 0.818 | 0.964 | 0.885 | `[[27, 6], [1, 27]]` |
| Calibrated SVM | 0.797 +/- 0.027 | 0.885 | 0.839 | 0.929 | 0.881 | `[[28, 5], [2, 26]]` |

These are small, single-dataset, holdout metrics—not evidence of clinical
performance or generalization. The JSON evaluation report is regenerated on
each training run.

## Security and deployment limits

- Set a persistent, randomly generated `SECRET_KEY`; do not commit secrets.
- Use HTTPS and secure cookies in any networked environment. The built-in Flask
  server is for local development only.
- Configure and secure SMTP before enabling password reset.
- The SQLite database stores account details and submitted feature records.
  Protect its filesystem access, set retention rules, and do not use actual
  identifiable patient information in this educational prototype.
- There is no email verification, MFA, rate limiting, production monitoring,
  clinical validation, fairness evaluation, or regulatory approval.
- SHAP describes how the selected model used inputs; it does not describe
  biological causation. The displayed probability is a model score and is not
  clinically calibrated.
- Chart.js is loaded from the pinned jsDelivr URL and requires browser network
  access for the explanation charts.
