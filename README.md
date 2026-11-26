# Support Ticket Classifier

A Python project that classifies English support tickets as `billing`, `account`, or `technical`. It uses a scikit-learn pipeline with TF-IDF and logistic regression. The trained model is available through a command-line script and a FastAPI endpoint.

## Setup and training

From the project folder, run these commands in PowerShell with Python 3.11 installed:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The training script reads `tickets.csv`, evaluates the model, and saves the trained pipeline to `tickets_classifier.joblib`. Run this step before starting the API or running the tests.

## Try the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app
```

Open [the interactive API docs](http://127.0.0.1:8000/docs), select `POST /predict`, and try this request:

```json
{"text": "I need help with my invoice"}
```

Expected response:

```json
{"category": "billing"}
```

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The four tests cover a valid invoice ticket and rejection of empty, whitespace-only, and overlong input.

## Evaluation

The dataset contains 12 synthetic tickets across three categories. A stratified split uses 9 tickets for training and 3 for evaluation, with one test ticket per category.

- **Accuracy:** 66.7% (2 of 3 correct)
- **Macro F1:** 0.556
- **Example error:** “I can't sign in to my account.” was predicted as `billing` instead of `account`.

These scores describe a single split of a small synthetic dataset. A larger and more varied set of labeled tickets would be needed to estimate performance on real support requests.