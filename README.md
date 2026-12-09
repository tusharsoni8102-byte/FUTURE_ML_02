# FUTURE_ML_02 - Support Ticket Classification & Prioritization

A small, explainable NLP decision-support project that predicts a support ticket's **category** and **priority** from its text. It includes a browser demo, command-line prediction, reproducible model training, evaluation artifacts, and a clearly labeled synthetic dataset.

## Quick start

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Open the local URL printed by Streamlit, enter a ticket, and select **Classify ticket**. The CLI is also available:

```bash
python predict.py "I was charged twice for my monthly subscription"
```

To retrain after replacing `data/tickets.csv`, run `python train.py`. The input CSV must contain `ticket_text`, `category`, and `priority` columns. Categories are `Account Access`, `Billing`, `General Inquiry`, and `Technical Issue`; priorities are `Low`, `Medium`, and `High`.

## What it does

- Cleans missing rows, duplicate examples, whitespace, and empty ticket text.
- Converts ticket text into TF-IDF word features (unigrams and bigrams).
- Fits separate Logistic Regression models for category and priority.
- Uses a stratified holdout split and reports accuracy, macro precision, macro recall, macro F1, and confusion matrices.
- Exposes the same saved models through a Streamlit demo and a command-line interface.

The models produce independent predictions. Review the ticket and model output before using it to route work; the output is decision support, not an automated service-level commitment.

## Dataset and evaluation limits

`data/tickets.csv` is a **synthetic, educational sample** authored for this project. It contains no real customer information and is not representative of a specific company's ticket distribution. Scores in `reports/metrics.json` measure performance on a held-out split of this synthetic sample only. They must not be presented as real-world production performance. For a meaningful deployment evaluation, replace the sample with appropriately permissioned, anonymized historical tickets and use a time-aware or customer-aware holdout where appropriate.

Priority labels in this sample represent the urgency described in the generated text. In a real support operation, priority should be aligned with the organization's impact, SLA, and escalation policy.

## Project structure

```text
FUTURE_ML_02/
├── app.py                 # Streamlit browser demo
├── predict.py             # CLI and reusable prediction functions
├── train.py               # Cleaning, training, holdout evaluation, artifacts
├── data/tickets.csv       # Synthetic labeled examples
├── models/                # Trained model pipelines created by train.py
├── reports/               # Metrics and confusion-matrix images
├── requirements.txt
└── .gitignore
```

## Repository submission note

The internship guide requests a public repository named `FUTURE_ML_02` and portal submission using the CIN ID from the offer letter. This ZIP is the project package; it does not publish a GitHub repository or submit work to the portal.
