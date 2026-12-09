"""Load saved pipelines and classify one or more support ticket messages."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent


def predict(ticket_text: str) -> dict[str, object]:
    if not ticket_text or not ticket_text.strip():
        raise ValueError("Ticket text must not be empty.")
    outputs: dict[str, object] = {"ticket_text": ticket_text.strip()}
    for target in ("category", "priority"):
        path = ROOT / "models" / f"{target}_model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model missing at {path}. Run `python train.py` first.")
        model = joblib.load(path)
        label = str(model.predict([ticket_text])[0])
        outputs[target] = label
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([ticket_text])[0]
            outputs[f"{target}_confidence"] = float(max(probabilities))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a support ticket's category and priority.")
    parser.add_argument("ticket_text", nargs="+", help="Ticket message to classify")
    args = parser.parse_args()
    result = predict(" ".join(args.ticket_text))
    print(f"Category: {result['category']} ({result['category_confidence']:.1%} model confidence)")
    print(f"Priority: {result['priority']} ({result['priority_confidence']:.1%} model confidence)")
    print("Confidence is a model score, not a guarantee. Review the ticket before routing.")


if __name__ == "__main__":
    main()
