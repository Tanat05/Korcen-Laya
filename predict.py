import argparse
import json
from pathlib import Path

import torch

from toxicity_model import CATEGORIES, load_model

VALID_DECISION_MODES = ("flagged_only", "max_non_spam", "max_all")


def load_calibration(model_dir, threshold=None, decision_mode=None):
    cal_path = Path(model_dir) / "calibrated_thresholds.json"
    cal_data = {}
    if cal_path.is_file():
        with cal_path.open(encoding="utf-8") as file:
            cal_data = json.load(file)

    resolved_mode = decision_mode or cal_data.get("decision_mode") or "max_non_spam"
    if resolved_mode not in VALID_DECISION_MODES:
        raise ValueError(f"Unsupported decision_mode: {resolved_mode}")

    if threshold is None:
        raw_threshold = cal_data.get("decision_threshold", cal_data.get("flagged", 0.5))
        resolved_threshold = float(raw_threshold)
    else:
        resolved_threshold = float(threshold)

    if not 0.0 <= resolved_threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    return resolved_threshold, resolved_mode


def predict(model_dir, text, threshold=None, max_length=None, decision_mode=None):
    if not text.strip():
        raise ValueError("Text must not be empty.")

    resolved_threshold, resolved_mode = load_calibration(
        model_dir, threshold=threshold, decision_mode=decision_mode
    )

    if max_length is None:
        summary_path = Path(model_dir) / "training_summary.json"
        if summary_path.is_file():
            with summary_path.open(encoding="utf-8") as file:
                max_length = json.load(file).get("max_length", 128)
        else:
            max_length = 128

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(model_dir, device)
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        category_logits, flagged_logit = model(
            encoded["input_ids"], encoded["attention_mask"]
        )
        category_scores = torch.sigmoid(category_logits)[0].cpu().tolist()
        flagged_score = torch.sigmoid(flagged_logit)[0].item()

    category_results = dict(zip(CATEGORIES, category_scores))
    if resolved_mode == "flagged_only":
        toxicity_score = flagged_score
    elif resolved_mode == "max_non_spam":
        non_spam = [s for c, s in zip(CATEGORIES, category_scores) if c != "spam"]
        toxicity_score = max([flagged_score, *non_spam])
    else:
        toxicity_score = max([flagged_score, *category_scores])

    return {
        "flagged": toxicity_score >= resolved_threshold,
        "toxicity_score": toxicity_score,
        "flagged_score": flagged_score,
        "threshold": resolved_threshold,
        "decision_mode": resolved_mode,
        "categories": category_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Classify Korean text with a fine-tuned Laya model."
    )
    parser.add_argument(
        "model_dir", help="Path to the downloaded or locally trained model."
    )
    parser.add_argument("text", help="Text to classify.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold override (defaults to calibrated_thresholds.json or 0.5).",
    )
    parser.add_argument(
        "--decision-mode",
        choices=list(VALID_DECISION_MODES),
        default=None,
        help="Overall decision mode override (defaults to calibrated_thresholds.json or max_non_spam).",
    )
    parser.add_argument("--max-length", type=int, default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            predict(
                args.model_dir,
                args.text,
                threshold=args.threshold,
                max_length=args.max_length,
                decision_mode=args.decision_mode,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
