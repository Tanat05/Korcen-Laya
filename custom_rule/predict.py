import argparse
import json
from pathlib import Path

import torch

from model import format_rule_pair, load_custom_rule_model


def predict_custom_rule(
    model_dir: str | Path,
    rule_name: str,
    rule_description: str,
    text: str,
    threshold: float = 0.5,
    max_length: int = 256,
    device: str | None = None,
) -> dict:
    model, tokenizer, target_device = load_custom_rule_model(model_dir, device=device)
    pair = format_rule_pair(rule_name, rule_description, text)
    enc = tokenizer(pair, truncation=True, max_length=max_length, return_tensors="pt")
    with torch.inference_mode():
        logits = model(
            enc["input_ids"].to(target_device),
            enc["attention_mask"].to(target_device),
        )
        prob = float(torch.sigmoid(logits).item())
    return {
        "rule_name": rule_name,
        "text": text,
        "score": round(prob, 4),
        "threshold": threshold,
        "flagged": prob >= threshold,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a message against a custom moderation rule.")
    parser.add_argument("model_dir", help="Path to downloaded laya-custom-rule-model directory")
    parser.add_argument("--rule-name", required=True, help="Short name of the custom rule")
    parser.add_argument("--rule-desc", required=True, help="Detailed rule description")
    parser.add_argument("--text", required=True, help="Message text to evaluate")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    result = predict_custom_rule(args.model_dir, args.rule_name, args.rule_desc, args.text, threshold=args.threshold)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
