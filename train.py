import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

import laya
from toxicity_model import CATEGORIES, LayaModerationClassifier

PROFANITY_PATTERN = re.compile(
    r"(시발(?!점)|씨발|ㅅㅂ|ㅆㅂ|시벌|시팔|스발|시2발|병신|ㅂㅅ|개새|새끼|새꺄|새기|"
    r"개같|존나|ㅈㄴ|좆|자지|보지|느금|니애미|애미|창녀|닥쳐|지랄|ㅈㄹ|꺼져|"
    r"뒤져|ㅗ|凸|따먹|성관계|자살|살해|패드립|앰티씨발|개패)"
)
BENIGN_ONLY_PATTERN = re.compile(
    r"^(?:[\s\.\,\!\?\~\-\_\(\)[\]]|"
    r"(?:ㅈ[0-9\s_.-]*ㅂ|ㅜㅠ|ㅠㅠ|ㅜㅜ|[ㅜㅠ]+|ㅈㅉ|ㅈㅅ|ㄹㅈㄷ|ㄱㄴ|ㄱㄷ|"
    r"ㅅㄱ|ㅂㅂ|ㅊㅋ|ㅎㅇ|ㅂㄷㅂㄷ|ㄹㅇ|ㅇㅈ|ㅇㅇ|ㄷㄷ|ㅋㅋ+|ㅎㅎ+))+$"
)
BENIGN_PHRASE_PATTERN = re.compile(
    r"(시발점|시골\s*밥상|존버하느라|바보야|시비 먼저|해킹범|뭐ㅈ|토로 울까바)"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _norm_key(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def sanitize_labels(text, flagged, labels):
    is_benign = (
        bool(BENIGN_ONLY_PATTERN.match(text)) or bool(BENIGN_PHRASE_PATTERN.search(text))
    ) and not bool(PROFANITY_PATTERN.search(text))
    has_profanity = (not is_benign) and bool(PROFANITY_PATTERN.search(text))
    if is_benign:
        return 0, {category: 0 for category in CATEGORIES}
    if has_profanity:
        updated = dict(labels)
        updated["harassment"] = 1
        return 1, updated
    return int(bool(flagged)), dict(labels)


def read_records(data_dir):
    files = sorted(Path(data_dir).rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl files found under {data_dir}")

    records = []
    seen_keys = set()
    malformed = 0
    duplicates = 0
    for path in files:
        if "custom_rule" in path.name:
            continue
        is_curated = path.name.startswith(("benign_shibal_compounds", "feedback_corrections"))
        with path.open(encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if not isinstance(item, dict):
                    malformed += 1
                    continue
                if item.get("type") == "custom_rule":
                    continue
                text = (item.get("text") or item.get("state") or "").strip()
                if not text:
                    continue
                key = _norm_key(text)
                if key in seen_keys:
                    duplicates += 1
                    continue
                seen_keys.add(key)

                target = item.get("target") or {}
                if not isinstance(target, dict):
                    target = {}
                source_categories = target.get("categories") or {}
                if not isinstance(source_categories, dict):
                    source_categories = {}
                labels = {}
                for category in CATEGORIES:
                    value = source_categories.get(category)
                    if value is None:
                        value = source_categories.get(category.replace("_", "-"))
                    if value is None:
                        value = source_categories.get(category.replace("_", "/"), False)
                    labels[category] = int(bool(value))
                if is_curated:
                    flagged, labels = int(bool(target.get("flagged", False))), dict(labels)
                else:
                    flagged, labels = sanitize_labels(
                        text, target.get("flagged", False), labels
                    )
                records.append({"text": text, "labels": labels, "flagged": flagged})

    if not records:
        raise ValueError(f"No usable records found in {len(files)} JSONL file(s)")
    if malformed:
        print(f"Skipped {malformed} malformed JSONL line(s).")
    print(
        f"Loaded {len(records):,} unique records from {len(files)} JSONL file(s) "
        f"(removed {duplicates:,} duplicates)."
    )
    return records


def split_records(records, seed):
    rng = random.Random(seed)
    groups = {0: [], 1: []}
    for record in records:
        groups[record["flagged"]].append(record)

    splits = ([], [], [])
    for group in groups.values():
        rng.shuffle(group)
        train_end = int(len(group) * 0.70)
        validation_end = int(len(group) * 0.85)
        splits[0].extend(group[:train_end])
        splits[1].extend(group[train_end:validation_end])
        splits[2].extend(group[validation_end:])
    for split in splits:
        rng.shuffle(split)
    if any(not split for split in splits):
        raise ValueError("The dataset must contain enough examples for all splits.")
    return splits


class ToxicityDataset(Dataset):
    def __init__(self, records, tokenizer, max_length):
        texts = [record["text"] for record in records]
        encoded = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.input_ids = encoded["input_ids"]
        self.labels = torch.tensor(
            [[record["labels"][c] for c in CATEGORIES] for record in records],
            dtype=torch.float32,
        )
        self.flagged = torch.tensor(
            [record["flagged"] for record in records],
            dtype=torch.float32,
        )

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index):
        return {
            "input_ids": self.input_ids[index],
            "labels": self.labels[index],
            "flagged": self.flagged[index],
        }


def make_collate_fn(pad_token_id):
    def collate_batch(batch):
        max_seq = max(len(item["input_ids"]) for item in batch)
        batch_size = len(batch)
        input_ids = torch.full((batch_size, max_seq), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_seq), dtype=torch.long)
        for i, item in enumerate(batch):
            ids = item["input_ids"]
            length = len(ids)
            input_ids[i, :length] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :length] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.stack([item["labels"] for item in batch]),
            "flagged": torch.stack([item["flagged"] for item in batch]),
        }

    return collate_batch


def rdrop_bernoulli_kl(logits1, logits2):
    p = torch.sigmoid(logits1.float()).clamp(1e-6, 1.0 - 1e-6)
    q = torch.sigmoid(logits2.float()).clamp(1e-6, 1.0 - 1e-6)
    kl_pq = p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))
    kl_qp = q * torch.log(q / p) + (1.0 - q) * torch.log((1.0 - q) / (1.0 - p))
    return 0.5 * (kl_pq + kl_qp).mean()


def build_llrd_param_groups(
    model_obj, encoder_lr=3e-5, head_lr=1.5e-4, weight_decay=0.01, decay=0.92
):
    num_layers = int(getattr(model_obj.encoder.config, "num_hidden_layers", 22))
    no_decay = (
        "bias",
        "LayerNorm.weight",
        "norm.weight",
        "final_norm.weight",
        "embeddings.norm.weight",
    )
    grouped = {}
    for name, param in model_obj.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("category_head.") or name.startswith("flagged_head."):
            lr = head_lr
        else:
            match = re.search(r"(?:^|\.)(?:layers|layer)\.(\d+)\.", name)
            if match:
                layer_idx = int(match.group(1))
                lr = encoder_lr * (decay ** max(0, num_layers - 1 - layer_idx))
            elif "embeddings" in name:
                lr = encoder_lr * (decay**num_layers)
            else:
                lr = encoder_lr
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        grouped.setdefault((round(lr, 12), wd), []).append(param)
    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in grouped.items()
    ]


class ModelEMA:
    def __init__(self, model_obj, decay=0.995):
        self.decay = decay
        self.updates = 0
        self.shadow = {
            k: v.detach().clone()
            for k, v in model_obj.state_dict().items()
            if v.is_floating_point()
        }
        self.backup = {}

    @torch.no_grad()
    def update(self, model_obj):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model_obj.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_shadow(self, model_obj):
        self.backup = {
            k: v.detach().clone()
            for k, v in model_obj.state_dict().items()
            if k in self.shadow
        }
        model_obj.load_state_dict(self.shadow, strict=False)

    @torch.no_grad()
    def restore(self, model_obj):
        if self.backup:
            model_obj.load_state_dict(self.backup, strict=False)
            self.backup = {}


def binary_f1(targets, predictions):
    tp = np.logical_and(targets == 1, predictions == 1).sum()
    fp = np.logical_and(targets == 0, predictions == 1).sum()
    fn = np.logical_and(targets == 1, predictions == 0).sum()
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 0.0


def evaluate_and_calibrate(
    model, loader, device, category_loss, flagged_loss, amp_enabled, calibration=None
):
    model.eval()
    total_loss = 0.0
    all_cat_probs, all_cat_targets = [], []
    all_flag_probs, all_flag_targets = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            flagged = batch["flagged"].to(device)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                category_logits, flagged_logits = model(input_ids, attention_mask)
                loss = category_loss(category_logits, labels) + flagged_loss(
                    flagged_logits, flagged
                )
            total_loss += loss.item()
            all_cat_probs.append(torch.sigmoid(category_logits.float()).cpu().numpy())
            all_cat_targets.append(labels.cpu().numpy().astype(int))
            all_flag_probs.append(torch.sigmoid(flagged_logits.float()).cpu().numpy())
            all_flag_targets.append(flagged.cpu().numpy().astype(int))

    cat_probs = np.vstack(all_cat_probs)
    cat_targets = np.vstack(all_cat_targets)
    flag_probs = np.concatenate(all_flag_probs)
    flag_targets = np.concatenate(all_flag_targets)
    non_spam_indices = [i for i, c in enumerate(CATEGORIES) if c != "spam"]

    if calibration is None:
        cat_grid = np.arange(0.15, 0.86, 0.05)
        flag_grid = np.arange(0.15, 0.86, 0.02)
        cal_cats = {}
        cat_f1s = []
        for ci, cname in enumerate(CATEGORIES):
            best_t, best_cf1 = 0.5, -1.0
            for t in cat_grid:
                cf1 = binary_f1(cat_targets[:, ci], (cat_probs[:, ci] >= t).astype(int))
                if cf1 > best_cf1:
                    best_cf1 = cf1
                    best_t = float(round(t, 2))
            cal_cats[cname] = best_t
            cat_f1s.append(best_cf1)
        val_cat_f1 = float(np.mean(cat_f1s))

        max_non_spam_scores = np.maximum(
            flag_probs, cat_probs[:, non_spam_indices].max(axis=1)
        )
        candidates = {
            "flagged_only": flag_probs,
            "max_non_spam": max_non_spam_scores,
        }
        best_mode, best_ft, best_ff1 = "flagged_only", 0.5, -1.0
        for mode_name, scores in candidates.items():
            for t in flag_grid:
                ff1 = binary_f1(flag_targets, (scores >= t).astype(int))
                if ff1 > best_ff1:
                    best_ff1 = ff1
                    best_ft = float(round(t, 2))
                    best_mode = mode_name

        calibration = {
            "categories": cal_cats,
            "flagged": best_ft,
            "decision_mode": best_mode,
            "decision_threshold": best_ft,
        }
    else:
        cat_f1s = [
            binary_f1(
                cat_targets[:, ci],
                (cat_probs[:, ci] >= calibration["categories"].get(cname, 0.5)).astype(
                    int
                ),
            )
            for ci, cname in enumerate(CATEGORIES)
        ]
        val_cat_f1 = float(np.mean(cat_f1s))
        mode_name = calibration.get("decision_mode", "flagged_only")
        thresh = float(
            calibration.get("decision_threshold", calibration.get("flagged", 0.5))
        )
        scores = (
            flag_probs
            if mode_name == "flagged_only"
            else np.maximum(flag_probs, cat_probs[:, non_spam_indices].max(axis=1))
        )
        best_ff1 = binary_f1(flag_targets, (scores >= thresh).astype(int))

    combined_f1 = 0.5 * best_ff1 + 0.5 * val_cat_f1
    return total_loss / len(loader), best_ff1, val_cat_f1, combined_f1, calibration


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    print(f"Using device: {device}")

    records = read_records(args.data_dir)
    train_records, validation_records, test_records = split_records(records, args.seed)
    print(
        "Split sizes: "
        f"train={len(train_records):,}, validation={len(validation_records):,}, "
        f"test={len(test_records):,}"
    )

    base_agent = laya.load("convaiinnovations/laya", subfolder="multilingual")
    tokenizer = base_agent.tok
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_collate_fn(pad_token_id)

    model = LayaModerationClassifier(base_agent.model.encoder).to(device)
    train_loader = DataLoader(
        ToxicityDataset(train_records, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    validation_loader = DataLoader(
        ToxicityDataset(validation_records, tokenizer, args.max_length),
        batch_size=args.batch_size,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        ToxicityDataset(test_records, tokenizer, args.max_length),
        batch_size=args.batch_size,
        collate_fn=collate_fn,
    )

    positive_counts = np.array(
        [
            sum(record["labels"][category] for record in train_records)
            for category in CATEGORIES
        ]
    )
    negative_counts = len(train_records) - positive_counts
    positive_weights = np.clip(
        np.sqrt(negative_counts / (positive_counts + 1e-5)), 1.0, 4.0
    )
    flag_pos = float(sum(record["flagged"] for record in train_records))
    flag_neg = float(len(train_records) - flag_pos)
    flag_pos_weight = float(np.clip(flag_neg / (flag_pos + 1e-5), 0.5, 2.0))

    category_loss = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weights, dtype=torch.float32, device=device)
    )
    flagged_loss = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([flag_pos_weight], dtype=torch.float32, device=device)
    )

    param_groups = build_llrd_param_groups(
        model,
        encoder_lr=args.learning_rate,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        decay=0.92,
    )
    optimizer = torch.optim.AdamW(param_groups)
    ema = ModelEMA(model, decay=0.995)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_weights = output_dir / ".best_model.pt"
    best_combined = -1.0
    best_calibration = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        start_time = time.time()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            flagged = batch["flagged"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                cat_logits_1, flag_logits_1 = model(input_ids, attention_mask)
                cat_logits_2, flag_logits_2 = model(input_ids, attention_mask)
                loss_cat = 0.5 * (
                    category_loss(cat_logits_1, labels)
                    + category_loss(cat_logits_2, labels)
                )
                loss_flag = 0.5 * (
                    flagged_loss(flag_logits_1, flagged)
                    + flagged_loss(flag_logits_2, flagged)
                )
                kl_loss = rdrop_bernoulli_kl(
                    cat_logits_1, cat_logits_2
                ) + rdrop_bernoulli_kl(flag_logits_1, flag_logits_2)
                loss = loss_cat + loss_flag + args.rdrop_alpha * kl_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
                ema.update(model)
            running_loss += loss.item()

        ema.apply_shadow(model)
        try:
            val_loss, val_flag_f1, val_cat_f1, val_combined, val_cal = (
                evaluate_and_calibrate(
                    model,
                    validation_loader,
                    device,
                    category_loss,
                    flagged_loss,
                    amp_enabled,
                )
            )
            print(
                f"Epoch {epoch}/{args.epochs} "
                f"train_loss={running_loss / len(train_loader):.4f} "
                f"val_loss={val_loss:.4f} "
                f"flagged_f1={val_flag_f1:.4f} ({val_cal['decision_mode']}@{val_cal['decision_threshold']:.2f}) "
                f"cat_macro_f1={val_cat_f1:.4f} combined={val_combined:.4f} "
                f"elapsed={time.time() - start_time:.1f}s"
            )
            if val_combined > best_combined:
                best_combined = val_combined
                best_calibration = val_cal
                torch.save(model.state_dict(), best_weights)
        finally:
            ema.restore(model)

    model.load_state_dict(torch.load(best_weights, map_location=device, weights_only=True))
    test_loss, test_flag_f1, test_cat_f1, test_combined, _ = evaluate_and_calibrate(
        model,
        test_loader,
        device,
        category_loss,
        flagged_loss,
        amp_enabled,
        calibration=best_calibration,
    )
    best_weights.unlink(missing_ok=True)

    tokenizer.save_pretrained(output_dir / "tokenizer")
    model.encoder.save_pretrained(output_dir / "encoder")
    torch.save(model.state_dict(), output_dir / "model.pt")
    with (output_dir / "calibrated_thresholds.json").open("w", encoding="utf-8") as file:
        json.dump(best_calibration, file, indent=2, ensure_ascii=False)

    summary = {
        "model_type": "laya-moderation",
        "base_model": "convaiinnovations/laya-multilingual",
        "categories": list(CATEGORIES),
        "max_length": args.max_length,
        "best_val_macro_f1": best_combined,
        "test_loss": test_loss,
        "test_flagged_f1": test_flag_f1,
        "test_cat_macro_f1": test_cat_f1,
        "test_macro_f1": test_combined,
        "train_samples": len(train_records),
        "val_samples": len(validation_records),
        "benchmark_samples": len(test_records),
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    print(
        f"Test loss={test_loss:.4f}, flagged_f1={test_flag_f1:.4f}, "
        f"cat_macro_f1={test_cat_f1:.4f}, combined={test_combined:.4f}"
    )
    print(f"Model artifacts saved to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune Laya for Korean toxicity moderation."
    )
    parser.add_argument("--data-dir", default="data", help="Directory containing JSONL files.")
    parser.add_argument("--output-dir", default="laya-korean-toxicity-model")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--rdrop-alpha", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 1:
        parser.error("epochs, batch-size, and max-length must be positive.")
    return args


if __name__ == "__main__":
    train(parse_args())
