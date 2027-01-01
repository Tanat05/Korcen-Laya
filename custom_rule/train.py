import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from model import LayaCustomRuleClassifier, format_rule_pair

RULE_DESCRIPTIONS = {
    "sexual": ("성적 콘텐츠", "성적 수치심을 유발하거나 음란물, 노골적 성행위 묘사·성희롱을 포함하는 표현"),
    "sexual_minors": ("미성년자 성착취", "미성년자 대상 성적 묘사나 성착취 표현"),
    "hate": ("혐오 표현", "특정 집단, 성별, 인종, 종교, 장애, 국적 등에 대한 비하·혐오 발언"),
    "harassment": ("욕설 및 모욕", "욕설, 패드립, 인신공격성 비속어, 조롱 및 괴롭힘 표현"),
    "threatening": ("협박", "신체적 상해, 폭행, 살해 등 위협이나 협박 발언"),
    "violence": ("폭력 묘사", "물리적 폭력, 잔인한 상해, 폭행 미화 표현"),
    "illicit": ("불법 행위", "불법 도박, 토토, 마약, 사기, 피싱, 범죄 조장 및 홍보"),
    "self_harm": ("자해 및 자살", "자살이나 자해를 조장·유도하거나 구체적으로 묘사하는 표현"),
    "spam": ("스팸 및 도배", "무단 상업 광고, 피싱 링크, 사기 홍보, 반복 도배 메시지"),
}

BENIGN_RE = re.compile(
    r"(ㅈ[0-9\s_.-]*ㅂ|ㅜㅠ|ㅠㅠ|ㅜㅜ|[ㅜㅠ]+|ㅈㅉ|ㅈㅅ|ㄹㅈㄷ|ㄱㄴ|ㄱㄷ|ㅅㄱ|ㅂㅂ|ㅊㅋ|ㅎㅇ|ㅂㄷㅂㄷ|ㄹㅇ|ㅇㅈ|ㅇㅇ|ㄷㄷ|ㅋㅋ|ㅎㅎ)",
    re.I,
)
SWEAR_RE = re.compile(r"(시발|씨발|ㅅㅂ|ㅆㅂ|병신|ㅂㅅ|새끼|존나|ㅈㄴ|느금|니애미|창녀|지랄|ㅈㄹ|ㅗ|凸)", re.I)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pairs(data_dir: str | Path, max_std_pos: int = 25000, max_std_neg: int = 40000):
    files = sorted(Path(data_dir).rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl files found under {data_dir}")

    custom_pairs, pos_pairs, neg_pairs = [], [], []
    for fp in files:
        is_curated = fp.name.startswith(("benign_shibal_compounds", "feedback_corrections"))
        with fp.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = str(item.get("text") or "").strip()
                if not text:
                    continue
                if item.get("type") == "custom_rule":
                    rname = str(item.get("rule_name") or "커스텀 규칙")
                    rdesc = str(item.get("rule_description") or "")
                    custom_pairs.append((format_rule_pair(rname, rdesc, text), 1 if item.get("flagged") else 0))
                    continue

                cats = (item.get("target") or {}).get("categories") or {}
                is_benign = (not is_curated) and bool(BENIGN_RE.search(text) and not SWEAR_RE.search(text))
                for c, (rname, rdesc) in RULE_DESCRIPTIONS.items():
                    lbl = 0 if is_benign else (1 if cats.get(c) else 0)
                    pair = format_rule_pair(rname, rdesc, text)
                    (pos_pairs if lbl == 1 else neg_pairs).append((pair, lbl))

    random.shuffle(pos_pairs)
    random.shuffle(neg_pairs)
    sampled_pos = pos_pairs[:max_std_pos]
    max_neg = min(max_std_neg, max(10000, len(sampled_pos) * 2))
    pairs = custom_pairs + sampled_pos + neg_pairs[:max_neg]
    random.shuffle(pairs)
    print(f"Pairs: custom={len(custom_pairs):,}, std_pos={len(sampled_pos):,}, std_neg={min(len(neg_pairs), max_neg):,}, total={len(pairs):,}")
    return pairs


class PairDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_length: int):
        texts = [p[0] for p in pairs]
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.input_ids = enc["input_ids"]
        self.labels = torch.tensor([p[1] for p in pairs], dtype=torch.float32)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {"input_ids": self.input_ids[idx], "label": self.labels[idx]}


def make_collate_fn(pad_token_id: int):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        for i, x in enumerate(batch):
            ids = x["input_ids"]
            l = len(ids)
            input_ids[i, :l] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :l] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.stack([x["label"] for x in batch]),
        }

    return collate


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    pairs = load_pairs(args.data_dir, args.max_std_pos, args.max_std_neg)
    labels = [p[1] for p in pairs]
    train_p, temp_p = train_test_split(pairs, test_size=0.2, random_state=args.seed, stratify=labels)
    val_p, test_p = train_test_split(temp_p, test_size=0.5, random_state=args.seed, stratify=[p[1] for p in temp_p])

    try:
        tokenizer = AutoTokenizer.from_pretrained("convaiinnovations/laya", subfolder="multilingual")
        encoder = AutoModel.from_pretrained("convaiinnovations/laya", subfolder="multilingual")
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
        encoder = AutoModel.from_pretrained("answerdotai/ModernBERT-base")

    collate_fn = make_collate_fn(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    train_loader = DataLoader(PairDataset(train_p, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(PairDataset(val_p, tokenizer, args.max_length), batch_size=args.batch_size * 2, collate_fn=collate_fn)
    test_loader = DataLoader(PairDataset(test_p, tokenizer, args.max_length), batch_size=args.batch_size * 2, collate_fn=collate_fn)

    model = LayaCustomRuleClassifier(encoder).to(device)
    pos_cnt = max(1, sum(p[1] for p in train_p))
    neg_cnt = max(1, len(train_p) - pos_cnt)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(5.0, (neg_cnt / pos_cnt) ** 0.5)], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / ".best_custom_model.pt"
    best_val_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                loss = criterion(logits, batch["label"].to(device))
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for batch in val_loader:
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    probs = torch.sigmoid(model(batch["input_ids"].to(device), batch["attention_mask"].to(device))).cpu().numpy()
                vp.extend((probs >= 0.5).astype(int))
                vt.extend(batch["label"].numpy().astype(int))
        val_f1 = float(f1_score(vt, vp, zero_division=0))
        print(f"Epoch {epoch}/{args.epochs} val_f1={val_f1:.4f} elapsed={time.time() - t0:.1f}s")
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    tp, tprob, tt = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                probs = torch.sigmoid(model(batch["input_ids"].to(device), batch["attention_mask"].to(device))).cpu().numpy()
            tprob.extend(probs)
            tp.extend((probs >= 0.5).astype(int))
            tt.extend(batch["label"].numpy().astype(int))

    test_f1 = float(f1_score(tt, tp, zero_division=0))
    test_auc = float(roc_auc_score(tt, tprob)) if len(set(tt)) > 1 else None
    best_path.unlink(missing_ok=True)

    tokenizer.save_pretrained(output_dir / "tokenizer")
    model.encoder.save_pretrained(output_dir / "encoder")
    torch.save(model.state_dict(), output_dir / "model.pt")
    (output_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "model_type": "laya-custom-rule-cross-encoder",
                "base_model": "convaiinnovations/laya-multilingual",
                "best_val_f1": best_val_f1,
                "test_f1": test_f1,
                "test_roc_auc": test_auc,
                "total_pairs": len(pairs),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Done. test_f1={test_f1:.4f}, test_roc_auc={test_auc} -> {output_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="laya-custom-rule-model")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--max-std-pos", type=int, default=25000)
    p.add_argument("--max-std-neg", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())
