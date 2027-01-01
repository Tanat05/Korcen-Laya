from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


def format_rule_pair(rule_name: str, rule_description: str, text: str) -> str:
    return f"[규칙] {rule_name.strip()}: {rule_description.strip()}\n[메시지] {text.strip()}"


class LayaCustomRuleClassifier(nn.Module):
    """Rule-conditioned cross-encoder binary classifier built on Laya Multilingual (ModernBERT 322M)."""

    def __init__(self, encoder, dropout: float = 0.2):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden_states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        pooled = self.dropout((hidden_states * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9))
        return self.head(pooled).squeeze(-1)


def load_custom_rule_model(model_dir: str | Path, device: str | None = None):
    model_path = Path(model_dir)
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(str(model_path / "tokenizer"))
    encoder = AutoModel.from_pretrained(str(model_path / "encoder"))
    model = LayaCustomRuleClassifier(encoder)
    state = torch.load(str(model_path / "model.pt"), map_location=target_device, weights_only=True)
    model.load_state_dict(state)
    model.to(target_device)
    model.eval()
    return model, tokenizer, target_device
