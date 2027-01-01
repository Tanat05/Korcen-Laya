<div align="center">

# Korcen-Laya Custom Rule

**서버별 사용자 정의 규칙(`[규칙] + [메시지]`)을 이해해 위반 여부를 판별하는 한국어 Cross-Encoder 모델**

[![Hugging Face](https://img.shields.io/badge/🤗%20Model-Tanat05%2FKorcen--Laya--Custom--Rule-FFD21E?style=flat-square)](https://huggingface.co/Tanat05/Korcen-Laya-Custom-Rule)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook%20v10-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/tanat05/korcen-laya-custom-rule)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f?style=flat-square)](../LICENSE)

[Quick Start](#quick-start) · [Input Format](#input-format) · [Benchmark](#benchmark) · [License](#license)

</div>

---

- **규칙 조건부 판별**: 고정된 9개 카테고리 대신 서버 운영자가 작성한 **임의의 규칙 설명**에 대해 위반 여부(`0`~`1`)를 계산.
- **실서비스 데이터 + 표준 9규칙 결합**: 실제 디스코드 운영 커스텀 규칙 로그(`custom_rule`)와 표준 9대 유해 카테고리 쌍을 결합해 주기적으로 재학습.
- **3-Track 벤치마크**: 미학습 규칙 10종(Track A), 교차 규칙 반사실 특이도(Track B), 실운영 홀드아웃(Track C) 자동 평가.
- **주기적 자동 학습**: 매주 일요일 22:00 UTC Kaggle Tesla T4 자동 실행(`v10+`).

## Quick Start

```bash
git clone https://github.com/Tanat05/Korcen-Laya.git && cd Korcen-Laya/custom_rule
python -m pip install -r ../requirements.txt
```

```python
from predict import predict_custom_rule

result = predict_custom_rule(
    model_dir="./laya-custom-rule-model",
    rule_name="반말 금지",
    rule_description="모든 채팅은 반드시 존댓말로 작성해야 하며 반말은 금지합니다.",
    text="야 너 지금 뭐하냐",
    threshold=0.50,
)
print(result)
# {'rule_name': '반말 금지', 'text': '야 너 지금 뭐하냐', 'score': ..., 'threshold': 0.5, 'flagged': True}
```

```bash
# CLI
python predict.py ./laya-custom-rule-model \
  --rule-name "반말 금지" \
  --rule-desc "모든 채팅은 반드시 존댓말로 작성해야 합니다." \
  --text "야 너 지금 뭐하냐"
```

## Input Format

```text
[규칙] {rule_name}: {rule_description}
[메시지] {message_text}
```

- **Backbone**: [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual) (ModernBERT 322M)
- **Head**: Mean pooling → `Linear(h, 128) → GELU → Dropout → Linear(128, 1)` (binary logit)
- **Training (`v10`)**: Pre-tokenized dynamic padding, class-weighted `BCEWithLogitsLoss`, AMP `GradScaler` guard, curated/feedback label preservation (`benign_shibal_compounds*`, `feedback_corrections*`).

## Benchmark

Kaggle 노트북 [`tanat05/korcen-laya-custom-rule`](https://www.kaggle.com/code/tanat05/korcen-laya-custom-rule) 실행 시 3개 트랙으로 자동 측정됩니다:

| Track | 구성 | 평가 목표 |
| :--- | :--- | :--- |
| **Track A** | 미학습 실전 디스코드 규칙 10종 × 20건 (`200`건 균형) | 새로운 규칙에 대한 Zero-Shot 일반화 |
| **Track B** | 교차 규칙 반사실(Counterfactual) 쌍 (`100`건, 전부 정상) | 규칙 무시 과차단 여부(특이도) 검증 |
| **Track C** | 운영 `custom_rule` Held-out 분할 | 실서비스 커스텀 규칙 분포 성능 |

> *현재 `v10` GPU 학습이 Kaggle에서 진행 중이며, 완료 후 가중치와 실측 벤치마크 수치가 업데이트됩니다.*

## License

- **Code**: [Apache License 2.0](../LICENSE) · **Base Model**: [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual) (Apache-2.0) · **Main Model**: [`Tanat05/Korcen-Laya`](https://huggingface.co/Tanat05/Korcen-Laya) · **Training Data**: Private (비공개)
