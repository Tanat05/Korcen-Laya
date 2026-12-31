<div align="center">

# Korcen-Laya

**한국어 유해성 · 욕설 · 혐오 표현 탐지 멀티라벨 AI 모델 (9종 카테고리)**  
*Calibrated Multi-Label Korean Toxicity & Safety Moderation Model*

[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Tanat05%2FKorcen--Laya-FFD21E?style=for-the-badge)](https://huggingface.co/Tanat05/Korcen-Laya)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook%20v55-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/tanat05/korcen-laya)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f?style=for-the-badge)](./LICENSE)
[![Backbone](https://img.shields.io/badge/ModernBERT-322M-blue?style=for-the-badge)](https://huggingface.co/convaiinnovations/laya-multilingual)

**8개 공개 데이터셋 10,000건 벤치마크 1위 (`F1 79.2%` · `Accuracy 78.7%` · `Recall 81.1%`)**  
실제 디스코드 커뮤니티 봇(15,000+ 서버)에서 실시간 채팅 검열에 운영 중인 오픈소스 모델입니다.

</div>

---

## 왜 Korcen-Laya인가?

| 비교 항목 | 특징 |
| :--- | :--- |
| **1위 벤치마크 성능** | `UnSmile`, `K-MHaS`, `K-HATERS`, `KOLD`, `BEEP!`, `APEACH`, `ZIZUN`, `2runo` **10,000건 균형 평가 1위/9종 (`F1 79.2%`)** |
| **9개 카테고리 동시 탐지** | 욕설·혐오·스팸·불법·폭력·자해·성적·위협·아동 성착취 + 종합 `flagged` 점수 |
| **대폭 성장한 성능** | `v44` (`F1 49.8%`, 7위/9) → **`v55` (`F1 79.2%`, 1위/9, `+29.4%p`)** |
| **CPU 환경 운영 가능** | 8코어 ARM64 Linux CPU (`FP32`, 6 threads) 기준 **평균 157.7ms / 메시지** |
| **자유로운 오픈소스** | 코드·가중치 모두 **Apache 2.0** (상업적 사용·수정·재배포 가능) |

---

## 3줄 빠른 시작 (Quick Start)

```bash
git clone https://github.com/Tanat05/Korcen-Laya.git && cd Korcen-Laya
python -m pip install -r requirements.txt
```

```python
from huggingface_hub import snapshot_download
from predict import predict

model_dir = snapshot_download(repo_id="Tanat05/Korcen-Laya", local_dir="./model/korcen-laya")
# 실서비스 채팅(~3-4% 유해율) 기본 권장값: threshold=0.70
print(predict(model_dir, "테스트할 한국어 문장을 입력하세요", threshold=0.70))
```

### CLI 사용

```bash
# calibrated_thresholds.json 자동 로드
python predict.py model/korcen-laya "이 문장을 분류해 주세요"

# 실서비스 권장 설정 (오탐 완화)
python predict.py model/korcen-laya "이 문장을 분류해 주세요" --threshold 0.70 --decision-mode max_non_spam
```

---

## 9개 모델 공개 벤치마크 (10,000건 · 8개 데이터셋)

Zero-leakage 균형 평가 (**정상 5,000 + 유해 5,000**, 각 데이터셋 1,250건 · **공개 벤치마크 데이터셋**: [Hugging Face](https://huggingface.co/datasets/Tanat05/korcen-laya-korean-toxicity-benchmark) · [Kaggle](https://www.kaggle.com/datasets/tanat05/korcen-laya-korean-toxicity-benchmark), 행 단위 출처·원 라이선스 표기, CC-BY-SA-4.0):

| 순위 | 모델 | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | FPR (오탐 %) | Latency (ms) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **`Korcen-Laya (v55)`** | **78.7** | **77.5** | **81.1** | **79.2** | **23.6** | **21.77** |
| 2 | `Smilegate UnSmile (KcELECTRA)` | 77.4 | 80.4 | 72.6 | 76.3 | 17.7 | 10.33 |
| 3 | `HateScore (RoBERTa)` | 77.0 | 88.1 | 62.6 | 73.2 | 8.5 | 8.76 |
| 4 | `Korcen-ML (VDCNN)` | 71.2 | 70.3 | 73.3 | 71.8 | 30.9 | 66.31 |
| 5 | `Beomi HateSpeech (KcBERT)` | 60.0 | 55.6 | 99.6 | 71.3 | 79.7 | 9.05 |
| 6 | `2tle Curse Detection (KcELECTRA)` | 76.1 | 90.0 | 58.7 | 71.1 | 6.5 | 8.63 |
| 7 | `Korcen (Rule-based)` | 63.4 | 95.3 | 28.1 | 43.4 | 1.4 | 0.13 |
| 8 | `Original Laya (Base)` | 61.7 | 85.2 | 28.2 | 42.4 | 4.9 | 27.83 |
| 9 | `Heuristic (Regex/Jamo)` | 58.6 | 95.7 | 18.0 | 30.3 | 0.8 | 0.00 |

<details>
<summary><b>데이터셋별 정확도 & 내부 테스트 ROC-AUC 상세 보기</b></summary>

### 데이터셋별 정확도 (Dataset-by-Dataset Accuracy)

| Dataset | Samples | Korcen | Korcen-ML | UnSmile | Beomi | 2tle Curse | HateScore | Base Laya | **Korcen-Laya (`v55`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `APEACH` | 1,250 | 62.5% | 71.2% | 78.5% | 56.6% | 74.5% | 77.8% | 61.2% | **79.4%** |
| `KOLD` | 1,250 | 53.4% | 64.0% | 71.5% | 64.3% | 63.0% | 66.3% | 58.5% | **75.2%** |
| `K-MHaS` | 1,250 | 63.8% | 72.4% | 76.6% | 57.8% | 77.0% | 82.6% | 60.6% | **77.8%** |
| `UnSmile` | 1,250 | 68.3% | 72.6% | 84.5% | 56.2% | 78.2% | 87.4% | 65.2% | **79.8%** |
| `BEEP!` | 1,250 | 54.5% | 67.3% | 70.4% | 70.6% | 64.1% | 64.3% | 57.6% | **72.8%** |
| `K-HATERS` | 1,250 | 55.7% | 64.1% | 72.6% | 56.4% | 71.5% | 66.2% | 56.7% | **75.4%** |
| `ZIZUN` | 1,250 | 74.4% | 79.1% | 85.2% | 61.7% | 90.1% | 90.2% | 69.2% | **87.4%** |
| `2runo` | 1,250 | 74.3% | 78.8% | 80.1% | 55.8% | 90.7% | 81.6% | 64.2% | **82.1%** |

### 내부 Discord 테스트 (21,664건 · 유해 4.2%) 카테고리별 ROC-AUC

| Category | 범위 | ROC-AUC |
| :--- | :--- | ---: |
| `spam` | 광고, 초대 스팸, 피싱 | `0.9909` |
| `illicit` | 불법 도박, 마약, 사기 | `0.9856` |
| `threatening` | 살해·신체 협박 | `0.9818` |
| `harassment` | 욕설, 비하, 패드립, 인신공격 | `0.9705` |
| `violence` | 폭력 조장 및 묘사 | `0.9556` |
| `self_harm` | 자해·자살 언급 및 조장 | `0.9546` |
| `hate` | 보호 대상 집단 혐오 표현 | `0.9238` |
| `sexual` | 음란·성적 표현 | `0.8798` |
| `sexual_minors` | 아동·청소년 성착취 관련 | `0.8228` |

</details>

---

## 실서비스 임계값 가이드

`v55` 보정 임계값(`0.37` / `0.55`)은 ~48% 유해 비율의 균형 검증셋 기준입니다. 실제 커뮤니티 채팅(~3–4% 유해)에서는 아래 기준을 권장합니다.

- **엄격 (`0.55`)**: 탐지율 우선 (관리자 검토 큐 병행 권장)
- **기본 (`0.70`)**: 실서비스 기본 권장값
- **완화 (`0.85`)**: 오탐 최소화 (자동 제재용)

---

## 모델 구조 및 학습 파이프라인

- **Backbone**: [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual) (ModernBERT 322M, 256k vocab)
- **Dual Heads**: Attention-masked mean pooling → **9-Class Multi-Label Head** + **Consolidated Flagged Head**
- **Training (`v55`)**: Balanced Discord downsampling + Zero-leakage official `train` split augmentation (`UnSmile`, `K-MHaS`, `K-HATERS`, 총 `65,109`건) + Class-weighted `BCEWithLogitsLoss` + LLRD + R-Drop + Warmup-EMA + Dynamic padding
- **CPU Latency (`batch_size=1`)**: ARM64 8-core (`FP32`, SDPA, 6 threads) 평균 **157.70 ms** (`p50`: 147.88 ms / `p95`: 221.43 ms)

### 저장소 구성
- [`toxicity_model.py`](toxicity_model.py): 모델 정의 및 로더
- [`train.py`](train.py): 로컬 JSONL 파인튜닝 CLI
- [`predict.py`](predict.py): CLI/Python 추론 진입점
- [`requirements.txt`](requirements.txt): 의존성 목록 (Python 3.10+)

### 로컬 재학습
```bash
kaggle datasets download -d tanat05/laya-korean-toxicity-finetune -p data --unzip
python train.py --data-dir data --output-dir laya-korean-toxicity-model
```

---

## 리소스 · 라이선스 · 인용

- **Weights (Hugging Face)**: [`Tanat05/Korcen-Laya`](https://huggingface.co/Tanat05/Korcen-Laya)
- **Training Notebook (Kaggle)**: [`tanat05/korcen-laya`](https://www.kaggle.com/code/tanat05/korcen-laya)
- **Dataset (Kaggle, CC0-1.0)**: [`tanat05/laya-korean-toxicity-finetune`](https://www.kaggle.com/datasets/tanat05/laya-korean-toxicity-finetune)
- **Benchmark Dataset (10K · 8 Datasets, CC-BY-SA-4.0)**: [Hugging Face](https://huggingface.co/datasets/Tanat05/korcen-laya-korean-toxicity-benchmark) · [Kaggle](https://www.kaggle.com/datasets/tanat05/korcen-laya-korean-toxicity-benchmark)
- **License**: [Apache License 2.0](./LICENSE)

```bibtex
@misc{tanat05_korcen_laya_2026,
  author       = {Tanat05},
  title        = {Korcen-Laya: Calibrated Multi-Label Korean Toxicity and Safety Moderation Model},
  year         = {2026},
  howpublished = {\url{https://github.com/Tanat05/Korcen-Laya}}
}
```
