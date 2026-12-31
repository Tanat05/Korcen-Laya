<div align="center">

# Korcen-Laya

**한국어 유해성 · 욕설 · 혐오 표현 탐지 멀티라벨 AI 모델 (9종 카테고리)**  
*Calibrated Multi-Label Korean Toxicity & Safety Moderation Model*

[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Tanat05%2FKorcen--Laya-FFD21E?style=for-the-badge)](https://huggingface.co/Tanat05/Korcen-Laya)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook%20v55-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/tanat05/korcen-laya)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f?style=for-the-badge)](./LICENSE)
[![Backbone](https://img.shields.io/badge/ModernBERT-322M-blue?style=for-the-badge)](https://huggingface.co/convaiinnovations/laya-multilingual)

**국내외 16개 모델 · 8개 데이터셋 10,000건 벤치마크: 정확도 2위 (`78.7%`) · F1 3위 (`79.2%`) · 글로벌 다국어 모델 전체 압도**  
실제 디스코드 커뮤니티 봇(15,000+ 서버)에서 실시간 채팅 검열에 운영 중인 오픈소스 모델입니다.

</div>

---

## 왜 Korcen-Laya인가?

| 비교 항목 | 특징 |
| :--- | :--- |
| **국내외 최상위 성능** | 16개 국내외 모델 **10,000건 평가: 정확도 2위(`78.7%`) · F1 3위(`79.2%`)**, 최고 글로벌 모델(`TextDetox XLM-R Large v2`, `76.8%`) 대비 **`+2.4%p`**, 상위 국내 모델(`35.5~35.7%`) 대비 **`12%p` 낮은 오탐율(`23.6%`)** |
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

## 16개 국내외 모델 공개 벤치마크 (10,000건 · 8개 데이터셋)

균형 평가 (**정상 5,000 + 유해 5,000**, 각 데이터셋 1,250건 · **공개 벤치마크 데이터셋**: [Hugging Face](https://huggingface.co/datasets/Tanat05/korcen-laya-korean-toxicity-benchmark) · [Kaggle](https://www.kaggle.com/datasets/tanat05/korcen-laya-korean-toxicity-benchmark), 행 단위 출처·원 라이선스 표기, CC-BY-SA-4.0 · 확장 평가 노트북: [Kaggle](https://www.kaggle.com/code/tanat05/korcen-laya-extended-benchmark)):

| 순위 | 모델 | 구분 | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | FPR (오탐 %) | Latency (ms) |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Sep-WH HateSpeech (KcELECTRA)` | KR | 79.4 | 72.6 | 94.6 | 82.1 | 35.7 | 7.81 |
| 2 | `Beomi HateSpeech Multi-label (KcBERT)` | KR | 77.8 | 71.9 | 91.1 | 80.4 | 35.5 | 7.65 |
| **3** | **`Korcen-Laya (v55)`** | **KR** | **78.7** | **77.5** | **81.1** | **79.2** | **23.6** | **21.77** |
| 4 | `TextDetox (XLM-R Large v2)` | Global | 76.7 | 76.5 | 77.1 | 76.8 | 23.7 | 14.48 |
| 5 | `Smilegate UnSmile (KcELECTRA)` | KR | 77.4 | 80.4 | 72.6 | 76.3 | 17.7 | 10.33 |
| 6 | `HateScore (RoBERTa)` | KR | 77.0 | 88.1 | 62.6 | 73.2 | 8.5 | 8.76 |
| 7 | `Korcen-ML (VDCNN)` | KR | 71.2 | 70.3 | 73.3 | 71.8 | 30.9 | 66.31 |
| 8 | `Beomi HateSpeech (KcBERT)` | KR | 60.0 | 55.6 | 99.6 | 71.3 | 79.7 | 9.05 |
| 9 | `2tle Curse Detection (KcELECTRA)` | KR | 76.1 | 90.0 | 58.7 | 71.1 | 6.5 | 8.63 |
| 10 | `TextDetox (mBERT)` | Global | 64.2 | 78.6 | 39.1 | 52.2 | 10.6 | 7.72 |
| 11 | `Korcen (Rule-based)` | KR | 63.4 | 95.3 | 28.1 | 43.4 | 1.4 | 0.13 |
| 12 | `Original Laya (Base)` | Global | 61.7 | 85.2 | 28.2 | 42.4 | 4.9 | 27.83 |
| 13 | `Horizon-Labs (Multilingual Base)` | Global | 60.2 | 89.1 | 23.3 | 36.9 | 2.9 | 18.14 |
| 14 | `Heuristic (Regex/Jamo)` | KR | 58.6 | 95.7 | 18.0 | 30.3 | 0.8 | 0.00 |
| 15 | `CitizenLab (mDistilBERT)` | Global | 50.2 | 60.7 | 1.4 | 2.7 | 0.9 | 4.25 |
| 16 | `Detoxify Multilingual (XLM-R)` | Global | 50.1 | 54.8 | 1.4 | 2.7 | 1.1 | 8.05 |

> **해석 포인트**: 상위 1·2위 국내 모델(`Sep-WH`, `Beomi Multi-label`)은 `BEEP!` 등에서 높은 재현율을 보이나 **오탐율(FPR)이 35% 이상**으로 실서비스에서는 정상 채팅이 과도하게 차단됩니다. **`Korcen-Laya (v55)`는 78.7% 정확도(전체 2위)와 23.6% 오탐율**로 탐지·오탐 균형이 가장 우수하며, 글로벌 다국어 모델(`TextDetox`, `Horizon-Labs`, `CitizenLab`, `Detoxify`) 전체를 상회합니다. *(추가 7종은 기본 임계값 0.50 기준, `Korcen-Laya`는 `v55` 보정 임계값 적용; `Detoxify`·`CitizenLab`은 한국어 저점 분포로 0.50 기준 재현율이 낮게 측정됨)*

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
