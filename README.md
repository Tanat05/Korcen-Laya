<div align="center">

# Korcen-Laya

**실서비스를 위한 9종 멀티라벨 한국어 유해성 · 혐오 · 욕설 탐지 모델**

[![Hugging Face](https://img.shields.io/badge/🤗%20Model-Tanat05%2FKorcen--Laya-FFD21E?style=flat-square)](https://huggingface.co/Tanat05/Korcen-Laya)
[![Dataset](https://img.shields.io/badge/Benchmark-10K%20%C2%B7%208%20Datasets-4B8BBE?style=flat-square)](https://huggingface.co/datasets/Tanat05/korcen-laya-korean-toxicity-benchmark)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook%20v55-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/tanat05/korcen-laya)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f?style=flat-square)](./LICENSE)

[Quick Start](#quick-start) · [Benchmark](#benchmark) · [Thresholds](#thresholds) · [Architecture](#architecture) · [License](#license)

</div>

---

- **국내외 16개 모델 최상위권**: 10,000건·8개 데이터셋 평가에서 **정확도 2위(`78.7%`) · F1 3위(`79.2%`)**, 최고 글로벌 모델 대비 **`+2.4%p` F1**.
- **낮은 오탐율**: F1 1·2위 국내 모델(`35.5~35.7%`) 대비 **`~12%p` 낮은 오탐율(`23.6%`)**로 실채팅 과차단을 줄임.
- **9개 카테고리 동시 분류**: 욕설·혐오·스팸·불법·폭력·자해·성적·위협·아동 성착취 + 종합 `flagged` 점수.
- **CPU 운영 가능 · Apache 2.0**: ARM64 8코어 CPU 평균 **157.7ms / 메시지**, 상업적 이용 가능 (디스코드 15,000+ 서버 운영 중).

## Quick Start

```bash
git clone https://github.com/Tanat05/Korcen-Laya.git && cd Korcen-Laya
python -m pip install -r requirements.txt
```

```python
from huggingface_hub import snapshot_download
from predict import predict

model_dir = snapshot_download("Tanat05/Korcen-Laya", local_dir="./model/korcen-laya")
result = predict(model_dir, "테스트할 한국어 문장을 입력하세요", threshold=0.70)
print(result)
```

```bash
# CLI (실서비스 권장 설정)
python predict.py ./model/korcen-laya "테스트할 문장" --threshold 0.70 --decision-mode max_non_spam
```

## Benchmark

8개 공개 한국어 데이터셋 균형 평가 (**10,000건**: 정상 5,000 / 유해 5,000, 데이터셋당 1,250건 · F1 순 Top 6).  
데이터셋: [Hugging Face](https://huggingface.co/datasets/Tanat05/korcen-laya-korean-toxicity-benchmark) · [Kaggle](https://www.kaggle.com/datasets/tanat05/korcen-laya-korean-toxicity-benchmark) (`CC-BY-SA-4.0`) | 평가 노트북: [Kaggle](https://www.kaggle.com/code/tanat05/korcen-laya-extended-benchmark)

| Rank | Model | Region | Acc | Precision | Recall | **F1** | FPR | Latency |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Sep-WH HateSpeech (KcELECTRA)` | KR | 79.4 | 72.6 | 94.6 | 82.1 | 35.7 | 7.81 ms |
| 2 | `Beomi HateSpeech Multi-label (KcBERT)` | KR | 77.8 | 71.9 | 91.1 | 80.4 | 35.5 | 7.65 ms |
| **3** | **`Korcen-Laya (v55)`** | **KR** | **78.7** | **77.5** | **81.1** | **79.2** | **23.6** | **21.77 ms** |
| 4 | `TextDetox (XLM-R Large v2)` | Global | 76.7 | 76.5 | 77.1 | 76.8 | 23.7 | 14.48 ms |
| 5 | `Smilegate UnSmile (KcELECTRA)` | KR | 77.4 | 80.4 | 72.6 | 76.3 | 17.7 | 10.33 ms |
| 6 | `HateScore (RoBERTa)` | KR | 77.0 | 88.1 | 62.6 | 73.2 | 8.5 | 8.76 ms |

> `Korcen-Laya (v55)`는 1·2위 대비 **오탐율(FPR)을 ~12%p 낮추면서도 정확도 2위(`78.7%`)**를 기록하며, `Original Laya (Base)` 대비 **`+36.8%p` F1** (`42.4% → 79.2%`) 향상되었습니다.

<details>
<summary><b>전체 16개 모델 비교 · 데이터셋별 정확도 · 내부 ROC-AUC 보기</b></summary>

### 전체 16개 모델 (10,000건 · F1 순)

| Rank | Model | Region | Acc | Precision | Recall | F1 | FPR | Latency |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Sep-WH HateSpeech (KcELECTRA)` | KR | 79.4 | 72.6 | 94.6 | 82.1 | 35.7 | 7.81 ms |
| 2 | `Beomi HateSpeech Multi-label (KcBERT)` | KR | 77.8 | 71.9 | 91.1 | 80.4 | 35.5 | 7.65 ms |
| **3** | **`Korcen-Laya (v55)`** | **KR** | **78.7** | **77.5** | **81.1** | **79.2** | **23.6** | **21.77 ms** |
| 4 | `TextDetox (XLM-R Large v2)` | Global | 76.7 | 76.5 | 77.1 | 76.8 | 23.7 | 14.48 ms |
| 5 | `Smilegate UnSmile (KcELECTRA)` | KR | 77.4 | 80.4 | 72.6 | 76.3 | 17.7 | 10.33 ms |
| 6 | `HateScore (RoBERTa)` | KR | 77.0 | 88.1 | 62.6 | 73.2 | 8.5 | 8.76 ms |
| 7 | `Korcen-ML (VDCNN)` | KR | 71.2 | 70.3 | 73.3 | 71.8 | 30.9 | 66.31 ms |
| 8 | `Beomi HateSpeech (KcBERT)` | KR | 60.0 | 55.6 | 99.6 | 71.3 | 79.7 | 9.05 ms |
| 9 | `2tle Curse Detection (KcELECTRA)` | KR | 76.1 | 90.0 | 58.7 | 71.1 | 6.5 | 8.63 ms |
| 10 | `TextDetox (mBERT)` | Global | 64.2 | 78.6 | 39.1 | 52.2 | 10.6 | 7.72 ms |
| 11 | `Korcen (Rule-based)` | KR | 63.4 | 95.3 | 28.1 | 43.4 | 1.4 | 0.13 ms |
| 12 | `Original Laya (Base)` | Global | 61.7 | 85.2 | 28.2 | 42.4 | 4.9 | 27.83 ms |
| 13 | `Horizon-Labs (Multilingual Base)` | Global | 60.2 | 89.1 | 23.3 | 36.9 | 2.9 | 18.14 ms |
| 14 | `Heuristic (Regex/Jamo)` | KR | 58.6 | 95.7 | 18.0 | 30.3 | 0.8 | 0.00 ms |
| 15 | `CitizenLab (mDistilBERT)` | Global | 50.2 | 60.7 | 1.4 | 2.7 | 0.9 | 4.25 ms |
| 16 | `Detoxify Multilingual (XLM-R)` | Global | 50.1 | 54.8 | 1.4 | 2.7 | 1.1 | 8.05 ms |

*비교 모델은 기본 임계값 `0.50`, `Korcen-Laya`는 `v55` 보정 임계값 기준. `Detoxify`·`CitizenLab`은 한국어 점수 분포가 낮아 `0.50` 기준 재현율이 낮게 측정됨.*

### 데이터셋별 정확도 (`1,250`건 / 세트)

| Dataset | **`Korcen-Laya (v55)`** | UnSmile | HateScore | Korcen-ML | 2tle Curse | Korcen | Beomi | Base Laya |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `APEACH` | **79.4%** | 78.5% | 77.8% | 71.2% | 74.5% | 62.5% | 56.6% | 61.2% |
| `KOLD` | **75.2%** | 71.5% | 66.3% | 64.0% | 63.0% | 53.4% | 64.3% | 58.5% |
| `K-MHaS` | **77.8%** | 76.6% | 82.6% | 72.4% | 77.0% | 63.8% | 57.8% | 60.6% |
| `UnSmile` | **79.8%** | 84.5% | 87.4% | 72.6% | 78.2% | 68.3% | 56.2% | 65.2% |
| `BEEP!` | **72.8%** | 70.4% | 64.3% | 67.3% | 64.1% | 54.5% | 70.6% | 57.6% |
| `K-HATERS` | **75.4%** | 72.6% | 66.2% | 64.1% | 71.5% | 55.7% | 56.4% | 56.7% |
| `ZIZUN` | **87.4%** | 85.2% | 90.2% | 79.1% | 90.1% | 74.4% | 61.7% | 69.2% |
| `2runo` | **82.1%** | 80.1% | 81.6% | 78.8% | 90.7% | 74.3% | 55.8% | 64.2% |

### 내부 Discord 테스트 ROC-AUC (`v55`, 21,664건 · 유해 4.2%)

`spam` `0.9909` · `illicit` `0.9856` · `threatening` `0.9818` · `harassment` `0.9705` · `violence` `0.9556` · `self_harm` `0.9546` · `hate` `0.9238` · `sexual` `0.8798` · `sexual_minors` `0.8228`

</details>

## Thresholds

실제 커뮤니티 채팅(~3–4% 유해율)에서는 보정 임계값(`0.37` / `0.55`) 대신 아래 값을 권장합니다.

| Mode | Threshold | 권장 용도 |
| :--- | :---: | :--- |
| Strict | `0.55` | 탐지율 우선 (검토 큐 병행) |
| **Normal (Default)** | **`0.70`** | **실서비스 기본값 — 탐지·오탐 균형** |
| Lenient | `0.85` | 오탐 최소화 (자동 제재용) |

## Architecture

- **Specs**: [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual) (ModernBERT 322M, 256k vocab) · Dual Heads (9-class multi-label + `flagged`) · Trained on `65,109` samples (Discord + `UnSmile`, `K-MHaS`, `K-HATERS` train splits; `BCEWithLogitsLoss`, LLRD, R-Drop, Warmup-EMA) · CPU avg `157.70 ms` (`p50` 147.88 / `p95` 221.43 ms, ARM64 8-core `FP32` SDPA).
- **Labels (9)**: `harassment` · `hate` · `spam` · `illicit` · `violence` · `self_harm` · `sexual` · `threatening` · `sexual_minors`
- **Limitations**: `"배고파 죽겠다"`, `"미친 듯이 공부했다"`, `"시발역"` 등 과장·유사 표현에서 오탐이 발생할 수 있습니다. 영구 제재 등 불가역 조치에는 단일 점수 단독 사용을 피하고 도메인별 임계값을 조정하세요.

```bash
# 로컬 재학습 (fine-tuning dataset: CC0-1.0)
kaggle datasets download -d tanat05/laya-korean-toxicity-finetune -p data --unzip
python train.py --data-dir data --output-dir laya-korean-toxicity-model
```

## License

- **Code & Weights**: [Apache License 2.0](./LICENSE) · **Weights**: [Hugging Face](https://huggingface.co/Tanat05/Korcen-Laya) · **Fine-tune Data**: [Kaggle (`CC0-1.0`)](https://www.kaggle.com/datasets/tanat05/laya-korean-toxicity-finetune) · **Benchmark Data**: [HF](https://huggingface.co/datasets/Tanat05/korcen-laya-korean-toxicity-benchmark) / [Kaggle (`CC-BY-SA-4.0`)](https://www.kaggle.com/datasets/tanat05/korcen-laya-korean-toxicity-benchmark)

```bibtex
@misc{tanat05_korcen_laya_2026,
  author       = {Tanat05},
  title        = {Korcen-Laya: Calibrated Multi-Label Korean Toxicity and Safety Moderation Model},
  year         = {2026},
  howpublished = {\url{https://github.com/Tanat05/Korcen-Laya}}
}
```
