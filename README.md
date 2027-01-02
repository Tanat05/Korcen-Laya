<div align="center">

# Korcen-Laya

**실서비스를 위한 9종 멀티라벨 한국어 유해성 · 혐오 · 욕설 탐지 모델**

[![Hugging Face](https://img.shields.io/badge/🤗%20Model-Tanat05%2FKorcen--Laya-FFD21E?style=flat-square)](https://huggingface.co/Tanat05/Korcen-Laya)
[![Dataset](https://img.shields.io/badge/Benchmark-50K%20%C2%B7%2014%20Datasets-4B8BBE?style=flat-square)](https://huggingface.co/datasets/Tanat05/korcen-laya-korean-toxicity-benchmark)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook%20v58-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/tanat05/korcen-laya)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f?style=flat-square)](https://github.com/Tanat05/Korcen-Laya/blob/main/LICENSE)

[Quick Start](#quick-start) · [Benchmark](#benchmark) · [Thresholds](#thresholds) · [Architecture](#architecture) · [License](#license)

</div>

---

- **Leak-Free 보정 기준 MCC 1위 · 정확도 공동 1위**: 학습 데이터 유출이 확인된 5개 모델에서 유출 셋을 제외한 23개 모델 비교에서 `Korcen-Laya (v58, @0.70 Prod)`가 **MCC `0.515` (1위)** · **Accuracy `74.91%` (공동 1위)** 달성.
- **Calibrated 운영점 F1 2위 · 낮은 오탐율**: `Korcen-Laya (v58, Calibrated)`가 **F1 `75.62%` (2위)** · **PR-AUC `84.72%`** · **Brier `0.1772`** 기록, `@0.70 Prod` 오탐율은 **`FPR 12.27%`** (`Sep-WH` `35.28%` 대비 **`-23.01%p`**).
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

14개 공개 한국어 데이터셋 균형 평가 (**50,000건**: 정상 25,000 / 유해 25,000, 전역 중복 제거 · 최소-최대 공정 워터필링 `seed=42`).  
데이터셋: [Hugging Face](https://huggingface.co/datasets/Tanat05/korcen-laya-korean-toxicity-benchmark) · [Kaggle](https://www.kaggle.com/datasets/tanat05/korcen-laya-korean-toxicity-benchmark) (`CC-BY-NC-SA-4.0`) | 평가 노트북: [Kaggle v4](https://www.kaggle.com/code/tanat05/korcen-laya-50k-14-dataset-benchmark)

### Leak-Free 보정 리더보드 (Top 9)

> `Korcen-Laya (v58)`을 맨 위에 고정하고, 각 열의 **최고 점수만 굵게** 표시했습니다.

| Model | Region | Eval Set | Acc | Prec | Rec | F1 | FPR | MCC | Latency |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Korcen-Laya (v58, Calibrated)` | KR (Ours) | All 14 | 74.82 | 73.28 | 78.12 | 75.62 | 28.48 | 0.497 | 16.54 ms |
| `Korcen-Laya (v58, @0.70 Prod)` | KR (Ours) | All 14 | **74.91** | 83.50 | 62.10 | 71.23 | 12.27 | **0.515** | 16.54 ms |
| `Sep-WH HateSpeech (KcELECTRA)` | KR | 13 (excl. BEEP!) | 74.85 | 71.06 | **84.76** | **77.31** | 35.28 | 0.506 | 8.01 ms |
| `KcBERT-Large UnSmile` | KR | All 14 | **74.91** | 73.94 | 76.95 | 75.41 | 27.13 | 0.499 | 14.97 ms |
| `Beomi Multi-label (KcBERT)` | KR | 13 (excl. BEEP!) | 71.68 | 68.67 | 80.88 | 74.28 | 37.71 | 0.440 | 8.25 ms |
| `TextDetox (XLM-R Large v2)` | Global | All 14 | 74.26 | 76.12 | 70.70 | 73.31 | 22.18 | 0.486 | 14.91 ms |
| `Smilegate UnSmile` | KR | All 14 | 73.30 | 78.08 | 64.79 | 70.81 | 18.19 | 0.473 | 8.06 ms |
| `HateScore (KcELECTRA)` | KR | 13 (excl. HateScore) | 71.70 | 86.11 | 53.96 | 66.35 | 9.31 | 0.477 | 7.95 ms |
| `2tle Curse-Detection` | KR | 13 (excl. 2runo) | 70.30 | **87.83** | 47.88 | 61.97 | **6.78** | 0.460 | **7.82 ms** |

> **공정 보정 기준**: 학습 셋(`train`/단일 파일)과 평가 벤치마크 간 **실제 행 누수**가 확인된 5개 모델(`Sep-WH`, `Beomi Multi-label`, `Beomi HateSpeech` → `BEEP!` 제외; `HateScore` → `HateScore` 제외; `2tle` → `2runo` 제외)만 해당 유출 데이터셋을 제외해 재집계했습니다. `Korcen-Laya`는 `UnSmile`·`K-MHaS`·`K-HATERS`의 공식 `train` 스플릿만 학습에 사용하고 벤치마크는 분리된 `valid`/`test` 스플릿만 사용하므로 14개 전체(`50,000건`)로 평가되었습니다.

![50K Leak-Free Benchmark Ranking](./assets/benchmark_50k_ranking.png)

<details>
<summary><b>전체 23개 모델 Leak-Free 비교 · 원본 50K 확장 지표 · 14개 데이터셋별 정확도 · 히트맵 · 내부 ROC-AUC 보기</b></summary>

### 1. 전체 23개 모델 (Leak-Free 보정 기준 · F1 순)

| Model | Region | Eval Set | Acc | Prec | Rec | F1 | FPR | MCC | Latency |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Korcen-Laya (v58, Calibrated)` | KR (Ours) | All 14 | 74.82 | 73.28 | 78.12 | 75.62 | 28.48 | 0.497 | 16.54 ms |
| `Korcen-Laya (v58, @0.70 Prod)` | KR (Ours) | All 14 | **74.91** | 83.50 | 62.10 | 71.23 | 12.27 | **0.515** | 16.54 ms |
| `Sep-WH HateSpeech (KcELECTRA)` | KR | 13 (excl. BEEP!) | 74.85 | 71.06 | 84.76 | **77.31** | 35.28 | 0.506 | 8.01 ms |
| `KcBERT-Large UnSmile` | KR | All 14 | **74.91** | 73.94 | 76.95 | 75.41 | 27.13 | 0.499 | 14.97 ms |
| `Beomi Multi-label (KcBERT)` | KR | 13 (excl. BEEP!) | 71.68 | 68.67 | 80.88 | 74.28 | 37.71 | 0.440 | 8.25 ms |
| `TextDetox (XLM-R Large v2)` | Global | All 14 | 74.26 | 76.12 | 70.70 | 73.31 | 22.18 | 0.486 | 14.91 ms |
| `Smilegate UnSmile` | KR | All 14 | 73.30 | 78.08 | 64.79 | 70.81 | 18.19 | 0.473 | 8.06 ms |
| `Korean-UnSmile (ignuy)` | KR | All 14 | 73.30 | 78.08 | 64.79 | 70.81 | 18.19 | 0.473 | 8.02 ms |
| `Beomi HateSpeech (KcELECTRA)` | KR | 13 (excl. BEEP!) | 57.87 | 54.61 | **98.49** | 70.26 | 83.65 | 0.261 | 7.98 ms |
| `TextDetox (XLM-R Large v1)` | Global | All 14 | 70.90 | 73.50 | 65.38 | 69.20 | 23.58 | 0.421 | 8.23 ms |
| `Gravitee (mDistilBERT)` | Global | All 14 | 59.65 | 56.37 | 85.45 | 67.93 | 66.15 | 0.225 | 4.21 ms |
| `RoBaCoFi HateSpeech (XLM-R)` | Global | All 14 | 71.12 | 78.64 | 57.98 | 66.75 | 15.74 | 0.438 | 8.85 ms |
| `HateScore (KcELECTRA)` | KR | 13 (excl. HateScore) | 71.70 | 86.11 | 53.96 | 66.35 | 9.31 | 0.477 | 7.95 ms |
| `2tle Curse-Detection` | KR | 13 (excl. 2runo) | 70.30 | 87.83 | 47.88 | 61.97 | 6.78 | 0.460 | 7.82 ms |
| `TextDetox (mBERT)` | Global | All 14 | 62.65 | 77.94 | 35.28 | 48.57 | 9.98 | 0.302 | 7.96 ms |
| `Sadjava HateSpeech (XLM-R)` | Global | All 14 | 49.78 | 49.75 | 45.24 | 47.39 | 45.68 | -0.004 | 8.59 ms |
| `Horizon Toxicity Small (ModernBERT)` | Global | All 14 | 62.58 | 86.40 | 29.85 | 44.37 | 4.70 | 0.333 | 17.58 ms |
| `ChristinaCDL HateSpeech (XLM-R)` | Global | All 14 | 61.19 | 83.68 | 27.81 | 41.74 | 5.42 | 0.301 | 16.31 ms |
| `Horizon Toxicity Base (ModernBERT)` | Global | All 14 | 59.01 | **89.19** | 20.50 | 33.33 | 2.48 | 0.282 | 16.46 ms |
| `Horizon HateSpeech Base (ModernBERT)` | Global | All 14 | 57.20 | 83.80 | 17.84 | 29.42 | 3.45 | 0.233 | 18.00 ms |
| `Detoxify Multilingual (XLM-R)` | Global | All 14 | 50.41 | 65.64 | 1.70 | 3.32 | 0.89 | 0.036 | 8.06 ms |
| `CitizenLab (mDistilBERT)` | Global | All 14 | 50.46 | 69.30 | 1.65 | 3.23 | 0.73 | 0.042 | **4.18 ms** |
| `K-MHaS Multi-label (JunHwi)` | KR | All 14 | 50.00 | 0.00 | 0.00 | 0.00 | **0.00** | 0.000 | 7.92 ms |

*비교 모델은 기본 임계값 `0.50` 기준, `Korcen-Laya (v58)`은 `Calibrated` (`flagged_only@0.33`) 및 `@0.70 Prod` (`max_non_spam@0.70`) 병기. `Korcen (Rule-Based)`는 패키지 API 불일치로 v4 실행에서 제외됨. `Korean-UnSmile (ignuy)`는 `Smilegate UnSmile`과 동일 가중치 미러로 동일 수치를 기록. `K-MHaS Multi-label (JunHwi)`는 공개 체크포인트 출력이 `~0.28`로 수렴해 `0.50` 기준 `F1 0.00%`로 측정됨.*

### 2. 원본 전체 14개 데이터셋 (50,000건 · 미보정 확장 지표)

| Model | Region | Acc | BalAcc | MacroF1 | F1 | Best-F1 | Prec | Rec | FPR | MCC | ROC-AUC | PR-AUC | Brier | Latency |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Korcen-Laya (v58, Calibrated)` | KR (Ours) | 74.82 | 74.82 | 74.79 | 75.62 | 75.63 | 73.28 | 78.12 | 28.48 | 0.497 | 83.12 | 84.72 | 0.1772 | 16.54 ms |
| `Korcen-Laya (v58, @0.70 Prod)` | KR (Ours) | 74.91 | 74.91 | 74.50 | 71.23 | 75.83 | 83.50 | 62.10 | 12.27 | 0.515 | 83.12 | 84.69 | 0.1763 | 16.54 ms |
| `Sep-WH HateSpeech (KcELECTRA)` | KR | **76.29** | **76.29** | **76.11** | **78.20** | **78.41** | 72.37 | 85.04 | 32.46 | **0.534** | **85.65** | **86.45** | **0.1721** | 8.01 ms |
| `KcBERT-Large UnSmile` | KR | 74.91 | 74.91 | 74.90 | 75.41 | 76.67 | 73.94 | 76.95 | 27.13 | 0.499 | 81.28 | 80.07 | 0.1885 | 14.97 ms |
| `Beomi Multi-label (KcBERT)` | KR | 73.23 | 73.23 | 73.06 | 75.19 | 75.93 | 70.06 | 81.12 | 34.66 | 0.470 | 81.62 | 79.14 | 0.1880 | 8.25 ms |
| `TextDetox (XLM-R Large v2)` | Global | 74.26 | 74.26 | 74.23 | 73.31 | 75.20 | 76.12 | 70.70 | 22.18 | 0.486 | 81.36 | 82.27 | 0.2173 | 14.91 ms |
| `Smilegate UnSmile` | KR | 73.30 | 73.30 | 73.10 | 70.81 | 75.82 | 78.08 | 64.79 | 18.19 | 0.473 | 80.72 | 79.98 | 0.1895 | 8.06 ms |
| `Korean-UnSmile (ignuy)` | KR | 73.30 | 73.30 | 73.10 | 70.81 | 75.82 | 78.08 | 64.79 | 18.19 | 0.473 | 80.72 | 79.98 | 0.1895 | 8.02 ms |
| `Beomi HateSpeech (KcELECTRA)` | KR | 58.66 | 58.66 | 50.84 | 70.45 | 77.13 | 54.82 | **98.54** | 81.22 | 0.287 | 83.89 | 83.41 | 0.3289 | 7.98 ms |
| `TextDetox (XLM-R Large v1)` | Global | 70.90 | 70.90 | 70.81 | 69.20 | 70.91 | 73.50 | 65.38 | 23.58 | 0.421 | 77.85 | 77.39 | 0.2754 | 8.23 ms |
| `Gravitee (mDistilBERT)` | Global | 59.65 | 59.65 | 56.77 | 67.93 | 68.12 | 56.37 | 85.45 | 66.15 | 0.225 | 67.50 | 65.95 | 0.3021 | 4.21 ms |
| `HateScore (KcELECTRA)` | KR | 73.53 | 73.53 | 72.64 | 67.72 | 73.19 | 86.77 | 55.52 | 8.47 | 0.504 | 83.23 | 84.68 | 0.2375 | 7.95 ms |
| `RoBaCoFi HateSpeech (XLM-R)` | Global | 71.12 | 71.12 | 70.61 | 66.75 | 71.58 | 78.64 | 57.98 | 15.74 | 0.438 | 77.59 | 79.60 | 0.2410 | 8.85 ms |
| `2tle Curse-Detection` | KR | 72.20 | 72.20 | 70.87 | 64.64 | 71.24 | 88.79 | 50.82 | 6.42 | 0.491 | 80.75 | 83.66 | 0.2494 | 7.82 ms |
| `TextDetox (mBERT)` | Global | 62.65 | 62.65 | 59.62 | 48.57 | 69.62 | 77.94 | 35.28 | 9.98 | 0.302 | 72.60 | 72.48 | 0.2809 | 7.96 ms |
| `Sadjava HateSpeech (XLM-R)` | Global | 49.78 | 49.78 | 49.67 | 47.39 | 66.67 | 49.75 | 45.24 | 45.68 | -0.004 | 48.92 | 49.64 | 0.3545 | 8.59 ms |
| `Horizon Toxicity Small (ModernBERT)` | Global | 62.58 | 62.58 | 58.09 | 44.37 | 72.25 | 86.40 | 29.85 | 4.70 | 0.333 | 77.46 | 77.67 | 0.2464 | 17.58 ms |
| `ChristinaCDL HateSpeech (XLM-R)` | Global | 61.19 | 61.19 | 56.32 | 41.74 | 61.38 | 83.68 | 27.81 | 5.42 | 0.301 | 67.17 | 70.60 | 0.3334 | 16.31 ms |
| `Horizon Toxicity Base (ModernBERT)` | Global | 59.01 | 59.01 | 51.87 | 33.33 | 73.14 | **89.19** | 20.50 | 2.48 | 0.282 | 78.43 | 78.20 | 0.2571 | 16.46 ms |
| `Horizon HateSpeech Base (ModernBERT)` | Global | 57.20 | 57.20 | 49.35 | 29.42 | 67.93 | 83.80 | 17.84 | 3.45 | 0.233 | 72.34 | 71.98 | 0.3369 | 18.00 ms |
| `Detoxify Multilingual (XLM-R)` | Global | 50.41 | 50.41 | 34.99 | 3.32 | 66.87 | 65.64 | 1.70 | 0.89 | 0.036 | 58.58 | 56.59 | 0.3233 | 8.06 ms |
| `CitizenLab (mDistilBERT)` | Global | 50.46 | 50.46 | 34.97 | 3.23 | 64.29 | 69.30 | 1.65 | 0.73 | 0.042 | 65.14 | 63.07 | 0.3924 | **4.18 ms** |
| `K-MHaS Multi-label (JunHwi)` | KR | 50.00 | 50.00 | 33.33 | 0.00 | 66.35 | 0.00 | 0.00 | **0.00** | 0.000 | 47.51 | 49.86 | 0.3122 | 7.92 ms |

*`Detoxify`·`CitizenLab`·`Horizon-Labs`는 한국어 점수 분포가 낮아 `0.50` 기준 재현율이 낮음(`Best-F1` 열 참고). `ROC-AUC`·`PR-AUC`·`Brier`는 원본 50,000건 전체 기준.*

### 3. 14개 데이터셋별 정확도 (Accuracy %)

| Dataset | Laya (Cal) | Laya (@0.70) | Sep-WH | KcBERT-L UnSmile | Beomi-ML | TextDetox v2 | UnSmile | HateScore |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `APEACH` | 80.5% | 77.9% | **85.0%** | 79.9% | 80.0% | 79.8% | 77.1% | 76.7% |
| `BEEP!` | 74.2% | 69.4% | 90.7%* | **75.0%** | 88.7%* | 73.7% | 71.1% | 67.3% |
| `2runo` | 81.4% | **84.3%** | 74.6% | 80.5% | 73.1% | 79.3% | 81.0% | 83.1% |
| `DKTC` | 64.5% | 40.3% | **76.7%** | 74.9% | 55.8% | 73.8% | 51.4% | 21.1% |
| `HateScore` | 79.8% | **87.7%** | 74.5% | 76.6% | 59.4% | 80.0% | 81.4% | 98.2%* |
| `K-HATERS` | 72.1% | **77.2%** | 68.0% | 71.0% | 69.2% | 70.7% | 72.0% | 69.4% |
| `K-MHaS` | 76.1% | **83.8%** | 68.4% | 73.1% | 69.8% | 75.0% | 75.7% | 81.9% |
| `KOLD` | 73.8% | 71.6% | **80.7%** | 74.9% | 78.5% | 76.6% | 73.8% | 68.4% |
| `KOTOX` | 67.1% | 73.9% | 72.5% | **74.0%** | 72.3% | 66.2% | 70.4% | 71.6% |
| `KoSBi-v2` | 56.2% | 56.0% | **58.3%** | 55.9% | 57.1% | 57.2% | 55.6% | 56.0% |
| `LGBT` | 74.3% | 65.6% | **78.9%** | 78.5% | 78.5% | 69.0% | 69.8% | 68.0% |
| `ZIZUN` | 85.2% | 89.8% | 82.9% | 82.0% | 81.6% | 83.9% | 84.4% | **89.9%** |
| `UnSmile` | 84.0% | 82.7% | 82.4% | 85.3% | 81.8% | 78.5% | 84.2% | **86.7%** |
| `Womad` | 80.3% | 74.7% | **82.8%** | 74.9% | 76.8% | 79.2% | 71.2% | 74.3% |

*`*` 표시는 해당 모델의 학습 데이터와 평가 셋이 겹치는(행 누수) 셀이며, 열별 굵은 글씨는 비누수 셀 중 최고점 기준입니다.*

![Per-Dataset Accuracy Heatmap](./assets/benchmark_50k_heatmap.png)

### 4. 내부 Discord 테스트 ROC-AUC (`v55`, 21,664건 · 유해 4.2%)

`spam` `0.9909` · `illicit` `0.9856` · `threatening` `0.9818` · `harassment` `0.9705` · `violence` `0.9556` · `self_harm` `0.9546` · `hate` `0.9238` · `sexual` `0.8798` · `sexual_minors` `0.8228`

</details>

## Thresholds

실제 커뮤니티 채팅(~3–4% 유해율)에서는 보정 임계값(`0.33`) 대신 아래 값을 권장합니다.

| Mode | Threshold | 권장 용도 |
| :--- | :---: | :--- |
| Strict | `0.55` | 탐지율 우선 (검토 큐 병행) |
| **Normal (Default)** | **`0.70`** | **실서비스 기본값 — 탐지·오탐 균형 (`FPR 12.27%`)** |
| Lenient | `0.85` | 오탐 최소화 (자동 제재용) |

## Architecture

- **Specs**: [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual) (ModernBERT 322M, 256k vocab) · Dual Heads (9-class multi-label + `flagged`) · Trained on `64,950` samples (Discord + `UnSmile`, `K-MHaS`, `K-HATERS` train splits; `BCEWithLogitsLoss`, LLRD, R-Drop, Warmup-EMA) · CPU avg `157.70 ms` (`p50` 147.88 / `p95` 221.43 ms, ARM64 8-core `FP32` SDPA).
- **Labels (9)**: `harassment` · `hate` · `spam` · `illicit` · `violence` · `self_harm` · `sexual` · `threatening` · `sexual_minors`
- **Limitations**: `"배고파 죽겠다"`, `"미친 듯이 공부했다"`, `"시발역"` 등 과장·유사 표현에서 오탐이 발생할 수 있습니다. 영구 제재 등 불가역 조치에는 단일 점수 단독 사용을 피하고 도메인별 임계값을 조정하세요.

```bash
# 로컬 재학습 (학습 데이터셋은 개인정보 보호를 위해 비공개로 전환됨)
python train.py --data-dir data --output-dir laya-korean-toxicity-model
```

## License

- **Code & Weights**: Apache License 2.0 · **Code**: [GitHub](https://github.com/Tanat05/Korcen-Laya) · **Custom Rule Model**: [Hugging Face](https://huggingface.co/Tanat05/Korcen-Laya-Custom-Rule) / [GitHub](https://github.com/Tanat05/Korcen-Laya/tree/main/custom_rule) · **Fine-tune Data**: Private (비공개) · **Benchmark Data**: [HF](https://huggingface.co/datasets/Tanat05/korcen-laya-korean-toxicity-benchmark) / [Kaggle (`CC-BY-NC-SA-4.0`)](https://www.kaggle.com/datasets/tanat05/korcen-laya-korean-toxicity-benchmark)

```bibtex
@misc{tanat05_korcen_laya_2026,
  author       = {Tanat05},
  title        = {Korcen-Laya: Calibrated Multi-Label Korean Toxicity and Safety Moderation Model},
  year         = {2026},
  howpublished = {\url{https://github.com/Tanat05/Korcen-Laya}}
}
```
