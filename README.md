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

- **3중 공정 벤치마크 최상위권 (50K · 14개 데이터셋 · 23개 모델)**:
  - **원본 50K**: `Korcen-Laya (v58, Calibrated)` **F1 `75.62%` (2위)** · **PR-AUC `84.72%` (2위)** · **Brier `0.1772` (2위)** / `@0.70 Prod` **Acc `74.91%` (공동 2위)** · **MCC `0.515` (2위)** · **`FPR 12.27%`**
  - **임계값 보정 (`Best-F1` · `ROC-AUC`)**: **`Best-F1 75.83%`** · **`ROC-AUC 83.12%`**로 임계값 무관 분별력 최상위권.
  - **동일 출처 전부 제외 (`Strict OOD`)**: `UnSmile`·`K-MHaS`·`K-HATERS` 3종을 제외해도 **`OOD Acc 74.28%` (2위, `-0.54%p`) · `OOD F1 74.15%`** 유지.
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

### 3중 공정 비교 리더보드 (Top 9)

> `Korcen-Laya (v58)`을 맨 위에 고정하고, 각 열의 **최고 점수만 굵게** 표시했습니다.

| Model | Region | Raw Acc | Raw F1 | Best-F1 | ROC-AUC | OOD Acc | OOD F1 | FPR | Latency |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Korcen-Laya (v58, Calibrated)` | KR (Ours) | 74.82 | 75.62 | 75.63 | 83.12 | 74.28 | 74.15 | 28.48 | 16.54 ms |
| `Korcen-Laya (v58, @0.70 Prod)` | KR (Ours) | 74.91 | 71.23 | 75.83 | 83.12 | 72.98 | 67.89 | 12.27 | 16.54 ms |
| `Sep-WH HateSpeech (KcELECTRA)` | KR | **76.29** | **78.20** | **78.41** | **85.65** | **74.85** | **77.31** | 32.46 | 8.01 ms |
| `Beomi Multi-label (KcBERT)` | KR | 73.23 | 75.19 | 75.93 | 81.62 | 71.68 | 74.28 | 34.66 | 8.25 ms |
| `KcBERT-Large UnSmile` | KR | 74.91 | 75.41 | 76.67 | 81.28 | 74.26 | 74.18 | 27.13 | 14.97 ms |
| `TextDetox (XLM-R Large v2)` | Global | 74.26 | 73.31 | 75.20 | 81.36 | 74.26 | 73.31 | 22.18 | 14.91 ms |
| `Smilegate UnSmile` | KR | 73.30 | 70.81 | 75.82 | 80.72 | 72.61 | 69.25 | 18.19 | 8.06 ms |
| `HateScore (KcELECTRA)` | KR | 73.53 | 67.72 | 73.19 | 83.23 | 71.70 | 66.35 | 8.47 | 7.95 ms |
| `2tle Curse-Detection` | KR | 72.20 | 64.64 | 71.24 | 80.75 | 70.30 | 61.97 | **6.42** | **7.82 ms** |

**공정 평가 3개 기준**
- **`Raw Acc` / `Raw F1` (원본 50K)**: 14개 데이터셋 전체 기본 임계값 성능.
- **`Best-F1` / `ROC-AUC` (임계값 보정)**: `0.05..0.95` 최적 임계값 탐색 및 임계값 무관 분별력으로 기본 임계값(`0.50`) 유불리를 제거한 잠재 성능.
- **`OOD Acc` / `OOD F1` (동일 출처 전부 제외)**: **`Korcen-Laya` 포함 모든 모델**에서 학습 출처가 겹치는 데이터셋을 공평하게 제외한 순수 일반화 성능.
  - `Korcen-Laya`: `UnSmile`, `K-MHaS`, `K-HATERS` 제외 (`train` 학습 / `valid·test` 평가로 행 중복 0%이나 동일 출처까지 엄격 제외, `N=37,965`)
  - `Sep-WH` · `Beomi Multi-label` · `Beomi HateSpeech`: `BEEP! (kocohub/korean-hate-speech)` 제외 (`N=45,462`)
  - `KcBERT-Large UnSmile` · `Smilegate UnSmile` · `Korean-UnSmile (ignuy)`: `UnSmile` 제외 (`N=47,043`)
  - `HateScore`: `HateScore` 제외 (`N=46,551`) · `2tle Curse-Detection`: `2runo` 제외 (`N=45,463`) · `K-MHaS Multi-label (JunHwi)`: `K-MHaS` 제외 (`N=45,461`)
  - 글로벌 12종: 14개 한국어 셋과 0% 겹침 (`N=50,000`, 순수 Zero-Shot)

![50K Fair 3-Way Benchmark Ranking](./assets/benchmark_50k_ranking.png)

<details>
<summary><b>전체 23개 모델 통합 공정 비교 · 14개 데이터셋별 정확도 · 히트맵 · 내부 ROC-AUC 보기</b></summary>

### 1. 전체 23개 모델 통합 공정 비교 (`OOD F1` 순)

| Model | Region | OOD 제외 셋 | Raw Acc | Raw F1 | Best-F1 | ROC-AUC | PR-AUC | OOD Acc | OOD F1 | OOD MCC | FPR | Brier | Latency |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Korcen-Laya (v58, Calibrated)` | KR (Ours) | K-HATERS, K-MHaS, UnSmile | 74.82 | 75.62 | 75.63 | 83.12 | 84.72 | 74.28 | 74.15 | 0.486 | 28.48 | 0.1772 | 16.54 ms |
| `Korcen-Laya (v58, @0.70 Prod)` | KR (Ours) | K-HATERS, K-MHaS, UnSmile | 74.91 | 71.23 | 75.83 | 83.12 | 84.69 | 72.98 | 67.89 | 0.483 | 12.27 | 0.1763 | 16.54 ms |
| `Sep-WH HateSpeech (KcELECTRA)` | KR | BEEP! | **76.29** | **78.20** | **78.41** | **85.65** | **86.45** | **74.85** | **77.31** | **0.506** | 32.46 | **0.1721** | 8.01 ms |
| `Beomi Multi-label (KcBERT)` | KR | BEEP! | 73.23 | 75.19 | 75.93 | 81.62 | 79.14 | 71.68 | 74.28 | 0.440 | 34.66 | 0.1880 | 8.25 ms |
| `KcBERT-Large UnSmile` | KR | UnSmile | 74.91 | 75.41 | 76.67 | 81.28 | 80.07 | 74.26 | 74.18 | 0.486 | 27.13 | 0.1885 | 14.97 ms |
| `TextDetox (XLM-R Large v2)` | Global | - | 74.26 | 73.31 | 75.20 | 81.36 | 82.27 | 74.26 | 73.31 | 0.487 | 22.18 | 0.2173 | 14.91 ms |
| `Beomi HateSpeech (KcELECTRA)` | KR | BEEP! | 58.66 | 70.45 | 77.13 | 83.89 | 83.41 | 57.87 | 70.26 | 0.261 | 81.22 | 0.3289 | 7.98 ms |
| `Smilegate UnSmile` | KR | UnSmile | 73.30 | 70.81 | 75.82 | 80.72 | 79.98 | 72.61 | 69.25 | 0.457 | 18.19 | 0.1895 | 8.06 ms |
| `Korean-UnSmile (ignuy)` | KR | UnSmile | 73.30 | 70.81 | 75.82 | 80.72 | 79.98 | 72.61 | 69.25 | 0.457 | 18.19 | 0.1895 | 8.02 ms |
| `TextDetox (XLM-R Large v1)` | Global | - | 70.90 | 69.20 | 70.91 | 77.85 | 77.39 | 70.90 | 69.20 | 0.421 | 23.58 | 0.2754 | 8.23 ms |
| `Gravitee (mDistilBERT)` | Global | - | 59.65 | 67.93 | 68.12 | 67.50 | 65.95 | 59.65 | 67.93 | 0.225 | 66.15 | 0.3021 | 4.21 ms |
| `RoBaCoFi HateSpeech (XLM-R)` | Global | - | 71.12 | 66.75 | 71.58 | 77.59 | 79.60 | 71.12 | 66.75 | 0.438 | 15.74 | 0.2410 | 8.85 ms |
| `HateScore (KcELECTRA)` | KR | HateScore | 73.53 | 67.72 | 73.19 | 83.23 | 84.68 | 71.70 | 66.35 | 0.477 | 8.47 | 0.2375 | 7.95 ms |
| `2tle Curse-Detection` | KR | 2runo | 72.20 | 64.64 | 71.24 | 80.75 | 83.66 | 70.30 | 61.97 | 0.460 | 6.42 | 0.2494 | 7.82 ms |
| `TextDetox (mBERT)` | Global | - | 62.65 | 48.57 | 69.62 | 72.60 | 72.48 | 62.65 | 48.57 | 0.302 | 9.98 | 0.2809 | 7.96 ms |
| `Sadjava HateSpeech (XLM-R)` | Global | - | 49.78 | 47.39 | 66.67 | 48.92 | 49.64 | 49.78 | 47.39 | -0.004 | 45.68 | 0.3545 | 8.59 ms |
| `Horizon Toxicity Small (ModernBERT)` | Global | - | 62.58 | 44.37 | 72.25 | 77.46 | 77.67 | 62.58 | 44.37 | 0.333 | 4.70 | 0.2464 | 17.58 ms |
| `ChristinaCDL HateSpeech (XLM-R)` | Global | - | 61.19 | 41.74 | 61.38 | 67.17 | 70.60 | 61.19 | 41.74 | 0.301 | 5.42 | 0.3334 | 16.31 ms |
| `Horizon Toxicity Base (ModernBERT)` | Global | - | 59.01 | 33.33 | 73.14 | 78.43 | 78.20 | 59.01 | 33.33 | 0.282 | 2.48 | 0.2571 | 16.46 ms |
| `Horizon HateSpeech Base (ModernBERT)` | Global | - | 57.20 | 29.42 | 67.93 | 72.34 | 71.98 | 57.20 | 29.42 | 0.233 | 3.45 | 0.3369 | 18.00 ms |
| `Detoxify Multilingual (XLM-R)` | Global | - | 50.41 | 3.32 | 66.87 | 58.58 | 56.59 | 50.41 | 3.32 | 0.036 | 0.89 | 0.3233 | 8.06 ms |
| `CitizenLab (mDistilBERT)` | Global | - | 50.46 | 3.23 | 64.29 | 65.14 | 63.07 | 50.46 | 3.23 | 0.042 | 0.73 | 0.3924 | **4.18 ms** |
| `K-MHaS Multi-label (JunHwi)` | KR | K-MHaS | 50.00 | 0.00 | 66.35 | 47.51 | 49.86 | 49.46 | 0.00 | 0.000 | **0.00** | 0.3122 | 7.92 ms |

*비교 모델은 기본 임계값 `0.50` 기준, `Korcen-Laya (v58)`은 `Calibrated` (`flagged_only@0.33`) 및 `@0.70 Prod` (`max_non_spam@0.70`) 병기. `Korcen (Rule-Based)`는 패키지 API 불일치로 v4 실행에서 제외됨. `Korean-UnSmile (ignuy)`는 `Smilegate UnSmile`과 동일 가중치 미러로 동일 수치를 기록. `K-MHaS Multi-label (JunHwi)`는 공개 체크포인트 출력이 `~0.28`로 수렴해 `0.50` 기준 `F1 0.00%`로 측정됨. `Detoxify`·`CitizenLab`·`Horizon-Labs`는 한국어 점수 분포가 낮아 `0.50` 기준 재현율이 낮음(`Best-F1`·`ROC-AUC` 열 참고).*

### 2. 14개 데이터셋별 정확도 (Accuracy %)

| Dataset | Laya (Cal) | Laya (@0.70) | Sep-WH | KcBERT-L UnSmile | Beomi-ML | TextDetox v2 | UnSmile | HateScore |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `APEACH` | 80.5% | 77.9% | **85.0%** | 79.9% | 80.0% | 79.8% | 77.1% | 76.7% |
| `BEEP!` | 74.2% | 69.4% | 90.7%* | **75.0%** | 88.7%* | 73.7% | 71.1% | 67.3% |
| `2runo` | 81.4% | **84.3%** | 74.6% | 80.5% | 73.1% | 79.3% | 81.0% | 83.1% |
| `DKTC` | 64.5% | 40.3% | **76.7%** | 74.9% | 55.8% | 73.8% | 51.4% | 21.1% |
| `HateScore` | 79.8% | **87.7%** | 74.5% | 76.6% | 59.4% | 80.0% | 81.4% | 98.2%* |
| `K-HATERS` | 72.1%† | 77.2%† | 68.0% | 71.0% | 69.2% | 70.7% | **72.0%** | 69.4% |
| `K-MHaS` | 76.1%† | 83.8%† | 68.4% | 73.1% | 69.8% | 75.0% | 75.7% | **81.9%** |
| `KOLD` | 73.8% | 71.6% | **80.7%** | 74.9% | 78.5% | 76.6% | 73.8% | 68.4% |
| `KOTOX` | 67.1% | 73.9% | 72.5% | **74.0%** | 72.3% | 66.2% | 70.4% | 71.6% |
| `KoSBi-v2` | 56.2% | 56.0% | **58.3%** | 55.9% | 57.1% | 57.2% | 55.6% | 56.0% |
| `LGBT` | 74.3% | 65.6% | **78.9%** | 78.5% | 78.5% | 69.0% | 69.8% | 68.0% |
| `ZIZUN` | 85.2% | 89.8% | 82.9% | 82.0% | 81.6% | 83.9% | 84.4% | **89.9%** |
| `UnSmile` | 84.0%† | 82.7%† | 82.4% | 85.3%† | 81.8% | 78.5% | 84.2%† | **86.7%** |
| `Womad` | 80.3% | 74.7% | **82.8%** | 74.9% | 76.8% | 79.2% | 71.2% | 74.3% |

*`*` = 직접 행 누수(`BEEP!`, `HateScore`, `2runo`), `†` = 동일 출처이나 `train`/`valid·test` 스플릿 분리(`UnSmile`, `K-MHaS`, `K-HATERS`). 열별(데이터셋별) 굵은 글씨는 `*`·`†`가 없는 비겹침 셀 중 최고점 기준입니다.*

![Per-Dataset Accuracy Heatmap](./assets/benchmark_50k_heatmap.png)

### 3. 내부 Discord 테스트 ROC-AUC (`v55`, 21,664건 · 유해 4.2%)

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
