# Korcen-Laya: Calibrated Multi-Label Korean Toxicity & Safety Moderation Model

<p>
  <img src="https://img.shields.io/badge/Backbone-ModernBERT%20(322M)-blue?style=flat-square" alt="Backbone" />
  <img src="https://img.shields.io/badge/Task-9--Class%20Multi--Label%20Moderation-orange?style=flat-square" alt="Task" />
  <img src="https://img.shields.io/badge/Method-BCE%20%7C%20LLRD%20%7C%20R--Drop%20%7C%20Warmup--EMA-blueviolet?style=flat-square" alt="Method" />
  <img src="https://img.shields.io/badge/PyTorch-2.11%20%2B%20CUDA%2012.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Hugging%20Face-Tanat05%2FKorcen--Laya-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/Kaggle-Notebook%20v55-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square" alt="License" />
</p>

> **Abstract**  
> **Korcen-Laya** is a fine-tuned Korean content moderation model built upon the multilingual ModernBERT backbone ([`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual), 322M parameters). The model jointly predicts **9 fine-grained safety categories** and a **consolidated violation (`flagged`) score** for real-time Korean community moderation. Our latest **Kaggle `v55` pipeline (2026-12-25)** combines **balanced Discord downsampling**, **zero-leakage official public `train`-split augmentation** (`UnSmile`, `K-MHaS`, `K-HATERS`), **fixed benign sanitization**, **class-weighted `BCEWithLogitsLoss`**, **LLRD**, **R-Drop**, **Warmup-EMA**, **dynamic batch padding**, and **calibrated decision mode/threshold export**—jumping from **`49.8%` F1 (7th/9 in `v44`)** to **`79.2%` F1 (1st/9 overall in `v55`)** across a **10,000-sample, 8-dataset open Korean benchmark**.

- **Hugging Face Model Hub (Weights & Model Card)**: [`Tanat05/Korcen-Laya`](https://huggingface.co/Tanat05/Korcen-Laya)
- **Kaggle Training Notebook (`v55` Benchmarks)**: [`tanat05/korcen-laya`](https://www.kaggle.com/code/tanat05/korcen-laya)
- **Original Baseline Notebook**: [`tanat05/laya-korean-toxicity-model-training`](https://www.kaggle.com/code/tanat05/laya-korean-toxicity-model-training)
- **Fine-Tuning Dataset**: [`tanat05/laya-korean-toxicity-finetune`](https://www.kaggle.com/datasets/tanat05/laya-korean-toxicity-finetune)

---

## 1. Model Architecture

Korcen-Laya inherits the pre-trained multilingual ModernBERT encoder (256,000-token vocabulary) and applies attention-masked mean pooling over token embeddings:

$$\mathbf{h} = \frac{\sum_{t=1}^{T} m_t \mathbf{e}_t}{\max\left(\sum_{t=1}^{T} m_t, 10^{-9}\right)}$$

Two task heads operate over $\mathbf{h}$:
- **Multi-Label Category Head (9 classes)**: `Linear(H, H/2) → GELU → Dropout(0.2) → Linear(H/2, 9)`
- **Consolidated Flagged Head (1 class)**: `Linear(H, 128) → GELU → Linear(128, 1)`

### Taxonomy (9 Safety Categories)

In `v55`, the raw Discord corpus (`144,426` deduplicated samples) is balanced and augmented with `50,999` official public `train`-split rows (`UnSmile`, `K-MHaS`, `K-HATERS`), yielding **`65,109` balanced training samples (`46.9%` Toxic)**:

| Category | Scope | `v55` Train Positives | Note |
| :--- | :--- | ---: | :--- |
| `hate` | Hate speech targeting protected groups | 18,472 (28.37%) | Augmented from official `train` splits (was `476` / `0.33%` raw) |
| `harassment` | Profanity, insults, abusive curses, family slurs | 11,380 (17.48%) | Raw Discord `4,472` (`3.10%`) + public `train` splits |
| `spam` | Unsolicited ads, invite spam, phishing | Discord corpus | Excluded from `max_non_spam` toxicity decision |
| `illicit` | Illegal gambling, drugs, fraud, scams | Discord corpus | `ROC-AUC = 0.9856` on internal Discord test |
| `violence` | Promotion or depiction of physical violence | Discord corpus | `ROC-AUC = 0.9556` on internal Discord test |
| `self_harm` | Suicide or self-harm encouragement | Discord corpus | `ROC-AUC = 0.9546` on internal Discord test |
| `sexual` | Explicit sexual content | Discord corpus | `ROC-AUC = 0.8798` on internal Discord test |
| `threatening` | Physical or death threats | Discord corpus | `ROC-AUC = 0.9818` on internal Discord test |
| `sexual_minors` | Child sexual exploitation / abuse material | Discord corpus | `ROC-AUC = 0.8228` on internal Discord test |

---

## 2. Dataset & Hard-Negative Curation (`v55`)

- **Raw Discord Corpus**: 22 JSONL files (`211,622` raw records → **`144,426` deduplicated unique samples**: `138,411` Clean [`95.8%`] / `6,015` Flagged [`4.2%`]).
- **Fixed Benign Sanitization**: Narrowed the benign regex to **standalone emoticons/jamo** (`BENIGN_ONLY_PATTERN`) and specific safe idioms (`시발점`, `시골 밥상`, `존버하느라`, etc.), preventing toxic/hate sentences that merely contain `ㅋㅋ`, `ㅎㅎ`, or `ㅠㅠ` from being wiped to clean.
- **Hard-Negative Mitigation & Balanced Downsampling**: Retains 100% of toxic rows and 100% of benign hard-negative rows (`benign_shibal_compounds*` and standalone emoticons) while downsampling excess clean Discord rows.
- **Zero-Leakage Public `train`-Split Augmentation**: Added official `train` splits only (strictly disjoint from the 8 evaluation splits in Section 4.2, and deduplicated against `train`/`val`/`test`):
  - `smilegate-ai/kor_unsmile` (`train`): `14,999` rows (Toxic: `11,266`)
  - `jeanlee/kmhas_korean_hate_speech` (`train`): `16,000` rows (Toxic: `8,000`)
  - `humane-lab/K-HATERS` (`train`): `20,000` rows (Toxic: `10,000`)
- **Final `v55` Splits**:
  - **Train Set**: `65,109` samples (Toxic: `30,549` / `46.9%`)
  - **Validation Set**: `8,003` samples (Toxic: `3,830` / `47.9%`)
  - **Held-Out Internal Discord Test**: `21,664` samples (Toxic: `902` / `4.2%`)

---

## 3. Training Methodology (Kaggle `v55` Pipeline)

1. **Class-Weighted `BCEWithLogitsLoss`**: Replaced aggressive Asymmetric Loss (`gamma_neg=4.0`) to restore probability calibration:
   - Category Head: `pos_weight = clip(sqrt(neg / pos), 1.0, 4.0)`
   - Flagged Head: `pos_weight = clip(neg / pos, 0.5, 2.0)` (`1.131` in `v55`)
2. **Layer-wise Learning Rate Decay (LLRD)** *(Clark et al., ICLR 2020)*: Exponential decay ($\xi = 0.92$) with `encoder_lr = 3e-5` and `head_lr = 1.5e-4` (biases and norm weights excluded from weight decay).
3. **R-Drop Regularization** *(Liang et al., NeurIPS 2021)*: Symmetric Bernoulli KL consistency across two stochastic dropout passes ($\alpha = 0.15$).
4. **Warmup-EMA**: Shadow exponential moving average with step warmup (`decay = 0.995`, $d = \min(\text{decay}, (1+\text{updates})/(10+\text{updates}))$) so early random head weights do not linger.
5. **Dynamic Batch Padding**: Pads each batch only to its longest sequence (up to `max_length=128`), reducing epoch time from ~33 min (`v54`) to ~19.5 min (`v55`).
6. **Validation Decision-Mode & Threshold Calibration** *(Guo et al., ICML 2017)*: Selects the best validation mode (`flagged_only` vs. `max_non_spam`) and optimal thresholds, exported to `calibrated_thresholds.json`:
   - `v55` overall decision: **`max_non_spam @ 0.37`**
   - `v55` per-category thresholds: `sexual: 0.35`, `sexual_minors: 0.15`, `hate: 0.50`, `harassment: 0.55`, `threatening: 0.20`, `violence: 0.60`, `illicit: 0.80`, `self_harm: 0.40`, `spam: 0.75`

### Compute & Hyperparameters (`v55`)

| Configuration | Value |
| :--- | :--- |
| Hardware | 2 × NVIDIA Tesla T4 (`nn.DataParallel`, 30 GB total VRAM) |
| Precision | Mixed Precision (`FP16` autocast + `FP32` KL / sigmoid) |
| Batch Size / Max Length | `64` / `128` tokens (dynamic batch padding) |
| Epochs / Optimizer Steps | `4` epochs / `4,068` steps (`~1,171 s/epoch`, total runtime `1h 28m 58s`) |
| Optimizer & Schedule | `AdamW` (`weight_decay=0.01`), Cosine schedule (10% warmup), `grad_clip=1.0` |

---

## 4. Benchmark Performance & Inference Latency

### 4.1 In-Domain Validation Progression

| Version | Train / Val / Test | Method | Flagged-F1 | Cat-Macro-F1 | Combined Macro-F1 |
| :--- | :---: | :--- | ---: | ---: | ---: |
| `v1` Baseline (`2026-11-14`) | `7,000` / `1,500` / `1,500` | Standard BCE | — | — | `0.0741` |
| `v37` Release (`2026-12-02`) | `53,547` / `11,475` / `11,475` | ASL + LLRD + R-Drop + EMA | — | — | `0.6034` |
| `v40` (`2026-12-02`) | `53,811` / `11,531` / `11,532` | ASL + LLRD + R-Drop + EMA | `0.8301` | `0.4207` | `0.6254` |
| `v44` (`2026-12-08`) | `62,735` / `13,443` / `13,444` | ASL + LLRD + R-Drop + EMA | `0.8122` | `0.3902` | `0.6012` |
| `v54` (`2026-12-25`) | `101,098` / `21,664` / `21,664` | ASL + LLRD + R-Drop + EMA | `0.7938` | `0.4149` | `0.6043` |
| **`v55` (`2026-12-25`)** | **`65,109` / `8,003` / `21,664`** | **Balanced BCE + Public Train Aug + LLRD + R-Drop + Warmup-EMA** | **`0.8370`** | **`0.5234`** | **`0.6802`** |

> **Epoch 3 EMA (`v55` best checkpoint)**: `Flagged-F1 = 0.8370` (`max_non_spam@0.37`) · `Cat-Macro-F1 = 0.5234` · `Combined = 0.6802`

### 4.2 9-Model Open Public Benchmark (Kaggle `v55` — 10,000 Samples · 8 Datasets)

Zero-leakage balanced evaluation (**`5,000` Clean + `5,000` Toxic**, `1,250` per dataset across `UnSmile valid`, `K-MHaS test`, `K-HATERS test`, `KOLD train`, `BEEP! train`, `APEACH test`, `2runo`, and `ZIZUN`):

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | FPR (오탐율 %) | FNR (미탐율 %) | Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Fine-Tuned Laya (Korcen-Laya v55)`** | **78.7** | **77.5** | **81.1** | **79.2** | **23.6** | **18.9** | **21.77** |
| `Smilegate UnSmile (KcELECTRA)` | 77.4 | 80.4 | 72.6 | 76.3 | 17.7 | 27.4 | 10.33 |
| `HateScore (RoBERTa)` | 77.0 | 88.1 | 62.6 | 73.2 | 8.5 | 37.4 | 8.76 |
| `Korcen-ML (VDCNN)` | 71.2 | 70.3 | 73.3 | 71.8 | 30.9 | 26.7 | 66.31 |
| `Beomi HateSpeech (KcBERT)` | 60.0 | 55.6 | 99.6 | 71.3 | 79.7 | 0.4 | 9.05 |
| `2tle Curse Detection (KcELECTRA)` | 76.1 | 90.0 | 58.7 | 71.1 | 6.5 | 41.3 | 8.63 |
| `Korcen (Rule-based)` | 63.4 | 95.3 | 28.1 | 43.4 | 1.4 | 71.9 | 0.13 |
| `Original Laya (Base)` | 61.7 | 85.2 | 28.2 | 42.4 | 4.9 | 71.8 | 27.83 |
| `Heuristic (Regex/Jamo)` | 58.6 | 95.7 | 18.0 | 30.3 | 0.8 | 82.0 | 0.00 |

> **`v44 → v55` Open Benchmark Leap**: On `v44`'s 3-dataset 1,000-sample benchmark (`UnSmile`, `K-MHaS`, `K-HATERS`), Fine-Tuned Laya ranked **7th/9** (`Accuracy 65.3%`, `Recall 34.4%`, **`F1 49.8%`**). In `v55`'s expanded 8-dataset 10,000-sample benchmark, it ranked **1st/9** (`Accuracy 78.7%`, `Recall 81.1%`, **`F1 79.2%`** — **`+29.4%p` F1**).

#### Dataset-by-Dataset Accuracy Breakdown (10,000 Samples, Kaggle `v55`)

| Dataset | Samples | Korcen | Heuristic | Korcen-ML | UnSmile | Beomi | 2tle Curse | HateScore | Base Laya | **Fine-Tuned Laya (`v55`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `APEACH (Open)` | 1,250 | 62.5% | 59.0% | 71.2% | 78.5% | 56.6% | 74.5% | 77.8% | 61.2% | **79.4%** |
| `KOLD (Open)` | 1,250 | 53.4% | 51.1% | 64.0% | 71.5% | 64.3% | 63.0% | 66.3% | 58.5% | **75.2%** |
| `K-MHaS (Open)` | 1,250 | 63.8% | 55.1% | 72.4% | 76.6% | 57.8% | 77.0% | 82.6% | 60.6% | **77.8%** |
| `UnSmile (Open)` | 1,250 | 68.3% | 64.6% | 72.6% | 84.5% | 56.2% | 78.2% | 87.4% | 65.2% | **79.8%** |
| `BEEP! (Open)` | 1,250 | 54.5% | 51.4% | 67.3% | 70.4% | 70.6% | 64.1% | 64.3% | 57.6% | **72.8%** |
| `K-HATERS (Open)` | 1,250 | 55.7% | 52.1% | 64.1% | 72.6% | 56.4% | 71.5% | 66.2% | 56.7% | **75.4%** |
| `Malicious-Comments (ZIZUN)` | 1,250 | 74.4% | 64.6% | 79.1% | 85.2% | 61.7% | 90.1% | 90.2% | 69.2% | **87.4%** |
| `Curse-Detection (2runo)` | 1,250 | 74.3% | 70.9% | 78.8% | 80.1% | 55.8% | 90.7% | 81.6% | 64.2% | **82.1%** |

### 4.3 Held-Out Internal Discord Test (`v55`, 21,664 Samples · 4.2% Toxic)

Evaluated with `calibrated_thresholds.json` (optimized on the `47.9%`-toxic balanced validation set):

| Category | Precision | Recall | F1-Score | Support | ROC-AUC | Cal. Threshold |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sexual` | 0.40 | 0.18 | 0.25 | 11 | 0.8798 | 0.35 |
| `sexual_minors` | 0.00 | 0.00 | 0.00 | 3 | 0.8228 | 0.15 |
| `hate` | 0.14 | 0.24 | 0.18 | 78 | **0.9238** | 0.50 |
| `harassment` | 0.47 | **0.85** | 0.61 | 682 | **0.9705** | 0.55 |
| `threatening` | 0.08 | 0.17 | 0.11 | 6 | 0.9818 | 0.20 |
| `violence` | 0.19 | 0.37 | 0.26 | 51 | 0.9556 | 0.60 |
| `illicit` | **0.94** | **0.89** | **0.92** | 131 | **0.9856** | 0.80 |
| `self_harm` | 0.15 | 0.50 | 0.23 | 14 | 0.9546 | 0.40 |
| `spam` | **0.82** | **0.84** | **0.83** | 145 | **0.9909** | 0.75 |
| **micro avg** | 0.48 | 0.78 | 0.59 | 1,121 | — | — |
| **macro avg** | 0.36 | 0.45 | 0.38 | 1,121 | — | — |
| **weighted avg** | 0.53 | 0.78 | 0.62 | 1,121 | — | — |

> **Production Threshold Guidance**: Although `v55`'s ranking power improved (`hate` ROC-AUC **`0.8714 → 0.9238`**, `harassment` ROC-AUC **`0.9663 → 0.9705`**), thresholds calibrated on a ~48%-toxic validation set (`0.37` / `0.55`) produce excess false positives in real-world chat (~3–4% toxic). For live Discord moderation, keep **`0.70` (normal)** as default (`0.55` strict / `0.85` lenient).

### 4.4 CPU Inference Latency (`batch_size=1`, `v37` Server Checkpoint)

Measured on an 8-core ARM64 Linux CPU host (`LAYA_NUM_THREADS=6`, PyTorch `FP32` SDPA, `max_length=128`, 5 warmup + 50 timed Korean samples):

| Runtime | Mean Latency | Median (`p50`) | Tail (`p95`) |
| :--- | ---: | ---: | ---: |
| ARM64 CPU (`FP32`, SDPA, 6 threads) | **157.70 ms/msg** | **147.88 ms/msg** | **221.43 ms/msg** |

---

## 5. Repository Files

- [`toxicity_model.py`](toxicity_model.py): ModernBERT dual-head classifier definition and model loader
- [`train.py`](train.py): Local JSONL fine-tuning CLI (class-weighted BCE, LLRD, R-Drop, Warmup-EMA, dynamic padding, exports `model.pt`, `encoder/`, `tokenizer/`, `training_summary.json`, `calibrated_thresholds.json`)
- [`predict.py`](predict.py): CLI and Python inference entrypoint with automatic `calibrated_thresholds.json` support (`--threshold` and `--decision-mode` overrides)
- [`requirements.txt`](requirements.txt): Python dependencies (Python 3.10+ recommended)

---

## 6. Installation & Usage

### Install Dependencies
Install CUDA-matched PyTorch first, then install remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

### Download Pre-Trained Weights (Hugging Face Hub / Kaggle)
Because the trained weights (~1.23 GB `model.pt` + encoder) exceed Git's file size limits, download them directly from **[Hugging Face (`Tanat05/Korcen-Laya`)](https://huggingface.co/Tanat05/Korcen-Laya)** or Kaggle:

```python
from huggingface_hub import snapshot_download
from predict import predict

model_dir = snapshot_download(repo_id="Tanat05/Korcen-Laya", local_dir="./model/korcen-laya")
# Automatically loads calibrated_thresholds.json if present (override with threshold=0.70 for low-prevalence chat)
result = predict(model_dir, "이 문장을 분류해 주세요", threshold=0.70)
print(result)
```

Or download via Kaggle CLI:

```bash
kaggle kernels output tanat05/korcen-laya -p model
```

### CLI Inference

```bash
# Uses calibrated_thresholds.json automatically (or 0.5 / max_non_spam if absent)
python predict.py model/korcen-laya "이 문장을 분류해 주세요"

# Recommended override for real-world ~3-4% toxic chat
python predict.py model/korcen-laya "이 문장을 분류해 주세요" --threshold 0.70 --decision-mode max_non_spam
```

### Local Training (`train.py`)

```bash
kaggle datasets download -d tanat05/laya-korean-toxicity-finetune -p data --unzip
python train.py --data-dir data --output-dir laya-korean-toxicity-model
```

---

## 7. Evaluation & Limitations

- **`v55` Stress-Test Result (`12/14`)**: Resolved the previous `v40`/`v44` neural false positive on **`"시발점이라는 뜻의 단어입니다"`** (now correctly passed as clean). At the aggressive `max_non_spam@0.37` benchmark threshold, `v55` flagged two expressive colloquial examples (`"와 이번 업데이트 퀄리티 진짜 미쳤다 ㅋㅋㅋ"`, `"존버하느라 빡치네"`). Raising the production threshold to **`0.70`** (with `0.55` strict / `0.85` lenient) mitigates these false positives in live chat.
- **Safety Notice**: Always evaluate on domain-specific held-out data and tune decision thresholds before enabling automated moderation actions. Do not rely solely on raw classifier scores for irreversible user penalties.
- **License**: **Korcen-Laya** (code & fine-tuned model weights) is released under the [Apache License 2.0](./LICENSE). The upstream backbone [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual) is licensed under Apache-2.0, and the fine-tuning dataset [`tanat05/laya-korean-toxicity-finetune`](https://www.kaggle.com/datasets/tanat05/laya-korean-toxicity-finetune) is released under CC0-1.0 (Public Domain).

---

## 8. References & Citation

- Ridnik, T., et al. (2021). *Asymmetric Loss For Multi-Label Classification*. ICCV 2021.
- Liang, X., et al. (2021). *R-Drop: Regularized Dropout for Neural Networks*. NeurIPS 2021.
- Clark, K., et al. (2020). *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*. ICLR 2020.
- Guo, C., et al. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.

```bibtex
@misc{tanat05_korcen_laya_2026,
  author       = {Tanat05},
  title        = {Korcen-Laya: Calibrated Multi-Label Korean Toxicity and Safety Moderation Model},
  year         = {2026},
  howpublished = {\url{https://github.com/Tanat05/Korcen-Laya}}
}
```
