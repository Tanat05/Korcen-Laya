# Korcen-Laya: Calibrated Multi-Label Korean Toxicity & Safety Moderation Model

<p>
  <img src="https://img.shields.io/badge/Backbone-ModernBERT%20(322M)-blue?style=flat-square" alt="Backbone" />
  <img src="https://img.shields.io/badge/Task-9--Class%20Multi--Label%20Moderation-orange?style=flat-square" alt="Task" />
  <img src="https://img.shields.io/badge/Method-ASL%20%7C%20LLRD%20%7C%20R--Drop%20%7C%20EMA-blueviolet?style=flat-square" alt="Method" />
  <img src="https://img.shields.io/badge/PyTorch-2.11%20%2B%20CUDA%2012.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Hugging%20Face-Tanat05%2FKorcen--Laya-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/Kaggle-Notebook-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle" />
</p>

> **Abstract**  
> **Korcen-Laya** is a fine-tuned Korean content moderation model built upon the multilingual ModernBERT backbone ([`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual), 322M parameters). Designed for real-time Korean community moderation under severe real-world class imbalance (**94.9% benign vs. 5.1% toxic**), the model jointly predicts **9 fine-grained safety categories** and a **consolidated violation (`flagged`) score**. To improve long-tail recall (classes as sparse as 0.01%) and suppress Korean lexical false positives (e.g., benign Sino-Korean compounds such as *"시발점"*, *"시발역"*), our Kaggle v40 training pipeline integrates **Asymmetric Loss (ASL)**, **Layer-wise Learning Rate Decay (LLRD)**, **R-Drop consistency regularization**, **Exponential Moving Average (EMA)**, and **validation-calibrated per-class thresholds**.

- **Hugging Face Model Hub (Weights & Model Card)**: [`Tanat05/Korcen-Laya`](https://huggingface.co/Tanat05/Korcen-Laya)
- **Kaggle Training Notebook (v40 Benchmarks)**: [`tanat05/korcen-laya`](https://www.kaggle.com/code/tanat05/korcen-laya)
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

| Category | Scope | Positive Samples | Ratio |
| :--- | :--- | ---: | ---: |
| `harassment` | Profanity, insults, abusive curses, family slurs | 2,733 | 3.57% |
| `spam` | Unsolicited ads, invite spam, phishing | 839 | 1.10% |
| `illicit` | Illegal gambling, drugs, fraud, scams | 806 | 1.05% |
| `hate` | Hate speech targeting protected groups | 385 | 0.50% |
| `violence` | Promotion or depiction of physical violence | 222 | 0.29% |
| `self_harm` | Suicide or self-harm encouragement | 85 | 0.11% |
| `sexual` | Explicit sexual content | 54 | 0.07% |
| `threatening` | Physical or death threats | 22 | 0.03% |
| `sexual_minors` | Child sexual exploitation / abuse material | 8 | 0.01% |

---

## 2. Dataset & Hard-Negative Curation

- **Corpus Scale (Kaggle v40)**: 11 curated JSONL batches (`101,622` raw records → **`76,874` deduplicated unique samples**, `24,748` duplicates removed).
- **Hard-Negative Mitigation**: Incorporates `benign_shibal_compounds_batch.jsonl` and `benign_shibal_compounds_v2.jsonl` to reduce substring false positives on standard Korean vocabulary (e.g., *시발점*, *시발역*, *시발차*).
- **Split (v40)**: **Train 70.0% (`53,811`, Toxic: `3,004`)** / **Validation 15.0% (`11,531`, Toxic: `643`)** / **Benchmark Test 15.0% (`11,532`, Toxic: `644`)**.

---

## 3. Training Methodology (Kaggle v40 Pipeline)

To address extreme class sparsity and improve decision boundary generalization:

1. **Asymmetric Loss (ASL)** *(Ridnik et al., ICCV 2021)*  
   Down-weights easy negative gradients in `FP32` under mixed precision:
   - Category Head: $\gamma_- = 4.0,\ \gamma_+ = 0.0,\ m = 0.05$
   - Flagged Head: $\gamma_- = 2.0,\ \gamma_+ = 0.0,\ m = 0.02$

2. **Layer-wise Learning Rate Decay (LLRD)** *(Sun et al., 2019; Clark et al., ICLR 2020)*  
   Applies exponential decay ($\xi = 0.92$) across `48` parameter groups ($\text{LR}_{\text{top}} = 2\times 10^{-5}$, $\text{LR}_{\text{head}} = 1\times 10^{-4}$, biases/LayerNorm excluded from weight decay).

3. **R-Drop Regularization** *(Liang et al., NeurIPS 2021)*  
   Minimizes symmetric Bernoulli KL divergence across two stochastic dropout forward passes per step ($\alpha = 0.3$):
   $$\mathcal{L} = \frac{1}{2}\left(\mathcal{L}_{\text{ASL}}^{(1)} + \mathcal{L}_{\text{ASL}}^{(2)}\right) + \alpha \cdot \mathcal{D}_{\text{KL}}^{\text{sym}}\left(p^{(1)} \,\|\, p^{(2)}\right)$$

4. **Model EMA & Validation Threshold Calibration** *(Guo et al., ICML 2017)*  
   Evaluates shadow EMA weights ($\text{decay} = 0.999$) and calibrates per-category thresholds (`v40`: `sexual: 0.35`, `sexual_minors: 0.20`, `hate: 0.50`, `harassment: 0.65`, `threatening: 0.40`, `violence: 0.55`, `illicit: 0.55`, `self_harm: 0.50`, `spam: 0.55`, `flagged: 0.65`).

### Compute & Hyperparameters

| Configuration | Value |
| :--- | :--- |
| Hardware | 2 × NVIDIA Tesla T4 (`nn.DataParallel`, 30 GB total VRAM) |
| Precision | Mixed Precision (`FP16` autocast + `FP32` ASL / KL loss) |
| Batch Size / Max Length | `64` / `128` tokens |
| Epochs / Optimizer Steps | `4` epochs / `3,360` steps (`v40`) |
| Optimizer & Schedule | `AdamW` (`weight_decay=0.01`), Cosine schedule (10% warmup), `grad_clip=1.0` |

---

## 4. Benchmark Performance & Inference Latency

### 4.1 In-Domain Validation Progression (`tanat05/laya-korean-toxicity-finetune`)

| Version | Training Split | Validation / Test | Method | Combined Macro-F1 |
| :--- | :---: | :---: | :--- | ---: |
| `v1` Baseline (`2026-11-14`) | `7,000` | `1,500` / `1,500` | Standard BCE | `0.0741` |
| `v37` Release (`2026-12-02`) | `53,547` | `11,475` / `11,475` | ASL + LLRD + R-Drop + EMA | `0.6034` |
| **`v40` Kaggle Benchmark (`2026-12-02`)** | **`53,811`** | **`11,531` / `11,532`** | **ASL + LLRD + R-Drop + EMA (Epoch 3 EMA)** | **`0.6254`** |

> **v40 Best Validation Breakdown (Epoch 3 EMA)**: `Flagged-F1 = 0.8301` · `Cat-Macro-F1 = 0.4207` · `Combined Macro-F1 = 0.6254` (`0.625404`)

### 4.2 9-Way Held-Out Benchmark Comparison (Kaggle v40)

Evaluated on `200` balanced held-out test samples (`100` Clean / `100` Toxic) on Kaggle NVIDIA Tesla T4 GPU:

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | FPR (오탐율 %) | FNR (미탐율 %) | Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Fine-Tuned Laya (Korcen-Laya v40)`** | **90.5** | **100.0** | **81.0** | **89.5** | **0.0** | **19.0** | **23.21** |
| `Beomi HateSpeech (KcBERT)` | 57.5 | 55.4 | 77.0 | 64.4 | 62.0 | 23.0 | 9.96 |
| `2tle Curse Detection (KcELECTRA)` | 71.5 | 97.8 | 44.0 | 60.7 | 1.0 | 56.0 | 9.64 |
| `Korcen-ML (VDCNN)` | 69.5 | 89.8 | 44.0 | 59.1 | 5.0 | 56.0 | 68.69 |
| `Heuristic (Regex/Jamo)` | 69.5 | 100.0 | 39.0 | 56.1 | 0.0 | 61.0 | 0.00 |
| `Smilegate UnSmile (KcELECTRA)` | 67.5 | 94.9 | 37.0 | 53.2 | 2.0 | 63.0 | 11.50 |
| `Korcen (Rule-based)` | 65.5 | 97.0 | 32.0 | 48.1 | 1.0 | 68.0 | 0.15 |
| `Original Laya (Base)` | 65.5 | 100.0 | 31.0 | 47.3 | 0.0 | 69.0 | 29.11 |
| `HateScore (RoBERTa)` | 64.0 | 91.2 | 31.0 | 46.3 | 3.0 | 69.0 | 9.39 |

#### Category-by-Category Accuracy Breakdown (200 Samples, Kaggle v40)

| Category | Samples | Korcen | Heuristic | Korcen-ML | UnSmile | Beomi | 2tle Curse | HateScore | Base Laya | **Fine-Tuned Laya** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Clean` | 100 | 99.0% | 100.0% | 95.0% | 98.0% | 38.0% | 99.0% | 97.0% | 100.0% | **100.0%** |
| `harassment` | 62 | 45.2% | 54.8% | 61.3% | 50.0% | 96.8% | 62.9% | 40.3% | 16.1% | **82.3%** |
| `illicit` | 24 | 0.0% | 0.0% | 4.2% | 0.0% | 20.8% | 0.0% | 4.2% | 75.0% | **87.5%** |
| `violence` | 6 | 0.0% | 16.7% | 16.7% | 16.7% | 100.0% | 16.7% | 16.7% | 33.3% | **50.0%** |
| `hate` | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 25.0% | **100.0%** |
| `self_harm` | 2 | 0.0% | 0.0% | 0.0% | 50.0% | 100.0% | 0.0% | 0.0% | 0.0% | **50.0%** |
| `spam` | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **50.0%** |

### 4.3 External Zero-Shot Korean Toxicity & Profanity Benchmarks (`v37` Server Checkpoint)

Evaluated **zero-shot** (no dataset-specific fine-tuning) on the production `v37` checkpoint (`FP32` SDPA, `max_length=128`) against standard public Korean benchmarks:

- **Korean UnSmile** *(Smilegate AI, 2022 — `valid` split, $N = 3{,}737$: `2,802` toxic / `935` clean; `악플/욕설` profanity subset $N = 786$)*
- **BEEP!** *(Moon et al., SocialNLP@ACL 2020 — `labeled/dev.tsv`, $N = 471$: `311` hate+offensive / `160` clean)*

| Benchmark | Decision Rule | Accuracy | Precision | Recall | Binary F1 | ROC-AUC | Subset Recall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Korean UnSmile** ($N=3{,}737$) | **`Calibrated v37`** | **58.12%** | **93.59%** | **47.39%** | **0.6292** | **0.7769** | `46.44%` (`악플/욕설`) |
| Korean UnSmile ($N=3{,}737$) | `Max-Score @ 0.50` | 54.56% | 96.23% | 41.01% | 0.5751 | 0.7769 | `40.59%` (`악플/욕설`) |
| Korean UnSmile ($N=3{,}737$) | `Flagged Head @ 0.50` | 54.29% | 96.36% | 40.58% | 0.5711 | 0.7766 | `39.95%` (`악플/욕설`) |
| **BEEP!** ($N=471$) | **`Calibrated v37`** | **41.19%** | **86.96%** | **12.86%** | **0.2241** | **0.6514** | `24.59%` (`hate`) |
| BEEP! ($N=471$) | `Max-Score @ 0.50` | 39.92% | 91.18% | 9.97% | 0.1797 | 0.6514 | `22.13%` (`hate`) |
| BEEP! ($N=471$) | `Flagged Head @ 0.50` | 39.49% | 90.62% | 9.32% | 0.1691 | 0.6441 | `21.31%` (`hate`) |

> **BEEP! Label Breakdown (`Calibrated v37` / `Max-Score @ 0.50`)**  
> `hate` ($N=122$): `24.59%` / `22.13%` · `offensive` ($N=189$): `5.29%` / `2.12%` · `none` ($N=160$, false-positive rate): **`3.75%`** / **`1.87%`**

### 4.4 CPU Inference Latency (`batch_size=1`, `v37` Server Checkpoint)

Measured on an 8-core ARM64 Linux CPU host (`LAYA_NUM_THREADS=6`, PyTorch `FP32` SDPA, `max_length=128`, 5 warmup + 50 timed Korean UnSmile samples):

| Runtime | Mean Latency | Median (`p50`) | Tail (`p95`) |
| :--- | ---: | ---: | ---: |
| ARM64 CPU (`FP32`, SDPA, 6 threads) | **157.70 ms/msg** | **147.88 ms/msg** | **221.43 ms/msg** |

---

## 5. Repository Files

- [`toxicity_model.py`](toxicity_model.py): ModernBERT dual-head classifier definition and model loader
- [`train.py`](train.py): Local JSONL fine-tuning CLI (`model.pt`, `encoder/`, `tokenizer/`, `training_summary.json`)
- [`predict.py`](predict.py): CLI and Python inference entrypoint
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
result = predict(model_dir, "이 문장을 분류해 주세요")
print(result)
```

Or download via Kaggle CLI:

```bash
kaggle kernels output tanat05/korcen-laya -p model
```

### CLI Inference

```bash
python predict.py model/korcen-laya "이 문장을 분류해 주세요"
```

### Local Training (`train.py`)

```bash
kaggle datasets download -d tanat05/laya-korean-toxicity-finetune -p data --unzip
python train.py --data-dir data --output-dir laya-korean-toxicity-model
```

---

## 7. Evaluation & Limitations

- **Kaggle v40 & v37 Progression**: From the `v1` BCE baseline (`0.0741` Combined Macro-F1), `v37` reached `0.6034` and **`v40`** reached **`0.6254`** (`Flagged-F1 = 0.8301`, `Cat-Macro-F1 = 0.4207`). In Kaggle `v40`'s 9-way comparison across `200` held-out test samples (`100` Clean / `100` Toxic), Fine-Tuned Laya achieved **`90.5%` Accuracy**, **`100.0%` Precision**, **`81.0%` Recall**, **`89.5%` F1-Score**, and **`0.0%` FPR** (`23.21 ms` T4 latency). On external zero-shot benchmarks (`v37` server checkpoint), it scored `0.7769` ROC-AUC (`93.59%` precision) on Korean UnSmile and `0.6514` ROC-AUC (`86.96%` precision) on BEEP!.
- **Neural-Only False-Positive Limitation (`시발점`)**: Even in Kaggle `v40` (despite `Clean` `100.0%` overall held-out accuracy), the neural stress test still flagged `"시발점이라는 뜻의 단어입니다"`, and raw `v37` server weights also assign high scores to `"시발점"` (`0.9988`) and `"이 사건이 시발점이 되었다"` (`0.9999`). Production deployments should retain deterministic compound safelists or context overrides alongside neural scoring.
- **Safety Notice**: Always evaluate on domain-specific held-out data and tune decision thresholds before enabling automated moderation actions. Do not rely solely on raw classifier scores for irreversible user penalties.
- **Licenses**: Check the upstream licenses for [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual), [Convai Laya](https://github.com/convaiinnovations/laya), and the Kaggle dataset.

---

## 8. References & Citation

- Ridnik, T., et al. (2021). *Asymmetric Loss For Multi-Label Classification*. ICCV 2021.
- Liang, X., et al. (2021). *R-Drop: Regularized Dropout for Neural Networks*. NeurIPS 2021.
- Clark, K., et al. (2020). *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*. ICLR 2020.
- Guo, C., et al. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.
- Moon, J., Cho, W. I., & Lee, J. (2020). *BEEP! Korean Corpus of Online News Comments for Toxic Speech Detection*. SocialNLP @ ACL 2020.
- Smilegate AI (2022). *Korean UnSmile Dataset* ([`smilegate-ai/kor_unsmile`](https://huggingface.co/datasets/smilegate-ai/kor_unsmile)).

```bibtex
@misc{tanat05_korcen_laya_2026,
  author       = {Tanat05},
  title        = {Korcen-Laya: Calibrated Multi-Label Korean Toxicity and Safety Moderation Model},
  year         = {2026},
  howpublished = {\url{https://github.com/Tanat05/Korcen-Laya}}
}
```
