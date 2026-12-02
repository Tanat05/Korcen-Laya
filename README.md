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
> **Korcen-Laya** is a fine-tuned Korean content moderation model built upon the multilingual ModernBERT backbone ([`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual), 322M parameters). Designed for real-time Korean community moderation under severe real-world class imbalance (**94.9% benign vs. 5.1% toxic**), the model jointly predicts **9 fine-grained safety categories** and a **consolidated violation (`flagged`) score**. To improve long-tail recall (classes as sparse as 0.01%) and suppress Korean lexical false positives (e.g., benign Sino-Korean compounds such as *"시발점"*, *"시발역"*), our Kaggle v37 training pipeline integrates **Asymmetric Loss (ASL)**, **Layer-wise Learning Rate Decay (LLRD)**, **R-Drop consistency regularization**, **Exponential Moving Average (EMA)**, and **validation-calibrated per-class thresholds**.

- **Hugging Face Model Hub (Weights & Model Card)**: [`Tanat05/Korcen-Laya`](https://huggingface.co/Tanat05/Korcen-Laya)
- **Kaggle Training Notebook (Latest v37)**: [`tanat05/korcen-laya`](https://www.kaggle.com/code/tanat05/korcen-laya)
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

- **Corpus Scale**: 10 curated JSONL batches (`101,232` raw records → **`76,497` deduplicated unique samples**, `24,735` duplicates removed).
- **Distribution**: Clean `72,583` (`94.9%`) / Flagged `3,914` (`5.1%`).
- **Hard-Negative Mitigation**: Incorporates `benign_shibal_compounds_batch.jsonl` to reduce substring false positives on standard Korean vocabulary (e.g., *시발점*, *시발역*, *시발차*).
- **Split**: **Train 70% (`53,547`)** / **Validation 15% (`11,475`)** / **Held-out Test 15% (`11,475`)**.

---

## 3. Training Methodology (Kaggle v37 Pipeline)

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
   Evaluates shadow EMA weights ($\text{decay} = 0.999$) and searches per-category optimal thresholds across $[0.20, 0.80]$ (`calibrated_thresholds.json`).

### Compute & Hyperparameters

| Configuration | Value |
| :--- | :--- |
| Hardware | 2 × NVIDIA Tesla T4 (`nn.DataParallel`, 30 GB total VRAM) |
| Precision | Mixed Precision (`FP16` autocast + `FP32` ASL / KL loss) |
| Batch Size / Max Length | `64` / `128` tokens |
| Epochs / Optimizer Steps | `4` epochs / `3,344` steps |
| Optimizer & Schedule | `AdamW` (`weight_decay=0.01`), Cosine schedule (10% warmup), `grad_clip=1.0` |

---

## 4. Model Compression & Distillation (`Korcen-Laya-Mini`, Kaggle v38)

To meet ultra-low-latency CPU moderation budgets without sacrificing high-frequency toxicity detection, the Kaggle v38 pipeline distills the 22-layer Teacher into a compact **6-layer `Korcen-Laya-Mini`** student and exports a **Dynamic INT8** variant:

1. **Uniform Transformer Layer Pruning** *(Sanh et al., NeurIPS 2019 Workshop — DistilBERT)*  
   Initializes a 6-layer `ModernBertModel` student by selecting evenly spaced teacher transformer layers (`[0, 4, 8, 12, 16, 21]`), cutting encoder depth by **72.7%**.

2. **Response-Based Knowledge Distillation** *(Hinton et al., 2015)*  
   Trains the 6-layer student for 3 epochs (`batch_size=64`, LLRD $\text{LR}_{\text{top}}=5\times 10^{-5}$) by combining ground-truth Asymmetric Loss with temperature-scaled soft targets ($T = 2.0$) from the frozen 22-layer teacher:
   $$\mathcal{L}_{\text{KD}} = \frac{1}{2}\,\mathcal{L}_{\text{ASL}}(z_S, y) + \frac{1}{2}\,T^2\,\mathcal{L}_{\text{BCE}}\!\left(\frac{z_S}{T},\ \sigma\!\left(\frac{z_T}{T}\right)\right)$$

3. **Post-Training Dynamic INT8 Quantization** *(Jacob et al., CVPR 2018)*  
   Quantizes all `nn.Linear` projection weights to `qint8` (`torch.ao.quantization.quantize_dynamic`) with dynamic activation scaling for zero-GPU CPU inference (`model_int8.pt`).

4. **Validation Threshold Calibration & Hard-Negative Verification**  
   Independently calibrates per-category thresholds (`calibrated_thresholds.json`) on the student validation probabilities and benchmarks Teacher vs. Student-FP32 vs. Student-INT8 on CPU latency (`ms/msg`), parameter count, model size, held-out F1, and Korean compound sanity checks (*시발점*, *시발역*).

| Variant | Layers | Quantization | Benchmarked Metrics |
| :--- | :---: | :---: | :--- |
| **Korcen-Laya Teacher** | 22L | `FP32` | Held-Out Binary F1, Cat Macro-F1, CPU ms/msg (`1.00x` baseline) |
| **Korcen-Laya-Mini Student** | 6L | `FP32` | Held-Out Binary F1, Cat Macro-F1, Size MB, CPU Speedup |
| **Korcen-Laya-Mini INT8** | 6L | `QInt8` (`nn.Linear`) | Held-Out Binary F1, Cat Macro-F1, Size MB, CPU Speedup |

*(Live Kaggle v38 metrics are exported automatically to `/kaggle/working/laya-korean-toxicity-mini/benchmark_compact.json`.)*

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

- **Baseline vs. v37/v38 Pipeline**: The original `31,191`-sample BCE baseline achieved ~`0.09` category macro-F1 due to extreme class sparsity. The v37 pipeline improved validation category macro-F1 to **`0.6034`** (`53,547` train / `11,475` val / `11,475` test) via ASL, LLRD, R-Drop, EMA, and per-class threshold calibration.
- **Hard-Negative Coverage**: v38 adds `benign_shibal_compounds_v2.jsonl` (`390` additional curated sentences) alongside `Korcen-Laya-Mini` 6L distillation & INT8 quantization benchmarking.
- **Safety Notice**: Always evaluate on domain-specific held-out data and tune decision thresholds before enabling automated moderation actions. Do not rely solely on raw classifier scores for irreversible user penalties.
- **Licenses**: Check the upstream licenses for [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual), [Convai Laya](https://github.com/convaiinnovations/laya), and the Kaggle dataset.

---

## 8. References & Citation

- Ridnik, T., et al. (2021). *Asymmetric Loss For Multi-Label Classification*. ICCV 2021.
- Liang, X., et al. (2021). *R-Drop: Regularized Dropout for Neural Networks*. NeurIPS 2021.
- Clark, K., et al. (2020). *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*. ICLR 2020.
- Guo, C., et al. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.
- Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. NeurIPS Deep Learning Workshop 2014 / arXiv:1503.02531.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. NeurIPS EMC² Workshop 2019.
- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR 2018.

```bibtex
@misc{tanat05_korcen_laya_2026,
  author       = {Tanat05},
  title        = {Korcen-Laya: Calibrated Multi-Label Korean Toxicity and Safety Moderation Model},
  year         = {2026},
  howpublished = {\url{https://github.com/Tanat05/Korcen-Laya}}
}
```
