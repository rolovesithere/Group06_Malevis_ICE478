# Group06_Malevis_ICE478 — Malware Image Classification using Custom CNN + CBAM Attention

* **Course:** ICE478 — Machine Learning (Section 01), East West University
* **Submitted To:** Dr. Raihan Ul Islam, Associate Professor, Department of CSE
* **Group:** 06
  * **Tasnim Ehsan Aurin** (2022-3-50-019)
  * **Rokya Bilkis** (2023-1-50-012)
  * **Kaniz Fatima** (2023-1-50-014)
* **Dataset:** MaleVis (Malware Vision — 26 classes: 25 malware families + 1 benign `Other` class)
* **Track:** Track 3 — Custom CNN + Attention (Convolutional Block Attention Module — CBAM)

---

## 1. Dataset & Leakage-Free Preprocessing Pipeline
* **Raw Dataset:** 14,226 RGB PNG byte-mapped images (`300×300×3`), spanning 25 malware families plus 1 benign class (`Other`, 1,832 raw images; smallest raw family `Agent`, 470 images; 3.90:1 raw imbalance ratio).
* **Decoded Pixel-Content Deduplication:** Before splitting, SHA-256 hashing on decoded pixel arrays identified **234 duplicate groups** and removed **625 redundant copies** (0 cross-family label conflicts), leaving **13,601 unique images** across all **26 evaluable families** (`Other`: 1,814 unique; `Fasong`: 155 unique; 11.70:1 post-deduplication ratio).
* **Locked Stratified Split (`SEED=42`):**
  * **Train:** 9,520 images (69.99%)
  * **Validation:** 2,040 images (15.00%)
  * **Hold-Out Test:** 2,041 images (15.01%)
* **Leakage & Imbalance Control:** Verified **0 filepath overlap** and **0 exact pixel-hash overlap** across all partitions. Images are resized to `224×224×3` and normalized to `[0, 1]` inside `tf.data`. Balanced class weights (`sklearn` `'balanced'`, ranging from `0.2883` for `Other` to `3.3592` for `Fasong`) are computed strictly from training labels.

---

## 2. How to Run

### A. Running the Notebooks (Google Colab)
1. Open any notebook under `code/task1/`, `code/task2/`, or `code/task3/` in **Google Colab**.
2. Set runtime to **Runtime → Change runtime type → T4 GPU**.
3. Store your Kaggle API token in Colab Secrets (`KAGGLE_KEY`) to fetch `sohamkumar1703/malevis-dataset` (`14,226` raw images).
4. Run all cells top-to-bottom. Outputs, metrics, and checkpoints save automatically to Google Drive.

### B. Loading the Best Saved Checkpoint (`models/Group06_Malevis_best.keras`)
```python
import json
import numpy as np
from PIL import Image
import tensorflow as tf

# Note: Register the custom ChannelAttention, SpatialAttention, and CBAM layers
# defined in code/task3/ before calling load_model()
model = tf.keras.models.load_model("models/Group06_Malevis_best.keras")

with open("models/label_map.json", "r") as f:
    label_map = {int(k): v for k, v in json.load(f).items()}

img = Image.open("sample_malware.png").convert("RGB").resize((224, 224))
arr = np.expand_dims(np.asarray(img, dtype=np.float32) / 255.0, axis=0)

probs = model.predict(arr)
pred_id = int(np.argmax(probs, axis=1)[0])
print(f"Predicted Family: {label_map[pred_id]} ({probs[0, pred_id]*100:.2f}%)")
```

---

## 3. Experimental Results

### A. Hold-Out Test Set Comparison (2,041 Untouched Images)

| Model | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 | Total Params | Size (MB) | Inference (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Simple CNN (Task 2 Baseline) | 80.21% | 82.80% | 82.00% | 82.32% | 83.00% | 308,218 | 1.18 | 2.94 |
| EfficientNetB0 (Frozen Baseline) | 84.52% | 86.10% | 85.95% | 85.78% | 84.41% | 4,216,893 | 16.09 | 4.90 |
| DenseNet121 (Frozen Baseline) | 85.94% | 87.60% | 87.45% | 87.28% | 86.08% | 7,172,058 | 27.36 | 7.35 |
| ResNet50 (Best Task 2 Baseline) | 89.17% | 90.85% | 90.62% | 90.50% | 89.44% | 23,853,338 | 90.99 | 6.37 |
| Custom CNN + CBAM (Task 2 Initial) | 89.86% | 91.32% | 91.52% | 91.19% | 90.04% | 312,556 | 3.70 | 4.97 |
| **Custom CNN + CBAM (Task 3 Final)** | **95.15%** | **95.95%** | **96.08%** | **95.95%** | **95.22%** | **312,556** | **3.70** | **9.53** |

*(Note: On the locked 2,041-image test set, `Task3_FinalModel` correctly classified **1,942 / 2,041** samples with only 99 errors, improving Macro-F1 by **+4.76 pp** over Task 2's initial CBAM model and **+5.45 pp** over frozen ResNet50 while using **76× fewer parameters**.)*

### B. 5-Fold Stratified Cross-Validation & Statistical Significance (11,560 Dev Images)
Evaluated across identical 5 stratified folds on the combined development set (`9,520 train + 2,040 val = 11,560` images; `2,041` test set untouched):

| Model | Macro-F1 (`mean ± std`) | Macro Recall (`mean ± std`) | Accuracy (`mean ± std`) |
| :--- | :---: | :---: | :---: |
| **Custom CNN + CBAM (Task 3 Final)** | **94.45% ± 0.60%** | **94.93% ± 0.68%** | **93.50% ± 0.68%** |
| ResNet50 (Best Task 2 Baseline) | 92.11% ± 0.64% | 92.26% ± 0.84% | 91.10% ± 0.71% |

* **Paired Wilcoxon Signed-Rank Test (Two-Sided, α = 0.05):** `W = 0.0`, `p = 0.0625`. Custom CNN + CBAM outperformed ResNet50 on **all 5 out of 5 folds** by **+2.34 percentage points** on average (note: with n=5 folds, the minimum achievable two-sided Wilcoxon p-value is 2/32 = 0.0625).

### C. Controlled Validation Ablation Summary (2,040 Val Images)

| Ablation Variant | Val Macro-F1 | Val Macro Recall | Val Accuracy | Δ Macro-F1 vs. Task 2 CBAM |
| :--- | :---: | :---: | :---: | :---: |
| **Augmentation OFF (`augmentation_off`)** | **94.83%** | **94.99%** | **94.17%** | **+4.76 pp** |
| Dropout = 0.0 (`dropout_0`) | 93.59% | 94.08% | 92.70% | +3.52 pp |
| 4 Conv Blocks (`blocks_4`) | 93.23% | 93.98% | 92.35% | +3.16 pp |
| Full CBAM (`first_model_cbam` / `ablation_cbam`) | 90.07% | 90.90% | 88.77% | 0.00 pp (ref) |
| Channel Attention Only (`ablation_channel`) | 89.60% | 90.68% | 88.28% | -0.47 pp |
| Spatial Attention Only (`ablation_spatial`) | 89.08% | 90.02% | 87.99% | -0.99 pp |
| No Attention (`ablation_cnn`) | 87.77% | 88.49% | 86.37% | -2.30 pp |
| 2 Conv Blocks (`blocks_2`) | 84.81% | 84.96% | 83.28% | -5.26 pp |
| BatchNorm OFF (`batchnorm_off`) | 84.30% | 85.06% | 82.99% | -5.77 pp |

### D. Explainable AI (Grad-CAM & LIME)
* Applied **Grad-CAM** (targeting `CBAM_attention`) and **LIME** superpixel explanations to test predictions (`correct_example`: `Other → Other`; `wrong_example`: `Other → Neshta`), verifying that the model focuses on localized byte-texture patterns while avoiding claims of semantic PE-header structure on synthetic byte-mapped images.

---

## 4. Repository Structure
```text
Group06_Malevis_ICE478/
├── README.md
├── code/
│   ├── task1/
│   ├── task2/
│   └── task3/
├── models/
│   ├── Group06_Malevis_best.keras
│   └── label_map.json
├── related_work/
│   └── papers/
└── report/
    ├── task1/
    ├── task2/
    └── task3/
```
