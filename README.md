# Group06_Malevis_CSE475 — Malware Image Classification using Custom CNN + CBAM Attention

* **Group:** 06 ([Member 1 Name - ID], [Member 2 Name - ID], [Member 3 Name - ID])
* **Course:** CSE475 — Machine Learning
* **Dataset:** MaleVis (Malware Vision — 26 classes: 25 malware families + 1 benign `Other` class)
* **Track:** Track 3 — Custom CNN + Attention (Convolutional Block Attention Module — CBAM)

---

## Overview & Data Leakage Prevention
Raw MaleVis contains **14,226** RGB byte-mapped malware images (`300×300`). Before splitting, we performed decoded pixel-content SHA-256 deduplication, removing **625 exact duplicates** to yield **13,601 unique images**. These were split using stratified sampling (`SEED=42`) into locked partitions with **zero pixel-hash or filepath overlap**:
* **Train:** 9,520 images (70%)
* **Validation:** 2,040 images (15%)
* **Hold-out Test:** 2,041 images (15%)

Class imbalance is handled using balanced class weights computed strictly on the training set (`make_class_weights()`).

---

## How to Run

### 1. Environment Setup (Google Colab)
All notebooks in `code/` are designed to run in Google Colab with a **T4 GPU**:
1. Open any notebook from `code/task1/`, `code/task2/`, or `code/task3/` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Configure your Kaggle API credentials in Colab Secrets (`KAGGLE_KEY`) to download the MaleVis dataset (`sohamkumar1703/malevis-dataset`).
4. Run all cells top-to-bottom. Outputs and checkpoints save automatically to Google Drive.

### 2. Inference with the Saved Best Model
To load the trained final model (`models/Group06_Malevis_best.keras`) and class mapping (`models/label_map.json`):

```python
import json
import numpy as np
from PIL import Image
import tensorflow as tf

# Note: Register the custom ChannelAttention, SpatialAttention, and CBAM layers
# from code/task3/ before calling load_model()
model = tf.keras.models.load_model("models/Group06_Malevis_best.keras")

with open("models/label_map.json", "r") as f:
    label_map = {int(k): v for k, v in json.load(f).items()}

img = Image.open("sample_malware.png").convert("RGB").resize((224, 224))
arr = np.expand_dims(np.asarray(img, dtype=np.float32) / 255.0, axis=0)

probs = model.predict(arr)
pred_id = int(np.argmax(probs, axis=1)[0])
print(f"Predicted Family: {label_map[pred_id]} ({probs[0][pred_id]*100:.2f}%)")
```

---

## Results Summary

### 1. Hold-Out Test Set Performance (2,041 Untouched Images)

| Model | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 | Parameters | Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Simple CNN (Task 2 Baseline) | 80.21% | 82.80% | 82.00% | 82.32% | 83.00% | 308,218 | 3.60 |
| EfficientNetB0 (Frozen Baseline) | 84.52% | 86.10% | 85.95% | 85.78% | 84.41% | 4,216,893 | 16.50 |
| DenseNet121 (Frozen Baseline) | 85.94% | 87.60% | 87.45% | 87.28% | 86.08% | 7,172,058 | 28.10 |
| ResNet50 (Best Task 2 Baseline) | 89.17% | 90.85% | 90.62% | 90.50% | 89.44% | 23,853,338 | 90.99 |
| Custom CNN + CBAM (Task 2 Initial) | 89.86% | 91.32% | 91.52% | 91.19% | 90.04% | 312,556 | 3.70 |
| **Custom CNN + CBAM (Task 3 Final)** | **95.15%** | **95.95%** | **96.08%** | **95.95%** | **95.22%** | **312,556** | **3.70** |

### 2. 5-Fold Stratified Cross-Validation & Significance Test (11,560 Dev Images)
* **Custom CNN + CBAM (Task 3 Final):** `94.45% ± 0.60%` Macro-F1 (`93.50% ± 0.68%` Accuracy)
* **ResNet50 (Best Task 2 Baseline):** `92.11% ± 0.64%` Macro-F1 (`91.10% ± 0.71%` Accuracy)
* **Wilcoxon Signed-Rank Test (Two-Sided, α=0.05):** `W = 0.0`, `p = 0.0625` (Custom CNN + CBAM outperformed ResNet50 on all 5 out of 5 folds by +2.34 percentage points on average, with 76× fewer parameters).

### 3. Key Ablation & Explainability Findings
* **Attention Ablation (Validation Macro-F1):** Full CBAM (`90.07%`) > Channel-Only (`89.60%`) > Spatial-Only (`89.08%`) > No Attention (`87.77%`).
* **Domain-Specific Improvement:** Disabling spatial/contrast augmentation (`augmentation=False`) preserved exact byte-to-pixel structure and yielded the largest single validation gain (**+4.76 pp**, from `90.07%` to `94.83%`).
* **Explainability (XAI):** Grad-CAM and LIME overlays confirm the model focuses on localized byte-texture regions characteristic of each malware family.

---

## Repository Structure
```text
Group06_Malevis_CSE475/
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
