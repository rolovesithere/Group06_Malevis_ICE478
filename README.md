# Group06_Malevis_ICE478

* **Course:** ICE478 - Machine Learning (Section 01), East West University
* **Instructor:** Dr. Raihan Ul Islam
* **Group:** 06 (Tasnim Ehsan Aurin `2022-3-50-019`, Rokya Bilkis `2023-1-50-012`, Kaniz Fatima `2023-1-50-014`)
* **Dataset:** MaleVis (14,226 raw RGB images; 13,601 unique after SHA-256 pixel deduplication; 26 classes)
* **Track:** Track 3 - Custom CNN + Attention (CBAM)

## Data Split (Leakage-Free, SEED=42)
* **Train:** 9,520 (70%) | **Validation:** 2,040 (15%) | **Test:** 2,041 (15%)
* Zero filepath or pixel-hash overlap across splits. Class imbalance handled via balanced training weights.

## How to Run
1. Open any notebook in `code/task1/`, `code/task2/`, or `code/task3/` in **Google Colab** with a **T4 GPU**.
2. Set `KAGGLE_KEY` in Colab Secrets to download `sohamkumar1703/malevis-dataset` and run all cells.
3. To run inference with the saved model (`models/Group06_Malevis_best.keras` and `models/label_map.json`), register the `ChannelAttention`, `SpatialAttention`, and `CBAM` custom layers from `code/task3/` before calling `tf.keras.models.load_model()`.

## Results

### Hold-Out Test Set (2,041 Images)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Params |
| :--- | :---: | :---: | :---: | :---: |
| Simple CNN (Task 2 Baseline) | 80.21% | 82.32% | 83.00% | 308,218 |
| EfficientNetB0 (Frozen) | 84.52% | 85.78% | 84.41% | 4,216,893 |
| DenseNet121 (Frozen) | 85.94% | 87.28% | 86.08% | 7,172,058 |
| ResNet50 (Best Baseline) | 89.17% | 90.50% | 89.44% | 23,853,338 |
| Custom CNN + CBAM (Task 2) | 89.86% | 91.19% | 90.04% | 312,556 |
| **Custom CNN + CBAM (Task 3 Final)** | **95.15%** | **95.95%** | **95.22%** | **312,556** |

### 5-Fold Cross-Validation & Ablations
* **5-Fold CV Macro-F1 (11,560 Dev Images):** Custom CNN + CBAM achieved **94.45% ± 0.60%** vs. ResNet50 **92.11% ± 0.64%** (Wilcoxon `W = 0.0`, `p = 0.0625`, winning 5/5 folds).
* **Ablation Findings (Val Macro-F1):** Full CBAM (**90.07%**) > Channel-Only (**89.60%**) > Spatial-Only (**89.08%**) > No Attention (**87.77%**). Disabling spatial/contrast augmentation (`augmentation_off`) improved validation Macro-F1 to **94.83%**.
* **Explainability:** Verified discriminative byte-texture regions using Grad-CAM and LIME.

## Repository Structure
```text
Group06_Malevis_ICE478/
├── README.md
├── code/          # task1/, task2/, task3/ notebooks
├── models/        # Group06_Malevis_best.keras, label_map.json
├── related_work/  # 5-paper summary PDF + papers/
└── report/        # task1/, task2/, task3/ PDF reports
```

    ├── task1/
    ├── task2/
    └── task3/
```
