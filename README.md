# 🔬 Cervical Cancer Cell Segmentation and Classification

A deep-learning pipeline for Pap-smear screening on the **Herlev** dataset: a **U-Net** finds the nucleus and cytoplasm of each cell, and a **ResNet-50 + Vision Transformer (ViT-B/16)** ensemble decides whether the cell is **Normal** or **Abnormal**. Every decision comes with a Grad-CAM heat-map, and a simple Gradio interface lets you upload a cell image and get the result.

> Digital Image Processing course project (Section 3060), Taif University · Supervisor: Dr. Schahrazad Soltane

![U-Net segmentation](figures/seg_examples.png)

## Results (held-out test set: 121 cells from 44 patients)

| Model (mean of 3 seeds) | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| ResNet-50 | 97.5% | 100% | 96.6% | 0.982 | 0.999 |
| ViT-B/16 | 95.0% | 99.6% | 93.5% | 0.964 | 0.997 |
| **Ensemble + TTA** | **98.1%** | **100%** | **97.3%** | **0.986** | **0.999** |

**Segmentation (U-Net):** Dice 0.96 for the nucleus, 0.89 for the cytoplasm, mean IoU 0.86.

![Classification results](figures/cls_comparison.png)

## Pipeline

1. **Pre-processing:** letterbox resize to 256×256; augmentation (rotation, scale, flip, brightness, stain colour, blur, noise) on training images only
2. **Segmentation:** U-Net with a ResNet-34 encoder → background / cytoplasm / nucleus (Dice + cross-entropy loss)
3. **Feature extraction:** N/C ratio, areas, colour, shape and GLCM texture, with a Random-Forest baseline
4. **Classification:** ResNet-50 and ViT-B/16, ImageNet pre-trained and fine-tuned, 3 seeds each (7 deep models in total)
5. **Ensemble + TTA:** soft voting of both models over several views of each image
6. **Evaluation & explainability:** accuracy, F1, AUC, bootstrap CI, McNemar test, Grad-CAM, ViT attention rollout, robustness and calibration checks

**Bonus (Cell 23B):** a full ResNet-50 (CNN) vs ViT-B/16 (Transformer) comparison.

![Live test on a new cell](figures/fastrun_sample_5_severe_dysplastic_149056785-149056813-002.png)

## Dataset

[Herlev Pap-smear dataset](https://mde-lab.aegean.gr/index.php/downloads/) (`smear2005`): 917 single-cell images in 7 classes (242 normal, 675 abnormal), each with an expert segmentation mask, from about 323 slides/patients. The data is split by patient (683 train · 113 validation · 121 test), so no patient appears in two sets. The images are not stored in this repository: download `smear2005.zip` from the official source.

## How to run

1. Put `smear2005.zip` in the root of your Google Drive.
2. Open `code/AlOtaibi_Renad_CervicalCancer_Herlev_notebook.ipynb` in Google Colab, choose **Runtime › T4 GPU**, and run the cells in order.
3. **Interface:** after training, run Cell 30 (FAST-RUN), then the cell in [`interface/interface_cell.py`](interface/interface_cell.py). See [`interface/README.md`](interface/README.md).

## Repository structure

| Path | Content |
|---|---|
| `code/` | Colab notebook, the same code as a `.py` script, and a full code explanation (Arabic, PDF) |
| `interface/` | Gradio interface and 5 demo images |
| `results/` | CSV tables and `final_summary.txt` |
| `figures/` | All figures used in the report |
| `presentation/` | Project slides |

## Team

Lina Eidhah Alnemari · Renad Saad AL-Osaimi · Renad Nahar AL-Otaibi · Hatun Mohammed Alsaif

> Academic prototype, not a clinical or diagnostic tool.
