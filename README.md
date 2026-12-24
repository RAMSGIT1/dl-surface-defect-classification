# DL-05 — Industrial Surface Defect Classification

**Domain:** Manufacturing  
**Dataset:** [NEU Surface Defect Database (Kaggle)](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)  
**Tech Stack:** PyTorch, torchvision, OpenCV, PIL, scikit-learn, matplotlib, seaborn

---

## 1. Project Overview, Problem Statement & Objectives

### Problem Statement
Identify categories of visible defects in hot-rolled steel surface images across **6 classes**: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`.

### Objectives
1. **Data Inspection & Preprocessing:** Load and inspect the NEU Surface Defect Database using OpenCV and PIL, resize images to `224 × 224`, and apply ImageNet normalization.
2. **Leak-Free Splitting:** Split the training folder into **85% Train (`1,224` images)** and **15% Validation (`216` images)** while keeping the official validation folder (**`360` images**, 60 per class) as an untouched **held-out test set**.
3. **Transfer Learning:** Fine-tune the classification head of a pretrained **ResNet50** model (`12,294` trainable parameters out of `23,520,326` total).
4. **Complete Deep Learning Evidence:** Generate training/validation learning curves, held-out test metrics (Accuracy, Precision, Recall, F1-score), a confusion matrix, sample predictions, and a working single-image inference demonstration.

---

## 2. Technology Stack & System Workflow

- **Language:** Python 3.x (Local Jupyter / VS Code)
- **Deep Learning:** `torch`, `torchvision` (`ResNet50` with pretrained ImageNet weights)
- **Computer Vision:** `opencv-python`, `Pillow` (PIL)
- **Evaluation & Visualization:** `scikit-learn`, `matplotlib`, `seaborn`, `pandas`, `numpy`
- **Dataset Hosting:** `kagglehub` (`kaustubhdikshit/neu-surface-defect-database`)

```text
[Kagglehub Download: NEU-DET]
        │
        ▼ (os.listdir + OpenCV/PIL inspection)
[ImageFolder + Transforms: Resize(224×224) + ImageNet Normalize]
   • Train: 1,224 images (85% of train folder)
   • Val  :   216 images (15% of train folder)
   • Test :   360 images (held-out official validation folder)
        │
        ▼ (ResNet50 Transfer Learning — Frozen Backbone + Linear(2048→6))
[Training: 5 Epochs, Adam (lr=0.001), CrossEntropyLoss]
        │
        ▼ (Evaluation & Export)
   • outputs/best_resnet50.pth
   • outputs/sample_defects.png
   • outputs/learning_curves.png
   • outputs/classification_report.txt
   • outputs/confusion_matrix.png
   • outputs/sample_predictions.png
```

---

## 3. Installation & Execution Instructions

```bash
git clone https://github.com/YOUR_USERNAME/dl-05-surface-defect-classification.git
cd dl-05-surface-defect-classification
pip install -r requirements.txt
```
Open the notebook in Jupyter / VS Code and run all cells sequentially. `kagglehub` automatically downloads the dataset on the first run.

---

## 4. Evaluation Results (Held-Out Test Set: 360 Images)

### Training Summary (5 Epochs)
- **Best Validation Accuracy:** **99.07%** (Epoch 4 & Epoch 5, Val Loss: `0.0846`)
- **Final Train Accuracy:** **97.47%** (Train Loss: `0.1480`)

### Held-Out Test Performance
- **Overall Test Accuracy:** **95.56%** (`344 / 360` correct)
- **Macro Avg F1-Score:** **0.9548**

| Defect Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `crazing` | 0.9231 | **1.0000** | 0.9600 | 60 |
| `inclusion` | **1.0000** | 0.8167 | 0.8991 | 60 |
| `patches` | **1.0000** | **1.0000** | **1.0000** | 60 |
| `pitted_surface` | 0.9077 | 0.9833 | 0.9440 | 60 |
| `rolled-in_scale` | **1.0000** | 0.9333 | 0.9655 | 60 |
| `scratches` | 0.9231 | **1.0000** | 0.9600 | 60 |
| **Accuracy** | | | **0.9556** | **360** |
| **Macro Avg** | **0.9590** | **0.9556** | **0.9548** | **360** |

### Error Analysis
Out of 360 unseen test images, only **16 were misclassified**:
- **11 `inclusion` images** were predicted as `pitted_surface` (6) or `scratches` (5) because narrow, dark inclusions visually resemble thin scratches or small surface pits.
- **4 `rolled-in_scale` images** and **1 `pitted_surface` image** were predicted as `crazing` due to overlapping fine-grained surface textures.

### Single-Image Inference Demo
Running `predict_image()` on `NEU-DET/validation/images/scratches/scratches_241.jpg`:
- **Predicted Class:** `scratches`
- **Confidence:** **96.26%**

---

## 5. Limitations, Future Improvements & References

### Limitations
- **Frozen backbone only:** Only the final linear layer (`fc`) was trained; fine-tuning deeper layers could further reduce confusion between `inclusion`, `scratches`, and `pitted_surface`.
- **No data augmentation:** Training used simple resizing and normalization without flips or rotations.
- **Small dataset size:** 300 images per class limits generalization to unseen lighting conditions or different steel grades.

### Future Improvements
- Add **data augmentation** (horizontal/vertical flips, random rotations, brightness jitter).
- Compare **ResNet50** against **EfficientNet-B0** and a **Custom CNN**.
- Unfreeze the final residual block (`layer4`) with a lower learning rate (`1e-4`) for full fine-tuning.
- Add **Grad-CAM** heatmaps to visualize where the model focuses on each defect.

### References
- Song, K., & Yan, Y. (2013). *A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects*. Applied Surface Science, 285, 858–864.
- Dataset: Dikshit, K. *NEU Surface Defect Database*, Kaggle. `https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database`
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.