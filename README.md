# Leveraging Low-Rank Simplicity Bias for Medical MAE

This repository explores how the **implicit low-rank simplicity bias of deep networks** can be leveraged to suppress high-frequency noise in latent representations, improving performance in medical image classification using Medical MAE models.

---

## 1. Problem Statement

Deep networks trained with gradient-based optimization exhibit an implicit **low-rank simplicity bias**, where learning dynamics favor representations with a few dominant singular values while suppressing smaller ones associated with noise. This bias has been shown to improve generalization by filtering high-frequency components in latent space [1]. In this work, we study this phenomenon in the context of **medical masked autoencoders (Medical MAE)** for chest X-ray classification, where subtle disease patterns are often obscured by radiographic noise [2].

**References**  
[1] https://arxiv.org/abs/2103.10427  
[2] https://arxiv.org/abs/2210.12843  

---

## 2. Approach

Motivated by prior theoretical insights, we induce implicit low-rank feature learning through **overparameterization**. Specifically, we stack multiple linear layers before the classification head of a pre-trained Medical MAE model. Increasing the depth of this linear stack strengthens the implicit bias of gradient descent, amplifying dominant singular values while suppressing smaller ones. The number of stacked layers is treated as a hyperparameter, allowing us to study how depth controls effective rank and downstream classification performance.

---

## 3. Experimental Setup and Results

We build upon the official **Medical MAE** implementation and initialize our models using publicly released pre-trained weights:

- Medical MAE GitHub: https://github.com/lambert-x/medical_mae

### Models
- Vision Transformer Small (ViT-S)
- Vision Transformer Base (ViT-B)

### Dataset
- **CheXpert** (multi-label chest X-ray classification)

### Setup
- Backbone initialized with Medical MAE pre-trained weights
- Backbone frozen unless specified
- Overparameterized linear layers trained on top
- Evaluation metric: per-class AUC and mean AUC (mAUC)

### Results on CheXpert

| Model | Depth | Cardiomegaly | Edema | Consolidation | Atelectasis | Pleural Effusion | mAUC |
|------|------|---------------|-------|---------------|-------------|------------------|------|
| ViT-S Overparam | 2  | 80.5 | 94.0 | 93.3 | 83.2 | 93.3 | 88.9 |
| ViT-S Overparam | 4  | 83.5 | 94.0 | 93.4 | 84.3 | 93.2 | 89.7 |
| ViT-S Overparam | 8  | 82.7 | 93.6 | 92.4 | 84.5 | 93.4 | 89.3 |
| ViT-S Overparam | 12 | 84.0 | 94.0 | 91.9 | 86.7 | 93.9 | 90.1 |
| ViT-S Overparam | 16 | 82.0 | 93.6 | 93.4 | 86.8 | 92.9 | 89.7 |
| ViT-S Base | – | 81.8 | 94.0 | 93.5 | 83.5 | 93.2 | 89.2 |

### Feature Rank Analysis

<p align="center">
  <img src="figures/vit-s-rank.png" width="45%" />
  <img src="figures/vit-b-rank.png" width="45%" />
</p>

*Normalized singular value spectra of feature Gram matrices for ViT-S (left) and ViT-B (right), showing progressive rank suppression with increased overparameterization depth.*

---

## 4. How to Run

All training and evaluation instructions are provided in `finetune.md`.

In addition to the original Medical MAE arguments, we introduce the following parameters:

```python
parser.add_argument("--depth", type=int, default=1,
                    help="Depth of overparameterized linear layer")

parser.add_argument("--activation", type=str, default="linear",
                    help="Activation function for overparameterized layers")

parser.add_argument("--finetune_all", action="store_true",
                    help="Whether to finetune all layers or only overparameterized layers")
