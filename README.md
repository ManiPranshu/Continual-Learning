# Continual Learning with Prototypes and Self-Training

This repository contains two main notebooks for continual learning using prototype-based models and self-training with knowledge distillation. The approach is designed for sequentially learning from multiple datasets, including both labeled and unlabeled data, while mitigating catastrophic forgetting.

---

## Notebooks Overview

### 1. **Problem1_Task1.ipynb** — *Baseline Continual Self-Training*

- Implements a continual learning pipeline using a ResNet50 feature extractor and a prototype-based classification head.
- **Initial Training:** Trains on the first labeled dataset (`D1`) using cross-entropy and prototype loss.
- **Self-Training:** For each subsequent unlabeled dataset (`D2` to `D10`), generates pseudo-labels using argmax, fine-tunes the model with cross-entropy, prototype, and distillation losses, and updates prototypes using a weighted average.
- **Evaluation:** After each stage, evaluates the model on all available test datasets (`D1hat` to `D10hat`), storing results in an `accuracy_matrix`.

### 2. **Problem1_Task2.ipynb** — *Advanced Self-Training with T2PL*

- Extends the baseline with an advanced pseudo-labeling strategy called **T2PL** for datasets `D11` to `D20`.
- **T2PL Pseudo-Labeling:** Selects top confident samples based on softmax outputs, computes class centroids, calculates cosine similarity, and uses kNN for refined pseudo-label assignment. Only the most confident samples are used for fine-tuning.
- **Prototype Updating:** Prototypes are updated using high-confidence samples and blended with previous prototypes.
- **Evaluation:** After each stage, evaluates the model on all available test datasets (`D1hat` to `D20hat`), storing results in an `accuracy_matrix`.

---

## Key Components

### Data Loading

- Datasets are loaded from `.pth` files containing image data and targets.
- Custom PyTorch `Dataset` class (`CustomImageDataset`) wraps the data and applies transformations.

### Data Transformations

- **Training Transform:** Resizing, random flips, rotations, color jitter, and normalization.
- **Test Transform:** Resizing and normalization.

### Model Architecture

- **Feature Extractor:** Pretrained ResNet50 (removes final classification layer).
- **Prototype Head:** Linear layer and learnable class prototypes.
- **Losses:**
  - Cross-entropy loss for classification.
  - Prototype loss (distance-based).
  - Distillation loss (KL divergence between student and teacher outputs).

### Training Procedure

#### Initial Training

- Trains on labeled data (`D1`) for several epochs.
- Updates prototypes after each epoch using class feature means.

#### Self-Training with Distillation (Notebook 1)

- For each new unlabeled dataset:
  - Generates pseudo-labels using the previous model (simple argmax).
  - Fine-tunes a copy of the model using pseudo-labeled data, cross-entropy, prototype, and distillation losses.
  - Updates prototypes using a weighted average of old and new prototypes.

#### Advanced Pseudo-Labeling (T2PL, Notebook 2)

- For datasets `D11` to `D20`:
  - Selects top confident samples based on softmax outputs.
  - Computes class centroids from these samples.
  - Calculates cosine similarity between centroids and all representations.
  - Uses kNN to assign pseudo-labels to top samples.
  - Fine-tunes the model only on the most confident samples.
  - Updates prototypes using high-confidence samples.

### Evaluation

- After each training stage, the model is evaluated on all available test datasets.
- Accuracies are stored in an `accuracy_matrix` for analysis.

---

## File Structure

- `Problem1_Task1.ipynb`: Baseline continual self-training notebook.
- `Problem1_Task2.ipynb`: Advanced self-training with T2PL notebook.
- `README.md`: This documentation file.
- Pretrained weights and prototypes are saved/loaded from `/kaggle/working/files/` and `/kaggle/input/weight-files/`.

---

## Usage

1. **Edit Dataset Paths:** Update the dataset paths in the notebooks to match your local or cloud environment.
2. **Run Notebooks:** Execute the notebooks sequentially. They will automatically load pretrained weights if available, or train from scratch.
3. **Monitor Outputs:** Training progress, losses, and accuracies are printed after each stage.
4. **Results:** The final `accuracy_matrix` contains the performance of the model on all test datasets after each training step.

---

## Advanced Techniques

- **Prototype Updating:** Prototypes are updated using either class means or a blend of old and new centroids.
- **Distillation:** Knowledge distillation helps retain information from previous tasks.
- **Confidence-Based Pseudo-Labeling (T2PL):** Only the most confident samples are used for pseudo-labeling, improving robustness.
- **kNN Refinement:** kNN is used to further refine pseudo-label assignments.

---

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- scikit-learn
- numpy

---

## Notes

- The code is designed for use in environments like Kaggle or Google Colab, but can be adapted for local use.
- For best results, ensure GPU acceleration is available.
- Pretrained weights and prototypes are reused if present, speeding up experimentation.

---

## References

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Knowledge Distillation](https://arxiv.org/abs/1503.02531)
- [Prototype Networks](https://arxiv.org/abs/1703.05175)
- [kNN Classifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)

---

**Tip:**  
Compare the `accuracy_matrix` results from both notebooks to analyze the impact of advanced pseudo-labeling and prototype updating strategies.
