# From-Scratch Neural Network for Breast Cancer Classification

A Python/NumPy implementation of a fully connected neural network for binary breast cancer classification on the Wisconsin Breast Cancer Dataset. This project focuses on **building the training pipeline from scratch** rather than relying on high-level deep learning libraries.

It includes:
- manual forward propagation and backpropagation
- ReLU hidden activations and sigmoid output
- binary cross-entropy loss
- L2 regularization
- train-set-only normalization
- evaluation on a held-out test set
- comparison against a logistic regression baseline

## Why this project

The goal was not just to train a classifier, but to understand the mechanics behind neural network training on structured clinical data. Instead of using PyTorch or TensorFlow, the neural network was implemented directly in **NumPy**, including gradient calculations and parameter updates.

This makes the project a good demonstration of:
- neural network fundamentals
- numerical computing in Python
- model evaluation and experimentation
- honest comparison between a neural network and a simpler classical baseline

## Dataset

This project uses the Wisconsin Breast Cancer Diagnostic dataset, containing **569 samples** with **30 numeric features** derived from digitized breast mass images.

For consistency with the original assignment setup:
- **100 samples** are used for training
- **469 samples** are used for testing

Labels:
- `B` = benign (`0`)
- `M` = malignant (`1`)

## Model architecture

The from-scratch model is a simple feedforward neural network:

- Input: 30 features
- Hidden Layer 1: ReLU
- Hidden Layer 2: ReLU
- Output Layer: Sigmoid

Training details:
- loss: binary cross-entropy
- regularization: L2
- optimizer: gradient descent
- normalization: mean/std computed on training set only

## Baseline

To make the project more realistic and interpretable, the neural network is compared against a **logistic regression baseline** from scikit-learn.

This is important because structured tabular datasets often perform very well with simpler models, and a good project should show comparison rather than assume a neural network must win.

## Results

Using the current run:

### Logistic Regression Baseline
- Accuracy: **97.44%**
- Precision: **97.06%**
- Recall: **95.93%**
- F1 Score: **96.49%**
- Confusion Matrix:

```text
[[292   5]
 [  7 165]]
```

### From-Scratch Neural Network
- Accuracy: **97.01%**
- Precision: **96.47%**
- Recall: **95.35%**
- F1 Score: **95.91%**
- Confusion Matrix:

```text
[[291   6]
 [  8 164]]
```

## Key takeaway

The neural network achieved strong performance (**97.01% test accuracy**) while being implemented entirely from scratch in NumPy. Logistic regression slightly outperformed it (**97.44%**), which is a useful result rather than a bad one: it shows that for tabular clinical data, simpler models can remain highly competitive.

That comparison makes the project more credible because it focuses on **implementation quality and evaluation**, not on forcing a story where deep learning always wins.

## Repository structure

```text
.
├── breast_cancer_nn_from_scratch.py
├── data.csv
├── training_loss.png
└── README.md
```

## Installation

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn
```

## How to run

Default run:

```bash
python breast_cancer_nn_from_scratch.py --csv data.csv
```

Example with different hyperparameters:

```bash
python breast_cancer_nn_from_scratch.py --csv data.csv --epochs 3000 --hidden-dim 32 --lr 0.005
```

## Example console output

```text
Train shape: (100, 30)
Test shape : (469, 30)
Train malignant ratio: 0.4000
Test malignant ratio : 0.3667

Logistic Regression Baseline
Accuracy : 0.9744
Precision: 0.9706
Recall   : 0.9593
F1 Score : 0.9649
Confusion Matrix:
[[292   5]
 [  7 165]]

From-Scratch Neural Network
Accuracy : 0.9701
Precision: 0.9647
Recall   : 0.9535
F1 Score : 0.9591
Confusion Matrix:
[[291   6]
 [  8 164]]
```

## What the code does

1. Loads the dataset from CSV
2. Randomly shuffles the data with a fixed seed
3. Splits the first 100 samples for training and the rest for testing
4. Normalizes features using training-set statistics only
5. Trains a logistic regression baseline
6. Trains a from-scratch neural network in NumPy
7. Reports:
   - accuracy
   - precision
   - recall
   - F1 score
   - confusion matrix
8. Saves a training loss plot

## Possible extensions

Good next steps if you want to make this project even stronger:
- add mini-batch gradient descent
- add early stopping
- compare more baselines such as k-NN or SVM
- run multiple seeds and report mean/std performance
- add ROC-AUC and PR-AUC
- create a Jupyter notebook demo
- package experiments more cleanly for reproducibility

## Resume-style summary

Implemented a binary classification neural network from scratch in Python/NumPy for breast cancer diagnosis, including manual forward propagation, backpropagation, ReLU activations, sigmoid output, and L2 regularization. Preprocessed 30-feature clinical data, trained on 100 samples, and evaluated on 469 held-out cases, achieving **97.01% test accuracy**. Benchmarked the model against a logistic regression baseline (**97.44% accuracy**) and evaluated performance using precision, recall, F1 score, confusion matrix, and training loss curves.

## Notes

This project is best understood as a **from-scratch ML implementation project**, not as a claim that neural networks always outperform classical methods on tabular data. The value is in the implementation, evaluation, and comparison.
