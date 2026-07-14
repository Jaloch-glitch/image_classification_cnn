# Image Classification — CNN (CIFAR-10)

A convolutional neural network trained from scratch on CIFAR-10 to classify 32×32 colour images into 10 categories. The step up from the MNIST feedforward network — introducing spatial feature extraction through convolutional filters and understanding why CNNs outperform fully connected networks on image data.

---

## Architecture

```
Input (32×32×3 RGB image)
    |
  Conv2d(3, 32, kernel=3, padding=1) → ReLU
    |
  MaxPool2d(2, 2) → 16×16×32
    |
  Conv2d(32, 64, kernel=3, padding=1) → ReLU
    |
  MaxPool2d(2, 2) → 8×8×64
    |
  Flatten (4,096)
    |
  Linear(4096, 128) → ReLU
    |
  Linear(128, 10)
    |
  Output (10 classes)
```

---

## Results

| Epoch | Train Accuracy | Test Accuracy |
|-------|---------------|---------------|
| 10 | 90.10% | 72.62% |
| 50 | 92.26% | 72.19% |
| 100 | — | **72.49%** |

Test accuracy: **72.49%** on 10,000 held-out images. Train accuracy diverges to ~92% by epoch 50 — the model is overfitting without regularisation. This is the expected behaviour for a small network without dropout, batch normalisation, or data augmentation on a genuinely difficult 10-class problem.

---

## Classes

`plane · car · bird · cat · deer · dog · frog · horse · ship · truck`

---

## Design Decisions

**Two convolutional layers, not one.** The first layer learns low-level features (edges, colours). The second layer combines those into mid-level patterns (corners, textures). A single conv layer would need an impractically large number of filters to capture the same range of features.

**MaxPool over AveragePool.** CIFAR-10 features are often sparse within a region — a wheel is present somewhere in a 16×16 patch, not uniformly spread. Max pooling preserves the strongest activation in a region. Average pooling would dilute it.

**Why test accuracy plateaus at 72%.** A two-conv architecture is genuinely limited on CIFAR-10. The gap to 90%+ accuracy (achievable with ResNets) is almost entirely attributable to depth, residual connections, and data augmentation — not hyperparameter tuning. The 72% result is correct for this architecture and sets a concrete baseline that deeper architectures exist to beat.

**100 epochs without early stopping.** The training curve shows accuracy stabilising around epoch 50 with no further gains. The lesson — diminishing returns past convergence, and the need for a held-out validation set to trigger early stopping — is visible in the training plots.

---

## Project Structure

```
image_classification_cnn/
    image_classification.ipynb   # Full pipeline with confusion matrix
    models/
        cnn_cifar10.pth          # Trained weights checkpoint (2.08 MB)
    data/
        cifar-10-batches-py/     # Auto-downloaded dataset
    README.md
```

---

## Usage

**Train:**

```python
train_dataset, test_dataset = load_cifar10()
train_loader, test_loader = create_data_loaders(train_dataset, test_dataset)
model = CNN().to(device)
train_model(model, train_loader, test_loader, epochs=100)
torch.save({'model_state_dict': model.state_dict(), 'test_accuracy': 0.7249}, 'models/cnn_cifar10.pth')
```

**Predict:**

```python
checkpoint = torch.load('models/cnn_cifar10.pth')
model = CNN().to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
# Pass a (1, 3, 32, 32) tensor; argmax of output gives the class index
```

---

## Dependencies

- Python 3.x
- PyTorch
- torchvision
- numpy, matplotlib
- scikit-learn, seaborn (confusion matrix)

---

## What This Demonstrates

- Convolutional feature extraction vs fully connected baselines
- Spatial hierarchy: how stacked conv layers compose low-level features into higher-level ones
- MaxPooling for spatial down-sampling and translation invariance
- Overfitting in practice: clear train/test divergence without regularisation
- Confusion matrix analysis to identify which classes are hardest to separate

---

*Part of a series building ML models from the ground up. Each project adds complexity while keeping the engineering fundamentals tight.*
