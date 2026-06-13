# 🐱🐶 Cat vs Dog Image Classifier using PyTorch

A Convolutional Neural Network (CNN) built with PyTorch for binary image classification. The model classifies images as either **Cat** or **Dog** with a best test accuracy of **91.48%**.

## 📌 Project Overview

This project implements a custom CNN architecture trained on a Cats vs Dogs image dataset. The model is trained using PyTorch and supports GPU acceleration through CUDA when available.

The trained model is saved automatically when a new best test accuracy is achieved and can later be used to predict custom images.

## 🚀 Features

* Custom CNN architecture
* Data augmentation using image transformations
* Automatic model checkpoint saving
* GPU (CUDA) support
* Cat vs Dog image prediction
* Achieved **91.48% Test Accuracy**


## 🧠 Model Architecture

### Feature Extraction Layers

1. Conv2D (3 → 32)

2. ReLU

3. MaxPool2D

4. Conv2D (32 → 64)

5. ReLU

6. MaxPool2D

7. Conv2D (64 → 128)

8. ReLU

9. MaxPool2D

### Classification Layers

1. Flatten
2. Linear (128 × 16 × 16 → 512)
3. ReLU
4. Dropout (0.5)
5. Linear (512 → 2)

Output Classes:

* Cat
* Dog

## 📂 Project Structure

```text
GPU/
│
├── predict.py
├── test.py
├── images/
├── dataset/
│   ├── train/
│   │   ├── cat/
│   │   └── dog/
│   └── test/
│       ├── cat/
│       └── dog/
│
└── best_model.pth
```

## 📊 Data Preprocessing

### Training Transformations

* Resize (128 × 128)
* Random Horizontal Flip
* Random Rotation (10°)
* Convert to Tensor
* Normalize Mean = [0.5, 0.5, 0.5]
* Normalize Std = [0.5, 0.5, 0.5]

### Testing Transformations

* Resize (128 × 128)
* Convert to Tensor
* Normalize Mean = [0.5, 0.5, 0.5]
* Normalize Std = [0.5, 0.5, 0.5]

## ⚙️ Training Configuration

| Parameter     | Value            |
| ------------- | ---------------- |
| Optimizer     | Adam             |
| Learning Rate | 0.001            |
| Loss Function | CrossEntropyLoss |
| Batch Size    | 32               |
| Epochs        | 20               |
| Image Size    | 128 × 128        |

## 📈 Results

### Best Test Accuracy

**91.48%**

The model automatically saves the best-performing weights as:

```text
best_model.pth
```

## ▶️ Training

Run:

```bash
python test.py
```

During training, the script displays:

* Training Loss
* Training Accuracy
* Test Accuracy
* Best Model Updates

## 🔍 Prediction

Run:

```bash
python predict.py
```

Enter the image path:

```text
Enter your image path:
```

Example:

```text
Enter your image path: images/dog.jpg
```

Output:

```text
Prediction: dog
```

or

```text
Prediction: cat
```

## 💻 Hardware Support

The project automatically detects available hardware:

```python
torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

* GPU (CUDA)
* CPU

## 📚 Dataset

Dataset structure used:

```text
dataset/
├── train/
│   ├── cat/
│   └── dog/
└── test/
    ├── cat/
    └── dog/
```

The dataset is not included in this repository due to its size.

## 👨‍💻 Author
