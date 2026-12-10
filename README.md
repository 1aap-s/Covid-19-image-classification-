# COVID-19 Detection Using CNN

A deep learning project that uses a custom Convolutional Neural Network (CNN) to classify chest X-ray images into two categories: **COVID-19** and **Normal**.

Implemented using Python and PyTorch, this project explores image preprocessing, data augmentation, CNN model development, training, validation, and performance evaluation.

## Project Overview

The model uses a custom CNN architecture for binary classification of chest X-ray images.

### CNN Architecture

- Input: RGB images resized to 224 × 224 pixels.
- Convolutional Layer 1: 3 -> 16 channels.
- Convolutional Layer 2: 16 -> 32 channels.
- ReLU activation.
- 2 × 2 Max Pooling after each convolutional layer.
- Fully Connected Layer: 100352 -> 128 neurons.
- Output Layer: 2 classes.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Scikit-learn

## Dataset

The dataset contains chest X-ray images belonging to two classes:

- COVID-19
- Normal

### Dataset Structure

Arrange the downloaded dataset in the following format:

```text
COVID-19-dataset/
├── train/
│   ├── Covid/
│   └── Normal/
│
└── test/
    ├── Covid/
    └── Normal/
```

The training directory is divided into training and validation subsets. The test directory is kept separate for final evaluation.

The dataset is not included in this repository.

## Project Structure

```text
COVID-19-Xray-CNN/
│
├── model.py
├── data_loader.py
├── train_val.py
├── test.py
├── system_check.py
│
├── models/
│   └── (Model checkpoints are stored here locally)
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone <your-repository-link>
cd COVID-19-Xray-CNN
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset and arrange it according to the directory structure described above.

## Usage

### 1. Train a New Model

```bash
python test.py --mode fresh
```

This trains a new CNN model, validates its performance, saves the best checkpoint, and evaluates it on the test dataset.

### 2. Evaluate a Pretrained Model

Place the pretrained `covid_cnn.pth` checkpoint in the project directory.

Run:

```bash
python test.py --mode load
```

This loads the saved model weights and evaluates the model using the test dataset.

## Results

The original experiment reported a test accuracy of **97.83%**.

This result is pending independent reproduction using the published training and evaluation setup.

## Learning Outcomes

- Image preprocessing and augmentation.
- CNN architecture implementation using PyTorch.
- Training and validation workflows.
- Model checkpoint saving and loading.
- Evaluation of binary image classification models.

## Disclaimer

This project is developed for educational and experimental purposes. It is not intended for clinical diagnosis or medical decision-making.
