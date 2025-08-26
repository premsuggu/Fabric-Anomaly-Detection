# Fabric Anomaly Detection

An unsupervised deep learning system for detecting defects in fabric using the FABLE (Fabric Anomaly Detection Automation) methodology. The system employs dual teacher-student neural networks to identify anomalies without requiring labeled defect data during training.

## 🎯 Overview

This project implements an automated fabric quality inspection system that can detect various types of defects including holes, cuts, needle lines, and other anomalies. The system uses knowledge distillation between teacher and student networks, training only on good fabric samples to learn normal patterns.

## ✨ Features

- **Unsupervised Learning**: Trains only on good fabric samples, no defect labels required
- **Dual-Branch Architecture**: ResNet18 and EfficientNet-B0 teacher networks
- **Real-time Detection**: Fast inference suitable for production environments
- **High Accuracy**: 98.85% accuracy with 100% recall on test dataset
- **Data Augmentation**: Robust training with augmented dataset
- **Comprehensive Evaluation**: Detailed metrics and visualization tools

## 🏗️ Architecture

The system uses a teacher-student knowledge distillation framework:

### Teacher Networks (Frozen)
- **ResNet18**: Extracts structural features from layers 1, 2, and 3
- **EfficientNet-B0**: Analyzes texture patterns using blocks 5 and 6

### Student Networks (Trainable)
- Lightweight networks that learn to reproduce teacher features
- Generate reconstruction errors when encountering anomalies
- Trained only on normal fabric samples

## 📊 Performance Results

### Model Performance
- **Accuracy**: 98.85% (429/434 samples)
- **AUC Score**: 1.0000 (Perfect discrimination)
- **Precision**: 94.38%
- **Recall**: 100% (Zero missed defects)
- **F1-Score**: 97.11%

### Score Distribution
- **Good Images**: Mean 0.7313 ± 0.0320
- **Defect Images**: Mean 1.0805 ± 0.0565
- **Threshold**: 0.7953 (statistical threshold)

### Test Dataset
- **Total Images**: 434 (350 good + 84 defect)
- **Defect Types**: Hole, lycra cut, needle line, two-ply
- **Detection Rate**: 100% across all defect categories

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
PyTorch
torchvision
scikit-learn
matplotlib
seaborn
Pillow
```

### Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/fabric-anomaly-detection.git
cd fabric-anomaly-detection

# Install dependencies
pip install -r requirements.txt
```

### Training
```bash
# Train the model
python train_model.py
```

### Evaluation
```bash
# Evaluate on test dataset
python results.py
```

## 📁 Project Structure

```
fabric-anomaly-detection/
├── fable_model.py          # Complete FABLE architecture
├── train_model.py          # Training script with early stopping
├── results.py              # Evaluation and visualization
├── utils.py                # Helper functions
├── data.py                 # Dataset preparation
├── augment_dataset.py      # Data augmentation pipeline
├── requirements.txt        # Dependencies
├── best_fable_model.pth    # Trained model weights
├── dataset.json            # Original dataset metadata
├── augmented_dataset.json  # Augmented dataset metadata
└── README.md              # This file
```