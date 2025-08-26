import torch
import numpy as np

def batch_l2_normed_loss(student, teacher):
    """
    Calculate L2 loss between normalized teacher and student features.
    Arguments:
        student, teacher: Feature tensors with shape (N, C, H, W)
    Returns:
        Mean L2 loss across spatial dimensions
    """
    # Flatten spatial dimensions and normalize per channel
    s = student.view(student.size(0), student.size(1), -1)
    t = teacher.view(teacher.size(0), teacher.size(1), -1)
    s = s / (s.norm(p=2, dim=2, keepdim=True) + 1e-8)  # Avoid division by zero
    t = t / (t.norm(p=2, dim=2, keepdim=True) + 1e-8)
    return ((s - t) ** 2).sum(-1).mean()

def anomaly_score_from_loss(outputs):
    """
    Calculate final anomaly score by averaging losses from all teacher-student pairs.
    Higher scores indicate more anomalous patterns.
    """
    losses = []
    # ResNet branch losses (3 comparison points)
    for s, t in zip(outputs["student_resnet"], outputs["teacher_resnet"]):
        losses.append(batch_l2_normed_loss(s, t))
    # EfficientNet branch losses (2 comparison points)
    for s, t in zip(outputs["student_effnet"], outputs["teacher_effnet"]):
        losses.append(batch_l2_normed_loss(s, t))
    return float(torch.tensor(losses).mean())

def load_good_samples(json_path):
    """Load paths of good fabric samples from dataset JSON file"""
    import json
    with open(json_path) as f:
        dataset = json.load(f)
    samples = []
    for item in dataset["dataset"]["good"]:
        # Handle both dict and string formats
        samples.append(item["path"] if isinstance(item, dict) else item)
    return samples

def load_image(path):
    """Load PIL image for augmentation"""
    from PIL import Image
    return Image.open(path).convert('RGB')

def preprocess_image(path):
    """
    Load and preprocess image for model inference.
    Applies standard ImageNet preprocessing for optimal teacher performance.
    """
    from PIL import Image
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize((224,224)),  # Standard input size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet statistics
                             std=[0.229, 0.224, 0.225])
    ])
    img = Image.open(path).convert('RGB')
    return tf(img).unsqueeze(0)  # Add batch dimension
