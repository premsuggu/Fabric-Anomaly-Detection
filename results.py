import torch
from fable_model import FABLEModel
from utils import preprocess_image, anomaly_score_from_loss
import glob
import os
import json
import numpy as np
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load the trained model
    model = FABLEModel().to(device)
    model.load_state_dict(torch.load("best_fable_model.pth", map_location=device))
    model.eval()
    print("Model loaded successfully")

    # Load test dataset (augmented)
    with open('augmented_dataset.json', 'r') as f:
        dataset = json.load(f)
    
    good_images = dataset['dataset']['good']
    defect_images = dataset['dataset']['defect']
    
    print(f"Test dataset: {len(good_images)} good + {len(defect_images)} defect images")
    
    # Evaluate good fabric samples
    print("\nEvaluating good fabric samples...")
    good_scores = []
    for i, img_info in enumerate(good_images):
        img_path = img_info['path'] if isinstance(img_info, dict) else img_info
        try:
            img = preprocess_image(img_path).to(device)
            with torch.no_grad():
                outputs = model(img)
            score = anomaly_score_from_loss(outputs)
            good_scores.append(score)
            # Progress update every 50 images
            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(good_images)} good images...")
        except Exception as e:
            print(f"  Error processing {img_path}: {e}")
    
    print(f"  Completed evaluation of {len(good_scores)} good images")
    
    # Evaluate defective fabric samples
    print("\nEvaluating defective fabric samples...")
    defect_scores = []
    defect_types = []
    for i, img_info in enumerate(defect_images):
        img_path = img_info['path'] if isinstance(img_info, dict) else img_info
        defect_type = img_info.get('type', 'unknown') if isinstance(img_info, dict) else 'unknown'
        try:
            img = preprocess_image(img_path).to(device)
            with torch.no_grad():
                outputs = model(img)
            score = anomaly_score_from_loss(outputs)
            defect_scores.append(score)
            defect_types.append(defect_type)
            # Progress update every 20 images
            if (i + 1) % 20 == 0:
                print(f"  Processed {i + 1}/{len(defect_images)} defect images...")
        except Exception as e:
            print(f"  Error processing {img_path}: {e}")
    
    print(f"  Completed evaluation of {len(defect_scores)} defect images")
    
    # Calculate and display statistics
    if good_scores and defect_scores:
        print("\nResults Summary:")
        print("=" * 60)
        print(f"Good Images    - Mean: {np.mean(good_scores):.4f} ± {np.std(good_scores):.4f}")
        print(f"                 Range: [{np.min(good_scores):.4f}, {np.max(good_scores):.4f}]")
        print(f"Defect Images  - Mean: {np.mean(defect_scores):.4f} ± {np.std(defect_scores):.4f}")
        print(f"                 Range: [{np.min(defect_scores):.4f}, {np.max(defect_scores):.4f}]")
        
        # Prepare data for classification metrics
        all_scores = good_scores + defect_scores
        all_labels = [0] * len(good_scores) + [1] * len(defect_scores)  # 0=good, 1=defect
        
        auc_score = roc_auc_score(all_labels, all_scores)
        print(f"\nAUC Score: {auc_score:.4f}")
        
        # Calculate optimal threshold and predictions
        threshold = np.mean(good_scores) + 2 * np.std(good_scores)
        print(f"Suggested Threshold: {threshold:.4f}")
        
        # Make binary predictions based on threshold
        good_predictions = [1 if score >= threshold else 0 for score in good_scores]
        defect_predictions = [1 if score >= threshold else 0 for score in defect_scores]
        all_predictions = good_predictions + defect_predictions
        
        # Generate confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        tn, fp, fn, tp = cm.ravel()
        
        print(f"\nConfusion Matrix:")
        print("=" * 40)
        print(f"              Predicted")
        print(f"Actual    Good  Defect")
        print(f"Good      {tn:4d}   {fp:4d}")
        print(f"Defect    {fn:4d}   {tp:4d}")
        
        # Calculate detailed performance metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"\nDetailed Metrics:")
        print("=" * 40)
        print(f"Accuracy    : {accuracy:.4f} ({tp + tn}/{tp + tn + fp + fn})")
        print(f"Precision   : {precision:.4f} (TP/{tp + fp})")
        print(f"Recall      : {recall:.4f} (TP/{tp + fn})")
        print(f"Specificity : {specificity:.4f} (TN/{tn + fp})")
        print(f"F1-Score    : {f1_score:.4f}")
        print(f"False Pos.  : {fp} (Good classified as Defect)")
        print(f"False Neg.  : {fn} (Defect classified as Good)")
        
        # Create visualization plots
        plt.figure(figsize=(12, 5))
        
        # Subplot 1: Confusion Matrix heatmap
        plt.subplot(1, 2, 1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Good', 'Defect'], 
                   yticklabels=['Good', 'Defect'])
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        # Subplot 2: Score Distribution histogram
        plt.subplot(1, 2, 2)
        plt.hist(good_scores, bins=15, alpha=0.7, label='Good Images', color='green', density=True)
        plt.hist(defect_scores, bins=15, alpha=0.7, label='Defect Images', color='red', density=True)
        plt.axvline(threshold, color='black', linestyle='--', label=f'Threshold: {threshold:.4f}')
        plt.xlabel('Anomaly Score')
        plt.ylabel('Density')
        plt.title('Score Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('detailed_evaluation_results.png', dpi=150, bbox_inches='tight')
        print(f"\nDetailed evaluation plot saved as 'detailed_evaluation_results.png'")
        
        # Print classification report
        target_names = ['Good', 'Defect']
        class_report = classification_report(all_labels, all_predictions, target_names=target_names)
        print(f"\nClassification Report:")
        print("=" * 50)
        print(class_report)
        
        # Save simple score distribution plot
        plt.figure(figsize=(10, 6))
        plt.hist(good_scores, bins=20, alpha=0.7, label='Good Images', color='green')
        plt.hist(defect_scores, bins=20, alpha=0.7, label='Defect Images', color='red')
        plt.axvline(threshold, color='black', linestyle='--', label=f'Threshold: {threshold:.4f}')
        plt.xlabel('Anomaly Score')
        plt.ylabel('Frequency')
        plt.title('FABLE Model - Anomaly Score Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('anomaly_score_distribution.png', dpi=150, bbox_inches='tight')
        print(f"Basic score distribution plot saved as 'anomaly_score_distribution.png'")
        
    else:
        print("Error: Could not calculate statistics")

def main():
    evaluate_model()

if __name__ == "__main__":
    main()
