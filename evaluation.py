import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve
)
from sklearn.preprocessing import label_binarize
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
import glob
from collections import Counter
import datetime
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# MODEL ARCHITECTURE
# ==========================================
class ResNet50Classifier(nn.Module):
    """ResNet50-based classifier for ECG-PCG signal classification."""
    def __init__(self, num_classes):
        super(ResNet50Classifier, self).__init__()
        self.resnet = models.resnet50(pretrained=False)
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)

# ==========================================
# DATASET CLASS
# ==========================================
class ECGPCGDataset(Dataset):
    """Custom PyTorch Dataset for loading ECG-PCG images and labels."""
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        return image, label

# ==========================================
# UTILITY FUNCTIONS
# ==========================================
def load_trained_model(model_path, device):
    """Load a trained model for evaluation."""
    print(f"Loading model from: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    class_names = checkpoint['class_names']
    class_to_idx = checkpoint['class_to_idx']
    num_classes = checkpoint['num_classes']
    
    print(f"Model info:")
    print(f"- Number of classes: {num_classes}")
    print(f"- Classes: {class_names}")
    
    model = ResNet50Classifier(num_classes=num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    metadata = {}
    if 'best_val_acc' in checkpoint:
        metadata['best_val_acc'] = checkpoint['best_val_acc']
    if 'final_val_acc' in checkpoint:
        metadata['final_val_acc'] = checkpoint['final_val_acc']
    if 'training_config' in checkpoint:
        metadata['training_config'] = checkpoint['training_config']
    
    print(f"Model loaded successfully on device: {next(model.parameters()).device}")
    
    return model, class_names, class_to_idx, metadata

def prepare_evaluation_data(images_dir, class_names, class_to_idx, batch_size=32):
    """Prepare evaluation dataset from processed images."""
    print(f"Preparing evaluation data from: {images_dir}")
    
    # Collect all image paths and labels
    all_image_paths = []
    all_labels = []
    
    for class_name in class_names:
        class_dir = os.path.join(images_dir, class_name)
        if os.path.exists(class_dir):
            class_images = glob.glob(os.path.join(class_dir, "*.png"))
            all_image_paths.extend(class_images)
            all_labels.extend([class_to_idx[class_name]] * len(class_images))
            print(f"Found {len(class_images)} images for class '{class_name}'")
        else:
            print(f"Warning: No directory found for class '{class_name}'")
    
    print(f"Total images found: {len(all_image_paths)}")
    
    if len(all_image_paths) == 0:
        raise ValueError("No images found! Check your data directory path.")
    
    # Create dataset
    transform = transforms.Compose([
        transforms.Resize((227, 227)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = ECGPCGDataset(all_image_paths, all_labels, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, 
                           num_workers=0, pin_memory=torch.cuda.is_available())
    
    return dataloader, all_image_paths, all_labels

def evaluate_model(model, test_loader, device, class_names):
    """Comprehensive model evaluation."""
    print("Running model evaluation...")
    model.eval()
    
    all_predictions = []
    all_probabilities = []
    all_targets = []
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(test_loader):
            data, targets = data.to(device), targets.to(device)
            
            outputs = model(data)
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = torch.max(outputs, 1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            if batch_idx % 10 == 0:
                print(f"Processed batch {batch_idx+1}/{len(test_loader)}")
    
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_targets = np.array(all_targets)
    
    print("Evaluation completed!")
    
    # Calculate metrics
    results = {
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'targets': all_targets,
        'accuracy': accuracy_score(all_targets, all_predictions),
        'confusion_matrix': confusion_matrix(all_targets, all_predictions),
        'classification_report': classification_report(
            all_targets, all_predictions, 
            target_names=class_names, 
            output_dict=True
        )
    }
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_targets, all_predictions, average=None
    )
    
    results['per_class_metrics'] = {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'support': support
    }
    
    # AUC calculation
    try:
        if len(class_names) == 2:
            results['auc'] = roc_auc_score(all_targets, all_probabilities[:, 1])
        else:
            results['auc'] = roc_auc_score(all_targets, all_probabilities, multi_class='ovr')
    except:
        results['auc'] = None
        print("Could not calculate AUC score")
    
    return results

def print_detailed_results(results, class_names):
    """Print comprehensive evaluation results."""
    print("\n" + "=" * 80)
    print("DETAILED EVALUATION RESULTS")
    print("=" * 80)
    
    # Overall metrics
    print(f"Overall Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    if results['auc'] is not None:
        print(f"AUC Score: {results['auc']:.4f}")
    
    # Classification report
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(
        results['targets'], 
        results['predictions'], 
        target_names=class_names
    ))
    
    # Confusion matrix
    print("CONFUSION MATRIX:")
    print(results['confusion_matrix'])
    
    # Per-class detailed analysis
    print("\nPER-CLASS DETAILED ANALYSIS:")
    per_class = results['per_class_metrics']
    
    for i, class_name in enumerate(class_names):
        print(f"\n{class_name}:")
        print(f"  Precision: {per_class['precision'][i]:.4f}")
        print(f"  Recall:    {per_class['recall'][i]:.4f}")
        print(f"  F1-Score:  {per_class['f1_score'][i]:.4f}")
        print(f"  Support:   {per_class['support'][i]}")
    
    # Error analysis
    misclassified_mask = results['predictions'] != results['targets']
    misclassified_indices = np.where(misclassified_mask)[0]
    
    print(f"\nERROR ANALYSIS:")
    print(f"Total misclassified samples: {len(misclassified_indices)} out of {len(results['targets'])}")
    print(f"Error rate: {len(misclassified_indices)/len(results['targets'])*100:.2f}%")
    
    if len(misclassified_indices) > 0:
        print(f"\nMost common misclassifications:")
        misclass_pairs = []
        for idx in misclassified_indices:
            true_class = class_names[results['targets'][idx]]
            pred_class = class_names[results['predictions'][idx]]
            misclass_pairs.append(f"{true_class} → {pred_class}")
        
        misclass_counts = Counter(misclass_pairs)
        for pair, count in misclass_counts.most_common(5):
            print(f"  {pair}: {count} times")
    
    # Confidence analysis
    confidences = np.max(results['probabilities'], axis=1)
    correct_mask = results['predictions'] == results['targets']
    
    print(f"\nCONFIDENCE ANALYSIS:")
    print(f"Mean confidence: {np.mean(confidences):.4f}")
    print(f"Median confidence: {np.median(confidences):.4f}")
    print(f"Std confidence: {np.std(confidences):.4f}")
    print(f"Min confidence: {np.min(confidences):.4f}")
    print(f"Max confidence: {np.max(confidences):.4f}")
    
    print(f"\nConfidence by Prediction Correctness:")
    print(f"Correct predictions - Mean confidence: {np.mean(confidences[correct_mask]):.4f}")
    print(f"Incorrect predictions - Mean confidence: {np.mean(confidences[~correct_mask]):.4f}")

def create_visualizations(results, class_names, output_dir):
    """Create comprehensive visualization plots."""
    print(f"\nCreating visualizations in: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Main evaluation plot
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # 1. Confusion Matrix
    sns.heatmap(results['confusion_matrix'], 
                annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0, 0])
    axes[0, 0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Predicted')
    axes[0, 0].set_ylabel('Actual')
    
    # 2. Normalized Confusion Matrix
    cm_normalized = results['confusion_matrix'].astype('float') / results['confusion_matrix'].sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_normalized, 
                annot=True, fmt='.3f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0, 1])
    axes[0, 1].set_title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Predicted')
    axes[0, 1].set_ylabel('Actual')
    
    # 3. Per-class metrics
    per_class = results['per_class_metrics']
    x_pos = np.arange(len(class_names))
    width = 0.25
    
    axes[0, 2].bar(x_pos - width, per_class['precision'], width, label='Precision', alpha=0.8)
    axes[0, 2].bar(x_pos, per_class['recall'], width, label='Recall', alpha=0.8)
    axes[0, 2].bar(x_pos + width, per_class['f1_score'], width, label='F1-Score', alpha=0.8)
    
    axes[0, 2].set_xlabel('Classes')
    axes[0, 2].set_ylabel('Score')
    axes[0, 2].set_title('Per-Class Metrics', fontsize=14, fontweight='bold')
    axes[0, 2].set_xticks(x_pos)
    axes[0, 2].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0, 2].legend()
    axes[0, 2].grid(axis='y', alpha=0.3)
    
    # 4. Class distribution
    axes[1, 0].bar(class_names, per_class['support'], alpha=0.7, color='skyblue')
    axes[1, 0].set_title('Class Distribution (Test Set)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Classes')
    axes[1, 0].set_ylabel('Number of Samples')
    axes[1, 0].tick_params(axis='x', rotation=45)
    for i, v in enumerate(per_class['support']):
        axes[1, 0].text(i, v + 0.5, str(v), ha='center', va='bottom')
    
    # 5. Confidence distribution
    confidences = np.max(results['probabilities'], axis=1)
    axes[1, 1].hist(confidences, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[1, 1].axvline(np.mean(confidences), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(confidences):.3f}')
    axes[1, 1].set_title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Confidence Score')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].legend()
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    # 6. Confidence by correctness
    correct_confidences = confidences[results['predictions'] == results['targets']]
    incorrect_confidences = confidences[results['predictions'] != results['targets']]
    
    axes[1, 2].hist([correct_confidences, incorrect_confidences], 
                    bins=20, alpha=0.7, 
                    label=['Correct', 'Incorrect'],
                    color=['green', 'red'])
    axes[1, 2].set_title('Confidence by Prediction Correctness', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Confidence Score')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].legend()
    axes[1, 2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'evaluation_results.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # ROC Curves
    if len(class_names) <= 10:
        plt.figure(figsize=(12, 8))
        
        if len(class_names) == 2:
            # Binary classification
            fpr, tpr, _ = roc_curve(results['targets'], results['probabilities'][:, 1])
            auc = results['auc']
            
            plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})', linewidth=2)
            plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve - Binary Classification', fontsize=14, fontweight='bold')
        else:
            # Multi-class ROC
            y_test_bin = label_binarize(results['targets'], classes=range(len(class_names)))
            
            for i in range(len(class_names)):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], results['probabilities'][:, i])
                auc_score = roc_auc_score(y_test_bin[:, i], results['probabilities'][:, i])
                plt.plot(fpr, tpr, label=f'{class_names[i]} (AUC = {auc_score:.3f})', linewidth=2)
            
            plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves - Multi-class (One-vs-Rest)', fontsize=14, fontweight='bold')
        
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    print("Visualizations saved successfully!")

def save_evaluation_report(results, class_names, model_path, output_dir):
    """Save comprehensive evaluation report."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = os.path.join(output_dir, f"evaluation_report_{timestamp}.txt")
    
    with open(report_filename, 'w') as f:
        f.write("ECG-PCG Model Evaluation Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Test samples: {len(results['targets'])}\n\n")
        
        f.write("OVERALL METRICS:\n")
        f.write(f"Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)\n")
        if results['auc'] is not None:
            f.write(f"AUC Score: {results['auc']:.4f}\n")
        f.write("\n")
        
        f.write("CLASSIFICATION REPORT:\n")
        f.write(classification_report(results['targets'], results['predictions'], 
                                    target_names=class_names))
        f.write("\n")
        
        f.write("CONFUSION MATRIX:\n")
        f.write(str(results['confusion_matrix']) + "\n\n")
        
        f.write("PER-CLASS METRICS:\n")
        per_class = results['per_class_metrics']
        for i, class_name in enumerate(class_names):
            f.write(f"{class_name}:\n")
            f.write(f"  Precision: {per_class['precision'][i]:.4f}\n")
            f.write(f"  Recall: {per_class['recall'][i]:.4f}\n")
            f.write(f"  F1-Score: {per_class['f1_score'][i]:.4f}\n")
            f.write(f"  Support: {per_class['support'][i]}\n\n")
        
        # Confidence analysis
        confidences = np.max(results['probabilities'], axis=1)
        f.write("CONFIDENCE ANALYSIS:\n")
        f.write(f"Mean confidence: {np.mean(confidences):.4f}\n")
        f.write(f"Median confidence: {np.median(confidences):.4f}\n")
        f.write(f"Min confidence: {np.min(confidences):.4f}\n")
        f.write(f"Max confidence: {np.max(confidences):.4f}\n")
        f.write(f"Std confidence: {np.std(confidences):.4f}\n\n")
        
        # Error analysis
        misclassified = np.sum(results['predictions'] != results['targets'])
        f.write("ERROR ANALYSIS:\n")
        f.write(f"Misclassified samples: {misclassified}\n")
        f.write(f"Error rate: {misclassified/len(results['targets'])*100:.2f}%\n")
    
    print(f"Evaluation report saved: {report_filename}")
    return report_filename

def save_results_csv(results, class_names, output_dir):
    """Save results in CSV format for further analysis."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Per-sample results
    sample_results_df = pd.DataFrame({
        'sample_index': range(len(results['targets'])),
        'true_label': [class_names[i] for i in results['targets']],
        'predicted_label': [class_names[i] for i in results['predictions']],
        'true_class_idx': results['targets'],
        'predicted_class_idx': results['predictions'],
        'confidence': np.max(results['probabilities'], axis=1),
        'correct': results['predictions'] == results['targets']
    })
    
    # Add probability columns for each class
    for i, class_name in enumerate(class_names):
        sample_results_df[f'prob_{class_name}'] = results['probabilities'][:, i]
    
    sample_results_df.to_csv(
        os.path.join(output_dir, f"sample_predictions_{timestamp}.csv"), 
        index=False
    )
    
    # Per-class summary
    per_class = results['per_class_metrics']
    class_summary_df = pd.DataFrame({
        'class_name': class_names,
        'precision': per_class['precision'],
        'recall': per_class['recall'],
        'f1_score': per_class['f1_score'],
        'support': per_class['support']
    })
    
    class_summary_df.to_csv(
        os.path.join(output_dir, f"class_summary_{timestamp}.csv"), 
        index=False
    )
    
    print(f"Results saved to CSV files in: {output_dir}")

def main():
  
    model_path = "ephnogram_resnet50_pytorch.pth"
    data_dir = "./processed_images"
    output_dir = "./output"
    batch_size = 16
    device_choice = 'auto'
    
     # Setup device
    if device_choice == 'auto':
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_choice)

    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    try:
        # Load model
        model, class_names, class_to_idx, metadata = load_trained_model(model_path, device)

        # Prepare data
        test_loader, test_paths, test_labels = prepare_evaluation_data(
            data_dir, class_names, class_to_idx, batch_size
        )

        # Run evaluation
        results = evaluate_model(model, test_loader, device, class_names)

        # Print results
        print_detailed_results(results, class_names)

        # Create visualizations
        create_visualizations(results, class_names, output_dir)

        # Save reports
        save_evaluation_report(results, class_names, model_path, output_dir)
        save_results_csv(results, class_names, output_dir)

        # Final summary
        print("\n" + "=" * 80)
        print("EVALUATION COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print(f"Model: {model_path}")
        print(f"Test Samples: {len(results['targets'])}")
        print(f"Overall Accuracy: {results['accuracy'] * 100:.2f}%")
        if results['auc'] is not None:
            print(f"AUC Score: {results['auc']:.4f}")
        print(f"Results saved in: {output_dir}")

        print(f"\nGenerated Files:")
        print(f"  - evaluation_results.png: Main visualization plots")
        print(f"  - roc_curves.png: ROC curves (if applicable)")
        print(f"  - evaluation_report_*.txt: Detailed text report")
        print(f"  - sample_predictions_*.csv: Per-sample results")
        print(f"  - class_summary_*.csv: Per-class summary")

    except Exception as e:
        print(f"Error during evaluation: {e}")
        raise

if __name__ == "__main__":
    main()