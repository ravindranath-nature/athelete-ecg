# ECG-PCG Signal Classification using ResNet50

This notebook implements a deep learning pipeline for classifying ECG and PCG (phonocardiogram) signals using a ResNet50 architecture. The signals are converted to 2D images and processed using computer vision techniques.

## Table of Contents
1. [Setup and Imports](#setup)
2. [Helper Functions](#helpers)
3. [Dataset Class](#dataset)
4. [Model Definition](#model)
5. [Data Preprocessing](#preprocessing)
6. [Training Functions](#training)
7. [Main Training Loop](#main-training)
8. [Evaluation and Visualization](#evaluation)

---

## 1. Setup and Imports {#setup}

# Cell 1: Import required libraries
import os
import numpy as np
import pandas as pd
import wfdb
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
import glob
from sklearn.model_selection import train_test_split
import csv
import datetime

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

---

## 2. Helper Functions {#helpers}

# Cell 2: Signal processing helper functions
def segment_signal(signal, window_size=5000):
    """
    Split long signal into smaller segments.
    
    Args:
        signal: 1D numpy array containing the signal
        window_size: Size of each segment
    
    Returns:
        numpy array of shape (n_segments, window_size)
    """
    if len(signal) < window_size:
        return np.array([])
    
    segments = []
    for start in range(0, len(signal) - window_size, window_size):
        segments.append(signal[start:start+window_size])
    
    return np.array(segments)

def fuse_signals(ecg, pcg):
    """
    Stack ECG and PCG into 2xN matrix for visualization.
    
    Args:
        ecg: ECG signal array
        pcg: PCG signal array
    
    Returns:
        2D numpy array with ECG and PCG stacked
    """
    return np.vstack([ecg, pcg])

def save_as_image(signal_2d, save_path):
    """
    Save a 2D array as a proper 3-channel RGB image.
    
    Args:
        signal_2d: 2D numpy array containing the fused signals
        save_path: Path where to save the image
    
    Returns:
        bool: True if successful, False otherwise
    """
    if signal_2d.size == 0:
        return False

    # Normalize to 0–255
    norm_data = (signal_2d - np.min(signal_2d)) / (np.max(signal_2d) - np.min(signal_2d) + 1e-8)
    norm_data = (norm_data * 255).astype(np.uint8)

    # Stack to make 3 channels (RGB)
    rgb_image = np.stack([norm_data]*3, axis=-1)  # shape: (H, W, 3)

    # Convert to PIL Image and save
    img = Image.fromarray(rgb_image)
    img = img.resize((227, 227))  # resize to target
    img.save(save_path, format='PNG')

    return True

print("Helper functions defined successfully!")

---

## 3. Custom Dataset Class {#dataset}

# Cell 3: Define custom PyTorch dataset
class ECGPCGDataset(Dataset):
    """
    Custom PyTorch Dataset for loading ECG-PCG images and labels.
    """
    def __init__(self, image_paths, labels, transform=None):
        """
        Args:
            image_paths: List of paths to images
            labels: List of corresponding labels
            transform: Optional transform to be applied on images
        """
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

print("ECGPCGDataset class defined!")

---

## 4. Model Definition {#model}

# Cell 4: Define ResNet50 classifier
class ResNet50Classifier(nn.Module):
    """
    ResNet50-based classifier for ECG-PCG signal classification.
    Uses transfer learning with a pre-trained ResNet50 backbone.
    """
    def __init__(self, num_classes):
        super(ResNet50Classifier, self).__init__()
        
        # Load pre-trained ResNet50
        self.resnet = models.resnet50(pretrained=True)
        
        # Freeze all layers initially (transfer learning)
        for param in self.resnet.parameters():
            param.requires_grad = False
        
        # Replace the final fully connected layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)

print("ResNet50Classifier model defined!")

---

## 5. Data Preprocessing {#preprocessing}

# Cell 5: Setup dataset paths and load metadata
# Configure dataset paths
base_path = "ephnogram/WFDB"
records_file = "ephnogram/RECORDS"
meta_file = "ephnogram/ECGPCGSpreadsheet.csv"

# Read and clean record IDs (remove 'WFDB/')
with open(records_file) as f:
    record_ids = [line.strip().replace("WFDB/", "") for line in f.readlines()]

print(f"Total records found: {len(record_ids)}")
print("Sample IDs:", record_ids[:5])

# Load labels from the spreadsheet
meta_df = pd.read_csv(meta_file)
print("Spreadsheet columns:", meta_df.columns.tolist())
print("\nFirst few rows:")
print(meta_df.head())

def get_label(record_id):
    """Extract label for a given record ID from metadata."""
    row = meta_df[meta_df['Record Name'] == record_id]
    if not row.empty:
        return str(row['Subject ID'].values[0])  # Or change to another column
    else:
        return "unknown"

# Cell 6: Process signals and create image dataset
output_dir = "processed_images"
os.makedirs(output_dir, exist_ok=True)

# For testing, use only first 50 files. For full dataset: len(record_ids)
max_files = 50
processed_count = 0

print("Starting signal processing...")

for idx, rec in enumerate(record_ids[:max_files]):
    rec_path = os.path.join(base_path, rec)
    
    try:
        # Load signals
        signals, fields = wfdb.rdsamp(rec_path)
        print(f"Processing {rec}: shape={signals.shape}")
        
        # Extract ECG and PCG channels
        ecg, pcg = signals[:, 0], signals[:, 1]
        
        # Segment signals
        ecg_segments = segment_signal(ecg, window_size=10000)
        pcg_segments = segment_signal(pcg, window_size=10000)
        
        # Get label
        label = get_label(rec)
        if label == "unknown":
            print(f"Skipping {rec}: no label found.")
            continue
        
        # Create label folder
        label_folder = os.path.join(output_dir, label)
        os.makedirs(label_folder, exist_ok=True)
        
        # Handle case where segmentation fails
        if len(ecg_segments) == 0 or len(pcg_segments) == 0:
            fused = fuse_signals(ecg[:5000], pcg[:5000])
            img_path = os.path.join(label_folder, f"{rec}_fallback.png")
            save_as_image(fused, img_path)
            print(f"No segments for {rec}, saved fallback.")
            continue
        
        # Save each segment as an image
        for i in range(len(ecg_segments)):
            fused = fuse_signals(ecg_segments[i], pcg_segments[i])
            img_path = os.path.join(label_folder, f"{rec}_{i}.png")
            save_as_image(fused, img_path)
        
        processed_count += 1
        print(f"[{processed_count}/{max_files}] Processed {rec} -> {len(ecg_segments)} segments saved.")
        
    except Exception as e:
        print(f"Skipping {rec} due to error: {e}")
        continue

print(f"\nPreprocessing completed!")
print(f"Images saved in: {output_dir}")
print("Class folders:", os.listdir(output_dir))
print("Total images:", len(glob.glob(f"{output_dir}/*/*.png", recursive=True)))

# Cell 7: Prepare data loaders
# Collect all image paths and labels
image_paths = []
labels = []
class_names = sorted(os.listdir(output_dir))
class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}

print(f"Found classes: {class_names}")

for class_name in class_names:
    class_dir = os.path.join(output_dir, class_name)
    if os.path.isdir(class_dir):
        class_images = glob.glob(os.path.join(class_dir, "*.png"))
        image_paths.extend(class_images)
        labels.extend([class_to_idx[class_name]] * len(class_images))

print(f"Total images: {len(image_paths)} across {len(class_names)} classes")

# Split into train/validation (90% train, 10% validation)
train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths, labels, test_size=0.1, random_state=42, stratify=labels
)

print(f"Training samples: {len(train_paths)}")
print(f"Validation samples: {len(val_paths)}")

# Define data transforms
train_transform = transforms.Compose([
    transforms.Resize((227, 227)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((227, 227)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create datasets and data loaders
train_dataset = ECGPCGDataset(train_paths, train_labels, transform=train_transform)
val_dataset = ECGPCGDataset(val_paths, val_labels, transform=val_transform)

# Optimize for CUDA
num_workers = 0  # Adjust based on your system
batch_size = 16

train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True, 
    num_workers=num_workers, pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset, batch_size=batch_size, shuffle=False, 
    num_workers=num_workers, pin_memory=torch.cuda.is_available()
)

print("Data loaders created successfully!")

---

## 6. Training Functions {#training}

# Cell 8: Define training and validation functions
def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train the model for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        # Move data to device
        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # Progress logging
        if batch_idx % 10 == 0:
            gpu_info = f', GPU Memory: {torch.cuda.memory_allocated(device)/1024**3:.1f}GB' if torch.cuda.is_available() else ''
            print(f'Batch {batch_idx}/{len(train_loader)}, '
                  f'Loss: {loss.item():.6f}, '
                  f'Acc: {100.*correct/total:.2f}%{gpu_info}')
    
    return running_loss / len(train_loader), 100. * correct / total

def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            output = model(data)
            val_loss += criterion(output, target).item()
            
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    return val_loss / len(val_loader), 100. * correct / total, all_preds, all_targets

print("Training functions defined!")

---

## 7. Model Setup and Training Configuration {#main-training}

# Cell 9: Setup device and model
# Check CUDA availability
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    device = torch.device("cpu")
    print("WARNING: CUDA not available, using CPU")

# Initialize model
model = ResNet50Classifier(num_classes=len(class_names))
model = model.to(device)

print(f"Model is on device: {next(model.parameters()).device}")
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# Cell 10: Training configuration
# Training hyperparameters
num_epochs = 50
learning_rate = 0.001

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Initialize logging
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
csv_filename = f"training_log_{timestamp}.csv"

# Create CSV file for logging
with open(csv_filename, 'w', newline='') as csvfile:
    fieldnames = ['epoch', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy', 
                 'gpu_memory_mb', 'gpu_memory_max_mb', 'timestamp']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

# Storage for plotting
train_losses = []
train_accs = []
val_losses = []
val_accs = []

print(f"Training configuration:")
print(f"- Epochs: {num_epochs}")
print(f"- Learning rate: {learning_rate}")
print(f"- Batch size: {batch_size}")
print(f"- Device: {device}")
print(f"- Log file: {csv_filename}")

# Cell 11: Main training loop
print("\n" + "="*60)
print("STARTING TRAINING")
print("="*60)

# Clear CUDA cache
if torch.cuda.is_available():
    torch.cuda.empty_cache()

best_val_acc = 0.0
best_epoch = 0

for epoch in range(num_epochs):
    epoch_start_time = datetime.datetime.now()
    print(f'\nEpoch {epoch+1}/{num_epochs}')
    print('-' * 50)
    
    # Training phase
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    
    # Validation phase
    val_loss, val_acc, val_preds, val_targets = validate(model, val_loader, criterion, device)
    
    # Store metrics
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    
    # Track best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch = epoch + 1
        # Save best model
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'class_names': class_names,
            'class_to_idx': class_to_idx,
            'num_classes': len(class_names),
            'val_acc': val_acc
        }, f"best_model_{timestamp}.pth")
    
    # Print results
    print(f'Train Loss: {train_loss:.6f}, Train Acc: {train_acc:.2f}%')
    print(f'Val Loss: {val_loss:.6f}, Val Acc: {val_acc:.2f}%')
    
    # GPU memory info
    gpu_memory_mb = 0
    gpu_memory_max_mb = 0
    if torch.cuda.is_available():
        gpu_memory_mb = torch.cuda.memory_allocated(device) / 1024**2
        gpu_memory_max_mb = torch.cuda.max_memory_allocated(device) / 1024**2
        print(f'GPU Memory: {gpu_memory_mb:.1f}MB / {gpu_memory_max_mb:.1f}MB (max)')
        torch.cuda.reset_peak_memory_stats(device)
    
    # Log to CSV
    with open(csv_filename, 'a', newline='') as csvfile:
        fieldnames = ['epoch', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy', 
                     'gpu_memory_mb', 'gpu_memory_max_mb', 'timestamp']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writerow({
            'epoch': epoch + 1,
            'train_loss': round(train_loss, 6),
            'train_accuracy': round(train_acc, 2),
            'val_loss': round(val_loss, 6),
            'val_accuracy': round(val_acc, 2),
            'gpu_memory_mb': round(gpu_memory_mb, 1),
            'gpu_memory_max_mb': round(gpu_memory_max_mb, 1),
            'timestamp': epoch_start_time.strftime("%Y-%m-%d %H:%M:%S")
        })

print(f"\nTraining completed!")
print(f"Best validation accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")

---

## 8. Evaluation and Visualization {#evaluation}

# Cell 12: Final evaluation
print("\n" + "="*60)
print("FINAL EVALUATION")
print("="*60)

# Get final predictions for detailed evaluation
_, _, final_preds, final_targets = validate(model, val_loader, criterion, device)

# Classification report
print("\nClassification Report:")
print(classification_report(final_targets, final_preds, target_names=class_names))

# Confusion matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(final_targets, final_preds)
print(cm)

# Cell 13: Visualization
# Plot training history
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Loss plot
axes[0, 0].plot(range(1, num_epochs + 1), train_losses, label='Train Loss', marker='o', alpha=0.7)
axes[0, 0].plot(range(1, num_epochs + 1), val_losses, label='Val Loss', marker='s', alpha=0.7)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Training and Validation Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Accuracy plot
axes[0, 1].plot(range(1, num_epochs + 1), train_accs, label='Train Acc', marker='o', alpha=0.7)
axes[0, 1].plot(range(1, num_epochs + 1), val_accs, label='Val Acc', marker='s', alpha=0.7)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy (%)')
axes[0, 1].set_title('Training and Validation Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# GPU memory usage (if available)
if torch.cuda.is_available():
    df = pd.read_csv(csv_filename)
    axes[1, 0].plot(df['epoch'], df['gpu_memory_mb'], label='GPU Memory', marker='d', color='red', alpha=0.7)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('GPU Memory (MB)')
    axes[1, 0].set_title('GPU Memory Usage')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
else:
    axes[1, 0].text(0.5, 0.5, 'GPU not available', ha='center', va='center', transform=axes[1, 0].transAxes)
    axes[1, 0].set_title('GPU Memory Usage')

# Confusion Matrix Heatmap
import matplotlib.pyplot as plt
import seaborn as sns

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names, ax=axes[1, 1])
axes[1, 1].set_title('Confusion Matrix')
axes[1, 1].set_xlabel('Predicted')
axes[1, 1].set_ylabel('Actual')

plt.tight_layout()
plot_filename = f'training_results_{timestamp}.png'
plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
plt.show()

print(f"Training results plot saved as {plot_filename}")

# Cell 14: Save final model and generate summary
# Save final model
final_model_path = f"ecg_pcg_resnet50_{timestamp}.pth"
torch.save({
    'model_state_dict': model.state_dict(),
    'class_names': class_names,
    'class_to_idx': class_to_idx,
    'num_classes': len(class_names),
    'best_val_acc': best_val_acc,
    'final_val_acc': val_accs[-1],
    'training_config': {
        'num_epochs': num_epochs,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'device': str(device)
    }
}, final_model_path)

# Generate and save summary
df = pd.read_csv(csv_filename)
summary = f"""
ECG-PCG Classification Training Summary
======================================
Timestamp: {timestamp}
Model: ResNet50 Classifier
Device: {device}

Dataset Information:
- Number of classes: {len(class_names)}
- Classes: {', '.join(class_names)}
- Training samples: {len(train_paths)}
- Validation samples: {len(val_paths)}

Training Configuration:
- Epochs: {num_epochs}
- Learning rate: {learning_rate}
- Batch size: {batch_size}

Results:
- Best validation accuracy: {df['val_accuracy'].max():.2f}% (Epoch {df.loc[df['val_accuracy'].idxmax(), 'epoch']})
- Final validation accuracy: {df['val_accuracy'].iloc[-1]:.2f}%
- Lowest validation loss: {df['val_loss'].min():.6f} (Epoch {df.loc[df['val_loss'].idxmin(), 'epoch']})
"""

if torch.cuda.is_available():
    summary += f"- Peak GPU memory usage: {df['gpu_memory_max_mb'].max():.1f}MB\n"

summary += f"""
Files Generated:
- Model: {final_model_path}
- Best model: best_model_{timestamp}.pth
- Training log: {csv_filename}
- Results plot: {plot_filename}
"""

summary_filename = f"training_summary_{timestamp}.txt"
with open(summary_filename, 'w') as f:
    f.write(summary)

print(summary)
print(f"\nSummary saved as {summary_filename}")
print(f"All files saved with timestamp: {timestamp}")

# Cell 15: Model loading example (for future use)
def load_trained_model(model_path, device):
    """
    Load a trained model for inference.
    
    Args:
        model_path: Path to the saved model
        device: Device to load the model on
    
    Returns:
        Loaded model and metadata
    """
    checkpoint = torch.load(model_path, map_location=device)
    
    # Recreate model
    model = ResNet50Classifier(num_classes=checkpoint['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, checkpoint['class_names'], checkpoint['class_to_idx']

print("Model loading function defined!")
print("\n" + "="*60)
print("NOTEBOOK EXECUTION COMPLETED")
print("="*60)