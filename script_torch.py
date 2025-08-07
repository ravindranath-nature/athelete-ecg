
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

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def segment_signal(signal, window_size=5000):
    """Split long signal into smaller segments."""
    if len(signal) < window_size:
        return np.array([])
    segments = []
    for start in range(0, len(signal) - window_size, window_size):
        segments.append(signal[start:start+window_size])
    return np.array(segments)

def fuse_signals(ecg, pcg):
    """Stack ECG and PCG into 2xN matrix."""
    return np.vstack([ecg, pcg])

def save_as_image(signal_2d, save_path):
    """Save a 2D array as a proper 3-channel RGB image."""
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

# ==========================================
# CUSTOM DATASET CLASS
# ==========================================
class ECGPCGDataset(Dataset):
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
# MODEL DEFINITION
# ==========================================
class ResNet50Classifier(nn.Module):
    def __init__(self, num_classes):
        super(ResNet50Classifier, self).__init__()
        # Load pre-trained ResNet50
        self.resnet = models.resnet50(pretrained=True)
        
        # Freeze all layers initially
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

# ==========================================
# TRAINING FUNCTIONS
# ==========================================
def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        # Ensure data is on the correct device
        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        if batch_idx % 10 == 0:
            print(f'Batch {batch_idx}/{len(train_loader)}, '
                  f'Loss: {loss.item():.6f}, '
                  f'Acc: {100.*correct/total:.2f}%, '
                  f'GPU Memory: {torch.cuda.memory_allocated(device)/1024**3:.1f}GB' if torch.cuda.is_available() else '')
    
    return running_loss / len(train_loader), 100. * correct / total

def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in val_loader:
            # Ensure data is on the correct device
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            output = model(data)
            val_loss += criterion(output, target).item()
            
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    return val_loss / len(val_loader), 100. * correct / total, all_preds, all_targets

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == '__main__':
    # ==========================================
    # STEP 1: Setup dataset paths
    # ==========================================
    base_path = "ephnogram/WFDB"
    records_file = "ephnogram/RECORDS"

    # Read and clean record IDs (remove 'WFDB/')
    with open(records_file) as f:
        record_ids = [line.strip().replace("WFDB/", "") for line in f.readlines()]

    print(f"Total records found: {len(record_ids)}")
    print("Sample IDs:", record_ids[:5])

    # ==========================================
    # STEP 2: Load labels from the spreadsheet
    # ==========================================
    meta_file = "ephnogram/ECGPCGSpreadsheet.csv"
    meta_df = pd.read_csv(meta_file)
    print("Spreadsheet columns:", meta_df.columns.tolist())
    print(meta_df.head())

    def get_label(record_id):
        row = meta_df[meta_df['Record Name'] == record_id]
        if not row.empty:
            return str(row['Subject ID'].values[0])  # Or change to another column (Exercise Intensity)
        else:
            return "unknown"

    # ==========================================
    # STEP 3: Preprocess & Save Images
    # ==========================================
    output_dir = "processed_images"
    os.makedirs(output_dir, exist_ok=True)

    max_files = len(record_ids) # Use only 5 files for quick testing; set to len(record_ids) for full dataset
    for idx, rec in enumerate(record_ids[:max_files]):
        rec_path = os.path.join(base_path, rec)
        try:
            # Load first 60,000 samples (~1 min)
            signals, fields = wfdb.rdsamp(rec_path)
        except Exception as e:
            print(f"Skipping {rec} due to error: {e}")
            continue

        print(f"Loaded {rec}: shape={signals.shape}")
        ecg, pcg = signals[:, 0], signals[:, 1]
        ecg_segments = segment_signal(ecg, window_size=10000)
        pcg_segments = segment_signal(pcg, window_size=10000)

        label = get_label(rec)
        if label == "unknown":
            print(f"Skipping {rec}: no label found.")
            continue

        label_folder = os.path.join(output_dir, label)
        os.makedirs(label_folder, exist_ok=True)

        if len(ecg_segments) == 0 or len(pcg_segments) == 0:
            fused = fuse_signals(ecg[:5000], pcg[:5000])
            img_path = os.path.join(label_folder, f"{rec}_fallback.png")
            save_as_image(fused, img_path)
            print(f"No segments for {rec}, saved fallback.")
            continue

        for i in range(len(ecg_segments)):
            fused = fuse_signals(ecg_segments[i], pcg_segments[i])
            img_path = os.path.join(label_folder, f"{rec}_{i}.png")
            save_as_image(fused, img_path)

        print(f"[{idx + 1}/{max_files}] Processed {rec} -> {len(ecg_segments)} segments saved.")

    print("\nPreprocessing done.")
    print(f"Images saved in: {output_dir}")
    print("Class folders:", os.listdir(output_dir))
    print("Total images:", len(glob.glob(f"{output_dir}/*/*.png", recursive=True)))

    # ==========================================
    # STEP 4: Prepare Data Loaders
    # ==========================================
    # Collect all image paths and labels
    image_paths = []
    labels = []
    class_names = sorted(os.listdir(output_dir))
    class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}

    for class_name in class_names:
        class_dir = os.path.join(output_dir, class_name)
        if os.path.isdir(class_dir):
            class_images = glob.glob(os.path.join(class_dir, "*.png"))
            image_paths.extend(class_images)
            labels.extend([class_to_idx[class_name]] * len(class_images))

    print(f"Found {len(image_paths)} images across {len(class_names)} classes")
    print(f"Classes: {class_names}")

    # Split into train/validation (90% train, 10% validation)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.1, random_state=42, stratify=labels
    )

    # Data transforms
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

    # Create datasets
    train_dataset = ECGPCGDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = ECGPCGDataset(val_paths, val_labels, transform=val_transform)

    # Create data loaders - Optimize for CUDA
    # Use pin_memory=True for faster GPU transfer, adjust num_workers based on your system
    num_workers = 0
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, 
                            num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, 
                          num_workers=num_workers, pin_memory=torch.cuda.is_available())

    # ==========================================
    # STEP 5: Initialize Model & CUDA Setup
    # ==========================================
    # Check CUDA availability and setup
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"GPU {i} Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    else:
        print("CUDA is not available. Please check your installation.")
        print("To install CUDA PyTorch, use: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    
    # Force CUDA usage or exit
    if torch.cuda.is_available():
        device = torch.device("cuda:0")  # Use first GPU
        torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
        print(f"Using device: {device}")
    else:
        print("WARNING: CUDA not available, falling back to CPU")
        device = torch.device("cpu")

    model = ResNet50Classifier(num_classes=len(class_names))
    model = model.to(device)
    
    # Verify model is on GPU
    print(f"Model is on device: {next(model.parameters()).device}")

    # Print model summary
    print(f"\nModel has {sum(p.numel() for p in model.parameters())} total parameters")
    print(f"Model has {sum(p.numel() for p in model.parameters() if p.requires_grad)} trainable parameters")

    # ==========================================
    # STEP 6: Training Setup
    # ==========================================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # ==========================================
    # STEP 7: Training Loop
    # ==========================================
    num_epochs = 50
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []

    # Initialize CSV logging
    import csv
    import datetime
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"training_log_{timestamp}.csv"
    
    # Create CSV file and write headers
    with open(csv_filename, 'w', newline='') as csvfile:
        fieldnames = ['epoch', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy', 
                     'gpu_memory_mb', 'gpu_memory_max_mb', 'timestamp']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

    print("\nStarting training...")
    print(f"Training progress will be saved to: {csv_filename}")
    
    # Clear CUDA cache before training
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    for epoch in range(num_epochs):
        epoch_start_time = datetime.datetime.now()
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        print('-' * 50)
        
        # Training
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validation
        val_loss, val_acc, val_preds, val_targets = validate(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f'Train Loss: {train_loss:.6f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.6f}, Val Acc: {val_acc:.2f}%')
        
        # Get GPU memory info
        gpu_memory_mb = 0
        gpu_memory_max_mb = 0
        if torch.cuda.is_available():
            gpu_memory_mb = torch.cuda.memory_allocated(device) / 1024**2
            gpu_memory_max_mb = torch.cuda.max_memory_allocated(device) / 1024**2
            print(f'GPU Memory Used: {gpu_memory_mb:.1f}MB / {gpu_memory_max_mb:.1f}MB (max)')
            torch.cuda.reset_peak_memory_stats(device)
        
        # Save progress to CSV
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

    # ==========================================
    # STEP 8: Evaluate
    # ==========================================
    print("\n" + "="*50)
    print("FINAL EVALUATION")
    print("="*50)

    # Get final predictions
    _, _, final_preds, final_targets = validate(model, val_loader, criterion, device)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(final_targets, final_preds, target_names=class_names))

    # Confusion matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(final_targets, final_preds))

    # ==========================================
    # STEP 9: Save Model
    # ==========================================
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'class_to_idx': class_to_idx,
        'num_classes': len(class_names)
    }, "ephnogram_resnet50_pytorch.pth")

    print("\nModel saved as ephnogram_resnet50_pytorch.pth")

    # ==========================================
    # STEP 10: Plot Training History
    # ==========================================
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss', marker='o')
    plt.plot(range(1, num_epochs + 1), val_losses, label='Val Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(range(1, num_epochs + 1), train_accs, label='Train Acc', marker='o')
    plt.plot(range(1, num_epochs + 1), val_accs, label='Val Acc', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot GPU memory usage if available
    if torch.cuda.is_available():
        plt.subplot(1, 3, 3)
        # Read GPU memory data from CSV for plotting
        df = pd.read_csv(csv_filename)
        plt.plot(df['epoch'], df['gpu_memory_mb'], label='GPU Memory', marker='d', color='red')
        plt.xlabel('Epoch')
        plt.ylabel('GPU Memory (MB)')
        plt.title('GPU Memory Usage')
        plt.legend()
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_filename = f'training_history_{timestamp}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"Training history plot saved as {plot_filename}")
    print(f"Training progress CSV saved as {csv_filename}")
    
    # Print final summary from CSV
    print(f"\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    
    df = pd.read_csv(csv_filename)
    print(f"Best validation accuracy: {df['val_accuracy'].max():.2f}% (Epoch {df.loc[df['val_accuracy'].idxmax(), 'epoch']})")
    print(f"Final validation accuracy: {df['val_accuracy'].iloc[-1]:.2f}%")
    print(f"Lowest validation loss: {df['val_loss'].min():.6f} (Epoch {df.loc[df['val_loss'].idxmin(), 'epoch']})")
    if torch.cuda.is_available():
        print(f"Peak GPU memory usage: {df['gpu_memory_max_mb'].max():.1f}MB")
    
    # Save summary to separate file
    summary_filename = f"training_summary_{timestamp}.txt"
    with open(summary_filename, 'w') as f:
        f.write(f"Training Summary - {timestamp}\n")
        f.write("="*50 + "\n\n")
        f.write(f"Model: ResNet50 Classifier\n")
        f.write(f"Number of classes: {len(class_names)}\n")
        f.write(f"Classes: {', '.join(class_names)}\n")
        f.write(f"Total epochs: {num_epochs}\n")
        f.write(f"Batch size: 32\n")
        f.write(f"Device: {device}\n\n")
        
        f.write("Results:\n")
        f.write(f"Best validation accuracy: {df['val_accuracy'].max():.2f}% (Epoch {df.loc[df['val_accuracy'].idxmax(), 'epoch']})\n")
        f.write(f"Final validation accuracy: {df['val_accuracy'].iloc[-1]:.2f}%\n")
        f.write(f"Lowest validation loss: {df['val_loss'].min():.6f} (Epoch {df.loc[df['val_loss'].idxmin(), 'epoch']})\n")
        if torch.cuda.is_available():
            f.write(f"Peak GPU memory usage: {df['gpu_memory_max_mb'].max():.1f}MB\n")
    
    print(f"Training summary saved as {summary_filename}")