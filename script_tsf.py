# ==========================================
# IMPORTS
# ==========================================
import os
import numpy as np
import pandas as pd
import wfdb
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from sklearn.metrics import classification_report, confusion_matrix
import glob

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
# STEP 3: Helper functions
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

from PIL import Image

from PIL import Image
import numpy as np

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
# STEP 4: Preprocess & Save Images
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
print("Total images:", len(glob.glob(f"{output_dir}//*.png", recursive=True)))

# ==========================================
# STEP 5: Data Generators (90% train / 10% validation)
# ==========================================
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.1)

train_gen = datagen.flow_from_directory(
    output_dir,
    target_size=(227, 227),
    batch_size=32,
    subset='training'
)
val_gen = datagen.flow_from_directory(
    output_dir,
    target_size=(227, 227),
    batch_size=32,
    subset='validation'
)

# ==========================================
# STEP 6: Build ResNet50 Model
# ==========================================
def build_resnet50(input_shape=(227, 227, 3), num_classes=len(train_gen.class_indices)):
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False  # Freeze base layers

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_resnet50()
model.summary()

# ==========================================
# STEP 7: Train Model
# ==========================================
history = model.fit(train_gen, validation_data=val_gen, epochs=15)

# ==========================================
# STEP 8: Evaluate
# ==========================================
y_true = val_gen.classes
y_pred = np.argmax(model.predict(val_gen), axis=1)

print(classification_report(y_true, y_pred))
print(confusion_matrix(y_true, y_pred))

# ==========================================
# STEP 9: Save Model
# ==========================================
model.save("ephnogram_resnet50.h5")
print("\nModel saved as ephnogram_resnet50.h5")