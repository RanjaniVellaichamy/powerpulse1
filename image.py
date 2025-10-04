import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -----------------------------
# 1. Image Data Generators
# -----------------------------

# Training data generator with augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0/255,         # Normalize pixel values to [0,1]
    rotation_range=30,       # Random rotations (0–30 degrees)
    zoom_range=0.2,          # Random zoom
    horizontal_flip=True,    # Random horizontal flip
    vertical_flip=True       # Random vertical flip
)

# Validation/Test data generator (only rescaling)
test_val_datagen = ImageDataGenerator(rescale=1.0/255)

# -----------------------------
# 2. Load Dataset
# -----------------------------
# Set paths (adjust to your dataset structure)
train_dir = "/Users/rajeshkumar/Desktop/imageclassification/data/test"
val_dir = "/Users/rajeshkumar/Desktop/imageclassification/data/train"
test_dir = "/Users/rajeshkumar/Desktop/imageclassification/data/val"

img_size = (224, 224)   # Resize all images
batch_size = 32

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical"   # For multiclass classification
)

val_generator = test_val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical"
)

test_generator = test_val_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False
)

# -----------------------------
# 3. Verify Class Labels
# -----------------------------
print("Class Labels:", train_generator.class_indices)
