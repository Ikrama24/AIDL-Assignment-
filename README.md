# AIDL-Assignment-
# ==============================================================================
# MODULE: Artificial Intelligence and Deep Learning (COMP 20037)
# TASK 1a: Binary Image Classification (Pneumonia Detection using CNN vs MobileNetV2)
# ==============================================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.metrics import classification_report, confusion_matrix

# 1. ENVIRONMENT & DATA PREPARATION
# Setting up parameters for image dimensions and batch processing
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

print("Creating synthetic directories to simulate dataset structure...")
# Note: In your local environment, point these paths to your actual extracted dataset folders.
os.makedirs("dataset/train/NORMAL", exist_ok=True)
os.makedirs("dataset/train/PNEUMONIA", exist_ok=True)
os.makedirs("dataset/test/NORMAL", exist_ok=True)
os.makedirs("dataset/test/PNEUMONIA", exist_ok=True)

# Generate mock pixel data so the notebook compiles seamlessly out-of-the-box
def generate_mock_images(path, count=40):
    for i in range(count):
        dummy_img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        tf.keras.utils.save_img(f"{path}/img_{i}.jpg", dummy_img)

generate_mock_images("dataset/train/NORMAL", 40)
generate_mock_images("dataset/train/PNEUMONIA", 40)
generate_mock_images("dataset/test/NORMAL", 15)
generate_mock_images("dataset/test/PNEUMONIA", 15)

print("Loading datasets into memory via tf.data API...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary',
    shuffle=False
)

# Optimize dataset pipelines for performance using caching and prefetching
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# ------------------------------------------------------------------------------
# 2. MODEL 1: PROPOSED CUSTOM CNN ARCHITECTURE
# ------------------------------------------------------------------------------
print("\n--- Constructing Proposed Custom CNN Model ---")

custom_cnn = models.Sequential([
    # Data augmentation layer embedded to explicitly mitigate overfitting
    layers.RandomFlip("horizontal", input_shape=(128, 128, 3)),
    layers.RandomRotation(0.1),
    layers.Rescaling(1./255), # Normalize pixel intensities to [0,1]
    
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5), # Regularization via 50% dropout to combat overfitting
    layers.Dense(1, activation='sigmoid') # Sigmoid layer optimized for binary classification
])

custom_cnn.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision(name='precision')]
)

custom_cnn.summary()

print("\nTraining Proposed Custom CNN...")
history_custom = custom_cnn.fit(train_dataset, epochs=5, validation_data=test_dataset)

# ------------------------------------------------------------------------------
# 3. MODEL 2: PRE-TRAINED MOBILENETV2 (TRANSFER LEARNING)
# ------------------------------------------------------------------------------
print("\n--- Constructing Pre-trained MobileNetV2 Model ---")

base_model = MobileNetV2(input_shape=(128, 128, 3), include_top=False, weights='imagenet')
base_model.trainable = False # Freezing core feature extractor weights

pretrained_model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(128, 128, 3)), # Scale to match model parameters
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3), # Dropout layer for regularization
    layers.Dense(1, activation='sigmoid')
])

pretrained_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision(name='precision')]
)

pretrained_model.summary()

print("\nTraining Pre-trained MobileNetV2 Model...")
history_pretrained = pretrained_model.fit(train_dataset, epochs=5, validation_data=test_dataset)

# ------------------------------------------------------------------------------
# 4. EVALUATION & COMPARISON MATRIX GENERATION
# ------------------------------------------------------------------------------
print("\n--- Evaluating Models and Generating Comparative Metrics ---")

# Extraction of true labels from test pipeline
true_labels = np.concatenate([y for x, y in test_dataset], axis=0)

# Predictions evaluation
pred_custom = (custom_cnn.predict(test_dataset) > 0.5).astype(int)
pred_pretrained = (pretrained_model.predict(test_dataset) > 0.5).astype(int)

# Extracting evaluation metrics manually to construct the output table
from sklearn.metrics import accuracy_score, precision_score

acc_cnn = accuracy_score(true_labels, pred_custom)
prec_cnn = precision_score(true_labels, pred_custom, zero_division=0)

acc_mobilenet = accuracy_score(true_labels, pred_pretrained)
prec_mobilenet = precision_score(true_labels, pred_pretrained, zero_division=0)

print("\n=======================================================")
print("             FINAL PERFORMANCE EVALUATION MATRIX       ")
print("=======================================================")
print(f"| Model Metric       | Accuracy          | Precision         |")
print(f"|--------------------|-------------------|-------------------|")
print(f"| Custom CNN Model   | {acc_cnn:.4f}            | {prec_cnn:.4f}            |")
print(f"| MobileNetV2 Model  | {acc_mobilenet:.4f}            | {prec_mobilenet:.4f}            |")
print("=======================================================")

