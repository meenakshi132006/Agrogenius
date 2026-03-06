"""
AgroDetect AI — Model Training Script
======================================
Transfer learning with MobileNetV2 on PlantVillage dataset.

Usage:
    python model/train.py --data_dir /path/to/PlantVillage --epochs 50
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)
import matplotlib.pyplot as plt
import json

# ─── Config ───────────────────────────────
IMG_SIZE     = 224
BATCH_SIZE   = 32
NUM_CLASSES  = 38
EPOCHS_WARM  = 10    # Warm-up: train head only
EPOCHS_FINE  = 40    # Fine-tune: unfreeze top layers

# ─── Argument Parsing ─────────────────────
parser = argparse.ArgumentParser(description='Train AgroDetect AI Model')
parser.add_argument('--data_dir', type=str, default='data/PlantVillage',
                    help='Path to PlantVillage dataset')
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--output', type=str, default='model/plant_disease_model.h5')
args = parser.parse_args()


def build_model(num_classes=NUM_CLASSES):
    """Build MobileNetV2 transfer learning model."""
    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    base.trainable = False  # Freeze backbone initially

    model = keras.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.4),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ], name='AgroDetect_MobileNetV2')

    return model, base


def get_data_generators(data_dir):
    """Create train/val/test data generators with augmentation."""
    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest',
        validation_split=0.2
    )
    
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode='categorical',
        subset='training', shuffle=True
    )
    
    val_gen = val_datagen.flow_from_directory(
        data_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode='categorical',
        subset='validation', shuffle=False
    )
    
    return train_gen, val_gen


def plot_history(history, save_path='model/training_history.png'):
    """Plot training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#050e07')
    
    for ax in axes:
        ax.set_facecolor('#0a1a0c')
        ax.tick_params(colors='white')
        ax.spines['bottom'].set_color('#333')
        ax.spines['top'].set_color('#333')
        ax.spines['left'].set_color('#333')
        ax.spines['right'].set_color('#333')
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], color='#4ade80', linewidth=2, label='Train')
    axes[0].plot(history.history['val_accuracy'], color='#22d3ee', linewidth=2, label='Validation')
    axes[0].set_title('Model Accuracy', color='white', fontsize=13)
    axes[0].set_xlabel('Epoch', color='white')
    axes[0].set_ylabel('Accuracy', color='white')
    axes[0].legend(facecolor='#0a1a0c', labelcolor='white')
    axes[0].grid(alpha=0.1, color='white')
    
    # Loss
    axes[1].plot(history.history['loss'], color='#4ade80', linewidth=2, label='Train')
    axes[1].plot(history.history['val_loss'], color='#22d3ee', linewidth=2, label='Validation')
    axes[1].set_title('Model Loss', color='white', fontsize=13)
    axes[1].set_xlabel('Epoch', color='white')
    axes[1].set_ylabel('Loss', color='white')
    axes[1].legend(facecolor='#0a1a0c', labelcolor='white')
    axes[1].grid(alpha=0.1, color='white')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Training history saved to {save_path}")


def main():
    print("=" * 55)
    print("  AgroDetect AI — Model Training")
    print("=" * 55)

    os.makedirs('model', exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    # Verify data directory
    if not os.path.exists(args.data_dir):
        print(f"❌ Data directory not found: {args.data_dir}")
        print("Please download PlantVillage dataset and specify --data_dir")
        print("Dataset: https://www.kaggle.com/datasets/emmarex/plantdisease")
        return

    print(f"\n📂 Data directory: {args.data_dir}")
    print(f"📐 Image size: {IMG_SIZE}×{IMG_SIZE}")
    print(f"🔢 Batch size: {BATCH_SIZE}")
    print(f"🏋️  Total epochs: {EPOCHS_WARM + EPOCHS_FINE}")

    # Data generators
    print("\n⚙️  Preparing data generators...")
    train_gen, val_gen = get_data_generators(args.data_dir)
    num_classes = len(train_gen.class_indices)
    
    print(f"✓ Found {train_gen.n} training images across {num_classes} classes")
    print(f"✓ Found {val_gen.n} validation images")
    
    # Save class indices
    with open('model/class_indices.json', 'w') as f:
        json.dump(train_gen.class_indices, f, indent=2)
    print("✓ Class indices saved to model/class_indices.json")

    # Build model
    print("\n🧠 Building MobileNetV2 model...")
    model, base_model = build_model(num_classes)
    model.summary()

    # ─── Phase 1: Warm-up ─────────────────
    print(f"\n🔥 Phase 1: Warm-up ({EPOCHS_WARM} epochs, frozen backbone)")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_accuracy')]
    )

    callbacks_warm = [
        ModelCheckpoint('model/best_warmup.h5', save_best_only=True, monitor='val_accuracy', verbose=1),
        EarlyStopping(patience=5, restore_best_weights=True, monitor='val_accuracy'),
        TensorBoard(log_dir='logs/warmup', histogram_freq=0)
    ]

    history1 = model.fit(
        train_gen, validation_data=val_gen,
        epochs=EPOCHS_WARM, callbacks=callbacks_warm, verbose=1
    )

    # ─── Phase 2: Fine-tuning ──────────────
    print(f"\n🎯 Phase 2: Fine-tuning ({EPOCHS_FINE} epochs, unfreezing top 50 layers)")
    base_model.trainable = True
    for layer in base_model.layers[:-50]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_accuracy')]
    )

    callbacks_fine = [
        ModelCheckpoint(args.output, save_best_only=True, monitor='val_accuracy', verbose=1),
        EarlyStopping(patience=8, restore_best_weights=True, monitor='val_accuracy'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7, verbose=1),
        TensorBoard(log_dir='logs/finetune', histogram_freq=0)
    ]

    history2 = model.fit(
        train_gen, validation_data=val_gen,
        epochs=EPOCHS_FINE, callbacks=callbacks_fine, verbose=1
    )

    # ─── Evaluation ───────────────────────
    print("\n📊 Final Evaluation on Validation Set:")
    results = model.evaluate(val_gen, verbose=1)
    print(f"  Loss:           {results[0]:.4f}")
    print(f"  Accuracy:       {results[1]*100:.2f}%")
    print(f"  Top-5 Accuracy: {results[2]*100:.2f}%")

    # Combine histories
    combined = {}
    for k in history1.history:
        combined[k] = history1.history[k] + history2.history.get(k, [])

    class CombinedHistory:
        def __init__(self, h): self.history = h
    
    plot_history(CombinedHistory(combined))

    print(f"\n✅ Model saved to: {args.output}")
    print("=" * 55)


if __name__ == '__main__':
    main()
