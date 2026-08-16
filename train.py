"""
CIFAR-10 Model Training Script
================================
Trains the Deep CNN on CIFAR-10 with data augmentation, learning rate
scheduling, and early stopping. Saves the best model and training plots.
"""

import os
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam  # type: ignore
from tensorflow.keras.callbacks import (  # type: ignore
    ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
)

from data_preprocessing import load_and_preprocess_data, get_data_augmentation
from model import build_model


# ===================== Configuration =====================
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = "cifar10_model.h5"
HISTORY_PLOT_PATH = "training_history.png"
# =========================================================


def train():
    """Train the CNN model on CIFAR-10 with data augmentation."""
    
    print("=" * 60)
    print("  CIFAR-10 Image Classification — Training")
    print("=" * 60)

    # Step 1: Load and preprocess data
    print("\n[1/4] Loading CIFAR-10 dataset...")
    x_train, y_train, x_test, y_test = load_and_preprocess_data()

    # Step 2: Build the model
    print("\n[2/4] Building Deep CNN model...")
    model = build_model()
    
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()

    # Step 3: Set up data augmentation and callbacks
    print("\n[3/4] Setting up data augmentation and callbacks...")
    datagen = get_data_augmentation()
    datagen.fit(x_train)

    callbacks = [
        # Reduce learning rate when val_accuracy stops improving
        ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        # Stop training if no improvement for 10 epochs
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        # Save the best model automatically
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    # Step 4: Train the model
    print("\n[4/4] Training started...")
    print(f"       Epochs: {EPOCHS}")
    print(f"       Batch Size: {BATCH_SIZE}")
    print(f"       Learning Rate: {LEARNING_RATE}")
    print("-" * 60)

    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("  Final Evaluation on Test Set")
    print("=" * 60)
    
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"  Model saved:   {os.path.abspath(MODEL_SAVE_PATH)}")

    # Plot training history
    plot_training_history(history)
    print(f"  Plot saved:    {os.path.abspath(HISTORY_PLOT_PATH)}")
    print("=" * 60)

    return history


def plot_training_history(history):
    """Plot and save training/validation accuracy and loss curves."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Loss plot
    ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(HISTORY_PLOT_PATH, dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    train()
