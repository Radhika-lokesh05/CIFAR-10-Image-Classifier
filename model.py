"""
CIFAR-10 CNN Model Architecture
================================
Deep Convolutional Neural Network with 6 Conv layers, BatchNormalization,
and Dropout — designed to achieve ~90% accuracy on CIFAR-10.
"""

from tensorflow.keras.models import Sequential  # type: ignore
from tensorflow.keras.layers import (  # type: ignore
    Conv2D, MaxPooling2D, Dense, Flatten,
    Dropout, BatchNormalization
)


def build_model(input_shape=(32, 32, 3), num_classes=10):
    """
    Build a Deep CNN for CIFAR-10 classification.
    
    Architecture:
        Block 1: Conv(32) → Conv(32) → BatchNorm → MaxPool → Dropout(0.25)
        Block 2: Conv(64) → Conv(64) → BatchNorm → MaxPool → Dropout(0.25)
        Block 3: Conv(128) → Conv(128) → BatchNorm → MaxPool → Dropout(0.25)
        Dense:   Flatten → Dense(256) → BatchNorm → Dropout(0.5) → Dense(10)
    
    Args:
        input_shape: Shape of input images (default: 32x32x3 for CIFAR-10)
        num_classes: Number of output classes (default: 10)
    
    Returns:
        model: Compiled Keras Sequential model
    """
    model = Sequential()

    # ===== Block 1: 32 filters =====
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same',
                     input_shape=input_shape))
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ===== Block 2: 64 filters =====
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ===== Block 3: 128 filters =====
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ===== Dense Layers =====
    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))

    return model


if __name__ == "__main__":
    # Quick test: build model and print summary
    model = build_model()
    model.summary()
