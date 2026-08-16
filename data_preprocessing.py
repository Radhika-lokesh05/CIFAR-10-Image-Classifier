"""
CIFAR-10 Data Preprocessing Module
===================================
Loads CIFAR-10 dataset, normalizes pixel values, one-hot encodes labels,
and provides data augmentation for training.
"""

import numpy as np
from tensorflow.keras.datasets import cifar10  # type: ignore
from tensorflow.keras.utils import to_categorical  # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore


# CIFAR-10 class names (index = label)
CLASS_NAMES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck"
]


def load_and_preprocess_data():
    """
    Load CIFAR-10 dataset and preprocess it.
    
    Returns:
        x_train: Training images, normalized to [0, 1] (50000, 32, 32, 3)
        y_train: Training labels, one-hot encoded (50000, 10)
        x_test:  Test images, normalized to [0, 1] (10000, 32, 32, 3)
        y_test:  Test labels, one-hot encoded (10000, 10)
    """
    # Load CIFAR-10 dataset
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    # Normalize pixel values from [0, 255] to [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    # One-hot encode labels (e.g., 3 → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    y_train = to_categorical(y_train, num_classes=10)
    y_test = to_categorical(y_test, num_classes=10)
    print(f"Training data shape: {x_train.shape}")
    print(f"Test data shape:     {x_test.shape}")
    print(f"Number of classes:   {len(CLASS_NAMES)}")
    return x_train, y_train, x_test, y_test
def get_data_augmentation():
    """
    Create an ImageDataGenerator with data augmentation.
    
    Augmentations applied:
    - Random horizontal flip
    - Random rotation up to 15 degrees
    - Random width/height shift up to 10%
    - Random zoom up to 10%
    
    These augmentations help prevent overfitting and boost accuracy by ~5-8%.
    
    Returns:
        datagen: Configured ImageDataGenerator
    """
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode='nearest'
    )

    return datagen
if __name__ == "__main__":
    # Quick test: load data and print shapes
    x_train, y_train, x_test, y_test = load_and_preprocess_data()
    print(f"\nSample label (one-hot): {y_train[0]}")
    print(f"Class: {CLASS_NAMES[np.argmax(y_train[0])]}")
