"""
CIFAR-10 Dataset Visualization
================================
Displays sample images from the CIFAR-10 dataset — useful for
demonstrating what the dataset looks like.

Run with:  python show_dataset.py
"""

import matplotlib
matplotlib.use('TkAgg')  # Use interactive backend to display window
import matplotlib.pyplot as plt
import numpy as np
from data_preprocessing import load_and_preprocess_data, CLASS_NAMES


def show_sample_images(x_train, y_train, samples_per_class=5):
    """
    Display a grid of sample images — one row per class.
    
    Args:
        x_train: Training images (normalized 0-1)
        y_train: Training labels (one-hot encoded)
        samples_per_class: Number of sample images per class
    """
    num_classes = len(CLASS_NAMES)
    fig, axes = plt.subplots(num_classes, samples_per_class,
                             figsize=(samples_per_class * 2, num_classes * 2))

    fig.suptitle("CIFAR-10 Dataset — Sample Images", fontsize=16, fontweight='bold', y=1.01)

    # Get integer labels from one-hot
    y_labels = np.argmax(y_train, axis=1)

    for class_idx in range(num_classes):
        # Find all images of this class
        class_images = x_train[y_labels == class_idx]

        # Pick random samples
        random_indices = np.random.choice(len(class_images), samples_per_class, replace=False)

        for col, img_idx in enumerate(random_indices):
            ax = axes[class_idx, col]
            ax.imshow(class_images[img_idx])
            ax.axis('off')

            # Add class name label on the first column
            if col == 0:
                ax.set_title(f"{CLASS_NAMES[class_idx]}", fontsize=10, fontweight='bold',
                           pad=4, loc='left')

    plt.tight_layout()
    plt.savefig("dataset_samples.png", dpi=150, bbox_inches='tight')
    print("✅ Saved: dataset_samples.png")
    plt.show()


def show_class_distribution(y_train, y_test):
    """
    Display a bar chart showing how many images are in each class.
    
    Args:
        y_train: Training labels (one-hot encoded)
        y_test: Test labels (one-hot encoded)
    """
    y_train_labels = np.argmax(y_train, axis=1)
    y_test_labels = np.argmax(y_test, axis=1)

    train_counts = [np.sum(y_train_labels == i) for i in range(10)]
    test_counts = [np.sum(y_test_labels == i) for i in range(10)]

    x = np.arange(len(CLASS_NAMES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))

    bars1 = ax.bar(x - width/2, train_counts, width, label='Train (50,000)',
                   color='#6366f1', alpha=0.85)
    bars2 = ax.bar(x + width/2, test_counts, width, label='Test (10,000)',
                   color='#f472b6', alpha=0.85)

    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Number of Images', fontsize=12)
    ax.set_title('CIFAR-10 Dataset — Class Distribution', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in bars1:
        ax.annotate(f'{int(bar.get_height())}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=150, bbox_inches='tight')
    print("✅ Saved: class_distribution.png")
    plt.show()


def show_single_image_detail(x_train, y_train, index=0):
    """
    Display a single image with its details (shape, label, pixel values).
    
    Args:
        x_train: Training images
        y_train: Training labels (one-hot encoded)
        index: Index of the image to show
    """
    img = x_train[index]
    label = np.argmax(y_train[index])

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))

    # Original image
    axes[0].imshow(img)
    axes[0].set_title(f"Original\n{CLASS_NAMES[label]}", fontweight='bold')
    axes[0].axis('off')

    # Red channel
    axes[1].imshow(img[:, :, 0], cmap='Reds')
    axes[1].set_title("Red Channel", fontweight='bold')
    axes[1].axis('off')

    # Green channel
    axes[2].imshow(img[:, :, 1], cmap='Greens')
    axes[2].set_title("Green Channel", fontweight='bold')
    axes[2].axis('off')

    # Blue channel
    axes[3].imshow(img[:, :, 2], cmap='Blues')
    axes[3].set_title("Blue Channel", fontweight='bold')
    axes[3].axis('off')

    fig.suptitle(f"Image Details — Shape: {img.shape} | Label: {label} ({CLASS_NAMES[label]}) | "
                 f"Pixel Range: [{img.min():.2f}, {img.max():.2f}]",
                 fontsize=11, y=1.02)

    plt.tight_layout()
    plt.savefig("image_detail.png", dpi=150, bbox_inches='tight')
    print("✅ Saved: image_detail.png")
    plt.show()


def print_dataset_info(x_train, y_train, x_test, y_test):
    """Print complete dataset information."""
    print("\n" + "=" * 55)
    print("  CIFAR-10 DATASET INFORMATION")
    print("=" * 55)
    print(f"  Dataset:          CIFAR-10 (Canadian Institute for")
    print(f"                    Advanced Research)")
    print(f"  Number of Classes: {len(CLASS_NAMES)}")
    print(f"  Classes:           {', '.join(CLASS_NAMES)}")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  Training Images:   {x_train.shape[0]:,}")
    print(f"  Test Images:       {x_test.shape[0]:,}")
    print(f"  Total Images:      {x_train.shape[0] + x_test.shape[0]:,}")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  Image Size:        {x_train.shape[1]}×{x_train.shape[2]} pixels")
    print(f"  Channels:          {x_train.shape[3]} (RGB Color)")
    print(f"  Image Shape:       {x_train.shape[1:]}")
    print(f"  Pixel Range:       [{x_train.min():.1f}, {x_train.max():.1f}]")
    print(f"  Data Type:         {x_train.dtype}")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  Train Data Size:   {x_train.shape}")
    print(f"  Train Labels Size: {y_train.shape}")
    print(f"  Test Data Size:    {x_test.shape}")
    print(f"  Test Labels Size:  {y_test.shape}")
    print("=" * 55)


if __name__ == "__main__":
    # Load dataset
    print("Loading CIFAR-10 dataset...")
    x_train, y_train, x_test, y_test = load_and_preprocess_data()

    # 1. Print dataset info
    print_dataset_info(x_train, y_train, x_test, y_test)

    # 2. Show sample images (5 per class = 50 images in a grid)
    print("\n📸 Showing sample images from each class...")
    show_sample_images(x_train, y_train, samples_per_class=5)

    # 3. Show class distribution bar chart
    print("\n📊 Showing class distribution...")
    show_class_distribution(y_train, y_test)

    # 4. Show single image detail (RGB channels)
    print("\n🔍 Showing single image detail...")
    show_single_image_detail(x_train, y_train, index=0)

    print("\n✅ All visualizations complete!")
