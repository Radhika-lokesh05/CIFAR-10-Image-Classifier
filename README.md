# 🧠 CIFAR-10 Image Classifier

A complete end-to-end deep learning image classification application that trains a Convolutional Neural Network (CNN) on the **CIFAR-10 dataset** and serves predictions through a premium **Streamlit web interface**.

Upload any image and the model classifies it into one of **10 categories** — or marks it as **"Not Matching"** if the confidence falls below 60%.

---

## 📸 Supported Classes

| Emoji | Class       | Emoji | Class       |
|-------|-------------|-------|-------------|
| ✈️    | Airplane    | 🐶    | Dog         |
| 🚗    | Automobile  | 🐸    | Frog        |
| 🐦    | Bird        | 🐴    | Horse       |
| 🐱    | Cat         | 🚢    | Ship        |
| 🦌    | Deer        | 🚛    | Truck       |

---

## 🏗️ Model Architecture

A **6-layer Deep CNN** with BatchNormalization and Dropout, designed to achieve **~90% accuracy** on CIFAR-10:

```
Input (32×32×3)
  └─ Block 1: Conv2D(32) × 2 → BatchNorm → MaxPool → Dropout(0.25)
  └─ Block 2: Conv2D(64) × 2 → BatchNorm → MaxPool → Dropout(0.25)
  └─ Block 3: Conv2D(128) × 2 → BatchNorm → MaxPool → Dropout(0.25)
  └─ Dense:   Flatten → Dense(256) → BatchNorm → Dropout(0.5) → Dense(10, softmax)
```

---

## 🛠️ Tech Stack

- **TensorFlow / Keras** — Model building & training
- **Streamlit** — Interactive web UI
- **Matplotlib** — Training visualizations & dataset plots
- **Pillow (PIL)** — Image preprocessing
- **NumPy** — Data manipulation

---

## 📁 Project Structure

```
train_image/
├── app.py                  # Streamlit web app (drag & drop classifier)
├── model.py                # CNN model architecture definition
├── train.py                # Training pipeline with callbacks & plotting
├── predict.py              # Inference module with confidence thresholding
├── data_preprocessing.py   # Data loading, normalization & augmentation
├── show_dataset.py         # Dataset visualization & exploration tool
├── requirements.txt        # Python dependencies
├── cifar10_model.h5        # Pre-trained model weights (~9.9 MB)
├── training_history.png    # Accuracy & loss training curves
├── dataset_samples.png     # Sample image grid from each class
└── README.md               # This file
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### 1. Clone the Repository

```bash
git clone <repository-url>
cd train_image
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Model

> **Note:** A pre-trained model (`cifar10_model.h5`) is already included. Skip this step if you want to use it directly.

```bash
python train.py
```

This will:
- Download the CIFAR-10 dataset (first run only)
- Train the CNN for up to 50 epochs with early stopping
- Save the best model to `cifar10_model.h5`
- Generate training curves in `training_history.png`

### 4. Run the Web App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser, upload an image, and click **🔍 Classify Image**.

---

## 📖 Usage

### Web App (Recommended)

```bash
streamlit run app.py
```

- Drag & drop or browse to upload an image
- Click **Classify Image** to see the prediction
- View probability bars for all 10 classes

### Command Line Prediction

```bash
python predict.py <image_path>
```

**Example:**

```bash
python predict.py test_image.jpg
```

**Output:**

```
Predicting: test_image.jpg
----------------------------------------
  Predicted Class: Cat
  Confidence:      87.34%

  All Probabilities:
    Cat         :  87.34% ███████████████████████████████████████████
    Dog         :   5.21% ██
    Deer        :   3.12% █
    ...
```

### Explore the Dataset

```bash
python show_dataset.py
```

Displays sample images, class distribution charts, and per-channel (RGB) image details.

---

## ⚙️ Training Configuration

| Parameter       | Value                  |
|-----------------|------------------------|
| Epochs          | 50 (with early stop)   |
| Batch Size      | 64                     |
| Learning Rate   | 0.001 (Adam optimizer) |
| LR Scheduler    | ReduceLROnPlateau      |
| Early Stopping  | Patience = 10 epochs   |
| Data Augmentation | Rotation, flip, shift, zoom |

---

## 📊 Data Augmentation

Applied during training to prevent overfitting and boost accuracy by **~5-8%**:

| Augmentation        | Range       |
|---------------------|-------------|
| Horizontal Flip     | Random      |
| Rotation            | ±15°        |
| Width/Height Shift  | ±10%        |
| Zoom                | ±10%        |

---

## 🔑 Key Features

- **Drag & Drop Web Interface** — Beautiful dark-mode UI with glassmorphism design
- **Confidence Thresholding** — Returns "Not Matching" when confidence < 60%
- **Data Augmentation** — Rotation, flip, shift, and zoom for robust training
- **Smart Callbacks** — Learning rate reduction, early stopping, and model checkpointing
- **Dataset Explorer** — Visualize sample images, class distributions, and RGB channels
- **CLI Support** — Predict directly from the command line

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
