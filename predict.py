"""
CIFAR-10 Prediction Module
============================
Loads the trained model and predicts the class of a given image.
Includes "Not Matching" detection using confidence threshold.
"""
import numpy as np
from tensorflow.keras.models import load_model  # type: ignore
from PIL import Image
import io

from data_preprocessing import CLASS_NAMES
# Confidence threshold: if max probability is below this, return "Not Matching"
CONFIDENCE_THRESHOLD = 0.60
# Path to the trained model
MODEL_PATH = "cifar10_model.h5"
# Global variable to hold the loaded model (loaded once)
_model = None
def get_model():
    """Load the trained model (singleton pattern — loads only once)."""
    global _model
    if _model is None:
        print(f"Loading model from {MODEL_PATH}...")
        _model = load_model(MODEL_PATH)
        print("Model loaded successfully!")
    return _model
def preprocess_image(image_file):
    """
    Preprocess an uploaded image for prediction.
    
    Args:
        image_file: File-like object or file path of the image
    
    Returns:
        Preprocessed image as numpy array with shape (1, 32, 32, 3)
    """
    # Open image
    if isinstance(image_file, str):
        img = Image.open(image_file)
    else:
        img = Image.open(io.BytesIO(image_file.read()))

    # Convert to RGB (in case of grayscale or RGBA)
    img = img.convert('RGB')

    # Resize to 32x32 pixels (CIFAR-10 input size)
    img = img.resize((32, 32), Image.LANCZOS)

    # Convert to numpy array and normalize to [0, 1]
    img_array = np.array(img).astype('float32') / 255.0
    # Add batch dimension: (32, 32, 3) → (1, 32, 32, 3)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array
def predict_image(image_file):
    """
    Predict the class of an image.
    
    Args:
        image_file: File-like object or file path of the image
    
    Returns:
        dict with keys:
            - 'class': Predicted class name or "Not Matching"
            - 'confidence': Confidence percentage (0-100)
            - 'is_match': True if image matches a class, False otherwise
            - 'all_predictions': Dict of all class probabilities
    """
    model = get_model()

    # Preprocess the image
    img_array = preprocess_image(image_file)

    # Get predictions (probabilities for each class)
    predictions = model.predict(img_array, verbose=0)[0]

    # Get the class with highest probability
    max_index = np.argmax(predictions)
    max_confidence = float(predictions[max_index])

    # Build all predictions dict
    all_predictions = {
        CLASS_NAMES[i]: round(float(predictions[i]) * 100, 2)
        for i in range(len(CLASS_NAMES))
    }

    # Check if confidence is above threshold
    if max_confidence >= CONFIDENCE_THRESHOLD:
        return {
            'class': CLASS_NAMES[max_index],
            'confidence': round(max_confidence * 100, 2),
            'is_match': True,
            'all_predictions': all_predictions
        }
    else:
        return {
            'class': 'Not Matching',
            'confidence': round(max_confidence * 100, 2),
            'is_match': False,
            'all_predictions': all_predictions
        }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("Example: python predict.py test_image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    print(f"\nPredicting: {image_path}")
    print("-" * 40)

    result = predict_image(image_path)

    if result['is_match']:
        print(f"  Predicted Class: {result['class']}")
        print(f"  Confidence:      {result['confidence']}%")
    else:
        print(f"  Result: NOT MATCHING")
        print(f"  Highest Confidence: {result['confidence']}%")

    print(f"\n  All Probabilities:")
    for class_name, prob in sorted(result['all_predictions'].items(),
                                     key=lambda x: x[1], reverse=True):
        bar = "█" * int(prob / 2)
        print(f"    {class_name:12s}: {prob:6.2f}% {bar}")
