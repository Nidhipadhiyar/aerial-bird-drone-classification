
import tensorflow as tf
import numpy as np
from pathlib import Path

# Load the trained model
MODEL_PATH = "models/best_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Dataset test folders
TEST_PATH = Path("classification_dataset/test")

def predict_image(image_path):
    # Load and resize image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    # Convert image to array
    image_array = tf.keras.utils.img_to_array(image)

    # Normalize pixels to 0-1
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    probability = float(model.predict(image_array, verbose=0)[0][0])

    # Class index 1 = Drone, class index 0 = Bird
    if probability >= 0.5:
        prediction = "Drone"
        confidence = probability * 100
    else:
        prediction = "Bird"
        confidence = (1 - probability) * 100

    print(f"\nImage: {image_path.name}")
    print(f"Predicted class: {prediction}")
    print(f"Confidence: {confidence:.2f}%")

# Find one image from each class
bird_images = list((TEST_PATH / "bird").glob("*"))
drone_images = list((TEST_PATH / "drone").glob("*"))

if not bird_images or not drone_images:
    raise FileNotFoundError("Bird or drone test images not found.")

print("Testing MobileNetV2 model...")

predict_image(bird_images[0])
predict_image(drone_images[0])

print("\nPrediction testing completed!")
