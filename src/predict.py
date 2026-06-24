import cv2
import numpy as np
import joblib
import os

def predict_image(image_path):
    try:
        model = joblib.load('models/digit_model.pkl')
        
        # Automatically generate a dummy image if it's missing
        if not os.path.exists(image_path):
            print(f"Image {image_path} not found. Generating a sample image...")
            os.makedirs(os.path.dirname(image_path), exist_ok=True)
            dummy_img = np.zeros((28, 28), dtype=np.uint8)
            # Draw a white vertical line to simulate a handwritten '1'
            cv2.line(dummy_img, (14, 4), (14, 24), 255, 2)
            cv2.imwrite(image_path, dummy_img)
            
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Image {image_path} could not be read.")
            return
            
        img = cv2.resize(img, (28, 28))
        img = img.astype('float32') / 255.0
        
        # Flatten image for MLP input (1, 784)
        img = img.reshape(1, -1)
        
        pred = model.predict(img)
        digit = pred[0]
        print(f"Predicted Digit: {digit}")
    except Exception as e:
        print("Prediction error:", e)

if __name__ == "__main__":
    predict_image("data/sample_digit.png")
