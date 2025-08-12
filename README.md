
## **Visual Perception System**  
```markdown
# 👁 Visual Perception System

## Overview
The Visual Perception System is a **real-time object and face detection tool** built using Python, OpenCV, TensorFlow, and Keras. It demonstrates the application of deep learning in visual recognition tasks.

## Tech Stack
- **Python**
- **OpenCV**
- **TensorFlow / Keras**
- **NumPy**
- **Matplotlib**

## Features
- Detects human faces and objects in images & videos.
- Works with both webcam streams and video files.
- Uses deep learning models for high accuracy.

## How It Works
1. **Capture Input**: Webcam or video file.
2. **Preprocessing**: Convert to grayscale, resize, normalize.
3. **Model Prediction**: TensorFlow model predicts object/face presence.
4. **Display Results**: Draw bounding boxes and labels on detected areas.

## Code Snippet
```python
import cv2
from tensorflow.keras.models import load_model

# Load pre-trained model
model = load_model('face_object_model.h5')

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64)).reshape(1, 64, 64, 1) / 255.0
    prediction = model.predict(resized)

    cv2.imshow('Visual Perception System', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
