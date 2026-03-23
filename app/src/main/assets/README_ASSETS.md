# Required Assets for Emotion Detection App

This directory must contain two essential files for the app to work.

---

## 1. haarcascade_frontalface_default.xml ✅ (INCLUDED)

**Purpose:** OpenCV Haar Cascade for face detection

**Status:** Already included in this directory.

If missing, download from:
```bash
curl -O https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml
```

---

## 2. emotion_model.tflite ⚠️ (REQUIRED - NOT INCLUDED)

**Purpose:** TensorFlow Lite model for emotion classification

**YOU MUST DOWNLOAD THIS FILE** - The app will not work without it!

### Model Specifications (MUST MATCH EXACTLY):
- **Input shape:** `[1, 48, 48, 1]` (batch, height, width, grayscale channels)
- **Output shape:** `[1, 7]` (7 emotion probabilities)
- **Input type:** Float32, normalized to 0.0-1.0
- **Output type:** Float32 probabilities
- **Class order:** `[Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral]`

### Download Options:

#### Option A: Kaggle FER2013 Pre-trained Model (Recommended)
1. Search Kaggle for "FER2013 TFLite" or "emotion detection TFLite"
2. Look for models with 48x48 input and 7 classes
3. Download and rename to `emotion_model.tflite`

#### Option B: Convert from Keras Model
If you have a Keras `.h5` model trained on FER2013:
```python
import tensorflow as tf

# Load your trained Keras model
model = tf.keras.models.load_model('emotion_model.h5')

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save
with open('emotion_model.tflite', 'wb') as f:
    f.write(tflite_model)
```

#### Option C: Train Your Own (Advanced)
1. Download FER2013 dataset from Kaggle
2. Train a CNN (48x48 grayscale input, 7 class output)
3. Convert to TFLite format
4. Ensure class order matches: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

---

## File Placement

After downloading, your assets directory should look like:

```
app/src/main/assets/
├── haarcascade_frontalface_default.xml  ✅
├── emotion_model.tflite                 ← YOU NEED TO ADD THIS
└── README_ASSETS.md
```

---

## Verification

Run this command to verify both files are present:
```bash
ls -lh app/src/main/assets/
```

You should see:
- `haarcascade_frontalface_default.xml` (~900 KB)
- `emotion_model.tflite` (varies, typically 500KB - 5MB)

---

## Troubleshooting

### "Model Load Error" Toast
- Ensure `emotion_model.tflite` exists in this folder
- Verify the file is not corrupted (try re-downloading)
- Check model input/output shapes match specifications above

### "Face Detection Error" Toast
- Ensure `haarcascade_frontalface_default.xml` exists
- Verify file is not empty or corrupted

### App Crashes on Start
- Clean and rebuild the project in Android Studio
- Check Logcat for detailed error messages
