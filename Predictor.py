import numpy as np
import cv2
import glob
from keras.models import Sequential, load_model
from keras.utils import np_utils

# -----------------------------
# Global settings
# -----------------------------
size = 100
model = load_model('sample.h5')

# -----------------------------
# Load Testing data: Non-Pothole
# -----------------------------
nonPotholeTestImages = glob.glob("My Dataset/test/Plain/*.jpg")
test_nonpothole = [cv2.imread(img, 0) for img in nonPotholeTestImages]

for i in range(len(test_nonpothole)):
    test_nonpothole[i] = cv2.resize(test_nonpothole[i], (size, size))

temp_nonpothole = np.asarray(test_nonpothole)

# -----------------------------
# Load Testing data: Potholes
# -----------------------------
potholeTestImages = glob.glob("My Dataset/test/Pothole/*.jpg")
test_pothole = [cv2.imread(img, 0) for img in potholeTestImages]

for i in range(len(test_pothole)):
    test_pothole[i] = cv2.resize(test_pothole[i], (size, size))

temp_pothole = np.asarray(test_pothole)

# -----------------------------
# Combine X_test and reshape
# -----------------------------
X_test = np.concatenate((temp_pothole, temp_nonpothole), axis=0)
X_test = X_test.reshape(X_test.shape[0], size, size, 1)

# -----------------------------
# Create y_test labels
# -----------------------------
y_test_pothole = np.ones(temp_pothole.shape[0], dtype=int)
y_test_nonpothole = np.zeros(temp_nonpothole.shape[0], dtype=int)

y_test = np.concatenate((y_test_pothole, y_test_nonpothole), axis=0)
y_test = np_utils.to_categorical(y_test)

# -----------------------------
# Make predictions
# -----------------------------
predictions = model.predict(X_test)           # probability outputs
tests = np.argmax(predictions, axis=-1)       # convert to class indices

# -----------------------------
# Print results
# -----------------------------
for i, pred_class in enumerate(tests):
    print(f">>> Image {i}: Predicted Class = {pred_class}, Probabilities = {predictions[i]}")
