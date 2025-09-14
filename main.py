import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time, cv2, glob

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Dense, Dropout, Activation, Flatten, Lambda, ELU,
    GlobalAveragePooling2D, Conv2D, Cropping2D, MaxPooling2D
)
from tensorflow.keras.callbacks import EarlyStopping, Callback
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import regularizers
from tensorflow.keras.utils import to_categorical

from sklearn.utils import shuffle

# =========================
# Global vars
# =========================
global inputShape, size
size = 100

# =========================
# Model definition
# =========================
def kerasModel4():
    model = Sequential()
    model.add(Conv2D(16, (8, 8), strides=(4, 4), padding='valid', input_shape=(size, size, 1)))
    model.add(Activation('relu'))
    model.add(Conv2D(32, (5, 5), padding="same"))
    model.add(Activation('relu'))
    model.add(GlobalAveragePooling2D())
    model.add(Dense(512))
    model.add(Dropout(0.1))
    model.add(Activation('relu'))
    model.add(Dense(2))
    model.add(Activation('softmax'))
    return model

# =========================
# Load training data
# =========================
potholeTrainImages = glob.glob("My Dataset/train/Pothole/*.jpg")
potholeTrainImages.extend(glob.glob("My Dataset/train/Pothole/*.jpeg"))
potholeTrainImages.extend(glob.glob("My Dataset/train/Pothole/*.png"))

train1 = [cv2.resize(cv2.imread(img, 0), (size, size)) for img in potholeTrainImages]
temp1 = np.asarray(train1)

nonPotholeTrainImages = glob.glob("My Dataset/train/Plain/*.jpg")
train2 = [cv2.resize(cv2.imread(img, 0), (size, size)) for img in nonPotholeTrainImages]
temp2 = np.asarray(train2)

# =========================
# Load testing data
# =========================
nonPotholeTestImages = glob.glob("My Dataset/test/Plain/*.jpg")
test2 = [cv2.resize(cv2.imread(img, 0), (size, size)) for img in nonPotholeTestImages]
temp4 = np.asarray(test2)

potholeTestImages = glob.glob("My Dataset/test/Pothole/*.jpg")
test1 = [cv2.resize(cv2.imread(img, 0), (size, size)) for img in potholeTestImages]
temp3 = np.asarray(test1)

# =========================
# Combine dataset
# =========================
X_train = np.asarray(list(temp1) + list(temp2))
X_test = np.asarray(list(temp3) + list(temp4))

y_train1 = np.ones([temp1.shape[0]], dtype=int)
y_train2 = np.zeros([temp2.shape[0]], dtype=int)
y_test1 = np.ones([temp3.shape[0]], dtype=int)
y_test2 = np.zeros([temp4.shape[0]], dtype=int)

y_train = np.asarray(list(y_train1) + list(y_train2))
y_test = np.asarray(list(y_test1) + list(y_test2))

X_train, y_train = shuffle(X_train, y_train)
X_test, y_test = shuffle(X_test, y_test)

# Reshape for CNN input
X_train = X_train.reshape(X_train.shape[0], size, size, 1)
X_test = X_test.reshape(X_test.shape[0], size, size, 1)

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

print("train shape X:", X_train.shape)
print("train shape y:", y_train.shape)

# =========================
# Build + train model
# =========================
inputShape = (size, size, 1)
model = kerasModel4()

model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

history = model.fit(X_train, y_train, epochs=50, validation_split=0.1)  # ⚡ reduced epochs from 500 → 50

metrics = model.evaluate(X_test, y_test)
for name, value in zip(model.metrics_names, metrics):
    print(f"{name}: {value}")

# =========================
# Save model
# =========================
print("Saving model weights and configuration file")
model.save('sample.h5')

model_json = model.to_json()
with open("truesample.json", "w") as json_file:
    json_file.write(model_json)

model.save_weights("truesample.h5")
print("Saved model to disk")
