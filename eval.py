# eval.py
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

model = load_model("final_emotion_model.h5")
test_dir = "data/test"

gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    test_dir, target_size=(48,48), color_mode='grayscale',
    batch_size=64, class_mode='categorical', shuffle=False
)

y_true = gen.classes
y_prob = model.predict(gen, verbose=1)
y_pred = y_prob.argmax(axis=1)
labels = list(gen.class_indices.keys())

print(classification_report(y_true, y_pred, target_names=labels))
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels)
plt.xlabel('Predicted'); plt.ylabel('True'); plt.show()
