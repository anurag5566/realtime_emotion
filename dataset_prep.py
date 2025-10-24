import os, csv, numpy as np
from PIL import Image

CSV_PATH = "data/fer2013.csv"
OUT_DIR = "data/FER2013_SPLIT"

# Label map from FER2013
label_map = {
    "0": "angry",
    "1": "disgust",
    "2": "fear",
    "3": "happy",
    "4": "sad",
    "5": "surprise",
    "6": "neutral"
}

os.makedirs(OUT_DIR, exist_ok=True)

with open(CSV_PATH) as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader):
        emotion = label_map[row["emotion"]]
        pixels = np.array(row["pixels"].split(), dtype=np.uint8).reshape(48, 48)
        usage = row["Usage"]
        folder = os.path.join(OUT_DIR, usage, emotion)
        os.makedirs(folder, exist_ok=True)
        Image.fromarray(pixels).save(os.path.join(folder, f"{i}.png"))

print("✅ Dataset prepared successfully!")
