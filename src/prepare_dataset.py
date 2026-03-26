import os
import shutil
import random

# Paths to original dataset
IMAGE_DIR = "DUTS-TR/DUTS-TR-Image"
MASK_DIR = "DUTS-TR/DUTS-TR-Mask"

# Output folders
OUT_IMG = "dataset/images"
OUT_MASK = "dataset/masks"

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_MASK, exist_ok=True)

# Get all image names
all_images = os.listdir(IMAGE_DIR)

# Select random 300 images
selected_images = random.sample(all_images, 300)

copied = 0

for img_name in selected_images:
    img_path = os.path.join(IMAGE_DIR, img_name)
    mask_name = img_name.replace(".jpg", ".png")
    mask_path = os.path.join(MASK_DIR, mask_name)

    if os.path.exists(mask_path):
        shutil.copy(img_path, os.path.join(OUT_IMG, img_name))
        shutil.copy(mask_path, os.path.join(OUT_MASK, mask_name))
        copied += 1

print(f"Copied {copied} image-mask pairs successfully!")