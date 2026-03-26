import cv2
import torch
import numpy as np


def remove_background(model, input_path, output_path, bg_type="white"):
    image = cv2.imread(input_path)
    original = image.copy()

    # Preprocess
    image_resized = cv2.resize(image, (320, 320))
    image_resized = image_resized / 255.0
    image_tensor = torch.tensor(image_resized, dtype=torch.float32).permute(2,0,1).unsqueeze(0)

    model.eval()

    with torch.no_grad():
        output = model(image_tensor)[0]
        mask = torch.sigmoid(output).squeeze().numpy()

    # Resize mask
    mask = cv2.resize(mask, (original.shape[1], original.shape[0]))

    # Sharpen mask
    mask = (mask > 0.6).astype(np.float32)

    # Morphological cleanup
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Smooth edges
    mask = cv2.GaussianBlur(mask, (7,7), 0)

    mask_3ch = np.stack([mask]*3, axis=-1)

    # Background options
    if bg_type == "white":
        bg = np.ones_like(original) * 255
    elif bg_type == "black":
        bg = np.zeros_like(original)
    else:
        bg = np.ones_like(original) * 255

    # Blend
    result = (original * mask_3ch + bg * (1 - mask_3ch)).astype(np.uint8)

    cv2.imwrite(output_path, result)