# -----------------------------------------
# Programming Language: Python
# Libraries: cv2, numpy, PIL
# Functionality: Simulate social media / attack effects:
# Compression, Resizing, Cropping
# -----------------------------------------
import cv2
import numpy as np
from PIL import Image
import io

def simulate_compression(rgb_img, quality=30):
    """
    Apply JPEG compression at the given quality (1-100).
    Input: rgb_img as numpy array (H,W,3) RGB
    Returns: attacked image as numpy RGB array
    """
    pil = Image.fromarray(rgb_img.astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=int(quality))
    buf.seek(0)
    attacked = np.array(Image.open(buf).convert("RGB"))
    return attacked

def simulate_resizing(rgb_img, scale=0.5, interpolation=cv2.INTER_AREA):
    """
    Resize the image by scale (0 < scale <= 1 or >1 for upscaling).
    Returns: resized back to original size to simulate social-media re-sampling.
    This simulates downscaling and upscaling which commonly occurs.
    """
    h,w = rgb_img.shape[:2]
    new_h = max(1, int(h*scale))
    new_w = max(1, int(w*scale))
    resized = cv2.resize(rgb_img, (new_w,new_h), interpolation=interpolation)
    restored = cv2.resize(resized, (w,h), interpolation=interpolation)
    return restored

def simulate_cropping(rgb_img, crop_fraction=0.2):
    """
    Crop the central region by crop_fraction (0..1).
    crop_fraction is fraction of image to remove from each border.
    Example: crop_fraction=0.2 will remove 20% from left/right/top/bottom.
    The cropped image is resized back to original size to simulate platform behavior.
    """
    h,w = rgb_img.shape[:2]
    crop_h = int(h * crop_fraction)
    crop_w = int(w * crop_fraction)
    top = crop_h
    bottom = h - crop_h
    left = crop_w
    right = w - crop_w
    if top >= bottom or left >= right:
        return rgb_img.copy()
    cropped = rgb_img[top:bottom, left:right]
    restored = cv2.resize(cropped, (w,h), interpolation=cv2.INTER_LINEAR)
    return restored
