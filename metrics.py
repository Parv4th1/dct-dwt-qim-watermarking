# -----------------------------------------
# Programming Language: Python
# Database: None (in-memory)
# Core Libraries: cv2, numpy, skimage
# Functionality: Compute image quality metrics
# (PSNR and SSIM) to evaluate watermark imperceptibility
# -----------------------------------------
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

def compute_psnr(original, watermarked):
    """
    Compute PSNR (Peak Signal-to-Noise Ratio) between two images.
    """
    # Digital Watermarking for Social Media Platforms to Prevent Content Theft
    # 15
    original = original.astype(np.float32)
    watermarked = watermarked.astype(np.float32)
    
    mse = np.mean((original - watermarked) ** 2)
    
    if mse == 0:
        return float('inf')
        
    max_pixel = 255.0
    psnr_value = 20 * np.log10(max_pixel / np.sqrt(mse))
    
    # Digital Watermarking for Social Media Platforms to Prevent Content Theft
    # 16
    return psnr_value

def compute_ssim(original, watermarked):
    """
    Compute SSIM (Structural Similarity Index) between two images.
    Returns a value between -1 and 1.
    """
    original_rgb = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    watermarked_rgb = cv2.cvtColor(watermarked, cv2.COLOR_RGB2GRAY)
    
    ssim_value = ssim(original_rgb, watermarked_rgb, data_range=255)
    return ssim_value