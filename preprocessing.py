# -----------------------------------------
# Programming Language: Python
# Libraries: OpenCV, NumPy
# -----------------------------------------
import cv2
import numpy as np

def preprocess_image(image_path):
    bgr_img = cv2.imread(image_path)
    if bgr_img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    
    # Convert to YCbCr
    ycbcr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2YCrCb)
    cv2.imwrite("output_ycbcr.jpg", cv2.cvtColor(ycbcr_img, cv2.COLOR_YCrCb2BGR))
    
    # Convert to YIQ
    transform_matrix = np.array([
        [0.299, 0.587, 0.114],
        [0.596, -0.274, -0.322],
        [0.211, -0.523, 0.312]
    ])
    yiq_img = np.dot(rgb_img.astype(np.float32) / 255.0, transform_matrix.T)
    yiq_img_scaled = np.clip((yiq_img - yiq_img.min()) / (yiq_img.max() - yiq_img.min()) * 255, 0,
                             255).astype(np.uint8)
    cv2.imwrite("output_yiq.jpg", yiq_img_scaled)
    
    return rgb_img, ycbcr_img, yiq_img_scaled