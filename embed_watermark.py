# -----------------------------------------
# Programming Language: Python
# Database: None (in-memory)
# Core Libraries: cv2, numpy, pywt, scipy.fftpack
# Functionality: Embed fingerprint bits into the
# luminance channel using DWT + DCT + QIM
# -----------------------------------------
import cv2
import numpy as np
import pywt
from scipy.fftpack import dct, idct
import hashlib
from reedsolo import RSCodec, ReedSolomonError 

# --- ECC Helper Functions ---
def bits_to_bytes(bits):
    """Converts a numpy array of bits (0/1) to a byte array."""
    if len(bits) % 8 != 0:
        padding_needed = (8 - (len(bits) % 8)) % 8
        bits = np.pad(bits, (0, padding_needed), 'constant', constant_values=0)
    return np.packbits(bits.reshape(-1, 8))

def bytes_to_bits(bytes_array, length):
    """Converts a byte array to a numpy array of bits, truncating to the desired length."""
    bits = np.unpackbits(np.frombuffer(bytes_array, dtype=np.uint8))
    return bits[:length]
# --- End ECC Helper Functions ---


def compute_raw_fingerprint(username, length=32):
    """Compute the RAW data fingerprint (binary array) from username."""
    if length % 8 != 0:
        raise ValueError("Raw fingerprint length for ECC must be a multiple of 8.")
        
    digest = hashlib.sha256(username.encode()).digest()
    bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))[:length]
    return bits


def compute_and_encode_fingerprint(username, data_length=32, ecc_symbols=10):
    """Computes the raw fingerprint and encodes it with Reed-Solomon ECC using reedsolo."""
    raw_bits = compute_raw_fingerprint(username, length=data_length)
    data_bytes = bits_to_bytes(raw_bits)
    rs = RSCodec(ecc_symbols)
    encoded_bytes = rs.encode(data_bytes.tolist())
    total_symbols = (data_length // 8) + ecc_symbols
    total_bits_length = total_symbols * 8
    encoded_bits = bytes_to_bits(np.array(encoded_bytes, dtype=np.uint8), total_bits_length)
    return encoded_bits

def embed_fingerprint(ycbcr_img, fingerprint_bits, alpha=5.0):
    """
    Embed a small fingerprint (binary array) into the Y channel using DWT->DCT->QIM.
    ycbcr_img: input YCbCr image
    fingerprint_bits: np.array of 0/1 (This will now be the ECC-encoded length)
    alpha: embedding strength
    """
    # Digital Watermarking for Social Media Platforms to Prevent Content Theft
    # 14
    Y = ycbcr_img[:, :, 0].astype(np.float32)
    Cb = ycbcr_img[:, :, 1]
    Cr = ycbcr_img[:, :, 2]

    # DWT
    cA, (cH, cV, cD) = pywt.dwt2(Y, 'haar')

    # DCT
    cA_dct = dct(dct(cA.T, norm='ortho').T, norm='ortho')

    # Embed fingerprint in the first coefficients
    flat_coeffs = cA_dct.flatten()
    
    # The loop runs for the length of fingerprint_bits (now FINGERPRINT_LENGTH)
    for i, bit in enumerate(fingerprint_bits):
        if bit == 1:
            flat_coeffs[i] = flat_coeffs[i] + alpha
        else:
            flat_coeffs[i] = flat_coeffs[i] - alpha

    cA_dct_wm = flat_coeffs.reshape(cA_dct.shape)

    # Inverse DCT
    cA_idct = idct(idct(cA_dct_wm.T, norm='ortho').T, norm='ortho')

    # Inverse DWT
    watermarked_Y = pywt.idwt2((cA_idct, (cH, cV, cD)), 'haar')
    watermarked_Y = np.clip(watermarked_Y, 0, 255).astype(np.uint8)

    # --- FIX: Match size of watermarked_Y to Cb/Cr ---
    # Cb and Cr have the same dimensions as the original Y channel (Y.shape)
    # Resize/Crop the watermarked_Y channel to match Cb.shape (which is the required size)
    target_h, target_w = Cb.shape 
    watermarked_Y = watermarked_Y[:target_h, :target_w] 
    # --- END FIX ---

    # Recombine channels
    watermarked_ycbcr = cv2.merge([watermarked_Y, Cb, Cr]) # <-- Error was here
    watermarked_rgb = cv2.cvtColor(watermarked_ycbcr, cv2.COLOR_YCrCb2RGB)
    return watermarked_rgb