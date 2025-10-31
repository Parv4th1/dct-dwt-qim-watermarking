# -----------------------------------------
# Programming Language: Python
# Database: None (in-memory)
# Core Libraries: cv2, numpy, pywt, scipy.fftpack,
# hashlib, reedsolo (New dependency for ECC)
# Functionality: Compute username fingerprint,
# encode/decode with ECC, and extract fingerprint bits
# -----------------------------------------
import cv2
import numpy as np
import pywt
from scipy.fftpack import dct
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

def decode_fingerprint(extracted_bits_ecc, data_length=32, ecc_symbols=10):
    """
    Decodes the extracted, potentially corrupted, ECC-encoded fingerprint using reedsolo.
    Returns the corrected *data* bits.
    """
    data_symbols = data_length // 8
    total_symbols = data_symbols + ecc_symbols
    total_encoded_bits_length = total_symbols * 8

    codeword_bits = extracted_bits_ecc[:total_encoded_bits_length]
    codeword_bytes = bits_to_bytes(codeword_bits)
    rs = RSCodec(ecc_symbols)

    try:
        decoded_data_sequence = rs.decode(codeword_bytes.tolist())

        # reedsolo.decode() may return (decoded, ecc) → handle tuple outputs
        if isinstance(decoded_data_sequence, tuple):
            decoded_data_sequence = decoded_data_sequence[0]

        # Normalize into bytes for np.frombuffer
        if isinstance(decoded_data_sequence, (list, tuple)):
            byte_sequence = bytes(decoded_data_sequence)
        elif isinstance(decoded_data_sequence, bytearray):
            byte_sequence = bytes(decoded_data_sequence)
        elif isinstance(decoded_data_sequence, memoryview):
            byte_sequence = decoded_data_sequence.tobytes()
        elif isinstance(decoded_data_sequence, bytes):
            byte_sequence = decoded_data_sequence
        else:
            raise TypeError(f"Unexpected type from RS decode: {type(decoded_data_sequence)}")

        decoded_data_bytes = np.frombuffer(byte_sequence, dtype=np.uint8)

    except ReedSolomonError:
        return np.zeros(data_length, dtype=np.uint8)

    decoded_data_bits = bytes_to_bits(decoded_data_bytes, data_length)
    return decoded_data_bits


def extract_fingerprint(orig_ycbcr, wm_ycbcr, length):
    """
    Extract the fingerprint bits from watermarked image (non-blind).
    The 'length' now refers to the total ECC-encoded length.
    """
    Y_orig = orig_ycbcr[:, :, 0].astype(np.float32)
    Y_wm = wm_ycbcr[:, :, 0].astype(np.float32)

    cA_orig, _ = pywt.dwt2(Y_orig, 'haar')
    cA_wm, _ = pywt.dwt2(Y_wm, 'haar')

    cA_dct_orig = dct(dct(cA_orig.T, norm='ortho').T, norm='ortho')
    cA_dct_wm = dct(dct(cA_wm.T, norm='ortho').T, norm='ortho')

    flat_orig = cA_dct_orig.flatten()
    flat_wm = cA_dct_wm.flatten()

    bits = []
    for i in range(length):
        diff = flat_wm[i] - flat_orig[i]
        bits.append(1 if diff > 0 else 0)

    return np.array(bits)
