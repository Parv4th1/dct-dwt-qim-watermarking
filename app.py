# -----------------------------------------
# Programming Language: Python
# Database: None (in-memory)
# Core Libraries: streamlit, cv2, numpy, PIL,
# custom modules: preprocessing, embed_watermark,
# extract_watermark, metrics
# -----------------------------------------
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import preprocessing
import embed_watermark
import extract_watermark
import metrics # Ensure metrics is imported
import robustness_testing  # NEW: robustness testing module

# --- Reed-Solomon Parameters for Error Correction ---
DATA_LENGTH = 32 # Original fingerprint length (data bits)
ECC_SYMBOLS = 10 # Number of Reed-Solomon parity symbols (bytes)
# The total embedded length must be a multiple of 8 if data_length is, because we're encoding symbols (bytes).
# Total Symbols = (DATA_LENGTH // 8) + ECC_SYMBOLS = 4 + 10 = 14
# Total Bits = Total Symbols * 8 = 14 * 8 = 112
FINGERPRINT_LENGTH = (DATA_LENGTH // 8 + ECC_SYMBOLS) * 8
# --- End ECC Parameters ---

ALPHA = 5.0
st.title("Username Watermarking Verification")

# Initialize session state for persistence
if 'psnr_val' not in st.session_state:
    st.session_state.psnr_val = None
if 'ssim_val' not in st.session_state:
    st.session_state.ssim_val = None
if 'watermarked_image_exists' not in st.session_state:
    st.session_state.watermarked_image_exists = False

# ---------------- Embed -----------------
uploaded_file = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])
if uploaded_file:
    with open("temp_image.png", "wb") as f:
        f.write(uploaded_file.getbuffer())
    rgb_img, ycbcr_img, _ = preprocessing.preprocess_image("temp_image.png")
    st.image(rgb_img, caption="Original RGB Image", use_container_width=True)

    username = st.text_input("Enter Username")
    if st.button("Embed Watermark") and username:
        # Use the new function that computes and ENCODES the fingerprint
        fingerprint_bits = embed_watermark.compute_and_encode_fingerprint(
            username,
            data_length=DATA_LENGTH,
            ecc_symbols=ECC_SYMBOLS
        )
        watermarked_rgb = embed_watermark.embed_fingerprint(
            ycbcr_img, fingerprint_bits, alpha=ALPHA
        )
        # Digital Watermarking for Social Media Platforms to Prevent Content Theft
        # 12
        st.image(watermarked_rgb, caption="Watermarked Image", use_container_width=True)
        cv2.imwrite("watermarked.png", cv2.cvtColor(watermarked_rgb, cv2.COLOR_RGB2BGR))
        
        # --- Calculate and Store Quality Metrics in session_state ---
        # NOTE: watermarked_rgb is guaranteed to be not None inside the button block
        st.session_state.psnr_val = metrics.compute_psnr(rgb_img, watermarked_rgb)
        st.session_state.ssim_val = metrics.compute_ssim(rgb_img, watermarked_rgb)
        st.session_state.watermarked_image_exists = True
        # --- End Quality Metrics Calculation ---

        with open("watermarked.png", "rb") as f:
            st.download_button("Download Watermarked Image", f,
                               file_name="watermarked.png", mime="image/png")

# ---------------- Display Persistent Metrics -----------------
# This block runs on every rerun if the metrics have been calculated once.
if st.session_state.watermarked_image_exists:
    st.markdown("### Quality Metrics (Imperceptibility)")
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="PSNR (Peak Signal-to-Noise Ratio)",
                  value=f"{st.session_state.psnr_val:.2f} dB",
                  help="Higher values indicate better imperceptibility (less visual distortion).")
    with col2:
        st.metric(label="SSIM (Structural Similarity Index)",
                  value=f"{st.session_state.ssim_val:.4f}",
                  help="Closer to 1.0 indicates better preservation of image structure.")

# ---------------- Verify -----------------
st.header("Verify Watermark (Non-Blind)")
orig_file = st.file_uploader("Upload ORIGINAL Image", type=["jpg","jpeg","png"], key="orig")
wm_file = st.file_uploader("Upload WATERMARKED Image", type=["jpg","jpeg","png"], key="wm")
verify_username = st.text_input("Username to verify", key="verify_user")

if st.button("Verify Watermark") and orig_file and wm_file and verify_username:
    orig = np.array(Image.open(orig_file).convert("RGB"))
    wm = np.array(Image.open(wm_file).convert("RGB"))
    orig_ycbcr = cv2.cvtColor(orig, cv2.COLOR_RGB2YCrCb)
    wm_ycbcr = cv2.cvtColor(wm, cv2.COLOR_RGB2YCrCb)

    # 1. Extract the full ECC-encoded bit sequence (length FINGERPRINT_LENGTH)
    extracted_bits_ecc = extract_watermark.extract_fingerprint(
        orig_ycbcr, wm_ycbcr, length=FINGERPRINT_LENGTH
    )

    # 2. Decode the extracted bits to correct errors and get the data bits (length DATA_LENGTH)
    decoded_data_bits = extract_watermark.decode_fingerprint(
        extracted_bits_ecc,
        data_length=DATA_LENGTH,
        ecc_symbols=ECC_SYMBOLS
    )

    # 3. Compute the expected *original* data bits for comparison (length DATA_LENGTH)
    expected_data_bits = embed_watermark.compute_raw_fingerprint(
        verify_username,
        length=DATA_LENGTH
    )
    
    # Use correlation instead of exact match
    similarity = np.sum(decoded_data_bits == expected_data_bits) / len(expected_data_bits)
    threshold = 0.9 # 90% bits match
    
    if similarity >= threshold:
        st.success(f" Watermarked image belongs to user '{verify_username}' ({similarity*100:.1f}% match)")
        # Digital Watermarking for Social Media Platforms to Prevent Content Theft
        # 13
    else:
        st.error(f" Watermarked image does NOT belong to user '{verify_username}' ({similarity*100:.1f}% match)")

# ---------------- Robustness Testing (Auto-verify) -----------------
st.header("Robustness Testing (Auto-verify)")

rt_orig_file = st.file_uploader("Upload ORIGINAL Image for Robustness Test", type=["jpg","jpeg","png"], key="rt_orig")
rt_wm_file = st.file_uploader("Upload WATERMARKED Image for Robustness Test", type=["jpg","jpeg","png"], key="rt_wm")
rt_verify_username = st.text_input("Username to verify (robustness)", key="rt_verify_user")

attack_type = st.selectbox("Select Attack Type", ["Compression","Resizing","Cropping"])

# Fixed attack parameters (no sliders)
comp_quality = 30
scale = 0.5
crop_frac = 0.2

if st.button("Run Attack & Auto-Verify") and rt_orig_file and rt_wm_file and rt_verify_username:
    orig_rgb = np.array(Image.open(rt_orig_file).convert("RGB"))
    wm_rgb = np.array(Image.open(rt_wm_file).convert("RGB"))

    # Apply selected attack
    if attack_type == "Compression":
        attacked_rgb = robustness_testing.simulate_compression(wm_rgb, quality=comp_quality)
    elif attack_type == "Resizing":
        attacked_rgb = robustness_testing.simulate_resizing(wm_rgb, scale=scale)
    else:
        attacked_rgb = robustness_testing.simulate_cropping(wm_rgb, crop_fraction=crop_frac)

    st.image(attacked_rgb, caption=f"Attacked Image ({attack_type})", use_container_width=True)
    cv2.imwrite("attacked.png", cv2.cvtColor(attacked_rgb, cv2.COLOR_RGB2BGR))

    # Auto-verify using the attacked image (non-blind)
    orig_ycbcr_rt = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2YCrCb)
    attacked_ycbcr_rt = cv2.cvtColor(attacked_rgb, cv2.COLOR_RGB2YCrCb)

    extracted_bits_ecc_rt = extract_watermark.extract_fingerprint(
        orig_ycbcr_rt, attacked_ycbcr_rt, length=FINGERPRINT_LENGTH
    )

    decoded_data_bits_rt = extract_watermark.decode_fingerprint(
        extracted_bits_ecc_rt,
        data_length=DATA_LENGTH,
        ecc_symbols=ECC_SYMBOLS
    )

    expected_bits_rt = embed_watermark.compute_raw_fingerprint(
        rt_verify_username,
        length=DATA_LENGTH
    )

    similarity_rt = np.sum(decoded_data_bits_rt == expected_bits_rt) / len(expected_bits_rt)
    threshold = 0.9

    if similarity_rt >= threshold:
        st.success(f"Attack Test PASSED: watermark belongs to '{rt_verify_username}' ({similarity_rt*100:.1f}% match)")
    else:
        st.error(f"Attack Test FAILED: watermark NOT matched for '{rt_verify_username}' ({similarity_rt*100:.1f}% match)")

    # Offer download of attacked image
    with open("attacked.png","rb") as f:
        st.download_button("Download Attacked Image", f, file_name="attacked.png", mime="image/png")
