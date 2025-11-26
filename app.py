import streamlit as st
import numpy as np
from PIL import Image
from io import BytesIO
import matplotlib.pyplot as plt

from encryption.utils import (
    assemble_canvases,
    image_entropy,
    pixel_correlation,
)
from encryption.core import encrypt_image, decrypt_image

st.set_page_config(page_title="Image Encryption (Chaos + DNA/RNA)", page_icon="🔐", layout="wide")


def get_image_bytes(array: np.ndarray, fmt: str) -> bytes:
    """
    Convert a (h,w,3) uint8 array to bytes in the given format.
    fmt: 'PNG', 'JPEG', 'BMP', 'TIFF'
    """
    img = Image.fromarray(array.astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def main():
    st.title("Multiple Image Encryption — Chaos + DNA/RNA")
    st.caption("Modularized, optimized, with UI controls, progress, and downloads.")

    # Sidebar controls
    with st.sidebar:
        st.header("Settings")
        user_key = st.text_input(
            "Encryption Key (optional)",
            help="Used to derive chaotic external keys from a passphrase.",
            type="password",
        )
        chaos_scale = st.slider("Chaos Scale", min_value=0.5, max_value=5.0, value=1.0, step=0.1)
        rounds = st.slider("Encryption Rounds", min_value=1, max_value=3, value=1, step=1)
        download_format = st.selectbox("Download Format", ["PNG", "JPEG", "BMP", "TIFF"])
        st.markdown("---")
        st.write("Images must be 256x256 or 512x512.")

    tab_encrypt, tab_analysis, tab_about = st.tabs(["Encrypt / Decrypt", "Analysis", "About"])

    # Keep results in session state so analysis tab can use them
    if "results" not in st.session_state:
        st.session_state["results"] = None

    with tab_encrypt:
        uploaded = st.file_uploader(
            "Upload one or more images",
            type=["png", "jpg", "jpeg", "bmp", "tiff"],
            accept_multiple_files=True,
        )

        if not uploaded:
            st.info("Upload at least one image to begin.")
            return

        # Assemble into canvases (may raise ValueError)
        try:
            canvases = assemble_canvases(uploaded)
        except ValueError as e:
            st.error(str(e))
            return

        st.write(f"Built {len(canvases)} canvas image(s) (512x512).")

        # Show canvases
        for idx, cv in enumerate(canvases, start=1):
            st.image(cv, caption=f"Canvas {idx}", use_column_width=False)

        if st.button("Encrypt and Decrypt Images"):
            st.info("Encrypting and decrypting canvases...")
            progress = st.progress(0)
            results = []

            for i, cv in enumerate(canvases):
                progress.progress((i + 1) / len(canvases))

                # Encrypt
                enc_bits, enc_img, rna_template = encrypt_image(
                    cv, user_key=user_key, chaos_scale=chaos_scale, rounds=rounds
                )
                # Decrypt
                dec_img = decrypt_image(
                    cv,
                    enc_bits,
                    rna_template,
                    user_key=user_key,
                    chaos_scale=chaos_scale,
                    rounds=rounds,
                )

                results.append(
                    {
                        "original": np.array(cv),
                        "encrypted": enc_img,
                        "decrypted": dec_img,
                    }
                )

            st.session_state["results"] = results
            st.success("Encryption and decryption complete!")

            # Show results + download buttons
            st.subheader("Results")
            for idx, r in enumerate(results, start=1):
                st.markdown(f"### Canvas {idx}")
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.image(r["original"], caption="Original")
                with col2:
                    st.image(r["encrypted"], caption="Encrypted")
                    enc_bytes = get_image_bytes(r["encrypted"], download_format)
                    st.download_button(
                        label=f"Download Encrypted ({download_format})",
                        data=enc_bytes,
                        file_name=f"encrypted_{idx}.{download_format.lower()}",
                    )
                with col3:
                    st.image(r["decrypted"], caption="Decrypted")
                    dec_bytes = get_image_bytes(r["decrypted"], download_format)
                    st.download_button(
                        label=f"Download Decrypted ({download_format})",
                        data=dec_bytes,
                        file_name=f"decrypted_{idx}.{download_format.lower()}",
                    )

    with tab_analysis:
        st.header("Encryption Quality Analysis")
        results = st.session_state.get("results", None)
        if not results:
            st.info("Run an encryption first on the 'Encrypt / Decrypt' tab.")
        else:
            for idx, r in enumerate(results, start=1):
                orig = r["original"]
                enc = r["encrypted"]
                st.markdown(f"### Canvas {idx}")

                col1, col2, col3 = st.columns(3)
                with col1:
                    e_orig = image_entropy(orig)
                    st.metric("Entropy (Original)", f"{e_orig:.3f}")
                with col2:
                    e_enc = image_entropy(enc)
                    st.metric("Entropy (Encrypted)", f"{e_enc:.3f}")
                with col3:
                    corr = pixel_correlation(orig, enc)
                    st.metric("Pixel Correlation (Orig vs Encrypted)", f"{corr:.4f}")

                # Show histograms
                fig, axes = plt.subplots(1, 2, figsize=(8, 3))
                axes[0].hist(orig.flatten(), bins=256, range=(0, 255))
                axes[0].set_title("Original Histogram")
                axes[1].hist(enc.flatten(), bins=256, range=(0, 255))
                axes[1].set_title("Encrypted Histogram")
                for ax in axes:
                    ax.set_xlabel("Pixel value")
                    ax.set_ylabel("Frequency")
                st.pyplot(fig)

    with tab_about:
        st.header("About the Algorithm")
        st.markdown(
            """
This project demonstrates an **image encryption scheme** that combines:

- **SHA-256 hashing** to tie the encryption to both the image content and an optional user key.
- A **3D sine-based chaotic system** whose parameters are derived from the hash and external keys.
- **DNA encoding** of bitplanes (mapping 2 bits to one of A/T/C/G).
- **RNA transcription, mutation, and translation** controlled by chaotic sequences.
- An **XOR-like operation in the RNA domain** using a custom truth table.
- Full **decryption pipeline** that reverses each step to recover the original image.

The current app is intended for **educational and research purposes**:
to explore chaos-based and bio-inspired cryptography on images, not as a production-grade security system.
"""
        )


if __name__ == "__main__":
    main()
