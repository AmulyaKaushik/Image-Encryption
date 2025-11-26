import numpy as np
from PIL import Image
import hashlib
import math


def sha256_image(img: Image.Image):
    """
    Compute SHA-256 hash of an image and return (hash_object, list_of_bytes).
    """
    arr = np.array(img)
    h = hashlib.sha256()
    h.update(arr.tobytes())
    hexd = h.hexdigest()
    byte_values = [int(hexd[i:i + 2], 16) for i in range(0, len(hexd), 2)]
    return h, byte_values


def assemble_canvases(files):
    """
    Build 512x512 canvases from uploaded files.

    - 512x512 images -> one per canvas
    - 256x256 images -> packed 4 per canvas (2x2 grid)
    - Any other size -> raises ValueError
    """
    small_imgs = []
    large_imgs = []

    for f in files:
        img = Image.open(f).convert("RGB")
        if img.size == (256, 256):
            small_imgs.append(img)
        elif img.size == (512, 512):
            large_imgs.append(img)
        else:
            raise ValueError("Only 256x256 and 512x512 images are supported.")

    canvases = []

    # 512x512 images: one per canvas
    for img in large_imgs:
        canvas = Image.new("RGB", (512, 512), color=(255, 255, 255))
        canvas.paste(img, (0, 0))
        canvases.append(canvas)

    # 256x256 images: 4 per canvas
    for i in range(0, len(small_imgs), 4):
        canvas = Image.new("RGB", (512, 512), color=(255, 255, 255))
        for q in range(4):
            if i + q < len(small_imgs):
                x_off = (q % 2) * 256
                y_off = (q // 2) * 256
                canvas.paste(small_imgs[i + q], (x_off, y_off))
        canvases.append(canvas)

    return canvases


def binary_array_to_decimal(matrix: np.ndarray) -> np.ndarray:
    """
    Convert last-dimension 8-bit binary arrays into uint8 decimals.
    Input shape: (..., 8) with 0/1 entries.
    """
    flat = matrix.reshape(-1, 8)
    packed = np.packbits(flat, axis=-1).reshape(-1)
    out_shape = matrix.shape[:-1]
    return packed.reshape(out_shape)


def image_entropy(image_array: np.ndarray) -> float:
    """
    Calculate Shannon entropy of an image (0-255) array.
    """
    # Flatten to 1D
    flat = image_array.flatten()
    hist, _ = np.histogram(flat, bins=256, range=(0, 255))
    probs = hist / np.sum(hist)
    entropy = -np.sum([p * math.log2(p) for p in probs if p > 0])
    return float(entropy)


def pixel_correlation(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Compute pixel-wise correlation coefficient between two images.
    Returns value in [-1,1], or 0 if undefined.
    """
    a = img1.flatten().astype(float)
    b = img2.flatten().astype(float)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return 0.0
    corr = np.corrcoef(a, b)[0, 1]
    return float(corr)
