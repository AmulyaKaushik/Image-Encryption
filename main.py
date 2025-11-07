import streamlit as st
import numpy as np
from PIL import Image
import hashlib
import matplotlib.pyplot as plt
from typing import Tuple, List

# Page configuration
st.set_page_config(page_title="ImageEncryption (Updated)", page_icon="🔐", layout="wide")


def app():
    st.title("Multiple Image Encryption — Updated")
    st.subheader("Image encryption/decryption demo (chaos + DNA/RNA inspired)")

    uploaded = st.file_uploader("Upload images (256×256 or 512×512). You can select multiple.", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

    if not uploaded:
        st.info("Upload one or more images to begin.")
        return

    st.write(f"Uploaded: {len(uploaded)} file(s).")

    # canvas assembly
    canvases = assemble_canvases(uploaded)
    if canvases is None:
        # assemble_canvases already shows an error in Streamlit
        return

    for idx, cv in enumerate(canvases, start=1):
        st.image(cv, caption=f"Canvas {idx}", use_column_width=False)

    # Trigger encryption/decryption
    if st.button("Encrypt and Decrypt Images"):
        st.info("Processing — encrypting and decrypting each canvas...")
        encrypted_list = []
        decrypted_list = []

        for cv in canvases:
            encrypt_bits, encrypted_image, rna_template = encrypt_image(cv)
            encrypted_list.append(encrypted_image)
            decrypted_img = decrypt_image(cv, encrypt_bits, rna_template)
            decrypted_list.append(decrypted_img)

        st.success("Done — showing results")

        # Plot results using matplotlib and show via st.pyplot(fig)
        fig = plt.figure(figsize=(6 * len(encrypted_list), 6))
        total = len(encrypted_list)
        for i, (enc, dec) in enumerate(zip(encrypted_list, decrypted_list)):
            ax1 = fig.add_subplot(2, total, i + 1)
            ax1.imshow(enc.astype(np.uint8))
            ax1.set_title(f"Encrypted {i+1}")
            ax1.axis("off")

            ax2 = fig.add_subplot(2, total, total + i + 1)
            ax2.imshow(dec.astype(np.uint8))
            ax2.set_title(f"Decrypted {i+1}")
            ax2.axis("off")

        plt.tight_layout()
        st.pyplot(fig)


# -----------------------
# Utilities and updated implementations
# -----------------------

def assemble_canvases(files) -> List[Image.Image] | None:
    """
    Build 512x512 canvases. 512x512 images go on their own canvas.
    256x256 images are packed 4 per canvas into quadrants.
    Return list of PIL Image canvases or None on invalid input.
    """
    small_imgs = []
    large_imgs = []
    for f in files:
        try:
            img = Image.open(f).convert("RGB")
        except Exception as e:
            st.error(f"Could not open file: {e}")
            return None

        if img.size == (256, 256):
            small_imgs.append(img)
        elif img.size == (512, 512):
            large_imgs.append(img)
        else:
            st.error("Please upload only 256×256 or 512×512 images.")
            return None

    canvases = []
    # large images: one per canvas
    for L in large_imgs:
        canvas = Image.new("RGB", (512, 512), color=(255, 255, 255))
        canvas.paste(L, (0, 0))
        canvases.append(canvas)

    # pack small images 4 per canvas
    for i in range(0, len(small_imgs), 4):
        canvas = Image.new("RGB", (512, 512), color=(255, 255, 255))
        for q in range(4):
            if i + q < len(small_imgs):
                x_off = (q % 2) * 256
                y_off = (q // 2) * 256
                canvas.paste(small_imgs[i + q], (x_off, y_off))
        canvases.append(canvas)

    return canvases


def sha256_image(img: Image.Image) -> Tuple[hashlib._hashlib.HASH, List[int]]:
    """
    Compute SHA-256 of image bytes and return the hash object and list of byte values (as ints) derived from the hex digest.
    """
    arr = np.array(img)
    h = hashlib.sha256()
    h.update(arr.tobytes())
    hexd = h.hexdigest()
    bytes_list = [int(hexd[i:i + 2], 16) for i in range(0, len(hexd), 2)]
    return h, bytes_list


# external keys kept as before (you can change these if you want)
GLOBAL_KEYS = [1, 2, 3, 4, 5, 6]


def derive_h_values(c_vals: List[int], k_vals: List[int]) -> Tuple[float, float, float, float, float, float]:
    """
    Calculate h1..h6 based on the original formula (keeps same functional result).
    k_vals is expected to be the digest bytes list (length 32).
    c_vals is GLOBAL_KEYS (length 6).
    """
    # if user provided fewer k values, pad (but SHA-256 yields 32 bytes normally)
    k = k_vals + [0] * max(0, 32 - len(k_vals))
    # follow the original formula pattern
    h1 = (c_vals[0] + (k[0] ^ k[1] ^ k[2] ^ k[3] ^ k[4])) / 256.0
    h2 = (c_vals[1] + (k[5] ^ k[6] ^ k[7] ^ k[8] ^ k[9])) / 256.0
    h3 = (c_vals[2] + (k[10] ^ k[11] ^ k[12] ^ k[13] ^ k[14])) / 256.0
    h4 = (c_vals[3] + (k[15] ^ k[16] ^ k[17] ^ k[18] ^ k[19])) / 256.0
    h5 = (c_vals[4] + (k[20] ^ k[21] ^ k[22] ^ k[23] ^ k[24] ^ k[25])) / 256.0
    h6 = (c_vals[5] + (k[26] ^ k[27] ^ k[28] ^ k[29] ^ k[30] ^ k[31])) / 256.0
    return h1, h2, h3, h4, h5, h6


def derive_initial_seeds(h1, h2, h3, h4, h5, h6):
    x0 = ((h1 + h2 + h5) * 10**8) % 256 / 255.0
    y0 = ((h3 + h4 + h6) * 10**8) % 256 / 255.0
    z0 = ((h1 + h2 + h3 + h4) * 10**8) % 256 / 255.0
    p0 = ((h1 + h2 + h3) * 10**8) % 256 / 255.0
    q0 = ((h4 + h6 + h5) * 10**8) % 256 / 255.0
    return x0, y0, z0, p0, q0


def derive_chaos_parameters(h1, h2, h3, h4, h5, h6):
    denom = (h1 + h2 + h3 + h4 + h5 + h6) or 1.0
    A = (h1 + h2 / denom) * 100 % 3 + 1
    B = (h3 + h4 / denom) * 100 % 3 + 1
    C = (h5 + h6 / denom) * 100 % 3 + 1
    D = (h1 + h2 + h3 / denom) % 1
    return A, B, C, D


def generate_3d_sine_chaos(x0, y0, z0, A, B, C, ucount: int):
    """
    Generate sequences using the 3D sine-based chaotic map.
    We iterate 'iterations' steps and then return the last 'ucount' values (discard initial transient).
    """
    iterations = 1000 + ucount
    x, y, z = x0, y0, z0
    Xs, Ys, Zs = [], [], []

    for i in range(iterations):
        # compute denominators safely
        den_x = np.sin(np.pi * y * (1 - z))
        den_y = np.sin(np.pi * z * (1 - x))
        den_z = np.sin(np.pi * x * (1 - y))

        # avoid division by zero by small epsilon
        eps = 1e-12
        den_x = den_x if abs(den_x) > eps else eps
        den_y = den_y if abs(den_y) > eps else eps
        den_z = den_z if abs(den_z) > eps else eps

        xi = (A**3 * np.sin(np.pi * x * (1 - y)) / den_x) % 1.0
        yi = (B**3 * np.sin(np.pi * y * (1 - z)) / den_y) % 1.0
        zi = (C**3 * np.sin(np.pi * z * (1 - x)) / den_z) % 1.0

        # after warm-up store
        if i >= 1000:
            Xs.append(xi)
            Ys.append(yi)
            Zs.append(zi)

        x, y, z = xi, yi, zi

    return np.array(Xs[:ucount]), np.array(Ys[:ucount]), np.array(Zs[:ucount])


# --- DNA/RNA rules and helpers ---

def dna_encoding_rule(rule_idx: int):
    rules = {
        1: {'00': 'A', '11': 'T', '01': 'C', '10': 'G'},
        2: {'00': 'A', '11': 'T', '10': 'C', '01': 'G'},
        3: {'01': 'A', '10': 'T', '00': 'C', '11': 'G'},
        4: {'01': 'A', '10': 'T', '11': 'C', '00': 'G'},
        5: {'10': 'A', '01': 'T', '00': 'C', '11': 'G'},
        6: {'10': 'A', '01': 'T', '11': 'C', '00': 'G'},
        7: {'11': 'A', '00': 'T', '01': 'C', '10': 'G'},
        8: {'11': 'A', '00': 'T', '10': 'C', '01': 'G'},
    }
    return rules.get(rule_idx, rules[1])


def encode_to_dna(bitplanes_4d: np.ndarray) -> np.ndarray:
    """
    Convert bitplanes (h, w, ch, 8) -> DNA characters by grouping bits pairwise.
    This mirrors your original dna_encoding() but ensures safe assignment.
    """
    h, w, ch, bits = bitplanes_4d.shape
    # Use rule index 1 for simplicity (same as original where l_i was set to 1)
    rule = dna_encoding_rule(1)

    dna_out = np.empty((h, w, ch, bits // 2), dtype='U1')
    for i in range(h):
        for j in range(w):
            for c in range(ch):
                for k in range(0, bits, 2):
                    pair = f"{bitplanes_4d[i, j, c, k]}{bitplanes_4d[i, j, c, k + 1]}"
                    dna_out[i, j, c, k // 2] = rule[pair]
    return dna_out


transcription_map = {'A': 'U', 'T': 'A', 'C': 'G', 'G': 'C'}


def transcribe_dna_to_rna(dna_arr: np.ndarray) -> np.ndarray:
    """A -> U, T -> A, C -> G, G -> C"""
    vect = np.vectorize(lambda x: transcription_map[x])
    return vect(dna_arr)


def generate_Y_sequence(p0, q0, d, ucount: int) -> np.ndarray:
    """
    Produce a sequence Y (and also Z if needed) using the provided generator.
    The earlier code created arrays length u*4 and used mod/reshape.
    We'll produce a flat array of size ucount*4 so it can be reshaped later.
    """
    p, q = p0, q0
    out = []
    iterations = ucount * 4
    for _ in range(iterations):
        p1 = np.sin(np.pi * d * (q + 3) * p * (1 - p))
        q1 = np.sin(np.pi * d * (p + 3) * q * (1 - q))
        out.append(p1)
        p = p1
        q = q1
    return np.array(out)


def mutation_map():
    return {
        0: {'A': 'A', 'U': 'U', 'G': 'G', 'C': 'C'},
        1: {'A': 'U', 'U': 'A', 'G': 'C', 'C': 'G'},
        2: {'A': 'G', 'U': 'C', 'G': 'A', 'C': 'U'},
        3: {'A': 'C', 'U': 'G', 'G': 'U', 'C': 'A'}
    }


def apply_rna_mutation(rna_arr: np.ndarray, Y_arr: np.ndarray) -> np.ndarray:
    """
    rna_arr shape: (h, w, ch, w_half)
    Y_arr is a flat array that will be reshaped to same shape with numeric modes 0..3
    """
    h, w, ch, w_half = rna_arr.shape
    # reshape Y to match the shape (fill row-major)
    Y_shaped = Y_arr[:h * w * ch * w_half].reshape((h, w, ch, w_half))
    modes = np.floor(np.mod(Y_shaped * 10**5, 4)).astype(int)
    rules = mutation_map()

    out = np.empty_like(rna_arr, dtype='U1')
    # vectorize elementwise using rules
    for mode_val in (0, 1, 2, 3):
        mask = (modes == mode_val)
        if np.any(mask):
            func = np.vectorize(lambda x: rules[mode_val][x])
            out[mask] = func(rna_arr[mask])
    return out


def translate_rna(rna_arr: np.ndarray) -> np.ndarray:
    # translation is A->U, U->A, C->G, G->C (same mapping used for translation earlier)
    trans = {'A': 'U', 'U': 'A', 'C': 'G', 'G': 'C'}
    vect = np.vectorize(lambda x: trans[x])
    return vect(rna_arr)


def generate_Z_sequence(p0, q0, d, ucount: int) -> np.ndarray:
    # Similar to earlier generate_sequences_Z but we only take ucount values
    full = generate_Y_sequence(p0, q0, d, ucount)
    # The original build appended q1 then took first u elements — replicate similar behaviour:
    return full[:ucount]


def rna_encode_from_chaos(Z_arr: np.ndarray, template_rna: np.ndarray) -> np.ndarray:
    """
    Map Z into 0..255 values, then into binary bit-planes and encode to RNA letters in 2-bit pairs.
    Returns a (h,w,ch,4)-shaped RNA sequence array consistent with original implementation.
    """
    # Map Z to bytes
    Z_prime = np.floor(np.mod(Z_arr * 10**5, 256)).astype(np.uint8)
    # Template RNA shape defines desired final shape
    h, w, ch, w_half = template_rna.shape
    # We need exactly h*w*ch bytes from Z_prime
    Z_needed = Z_prime[:h * w * ch].reshape((h, w, ch))

    # Convert to bitplanes (for each channel) -> shape (h,w,ch,8)
    bitplanes = np.unpackbits(np.expand_dims(Z_needed, axis=-1), axis=-1)  # shape (h,w,ch,1,8)
    # Collapse last dimension: we want shape (h,w,ch,8)
    bitplanes = bitplanes.reshape((h, w, ch, 8))

    encoding_rules = {'00': 'A', '11': 'U', '01': 'C', '10': 'G'}

    # Build (h,w,ch,4) array mapping each two-bit pair to RNA base
    rna_seq = np.empty((h, w, ch, 4), dtype='U1')
    for i in range(h):
        for j in range(w):
            for c in range(ch):
                for k in range(0, 8, 2):
                    pair = f"{bitplanes[i, j, c, k]}{bitplanes[i, j, c, k + 1]}"
                    rna_seq[i, j, c, k // 2] = encoding_rules[pair]

    return rna_seq


# XOR truth table for RNA 'XOR' (same as original)
RNA_XOR_TABLE = {
    'A': {'A': 'A', 'U': 'U', 'C': 'C', 'G': 'G'},
    'U': {'A': 'U', 'U': 'A', 'C': 'G', 'G': 'C'},
    'C': {'A': 'C', 'U': 'G', 'C': 'A', 'G': 'U'},
    'G': {'A': 'G', 'U': 'C', 'C': 'U', 'G': 'A'}
}


def rna_xor_apply(encoded_seq: np.ndarray, key_seq: np.ndarray) -> np.ndarray:
    """
    Apply pairwise XOR-like operation (using RNA_XOR_TABLE) between two arrays of same shape.
    """
    out = np.empty_like(encoded_seq, dtype='U1')
    h, w, ch, m = encoded_seq.shape
    for i in range(h):
        for j in range(w):
            for c in range(ch):
                # vectorized via python loops due to mapping complexity
                for k in range(m):
                    out[i, j, c, k] = RNA_XOR_TABLE[encoded_seq[i, j, c, k]][key_seq[i, j, c, k]]
    return out


def binary_array_to_decimal(matrix: np.ndarray) -> np.ndarray:
    """
    Convert last-dimension binary arrays of length 8 into uint8 decimals.
    Accepts arrays shaped (..., 8) with 0/1 entries.
    """
    flat = matrix.reshape(-1, 8)
    ints = np.packbits(flat, axis=-1)  # returns shape (N, 1)
    ints = ints.reshape(-1)
    out_shape = matrix.shape[:-1]
    return ints.reshape(out_shape)


# Reverse operations for decryption
def rna_xor_reverse(encoded_seq: np.ndarray, p11_seq: np.ndarray) -> np.ndarray:
    # same operation because RNA XOR table is self-inverse in this design
    return rna_xor_apply(encoded_seq, p11_seq)


reverse_translation_map = {'U': 'A', 'A': 'U', 'G': 'C', 'C': 'G'}


def reverse_translate_rna(arr: np.ndarray) -> np.ndarray:
    vect = np.vectorize(lambda x: reverse_translation_map[x])
    return vect(arr)


def reverse_mutation(rna_arr: np.ndarray, Y_seq: np.ndarray) -> np.ndarray:
    # same shape logic as forward mutation; we reuse the same table (it's symmetric here)
    h, w, ch, m = rna_arr.shape
    Y_shaped = Y_seq[:h * w * ch * m].reshape((h, w, ch, m))
    modes = np.floor(np.mod(Y_shaped * 10**5, 4)).astype(int)
    reverse_rules = mutation_map()  # same mapping works for reversing since definitions are symmetric
    out = np.empty_like(rna_arr, dtype='U1')
    for mode_val in (0, 1, 2, 3):
        mask = (modes == mode_val)
        if np.any(mask):
            func = np.vectorize(lambda x: reverse_rules[mode_val][x])
            out[mask] = func(rna_arr[mask])
    return out


reverse_transcription_map = {'U': 'A', 'A': 'T', 'G': 'C', 'C': 'G'}


def reverse_transcribe_rna(rna_arr: np.ndarray) -> np.ndarray:
    vect = np.vectorize(lambda x: reverse_transcription_map[x])
    return vect(rna_arr)


def dna_to_bits(encoded_dna: np.ndarray, rule_idx: int) -> np.ndarray:
    """
    Decode DNA letters back to bit pairs. Returns shape (h, w, ch, w_half*2) of ints.
    """
    decode_map = {
        1: {'A': '00', 'T': '11', 'C': '01', 'G': '10'},
        2: {'A': '00', 'T': '11', 'C': '10', 'G': '01'},
        3: {'A': '01', 'T': '10', 'C': '00', 'G': '11'},
        4: {'A': '01', 'T': '10', 'C': '11', 'G': '00'},
        5: {'A': '10', 'T': '01', 'C': '00', 'G': '11'},
        6: {'A': '10', 'T': '01', 'C': '11', 'G': '00'},
        7: {'A': '11', 'T': '00', 'C': '01', 'G': '10'},
        8: {'A': '11', 'T': '00', 'C': '10', 'G': '01'},
    }
    map_used = decode_map.get(rule_idx, decode_map[1])
    h, w, ch, half = encoded_dna.shape
    out = np.zeros((h, w, ch, half * 2), dtype=int)
    for i in range(h):
        for j in range(w):
            for c in range(ch):
                for k in range(half):
                    pair_letter = encoded_dna[i, j, c, k]
                    bits = map_used[pair_letter]
                    out[i, j, c, 2 * k] = int(bits[0])
                    out[i, j, c, 2 * k + 1] = int(bits[1])
    return out


# -------------
# Encryption & Decryption high-level wrappers (kept same functional pipeline)
# -------------


def encrypt_image(img: Image.Image):
    """
    Returns:
      - encrypted_matrix_bits: a 4D binary matrix (h,w,ch,8)
      - final_encrypted_image: decimal 3-channel image (h,w,3) produced from binary matrix
      - rna_translation_template: used later for XOR computing (keeps internal template to be used for decryption)
    """
    _, hash_bytes = sha256_image(img)
    h1, h2, h3, h4, h5, h6 = derive_h_values(GLOBAL_KEYS, hash_bytes)
    x0, y0, z0, p0, q0 = derive_initial_seeds(h1, h2, h3, h4, h5, h6)
    A, B, C, D = derive_chaos_parameters(h1, h2, h3, h4, h5, h6)

    rgb = np.array(img)  # shape (h,w,3)
    # Make bitplanes (h,w,3,8)
    bitplanes = np.unpackbits(rgb, axis=-1).reshape(rgb.shape + (8,))

    # u count roughly height*width*3
    h_shape = bitplanes.shape[0] * bitplanes.shape[1] * 3

    X1, X2, X3 = generate_3d_sine_chaos(x0, y0, z0, A, B, C, h_shape)

    # Shuffle (original code used 1 - bitplanes for a simple flip) -> replicate
    shuffled = 1 - bitplanes

    # DNA encode
    dna_encoded = encode_to_dna(shuffled)

    # DNA -> RNA transcription
    rna_transcribed = transcribe_dna_to_rna(dna_encoded)

    # Generate Y sequence and apply mutation
    Y_seq = generate_Y_sequence(p0, q0, D, h_shape)
    rna_mutated = apply_rna_mutation(rna_transcribed, Y_seq)

    # Translate mutated RNA
    rna_translated = translate_rna(rna_mutated)

    # Z sequence and rna-encoding from Z (creates encoded array)
    Z_seq = generate_Z_sequence(p0, q0, D, h_shape)
    encoded_from_Z = rna_encode_from_chaos(Z_seq, rna_translated)

    # Compute XOR-like operation between encoded_from_Z and rna_translated
    rna_computed = rna_xor_apply(encoded_from_Z, rna_translated)

    # Now map the resulting RNA letters back to bit pairs and produce final binary matrix (h,w,3,8)
    decode_map = {'A': '00', 'U': '11', 'C': '01', 'G': '10'}
    h_, w_, ch_, m = rna_computed.shape
    final_bits = np.zeros((h_, w_, ch_, 8), dtype=int)
    for i in range(h_):
        for j in range(w_):
            for c in range(ch_):
                for k in range(m):
                    pair = decode_map[rna_computed[i, j, c, k]]
                    final_bits[i, j, c, 2 * k] = int(pair[0])
                    final_bits[i, j, c, 2 * k + 1] = int(pair[1])

    # Convert bits -> decimals (uint8) for image display
    final_dec_image = binary_array_to_decimal(final_bits).astype(np.uint8)

    return final_bits, final_dec_image, rna_translated


def decrypt_image(img: Image.Image, encrypted_bits: np.ndarray, rna_template: np.ndarray):
    """
    Reverse the pipeline to produce decrypted image (decimal).
    encrypted_bits: (h,w,3,8) binary matrix produced earlier
    rna_template: the rna_translation_matrix the encryption returned (used as 'key' in rna computation)
    """
    _, hash_bytes = sha256_image(img)
    h1, h2, h3, h4, h5, h6 = derive_h_values(GLOBAL_KEYS, hash_bytes)
    x0, y0, z0, p0, q0 = derive_initial_seeds(h1, h2, h3, h4, h5, h6)
    A, B, C, D = derive_chaos_parameters(h1, h2, h3, h4, h5, h6)

    rgb = np.array(img)
    bitplanes = np.unpackbits(rgb, axis=-1).reshape(rgb.shape + (8,))
    h_shape = bitplanes.shape[0] * bitplanes.shape[1] * 3

    # regenerate sequences (same as encryption)
    X1, X2, X3 = generate_3d_sine_chaos(x0, y0, z0, A, B, C, h_shape)
    Y_seq = generate_Y_sequence(p0, q0, D, h_shape)
    Z_seq = generate_Z_sequence(p0, q0, D, h_shape)

    # Convert encrypted bits to RNA-coded matrix with 4 letters (since bits grouped in pairs)
    encoding_rules = {'00': 'A', '11': 'U', '01': 'C', '10': 'G'}
    h_, w_, ch_, eight = encrypted_bits.shape
    half = eight // 2
    encoded_rna_matrix = np.empty((h_, w_, ch_, half), dtype='U1')

    for i in range(h_):
        for j in range(w_):
            for c in range(ch_):
                bit_pairs = ''.join(map(str, encrypted_bits[i, j, c, :].tolist()))
                # decode into letters
                encoded_rna_matrix[i, j, c, :] = [encoding_rules[bit_pairs[k:k + 2]] for k in range(0, len(bit_pairs), 2)]

    # recompute the same encoded array from Z for use in XOR reverse
    encoded_from_Z = rna_encode_from_chaos(Z_seq, rna_template)

    # reverse rna computation (XOR-like)
    recovered_p10 = rna_xor_reverse(encoded_from_Z, encoded_rna_matrix)

    # reverse translation, mutation, transcription
    reversed_translated = reverse_translate_rna(recovered_p10)
    reversed_mutation = reverse_mutation(reversed_translated, Y_seq)
    reversed_transcription = reverse_transcribe_rna(reversed_mutation)

    # turn DNA letters back to bit pairs -> get binary matrix
    dna_rule_index = 1  # same as encoding
    decoded_bits = dna_to_bits(reversed_transcription, dna_rule_index)

    # invert the earlier shuffle (1 - bits)
    reshuffled = 1 - decoded_bits

    # convert bitplanes to decimal RGB image
    final_image = binary_array_to_decimal(reshuffled).astype(np.uint8)
    return final_image


if __name__ == "__main__":
    app()
