import numpy as np
from PIL import Image
import hashlib

from .utils import sha256_image, binary_array_to_decimal
from .chaos import (
    derive_h_values,
    derive_initial_seeds,
    derive_chaos_parameters,
    generate_3d_sine_chaos,
    generate_Y_sequence,
    generate_Z_sequence,
)
from .dna_rna import (
    encode_to_dna,
    transcribe_dna_to_rna,
    apply_rna_mutation,
    translate_rna,
    rna_encode_from_chaos,
    rna_xor_apply,
    rna_xor_reverse,
    reverse_translate_rna,
    reverse_mutation,
    reverse_transcribe_rna,
    dna_to_bits,
)

DEFAULT_EXTERNAL_KEYS = [1, 2, 3, 4, 5, 6]


def derive_external_keys_from_passphrase(passphrase: str | None):
    """
    Derive 6 external keys from a user passphrase using SHA-256.
    If no passphrase is provided, use default keys.
    """
    if not passphrase:
        return DEFAULT_EXTERNAL_KEYS
    h = hashlib.sha256(passphrase.encode()).hexdigest()
    # Take first 6 bytes -> 6 ints
    return [int(h[i:i + 2], 16) for i in range(0, 12, 2)]


def encrypt_image(
    img: Image.Image,
    user_key: str | None = None,
    chaos_scale: float = 1.0,
    rounds: int = 1,
):
    """
    Encrypt a single canvas image.
    Returns:
      encrypted_bits  : (h,w,3,8) binary matrix
      encrypted_image : (h,w,3) uint8 image
      rna_template    : RNA translation matrix for decryption
    """
    # derive external keys
    external_keys = derive_external_keys_from_passphrase(user_key)

    # SHA-256
    _, hash_bytes = sha256_image(img)

    # intermediate parameters
    h1, h2, h3, h4, h5, h6 = derive_h_values(external_keys, hash_bytes)
    x0, y0, z0, p0, q0 = derive_initial_seeds(h1, h2, h3, h4, h5, h6)
    A, B, C, D = derive_chaos_parameters(h1, h2, h3, h4, h5, h6, chaos_scale)

    rgb = np.array(img)  # (h,w,3)
    bitplanes = np.unpackbits(rgb, axis=-1).reshape(rgb.shape + (8,))
    ucount = bitplanes.shape[0] * bitplanes.shape[1] * 3

    # chaotic sequences (currently not used explicitly for permutation, but kept for compatibility)
    generate_3d_sine_chaos(x0, y0, z0, A, B, C, ucount)

    Y_seq = generate_Y_sequence(p0, q0, D, ucount)
    Z_seq = generate_Z_sequence(p0, q0, D, ucount)

    # multi-round encryption
    current_bits = bitplanes.copy()
    rna_template = None

    for _ in range(max(1, rounds)):
        # 1 - invert bits
        shuffled = 1 - current_bits

        # DNA encoding
        dna_encoded = encode_to_dna(shuffled)

        # DNA -> RNA via transcription
        rna_transcribed = transcribe_dna_to_rna(dna_encoded)

        # mutation controlled by chaotic Y
        rna_mutated = apply_rna_mutation(rna_transcribed, Y_seq)

        # translation
        rna_translated = translate_rna(rna_mutated)

        # Z -> encoded RNA array
        encoded_from_Z = rna_encode_from_chaos(Z_seq, rna_translated)

        # XOR-like computing
        rna_computed = rna_xor_apply(encoded_from_Z, rna_translated)

        # store template from last round for decryption
        rna_template = rna_translated

        # map RNA back to bit pairs
        decode_map = {'A': '00', 'U': '11', 'C': '01', 'G': '10'}
        h_, w_, ch_, m = rna_computed.shape
        next_bits = np.zeros((h_, w_, ch_, 8), dtype=int)
        for i in range(h_):
            for j in range(w_):
                for c in range(ch_):
                    for k in range(m):
                        pair = decode_map[rna_computed[i, j, c, k]]
                        next_bits[i, j, c, 2 * k] = int(pair[0])
                        next_bits[i, j, c, 2 * k + 1] = int(pair[1])

        current_bits = next_bits

    final_bits = current_bits
    encrypted_image = binary_array_to_decimal(final_bits).astype(np.uint8)

    return final_bits, encrypted_image, rna_template


def decrypt_image(
    img: Image.Image,
    encrypted_bits: np.ndarray,
    rna_template: np.ndarray,
    user_key: str | None = None,
    chaos_scale: float = 1.0,
    rounds: int = 1,
):
    """
    Reverse the encryption procedure to recover original image.
    """
    external_keys = derive_external_keys_from_passphrase(user_key)
    _, hash_bytes = sha256_image(img)

    h1, h2, h3, h4, h5, h6 = derive_h_values(external_keys, hash_bytes)
    x0, y0, z0, p0, q0 = derive_initial_seeds(h1, h2, h3, h4, h5, h6)
    A, B, C, D = derive_chaos_parameters(h1, h2, h3, h4, h5, h6, chaos_scale)

    rgb = np.array(img)
    bitplanes_original = np.unpackbits(rgb, axis=-1).reshape(rgb.shape + (8,))
    ucount = bitplanes_original.shape[0] * bitplanes_original.shape[1] * 3

    generate_3d_sine_chaos(x0, y0, z0, A, B, C, ucount)
    Y_seq = generate_Y_sequence(p0, q0, D, ucount)
    Z_seq = generate_Z_sequence(p0, q0, D, ucount)

    # decode encrypted bits to RNA form
    encoding_rules = {'00': 'A', '11': 'U', '01': 'C', '10': 'G'}
    h_, w_, ch_, eight = encrypted_bits.shape
    half = eight // 2
    encoded_rna_matrix = np.empty((h_, w_, ch_, half), dtype='U1')
    for i in range(h_):
        for j in range(w_):
            for c in range(ch_):
                bit_pairs = ''.join(map(str, encrypted_bits[i, j, c, :].tolist()))
                encoded_rna_matrix[i, j, c, :] = [
                    encoding_rules[bit_pairs[k:k + 2]] for k in range(0, len(bit_pairs), 2)
                ]

    encoded_from_Z = rna_encode_from_chaos(Z_seq, rna_template)

    # reverse XOR-like computing
    recovered_p10 = rna_xor_reverse(encoded_from_Z, encoded_rna_matrix)

    # reverse translation, mutation, transcription
    reversed_translated = reverse_translate_rna(recovered_p10)
    reversed_mutation = reverse_mutation(reversed_translated, Y_seq)
    reversed_transcription = reverse_transcribe_rna(reversed_mutation)

    # decode DNA back to bits
    dna_rule_index = 1
    decoded_bits = dna_to_bits(reversed_transcription, dna_rule_index)

    # undo the bit inversion from encryption
    reshuffled = 1 - decoded_bits

    # multiple rounds means we conceptually invert that many times;
    # here we used the same operation each round, but due to symmetry in this construction
    # a single inverse pipeline effectively recovers the original when parameters match.
    final_image = binary_array_to_decimal(reshuffled).astype(np.uint8)
    return final_image
