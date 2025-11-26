import numpy as np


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
    """
    h, w, ch, bits = bitplanes_4d.shape
    rule = dna_encoding_rule(1)  # fixed rule for compatibility

    dna_out = np.empty((h, w, ch, bits // 2), dtype='U1')
    for i in range(h):
        for j in range(w):
            for c in range(ch):
                for k in range(0, bits, 2):
                    pair = f"{bitplanes_4d[i, j, c, k]}{bitplanes_4d[i, j, c, k + 1]}"
                    dna_out[i, j, c, k // 2] = rule[pair]
    return dna_out


_transcription_map = {'A': 'U', 'T': 'A', 'C': 'G', 'G': 'C'}


def transcribe_dna_to_rna(dna_arr: np.ndarray) -> np.ndarray:
    """
    DNA (A,T,C,G) -> RNA (A,U,C,G)
    """
    vect = np.vectorize(lambda x: _transcription_map[x])
    return vect(dna_arr)


def mutation_map():
    return {
        0: {'A': 'A', 'U': 'U', 'G': 'G', 'C': 'C'},
        1: {'A': 'U', 'U': 'A', 'G': 'C', 'C': 'G'},
        2: {'A': 'G', 'U': 'C', 'G': 'A', 'C': 'U'},
        3: {'A': 'C', 'U': 'G', 'G': 'U', 'C': 'A'}
    }


def apply_rna_mutation(rna_arr: np.ndarray, Y_arr: np.ndarray) -> np.ndarray:
    """
    Apply mutation based on Y_arr values (converted into modes 0..3).
    rna_arr shape: (h, w, ch, w_half)
    Y_arr length >= h*w*ch*w_half
    """
    h, w, ch, w_half = rna_arr.shape
    Y_shaped = Y_arr[:h * w * ch * w_half].reshape((h, w, ch, w_half))
    modes = np.floor(np.mod(Y_shaped * 10**5, 4)).astype(int)
    rules = mutation_map()

    out = np.empty_like(rna_arr, dtype='U1')
    for mode_val in (0, 1, 2, 3):
        mask = (modes == mode_val)
        if np.any(mask):
            func = np.vectorize(lambda x: rules[mode_val][x])
            out[mask] = func(rna_arr[mask])
    return out


def translate_rna(rna_arr: np.ndarray) -> np.ndarray:
    """
    RNA translation: A<->U, C<->G
    """
    trans = {'A': 'U', 'U': 'A', 'C': 'G', 'G': 'C'}
    vect = np.vectorize(lambda x: trans[x])
    return vect(rna_arr)


def rna_encode_from_chaos(Z_arr: np.ndarray, template_rna: np.ndarray) -> np.ndarray:
    """
    Map Z values into bytes, then to bit planes, then to RNA letters (4 per pixel).
    This shape matches template_rna: (h,w,ch,w_half).
    """
    Z_prime = np.floor(np.mod(Z_arr * 10**5, 256)).astype(np.uint8)
    h, w, ch, w_half = template_rna.shape
    Z_needed = Z_prime[:h * w * ch].reshape((h, w, ch))

    bitplanes = np.unpackbits(np.expand_dims(Z_needed, axis=-1), axis=-1)
    bitplanes = bitplanes.reshape((h, w, ch, 8))

    encoding_rules = {'00': 'A', '11': 'U', '01': 'C', '10': 'G'}

    rna_seq = np.empty((h, w, ch, 4), dtype='U1')
    for i in range(h):
        for j in range(w):
            for c in range(ch):
                for k in range(0, 8, 2):
                    pair = f"{bitplanes[i, j, c, k]}{bitplanes[i, j, c, k + 1]}"
                    rna_seq[i, j, c, k // 2] = encoding_rules[pair]

    return rna_seq


RNA_XOR_TABLE = {
    'A': {'A': 'A', 'U': 'U', 'C': 'C', 'G': 'G'},
    'U': {'A': 'U', 'U': 'A', 'C': 'G', 'G': 'C'},
    'C': {'A': 'C', 'U': 'G', 'C': 'A', 'G': 'U'},
    'G': {'A': 'G', 'U': 'C', 'C': 'U', 'G': 'A'}
}


def rna_xor_apply(encoded_seq: np.ndarray, key_seq: np.ndarray) -> np.ndarray:
    """
    Apply pairwise XOR-like operation between RNA sequences.
    """
    out = np.empty_like(encoded_seq, dtype='U1')
    h, w, ch, m = encoded_seq.shape
    for i in range(h):
        for j in range(w):
            for c in range(ch):
                for k in range(m):
                    out[i, j, c, k] = RNA_XOR_TABLE[encoded_seq[i, j, c, k]][key_seq[i, j, c, k]]
    return out


def rna_xor_reverse(encoded_seq: np.ndarray, p11_seq: np.ndarray) -> np.ndarray:
    """
    Reverse XOR; table is self-inverse so same operation.
    """
    return rna_xor_apply(encoded_seq, p11_seq)


_reverse_translation_map = {'U': 'A', 'A': 'U', 'G': 'C', 'C': 'G'}


def reverse_translate_rna(arr: np.ndarray) -> np.ndarray:
    vect = np.vectorize(lambda x: _reverse_translation_map[x])
    return vect(arr)


def reverse_mutation(rna_arr: np.ndarray, Y_seq: np.ndarray) -> np.ndarray:
    """
    Reverse mutation; uses same mapping because it's symmetric per mode.
    """
    h, w, ch, m = rna_arr.shape
    Y_shaped = Y_seq[:h * w * ch * m].reshape((h, w, ch, m))
    modes = np.floor(np.mod(Y_shaped * 10**5, 4)).astype(int)
    reverse_rules = mutation_map()
    out = np.empty_like(rna_arr, dtype='U1')
    for mode_val in (0, 1, 2, 3):
        mask = (modes == mode_val)
        if np.any(mask):
            func = np.vectorize(lambda x: reverse_rules[mode_val][x])
            out[mask] = func(rna_arr[mask])
    return out


_reverse_transcription_map = {'U': 'A', 'A': 'T', 'G': 'C', 'C': 'G'}


def reverse_transcribe_rna(rna_arr: np.ndarray) -> np.ndarray:
    vect = np.vectorize(lambda x: _reverse_transcription_map[x])
    return vect(rna_arr)


def dna_to_bits(encoded_dna: np.ndarray, rule_idx: int) -> np.ndarray:
    """
    Decode DNA letters back to bits. Returns shape (h,w,ch,w_half*2).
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
    mapping = decode_map.get(rule_idx, decode_map[1])
    h, w, ch, half = encoded_dna.shape
    out = np.zeros((h, w, ch, half * 2), dtype=int)
    for i in range(h):
        for j in range(w):
            for c in range(ch):
                for k in range(half):
                    letter = encoded_dna[i, j, c, k]
                    bits = mapping[letter]
                    out[i, j, c, 2 * k] = int(bits[0])
                    out[i, j, c, 2 * k + 1] = int(bits[1])
    return out
