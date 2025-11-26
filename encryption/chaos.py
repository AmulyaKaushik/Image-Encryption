import numpy as np
from typing import List, Tuple


def derive_h_values(c_vals: List[int], k_vals: List[int]) -> Tuple[float, float, float, float, float, float]:
    """
    Calculate h1..h6 based on external keys and SHA-256 digest bytes.
    """
    k = k_vals + [0] * max(0, 32 - len(k_vals))  # pad to 32 if needed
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


def derive_chaos_parameters(h1, h2, h3, h4, h5, h6, chaos_scale: float = 1.0):
    denom = (h1 + h2 + h3 + h4 + h5 + h6) or 1.0
    A = ((h1 + h2 / denom) * 100 % 3 + 1) * chaos_scale
    B = ((h3 + h4 / denom) * 100 % 3 + 1) * chaos_scale
    C = ((h5 + h6 / denom) * 100 % 3 + 1) * chaos_scale
    D = (h1 + h2 + h3 / denom) % 1
    return A, B, C, D


def generate_3d_sine_chaos(x0, y0, z0, A, B, C, ucount: int):
    """
    Generate sequences using a 3D sine-based chaotic map.
    Returns three arrays Xs, Ys, Zs of length ucount.
    """
    iterations = 1000 + ucount
    x, y, z = x0, y0, z0
    Xs, Ys, Zs = [], [], []

    for i in range(iterations):
        den_x = np.sin(np.pi * y * (1 - z))
        den_y = np.sin(np.pi * z * (1 - x))
        den_z = np.sin(np.pi * x * (1 - y))

        eps = 1e-12
        den_x = den_x if abs(den_x) > eps else eps
        den_y = den_y if abs(den_y) > eps else eps
        den_z = den_z if abs(den_z) > eps else eps

        xi = (A**3 * np.sin(np.pi * x * (1 - y)) / den_x) % 1.0
        yi = (B**3 * np.sin(np.pi * y * (1 - z)) / den_y) % 1.0
        zi = (C**3 * np.sin(np.pi * z * (1 - x)) / den_z) % 1.0

        if i >= 1000:
            Xs.append(xi)
            Ys.append(yi)
            Zs.append(zi)

        x, y, z = xi, yi, zi

    return np.array(Xs[:ucount]), np.array(Ys[:ucount]), np.array(Zs[:ucount])


def generate_Y_sequence(p0, q0, d, ucount: int):
    """
    Generate Y sequence used for RNA mutation (length = ucount * 4).
    """
    p, q = p0, q0
    out = []
    iterations = ucount * 4
    for _ in range(iterations):
        p1 = np.sin(np.pi * d * (q + 3) * p * (1 - p))
        q1 = np.sin(np.pi * d * (p + 3) * q * (1 - q))
        out.append(p1)
        p, q = p1, q1
    return np.array(out)


def generate_Z_sequence(p0, q0, d, ucount: int):
    """
    Generate Z sequence; we keep the same pattern as the original approach.
    We simply reuse the first ucount values from the chaotic generation.
    """
    full = generate_Y_sequence(p0, q0, d, ucount)
    return full[:ucount]
