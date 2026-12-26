import numpy as np

TILE = 64
SCALE = 4
BANDS = 8


def starts(length, overlap):
    stride = TILE - overlap
    positions = list(range(0, length - TILE + 1, stride))
    if positions[-1] != length - TILE:
        positions.append(length - TILE)
    if any((value % SCALE for value in positions)):
        raise ValueError("PAN/MS tile alignment mismatch")
    return positions


def window(positions, index):
    weights = np.ones(TILE, dtype=np.float32)
    for side in ("left", "right"):
        if side == "left" and index > 0:
            overlap = positions[index - 1] + TILE - positions[index]
        elif side == "right" and index + 1 < len(positions):
            overlap = positions[index] + TILE - positions[index + 1]
        else:
            continue
        if overlap <= 0 or overlap >= TILE:
            raise ValueError("Invalid pairwise overlap")
        phase = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        rising = np.float32(0.5) - np.float32(0.5) * np.cos(np.pi * phase)
        if side == "left":
            weights[:overlap] *= rising
        else:
            weights[-overlap:] *= rising[::-1]
    return weights


def predict(forward, ms_dn, pan_dn, overlap):
    _, height, width = pan_dn.shape
    ms = np.asarray(ms_dn, dtype=np.float32) / np.float32(2047)
    pan = np.asarray(pan_dn, dtype=np.float32) / np.float32(2047)
    rows, cols = (starts(height, overlap), starts(width, overlap))
    total = np.zeros((height, width, BANDS), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    for r, top in enumerate(rows):
        vertical = window(rows, r)
        for c, left in enumerate(cols):
            horizontal = window(cols, c)
            weight = vertical[:, None] * horizontal[None, :]
            x = np.ascontiguousarray(
                ms[:, top // SCALE : (top + TILE) // SCALE, left // SCALE : (left + TILE) // SCALE]
            )
            y = np.ascontiguousarray(pan[:, top : top + TILE, left : left + TILE])
            value = np.asarray(forward(x, y))
            if (
                value.shape != (BANDS, TILE, TILE)
                or value.dtype != np.float32
                or (not np.isfinite(value).all())
            ):
                raise ValueError("Invalid tile prediction")
            total[top : top + TILE, left : left + TILE] += (
                value.transpose(1, 2, 0) * weight[..., None]
            )
            weights[top : top + TILE, left : left + TILE] += weight
    if np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("Incomplete or invalid coverage")
    geometry = {
        "tile": TILE,
        "nominal_overlap": overlap,
        "rows": rows,
        "cols": cols,
        "row_overlaps": [rows[i] + TILE - rows[i + 1] for i in range(len(rows) - 1)],
        "col_overlaps": [cols[i] + TILE - cols[i + 1] for i in range(len(cols) - 1)],
        "tile_count": len(rows) * len(cols),
        "padding": "none",
    }
    return (np.clip(total / weights[..., None], 0, 1), geometry)


def blend_geometry():
    starts = (0, 32, 64)
    phase = (np.arange(16, dtype=np.float32) + np.float32(0.5)) / np.float32(16)
    ramp = np.float32(0.5) - np.float32(0.5) * np.cos(np.pi * phase)
    weights = np.zeros((3, 64), dtype=np.float32)
    weights[0, :48] = 1
    weights[0, 48:] = 1 - ramp
    weights[1, 16:32] = ramp
    weights[1, 32:48] = 1 - ramp
    weights[2, :16] = ramp
    weights[2, 16:] = 1
    axis = np.zeros(128, dtype=np.float32)
    for k, x in enumerate(starts):
        axis[x : x + 64] += weights[k]
    if not np.allclose(axis, 1, rtol=0, atol=1e-07):
        raise ValueError("Invalid blend coverage or normalization")
    middle = np.zeros(128, dtype=bool)
    middle[32:96] = weights[1] > 0
    mask = middle[:, None] | middle[None, :]
    if int(mask.sum()) != 7168:
        raise ValueError("Unexpected modified seam support")
    return (starts, weights, axis, mask)


def recipe(side):
    if side == 128:
        starts, local, axis, mask = blend_geometry()
        return (starts, local, axis, mask)
    if side != 400:
        raise ValueError(f"Unsupported scene size {side}")
    starts = (0, 64, 128, 192, 256, 320, 336)
    phase = (np.arange(16, dtype=np.float32) + np.float32(0.5)) / np.float32(16)
    ramp = np.float32(0.5) - np.float32(0.5) * np.cos(np.pi * phase)
    window = np.ones((7, 64), dtype=np.float32)
    window[-2, 48:] = 1 - ramp
    window[-1, :32] = 0
    window[-1, 32:48] = ramp
    axis = np.zeros(side, dtype=np.float32)
    for y, weights in zip(starts, window):
        axis[y : y + 64] += weights
    if not np.allclose(axis, 1, rtol=0, atol=1e-07):
        raise ValueError("Unexpected Pavia seam coverage")
    tail = np.arange(side) >= 368
    return (starts, window, axis, tail[:, None] | tail[None, :])
