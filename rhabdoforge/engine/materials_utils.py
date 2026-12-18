from typing import Sequence, Optional, Tuple
import numpy as np
from numpy.typing import ArrayLike
from pathlib import Path

from rhabdoforge.engine.lights import Sun


def checkerboard_texture(width: int, height: int, block_size: int = 1, ratio: float = 0.5) -> np.ndarray:
    """
    Generate a full contrast chequerboard pattern.

    Args:
        - width (int): Texture width (pixels)
        - height (int): Texture height (pixels)
        - block_size (float): Size of each block
        - ratio (float): Ratio of black vs. white squares
    """

    low_res_w = width // block_size
    low_res_h = height // block_size

    random_grid = np.random.random((low_res_w, low_res_h))
    small_pattern = (random_grid < ratio).astype(np.uint8) * 255

    pattern = np.repeat(np.repeat(small_pattern, block_size, axis=0), block_size, axis=1)

    return pattern.astype(np.uint8)


def grating_texture(width: int, height: int, num_bands: int = 18, orientation: str='vertical', angle: Optional[float] = None, wave_type: str = 'square') -> np.ndarray:
    """
    Generate a full contrast grating texture.

    Args:
        - width (int): Texture width (pixels)
        - height (int): Texture height (pixels)
        - num_bands (float): Number of repeating periods in the texture
        - orientation (str): 'vertical' or 'horizontal' (ignored if angle is provided)
        - angle (float, optional): Angle of the bands in degrees (0 = vertical bands). Overrides `orientation` if provided.
        - wave_type (str): 'square' (hard black/white bands) or 'sine' (smooth gradient)
    """
    if angle is not None:
        theta = np.deg2rad(angle)

        # We base spatial frequency on the width so the thickness of the bars
        # remains physically constant regardless of the angle
        freq = num_bands / width

        # Create a 2D coordinate grid for every pixel
        x = np.arange(width)
        y = np.arange(height)
        X, Y = np.meshgrid(x, y)

        # Calculate the phase at each pixel based on the rotated wave vector
        coords = 2 * np.pi * freq * (X * np.cos(theta) + Y * np.sin(theta))

        if wave_type == 'square':
            pattern = (np.sin(coords) > 0).astype(np.uint8) * 255
        elif wave_type == 'sine':
            pattern = ((np.sin(coords) + 1.0) * 127.5).astype(np.uint8)
        else:
            raise ValueError("wave_type must be 'square' or 'sine'")

        return pattern

    else:
        pattern = np.zeros((height, width), dtype=np.uint8)

        if orientation == 'vertical':
            coords = np.linspace(0, num_bands * 2 * np.pi, width, endpoint=False)
        elif orientation == 'horizontal':
            coords = np.linspace(0, num_bands * 2 * np.pi, height, endpoint=False)
        else:
            raise ValueError("orientation must be 'vertical' or 'horizontal'")

        if wave_type == 'square':
            wave_1d = (np.sin(coords) > 0).astype(np.uint8) * 255
        elif wave_type == 'sine':
            wave_1d = ((np.sin(coords) + 1.0) * 127.5).astype(np.uint8)
        else:
            raise ValueError("wave_type must be 'square' or 'sine'")

        if orientation == 'vertical':
            pattern[:] = wave_1d
        else:
            pattern[:] = wave_1d[:, np.newaxis]

        return pattern


def chirp_texture(resolution: int, f_start: float, f_end: float, phase: float, angle_deg: float) -> np.ndarray:
    """Generates a high-res grating where spacing gets progressively smaller (chirp)."""

    theta = np.deg2rad(angle_deg)

    # Coordinate grid centered on 0
    x = np.linspace(-0.5, 0.5, resolution)
    X, Y = np.meshgrid(x, x)

    # Rotate coordinates
    X_rot = X * np.cos(theta) - Y * np.sin(theta)
    u = X_rot + 0.5

    chirp_phase = f_start * u + 0.5 * (f_end - f_start) * (u ** 2)
    total_phase = chirp_phase + phase
    pattern = (np.sin(2 * np.pi * total_phase) > 0).astype(np.uint8) * 255

    return pattern


def load_exr_equirect(
        input_path: str | Path,
        max_height: int = 2048,
        scale: float = 1.0,
        vfov: float | None = None,
        fill: str = 'black',
        max_radiance: float | None = 1.0e4
    ) -> np.ndarray:
    """
    Load an HDR equirectangular EXR as a linear float32 RGB array (H, W, 3). No tonemapping.

    Args:
        scale: multiplies radiance
        max_radiance: Optional, range clip (after scale)
        vfov: degrees, treat the image as a cylinder and pad the poles with 'fill'
        fill: 'black', or 'edge' (repeat the image's top/bottom rows)
    """

    import os
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    import cv2

    img = cv2.imread(str(Path(input_path)), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYCOLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load EXR: {input_path}")

    img = img[:, :, :3][:, :, ::-1]  # BGR -> RGB
    if not np.issubdtype(img.dtype, np.floating):  # LDR (8/16-bit) source
        img = img.astype(np.float32) / float(np.iinfo(img.dtype).max)
        img = np.power(img, 2.2)  # sRGB -> linear (approx)
    else:
        img = img.astype(np.float32)  # EXR/HDR already linear

    img = np.ascontiguousarray(img, dtype=np.float32)   # just to be sure

    img = np.nan_to_num(img, nan=0.0, posinf=np.finfo(np.float32).max, neginf=0.0)
    img = np.clip(img * scale, 0.0, max_radiance).astype(np.float32)

    h, w = img.shape[:2]

    if fill not in ('black', 'edge'):
        raise ValueError(f"fill must be 'black' or 'edge', got {fill!r}")

    if vfov is not None:

        full_h = int(round(w / 2))
        span_h = max(1, min(full_h, int(round(full_h * vfov / 180.0))))

        if span_h != h:
            img = cv2.resize(img, (w, span_h), interpolation=cv2.INTER_AREA)

        top = (full_h - span_h) // 2
        canvas = np.zeros((full_h, w, 3), np.float32)
        canvas[top:top + span_h] = img

        if fill == 'edge':
            canvas[:top] = img[0]
            canvas[top + span_h:] = img[-1]

        img, h = canvas, full_h

    if h > max_height:
        new_h = max_height
        new_w = int(round(w * new_h / h))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        img = np.ascontiguousarray(img, dtype=np.float32)

    return img


def sh_irradiance(equirect_rgb: ArrayLike) -> np.ndarray:
    """
    Project an HDR equirect (H, W, 3, linear) onto 9 SH coeffs scaled for diffuse irradiance.
    Returns (9, 3) float32 array such that  irradiance(N) = sum_i c_i * Y_i(N)  (multiply by albedo).
    """

    equirect_rgb = np.asarray(equirect_rgb, dtype=np.float32)
    H, W = equirect_rgb.shape[:2]

    # Coordinates generation
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    phi = (u - 0.5) * (2.0 * np.pi)
    el = (0.5 - v) * np.pi

    cos_el = np.cos(el)
    sin_el = np.sin(el)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    # Weight the image by the solid angle (dw)
    dw = cos_el * ((2.0 * np.pi / W) * (np.pi / H))
    img_weighted = (equirect_rgb * dw[:, None, None]).reshape(-1, 3)

    X = np.outer(cos_el, sin_phi).ravel()
    Y = np.repeat(sin_el, W)
    Z = np.outer(cos_el, cos_phi).ravel()

    basis = np.empty((9, H * W), dtype=X.dtype)

    basis[0] = 0.282095
    basis[1] = 0.32573533 * Y
    basis[2] = 0.32573533 * Z
    basis[3] = 0.32573533 * X
    basis[4] = 0.27313700 * X * Y
    basis[5] = 0.27313700 * Y * Z
    basis[6] = 0.07884800 * (3.0 * Z * Z - 1.0)
    basis[7] = 0.27313700 * X * Z
    basis[8] = 0.13656850 * (X * X - Y * Y)

    coeffs = basis @ img_weighted

    return coeffs.astype(np.float32)


def constant_sh(bg_color: Sequence[float]) -> np.ndarray:
    c = np.zeros((9, 3), np.float32)
    c[0] = np.power(np.asarray(bg_color, np.float32), 2.2) / 0.282095  # linear bg as constant irradiance
    return c


def split_sun(
        equirect_rgb: ArrayLike,
        radius_deg: float = 5.0,
        min_contrast: float = 1.0e4
    ) -> Tuple[np.ndarray, Optional[Sun]]:
    """
    Separate the sun from an HDR equirect (H, W, 3, linear, unclipped), returns the image without it, and the sun.

    Sun is the brightest pixel, but only if at least min_contrast x image median (of the non-black pixels: padding is ignored).
    Everything brighter than the sky (median of radius_deg -> 1.5 * radius_deg) within radius_deg is considered the Sun.

    Returns:
        image without the sun, and a Sun light instance (None if there is none):
            direction, color (max 1), intensity, angular_size (radius of the half-maximum disk).

        intensity * color = irradiance (given to a surface facing it) / pi
        It should replace exactly what was originally in the image.
    """

    img = np.asarray(equirect_rgb, dtype=np.float32)
    H, W = img.shape[:2]
    L = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)

    y, x = np.unravel_index(np.argmax(L), L.shape)
    lit = L[L > 0]
    if not lit.size or L[y, x] < min_contrast * float(np.median(lit)):
        return img, None

    phi = ((np.arange(W) + 0.5) / W - 0.5) * (2.0 * np.pi)
    el = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
    cos_sep = np.cos(el)[:, None] * np.cos(el[y]) * np.cos(phi[None, :] - phi[x]) + np.sin(el)[:, None] * np.sin(el[y])
    sep = np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0)))

    disk = sep < radius_deg
    sky = np.median(img[(sep >= radius_deg) & (sep < 1.5 * radius_deg)], axis=0)
    excess = np.clip(img - sky, 0.0, None) * disk[..., None]

    dw = (np.cos(el) * (2.0 * np.pi / W) * (np.pi / H))[:, None]
    rgb = (excess * dw[..., None]).sum((0, 1)) / np.pi
    intensity = float(rgb.max())

    # Centroid of the excess = direction
    e = excess.sum(-1) * dw

    d = np.stack([
        np.cos(el)[:, None] * np.sin(phi),
        np.broadcast_to(np.sin(el)[:, None], (H, W)),
        np.cos(el)[:, None] * np.cos(phi)
    ], -1)

    c = (d * e[..., None]).sum((0, 1))
    c /= np.linalg.norm(c)

    half = excess.sum(-1) >= 0.5 * excess.sum(-1).max()
    radius = float(np.sqrt((dw * half).sum() / np.pi))  # radius of the disk > half its peak

    out = img.copy()
    out[disk] = np.minimum(img[disk], sky)

    sun = Sun(
        azimuth=float(np.degrees(np.arctan2(c[0], c[2]))),
        elevation=float(np.degrees(np.arcsin(c[1]))),
        intensity=intensity,
        angular_size=radius,
        color=rgb / max(intensity, 1e-12)
    )

    return out, sun

