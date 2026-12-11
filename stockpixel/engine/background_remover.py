"""Offline precision background removal for flat-color artwork.

Four modes are supported:

* **Smart** learns the background color from the whole image plus its border ring
  and measures the real JPEG/anti-aliasing spread. When that color is a major
  subject color too (low overall coverage), only border-connected parts of the
  color cluster are removed so large motif shapes survive.
* **Pure white** skips color learning entirely and treats near-white pixels as the
  background. It is faster and more accurate for genuinely white source images.
* **AI Subject** runs a small CPU matting model (MODNet, guided refinement)
  for photographic subjects; patterns/artwork must not use it.
* **Auto** routes photographic single-subject images to AI and everything
  else (flat artwork, patterns, wreaths) to the deterministic engine.

The deterministic alpha mask is derived from the measured color distance
instead of a global blur, so solid artwork stays 100% opaque and only true
edges receive anti-aliased transparency. A watershed assignment then claims
the uncertain near-background band for foreground/background along real
image gradients, enclosed holes are classified by size and color distance
(cream envelope interiors fill opaque; wreath centers stay transparent),
and subject interiors are solidified to full opacity. GrabCut was
deliberately removed: its global color model destroys flat artwork whose
subject colors share tones with the background.
"""

from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from stockpixel.config import BG_MODE_AI, BG_MODE_AUTO, BG_MODE_PURE_WHITE, BG_MODE_SMART
from stockpixel.engine import ai_matting
from stockpixel.utils.logger import logger

# Higher than the old 1600 px cap: a 4x upscale of the mask created a wide,
# washed-out alpha band on large 6720 px artwork. 3200 px keeps memory low
# (~120 MB for Lab data) while preserving crisp edges.
MAX_SEGMENTATION_DIMENSION = 3200

BORDER_BAND_MAX = 12
DETECTION_SAMPLE_SIZE = 256
DETECTION_COLOR_BIN_SIZE = 8
DETECTION_CLUSTER_DISTANCE = 14.0
INITIAL_BACKGROUND_DISTANCE = 24.0
MIN_BACKGROUND_RADIUS = 8.0
MAX_BACKGROUND_RADIUS = 18.0
BASE_EDGE_FACTOR = 0.8
MAX_BASE_EDGE = 10.0
SOFTNESS_BASE = 0.7
SOFTNESS_PER_FEATHER = 0.35
PURE_WHITE_RGB = (255, 255, 255)
PURE_WHITE_RADIUS_FACTOR = 0.5
# Images exported from vector tools often already contain a real alpha matte.
# When a meaningful part of the image is transparent, that matte is authoritative:
# color clustering must not delete large opaque motif colors (e.g. mint leaves).
ALPHA_MATTE_MIN_TRANSPARENT_SHARE = 0.02
ALPHA_MATTE_MIN_OPAQUE_SHARE = 0.10
# Pixelcut treats fully transparent pixels that carry black RGB (common in vector
# exports) as solid black artwork rather than as see-through background.
NEAR_BLACK_RGB_MAX = 12
BLACK_HOLE_FILL_SHARE = 0.80
# A low-coverage background means the detected color is also used heavily inside
# the artwork (e.g. dark olive leaves on a dark olive seamless background). In
# that case global color removal is destructive: restrict transparency to the
# background regions connected to the image border.
AMBIGUOUS_BACKGROUND_COVERAGE_MAX = 0.50
AMBIGUOUS_RADIUS_FACTOR = 0.65
# Enclosed near-background components (holes/gaps inside the foreground):
# a mean OpenCV-Lab distance at or above max(HOLE_MEAN_MIN_DISTANCE,
# HOLE_MEAN_RADIUS_FRACTION * radius) reads as subject interior (tinted
# petals, cream envelope, fruit highlights) and fills opaque; below it
# reads as genuine background pocket (pattern gaps, wreath centers) and
# stays transparent. Tiny pinholes always fill (mottling).
HOLE_MEAN_MIN_DISTANCE = 3.0
HOLE_MEAN_RADIUS_FRACTION = 0.45
PINHOLE_FRACTION = 0.0002
# Pure-white mode only: drop shadows around a colored subject sit just outside
# the white radius as a border-connected band of low-chroma pixels (warm gray
# from bounce light, not pure neutral). The band is not deleted outright:
# its alpha is set to zero so no shadow remains on any background, instead of
# a solid white halo. Chromatic
# subjects (the pure-white use case) sit far above the chroma ceiling;
# white-on-white artwork belongs in Smart mode.
SHADOW_MAX_DISTANCE = 120.0  # OpenCV Lab units (L scaled 0-255)
SHADOW_MAX_CHROMA = 32
SHADOW_ALPHA_KEEP = 0.0  # shadows are removed outright (Pixelcut parity)
# Tier 2: the darker warm shadow core hugging the subject (bounce-light tint
# pushes chroma and distance well past tier 1). Only pixels within a short
# spatial distance of the confident subject core qualify, which keeps pale
# artwork interiors safe.
SHADOW_TIER2_MAX_DISTANCE = 200.0
SHADOW_TIER2_MAX_CHROMA = 64
SHADOW_CORE_MIN_CHROMA = 80
SHADOW_TIER2_MAX_SPATIAL = 28.0


def detect_background_color(
    image: Image.Image, mode: str = BG_MODE_SMART
) -> Tuple[int, int, int]:
    """Finds the background color for the requested removal mode.

    Smart mode scores every quantized color by how much of the whole image and
    of the border ring it explains. Using both signals prevents a large leaf or
    flower that touches the edge from being mistaken for the background — the
    failure mode of border-only detection. Pure-white mode returns a fixed
    color without inspecting the image.

    Args:
        image: Source PIL image.
        mode: ``BG_MODE_SMART`` or ``BG_MODE_PURE_WHITE``.

    Returns:
        Tuple[int, int, int]: Background RGB color.
    """
    if mode == BG_MODE_PURE_WHITE:
        logger.info("Pure-white mode: using fixed background color (255, 255, 255)")
        return PURE_WHITE_RGB

    small = image.convert("RGB")
    small.thumbnail((DETECTION_SAMPLE_SIZE, DETECTION_SAMPLE_SIZE))
    arr = np.asarray(small, dtype=np.uint8)
    height, width = arr.shape[:2]
    band = max(1, min(BORDER_BAND_MAX, min(height, width) // 16))

    bins = (arr // DETECTION_COLOR_BIN_SIZE) * DETECTION_COLOR_BIN_SIZE + (
        DETECTION_COLOR_BIN_SIZE // 2
    )
    border = np.concatenate(
        [
            bins[:band].reshape(-1, 3),
            bins[-band:].reshape(-1, 3),
            bins[:, :band].reshape(-1, 3),
            bins[:, -band:].reshape(-1, 3),
        ],
        axis=0,
    )

    colors, counts = np.unique(bins.reshape(-1, 3), axis=0, return_counts=True)
    border_colors, border_counts = np.unique(border, axis=0, return_counts=True)

    lab_colors = _rgb_to_lab(colors)
    lab_border = _rgb_to_lab(border_colors)

    best_score = -1.0
    best_index = 0
    for index in range(len(colors)):
        whole_distance = np.linalg.norm(lab_colors - lab_colors[index], axis=1)
        border_distance = np.linalg.norm(lab_border - lab_colors[index], axis=1)
        whole_share = float(counts[whole_distance <= DETECTION_CLUSTER_DISTANCE].sum()) / float(
            counts.sum()
        )
        border_share = float(
            border_counts[border_distance <= DETECTION_CLUSTER_DISTANCE].sum()
        ) / float(border_counts.sum())
        score = whole_share + border_share
        if score > best_score:
            best_score = score
            best_index = index

    center_lab = lab_colors[best_index]
    cluster_distances = np.linalg.norm(lab_colors - center_lab, axis=1)
    cluster_colors = colors[cluster_distances <= DETECTION_CLUSTER_DISTANCE]

    mask = np.zeros(arr.shape[:2], dtype=bool)
    for color in cluster_colors:
        mask |= np.all(bins == color, axis=2)
    if not np.any(mask):
        mask = np.ones(arr.shape[:2], dtype=bool)

    color = tuple(int(v) for v in np.median(arr[mask], axis=0))
    logger.info(
        f"Detected background color: {color} "
        f"(coverage score={best_score:.2f}, mode={mode})"
    )
    return color


def _has_meaningful_alpha(existing_alpha: Optional[np.ndarray]) -> bool:
    """Returns True when the source already carries a usable alpha matte."""
    if existing_alpha is None:
        return False
    transparent_share = float((existing_alpha == 0).mean())
    opaque_share = float((existing_alpha == 255).mean())
    return (
        transparent_share >= ALPHA_MATTE_MIN_TRANSPARENT_SHARE
        and opaque_share >= ALPHA_MATTE_MIN_OPAQUE_SHARE
    )


def _refine_existing_alpha(existing_alpha: np.ndarray) -> np.ndarray:
    """Cleans a source alpha matte without changing which regions are solid."""
    alpha = existing_alpha.astype(np.uint8).copy()
    alpha[alpha <= 16] = 0
    alpha[alpha >= 240] = 255
    return alpha


def _detection_rgb(image: Image.Image, has_alpha: bool) -> Image.Image:
    """Composites transparent pixels over white before color detection.

    Transparent PNGs frequently store black RGB under fully transparent pixels.
    Feeding those values to the color detector would make black compete with the
    real background color.
    """
    if not has_alpha:
        return image.convert("RGB")
    base = Image.new("RGBA", image.size, (255, 255, 255, 255))
    return Image.alpha_composite(base, image.convert("RGBA")).convert("RGB")


def _border_connected_mask(mask: np.ndarray) -> np.ndarray:
    """Returns only components of ``mask`` that touch an image border."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(mask.shape, dtype=bool)

    border_ids = np.unique(
        np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]))
    )
    border_ids = border_ids[border_ids != 0]
    lookup = np.zeros(count, dtype=bool)
    lookup[border_ids] = True
    return lookup[labels]


def _seed_connected_mask(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Components of ``mask`` that contain at least one seed pixel.

    Unlike border connectivity, enclosed background pockets (e.g. the hole
    inside a petal-photo frame) still qualify, so their surrounding shadow
    band is treated the same as outer shadows.
    """
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(mask.shape, dtype=bool)
    seed_ids = np.unique(labels[seed & mask])
    seed_ids = seed_ids[seed_ids != 0]
    lookup = np.zeros(count, dtype=bool)
    lookup[seed_ids] = True
    return lookup[labels]


def _rgb_to_lab(colors: np.ndarray) -> np.ndarray:
    """Converts an (N, 3) uint8 RGB array to float32 Lab values."""
    contiguous = np.ascontiguousarray(colors.astype(np.uint8)).reshape(-1, 1, 3)
    return cv2.cvtColor(contiguous, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


def _estimate_background_radius(
    distance: np.ndarray, tolerance: int, mode: str = BG_MODE_SMART
) -> float:
    """Measures how far the real background color spreads in Lab space.

    JPEG compression and anti-aliasing create several near-background shades. A
    fixed threshold either leaves cream haze or eats pale artwork. The 99.5th
    percentile of the whole near-background cluster captures the real spread
    while a tighter upper bound keeps the partial-alpha band small on textured
    artwork.

    Args:
        distance: Lab distance map from the detected background color.
        tolerance: Upper bound from the UI slider.
        mode: Removal mode selecting smart or fixed-white estimation.

    Returns:
        float: Background cluster radius in Lab units.
    """
    tolerance_radius = max(1.0, float(tolerance))
    if mode == BG_MODE_PURE_WHITE:
        return min(
            tolerance_radius,
            max(MIN_BACKGROUND_RADIUS, tolerance_radius * PURE_WHITE_RADIUS_FACTOR),
        )

    # Measure the whole near-background cluster, not just the border ring. On
    # seamless patterns the border can be dominated by motif colors; the full
    # distribution captures the true JPEG/anti-alias spread of the background.
    core = distance[distance <= INITIAL_BACKGROUND_DISTANCE]
    radius = (
        float(np.percentile(core, 99.5) + 2.0)
        if core.size
        else MIN_BACKGROUND_RADIUS
    )
    radius = min(MAX_BACKGROUND_RADIUS, max(MIN_BACKGROUND_RADIUS, radius))
    return min(radius, tolerance_radius)


def _enclosed_fill_lookup(
    labels: np.ndarray,
    count: int,
    distance: np.ndarray,
    mean_threshold: float,
    force_fill: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Classifies enclosed components for seed/hole filling (vectorized).

    Returns ``(fill_lookup, bg_lookup)`` indexed by component label. A
    component fills (becomes foreground) when its mean Lab distance to the
    background color is subject-like, when it is a pinhole, or when forced
    (ambiguous same-color motifs); otherwise it stays background.
    """
    areas = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    sums = np.bincount(labels.ravel(), weights=distance.ravel(), minlength=count)
    means = sums / np.maximum(areas, 1.0)
    border_ids = np.unique(
        np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]))
    )
    enclosed = np.ones(count, dtype=bool)
    enclosed[0] = False
    enclosed[border_ids] = False
    pinhole = max(16.0, PINHOLE_FRACTION * float(distance.size))
    fill = enclosed & (
        (means >= mean_threshold) | (areas <= pinhole) | bool(force_fill)
    )
    return fill, enclosed & ~fill


def _structural_fg_mask(
    small_rgb: np.ndarray,
    distance: np.ndarray,
    radius: float,
    edge_width: float,
    alpha_dist: np.ndarray,
    ambiguous_background: bool,
) -> Optional[np.ndarray]:
    """Assigns the uncertain near-background band via seeded watershed.

    Confident background seeds are tight-core pixels connected to the
    border; confident foreground seeds are pixels past the distance ramp.
    Enclosed near-background components are seeded by the hole rule
    (tinted interiors foreground, pure-background pockets background), so
    pattern gaps and wreath centers stay transparent while pale petals,
    cream subjects and highlights become solid foreground. Returns None
    when seeding is impossible (caller falls back to distance alpha).
    """
    bg_seed = _border_connected_mask(distance <= radius * 0.55)
    fg_seed = distance >= radius + edge_width

    core = distance <= radius
    fill_mask = np.zeros(distance.shape, dtype=bool)
    mean_threshold = max(HOLE_MEAN_MIN_DISTANCE, HOLE_MEAN_RADIUS_FRACTION * radius)
    count, labels = cv2.connectedComponents(core.astype(np.uint8), connectivity=8)
    if count > 2:
        fill_lookup, bg_lookup = _enclosed_fill_lookup(
            labels, count, distance, mean_threshold, force_fill=ambiguous_background
        )
        fill_mask = fill_lookup[labels]
        fg_seed |= fill_mask
        bg_seed |= bg_lookup[labels]

    fg_seed &= ~bg_seed
    if not np.any(fg_seed) or not np.any(bg_seed):
        return None

    markers = np.zeros(distance.shape, dtype=np.int32)
    markers[bg_seed] = 1
    markers[fg_seed] = 2
    try:
        cv2.watershed(small_rgb, markers)
    except cv2.error:
        return None

    fg_mask = markers == 2
    fg_mask |= (markers == -1) & (alpha_dist >= 0.5)

    # Post-pass: enclosed regions the watershed still assigned to
    # background but which read as subject interior by color/size.
    count2, labels2 = cv2.connectedComponents((~fg_mask).astype(np.uint8), connectivity=8)
    if count2 > 2:
        fill_lookup2, _ = _enclosed_fill_lookup(labels2, count2, distance, mean_threshold)
        post_fill = fill_lookup2[labels2]
        fg_mask |= post_fill
        fill_mask |= post_fill
    return fg_mask, fill_mask


def _looks_like_photo(
    small_rgb: np.ndarray, distance: np.ndarray, radius: float, edge_width: float
) -> bool:
    """Heuristic router: single textured subject vs flat artwork/patterns.

    Photographic images have one dominant foreground component, lots of
    fine gradient texture everywhere, and comparatively little flat
    background-color coverage. Patterns, wreaths and flat illustrations
    fail at least one test and stay on the deterministic engine, where
    portrait-matting models are known to hallucinate.
    """
    fg_core = distance >= radius + edge_width
    fg_total = int(np.count_nonzero(fg_core))
    if fg_total < 0.02 * distance.size or fg_total > 0.92 * distance.size:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(
        fg_core.astype(np.uint8), connectivity=8
    )
    if len(stats) <= 1:
        return False
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    significant = areas >= max(64.0, 0.0005 * distance.size)
    if not np.any(significant):
        return False
    largest_share = float(areas.max()) / float(fg_total)
    if largest_share < 0.60 or int(np.count_nonzero(significant)) > 10:
        return False
    if float(np.count_nonzero(distance <= radius)) / float(distance.size) >= 0.65:
        return False
    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_coverage = float(np.count_nonzero(np.hypot(gx, gy) > 80.0)) / float(distance.size)
    return grad_coverage >= 0.10


def remove_background(
    image: Image.Image,
    tolerance: int = 32,
    feather: int = 2,
    use_grabcut: bool = False,
    mode: str = BG_MODE_SMART,
) -> Image.Image:
    """Removes the selected background and returns a full-resolution RGBA image.

    Every pixel inside the measured background-color cluster becomes transparent,
    including gaps enclosed inside a seamless pattern. If smart mode detects that
    the background color is also a large part of the artwork, only the
    border-connected part of that cluster is removed so same-color motifs survive.
    Every distinct subject color remains fully opaque; alpha is applied only
    across the narrow anti-aliased boundary. A source image that already contains
    a meaningful alpha matte is preserved instead of being re-segmented by color.
    ``use_grabcut`` is kept for API compatibility and is ignored.

    Args:
        image: Source PIL image (RGB/RGBA).
        tolerance: Upper bound for the measured background color radius (0-100).
        feather: Edge softness (0-6). 2 is the balanced default.
        use_grabcut: Deprecated, ignored.
        mode: ``BG_MODE_SMART``, ``BG_MODE_PURE_WHITE``, ``BG_MODE_AI`` or
        ``BG_MODE_AUTO`` (AI for photos, Auto routes per image).

    Returns:
        Image.Image: RGBA image with a transparent background.
    """
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    original_rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    original_rgb = original_rgba[:, :, :3]
    existing_alpha = original_rgba[:, :, 3] if has_alpha else None
    height, width = original_rgb.shape[:2]

    effective_mode = mode if mode == BG_MODE_PURE_WHITE else BG_MODE_SMART

    # A source that already contains a real alpha matte is authoritative. Color
    # clustering would otherwise erase large flat motif colors (mint leaves,
    # cream fills) that are part of the artwork, not the surrounding background.
    if effective_mode == BG_MODE_SMART and _has_meaningful_alpha(existing_alpha):
        refined_alpha = _refine_existing_alpha(existing_alpha)
        filled_black = 0
        transparent_mask = refined_alpha == 0
        if np.any(transparent_mask):
            near_black = np.max(original_rgb, axis=2) <= NEAR_BLACK_RGB_MAX
            black_holes = transparent_mask & near_black
            if (
                np.count_nonzero(black_holes) / np.count_nonzero(transparent_mask)
                >= BLACK_HOLE_FILL_SHARE
            ):
                refined_alpha[black_holes] = 255
                filled_black = int(np.count_nonzero(black_holes))
        result = Image.fromarray(np.dstack((original_rgb, refined_alpha)), mode="RGBA")
        logger.info(
            f"Preserved source alpha matte: {width}x{height}, "
            f"transparent_pixels={int(np.count_nonzero(refined_alpha == 0))}, "
            f"filled_black_holes={filled_black}"
        )
        return result

    scale = min(1.0, MAX_SEGMENTATION_DIMENSION / max(height, width))
    work_w = max(1, round(width * scale))
    work_h = max(1, round(height * scale))
    small_rgb = (
        cv2.resize(original_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else original_rgb
    )

    bg_color = detect_background_color(
        _detection_rgb(image, has_alpha), mode=effective_mode
    )
    bg_lab = cv2.cvtColor(np.uint8([[bg_color]]), cv2.COLOR_RGB2LAB)[0, 0].astype(
        np.float32
    )
    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    distance = np.linalg.norm(lab - bg_lab, axis=2)
    del lab

    radius = _estimate_background_radius(distance, tolerance, mode=effective_mode)

    # When the learned color covers only a small part of the image, it is also a
    # major motif color. Removing every matching pixel would delete the artwork,
    # so use a tighter core and keep only border-connected background regions.
    ambiguous_background = False
    if effective_mode == BG_MODE_SMART:
        coverage = float(np.count_nonzero(distance <= radius)) / float(distance.size)
        ambiguous_background = coverage < AMBIGUOUS_BACKGROUND_COVERAGE_MAX
        if ambiguous_background:
            radius = max(1.0, radius * AMBIGUOUS_RADIUS_FACTOR)

    # Smoothstep over a narrow band gives clean anti-aliased edges without the
    # global Gaussian blur that previously made most of the artwork semi-transparent.
    base_edge = max(6.0, min(MAX_BASE_EDGE, radius * BASE_EDGE_FACTOR))
    clamped_feather = max(0.0, min(6.0, float(feather)))
    if effective_mode == BG_MODE_PURE_WHITE:
        softness = 0.5 + 0.25 * clamped_feather
    else:
        softness = SOFTNESS_BASE + SOFTNESS_PER_FEATHER * clamped_feather
    edge_width = max(1.0, base_edge * softness)
    ramp = np.clip((distance - radius) / edge_width, 0.0, 1.0)
    alpha_small = (ramp * ramp * (3.0 - 2.0 * ramp)).astype(np.float32)
    alpha_dist = alpha_small

    # Route selection: AI matting only for photographic subjects (explicit
    # AI mode, or Auto's conservative photo heuristic). Anything AI-shaped
    # that fails (missing model, degenerate matte) falls back below.
    route = "deterministic"
    structural_mask: Optional[np.ndarray] = None
    structural_fill: Optional[np.ndarray] = None
    if mode in (BG_MODE_AI, BG_MODE_AUTO):
        use_ai = mode == BG_MODE_AI or _looks_like_photo(
            small_rgb, distance, radius, edge_width
        )
        if mode == BG_MODE_AUTO:
            logger.info(f"Auto route: photo={use_ai}")
        if use_ai:
            try:
                candidate = ai_matting.predict_alpha(
                    small_rgb, feather=int(clamped_feather)
                )
                # Safety net: a matte that misses most confident-subject
                # pixels is hallucinating/empty for this image; fall back.
                fg_core = distance >= radius + edge_width
                if int(np.count_nonzero(fg_core)) >= 0.001 * distance.size:
                    recall = float(np.mean(candidate[fg_core] > 0.5))
                    if recall < 0.5:
                        raise ValueError(
                            f"AI matte misses confident subject (recall={recall:.2f})"
                        )
                alpha_small = candidate
                route = "ai"
            except Exception as exc:
                logger.warning(f"AI matting unavailable ({exc}); using artwork engine")

    if route != "ai":
        structural = _structural_fg_mask(
            small_rgb, distance, radius, edge_width, alpha_dist, ambiguous_background
        )
        if structural is not None:
            structural_mask, structural_fill = structural
            # Conservative overlay on the distance alpha: solidify only
            # watershed-foreground interiors whose color is subject-like
            # (past the bg radius, or in a classified fill component), and
            # clear only watershed-background interiors in the uncertain
            # band. Confident distance decisions are never overridden,
            # which keeps gradient/photo backgrounds at baseline behavior.
            fg_u8 = structural_mask.astype(np.uint8)
            depth_in = cv2.distanceTransform(fg_u8, cv2.DIST_L2, 5)
            solid = (
                structural_mask
                & (depth_in > 2.0)
                & ((distance >= radius) | structural_fill)
            )
            alpha_small[solid] = 1.0
            depth_out = cv2.distanceTransform(1 - fg_u8, cv2.DIST_L2, 5)
            clear = (
                (~structural_mask)
                & (depth_out > 2.0)
                & (distance < radius + edge_width)
            )
            alpha_small[clear] = 0.0

    shadow_small = np.zeros(small_rgb.shape[:2], dtype=bool)
    if effective_mode == BG_MODE_PURE_WHITE:
        chroma = small_rgb.max(axis=2).astype(np.int16) - small_rgb.min(axis=2).astype(np.int16)
        shadow_candidate = (
            (chroma <= SHADOW_MAX_CHROMA)
            & (distance > radius)
            & (distance <= SHADOW_MAX_DISTANCE)
        )
        if np.any(shadow_candidate):
            connected = _seed_connected_mask(
                (distance <= radius) | shadow_candidate, distance <= radius
            )
            shadow_small = shadow_candidate & connected

        # Confident subject: far from white in Lab distance, or strongly
        # chromatic. (Ramp alpha alone cannot define this: shadow pixels
        # past the ramp also reach alpha 1.0.)
        core = (distance > SHADOW_TIER2_MAX_DISTANCE) | (
            (chroma > SHADOW_CORE_MIN_CHROMA) & (distance > radius)
        )
        if np.any(core):
            spatial_to_core = cv2.distanceTransform(
                np.where(core, 0, 255).astype(np.uint8), cv2.DIST_L2, 5
            )
            # Luminance ceiling keeps pale artwork edges (mean > 205) out of
            # tier 2; measured shadow bands sit well below it.
            tier2_candidate = (
                (chroma <= SHADOW_TIER2_MAX_CHROMA)
                & (distance > radius)
                & (distance <= SHADOW_TIER2_MAX_DISTANCE)
                & (spatial_to_core <= SHADOW_TIER2_MAX_SPATIAL)
                & (small_rgb.mean(axis=2) <= 205.0)
                & (~core)
            )
            if np.any(tier2_candidate):
                connected2 = _seed_connected_mask(
                    (distance <= radius) | tier2_candidate, distance <= radius
                )
                shadow_small |= tier2_candidate & connected2

        if np.any(shadow_small):
            alpha_small[shadow_small] *= SHADOW_ALPHA_KEEP

    if ambiguous_background and route != "ai":
        background_seed = distance <= radius
        border_background = _border_connected_mask(background_seed)
        alpha_small[~border_background] = 1.0

    if route == "ai":
        alpha = (
            cv2.resize(alpha_small, (width, height), interpolation=cv2.INTER_LINEAR)
            if scale < 1.0
            else alpha_small
        )
    elif structural_mask is not None:
        # Start from the upsampled distance/structural alpha, then
        # re-solidify subject interiors at full resolution so thin stems
        # are not diluted by alpha interpolation from the capped size.
        alpha = (
            cv2.resize(alpha_small, (width, height), interpolation=cv2.INTER_LINEAR)
            if scale < 1.0
            else alpha_small.copy()
        )
        fg_full = (
            cv2.resize(
                structural_mask.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            if scale < 1.0
            else structural_mask
        )
        cond_small = (distance >= radius) | structural_fill
        cond_full = (
            cv2.resize(
                cond_small.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            if scale < 1.0
            else cond_small
        )
        depth_full = cv2.distanceTransform(fg_full.astype(np.uint8), cv2.DIST_L2, 5)
        alpha[fg_full & (depth_full > 1.0) & cond_full] = 1.0
        if np.any(shadow_small):
            shadow_full = (
                cv2.resize(
                    shadow_small.astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                if scale < 1.0
                else shadow_small
            )
            alpha[shadow_full] *= SHADOW_ALPHA_KEEP
    else:
        alpha = (
            cv2.resize(alpha_small, (width, height), interpolation=cv2.INTER_LINEAR)
            if scale < 1.0
            else alpha_small
        )
    if existing_alpha is not None:
        alpha = np.minimum(alpha, existing_alpha.astype(np.float32) / 255.0)
    alpha_8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    # Decontaminate genuine edge pixels: propagate the nearest fully-opaque
    # subject color into the partial-alpha band so no white/cream halo remains
    # on dark or colored backgrounds (done in segmentation space).
    small_rgb_decontam = small_rgb.copy()
    # Only true subject-edge pixels (near an opaque seed, not shadow band)
    # get propagated color; far-away faint pixels keep their original RGB so
    # low-alpha background noise cannot inherit distant subject colors.
    edge_small = (alpha_small > 0.05) & (alpha_small < 0.95) & (~shadow_small)
    seed_small = alpha_small >= 0.95
    if np.any(edge_small) and np.any(seed_small):
        seed_src = np.where(seed_small, 0, 255).astype(np.uint8)
        spatial_dist, labels = cv2.distanceTransformWithLabels(
            seed_src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        edge_small &= spatial_dist <= 12.0
        _sh, _sw = seed_small.shape
        seed_coords = np.argwhere(seed_small)
        seed_flat = (seed_coords[:, 0] * _sw + seed_coords[:, 1]).astype(np.int64)
        seed_rgb = small_rgb.reshape(-1, 3)[seed_flat]
        nearest = seed_rgb[np.clip(labels.ravel() - 1, 0, len(seed_rgb) - 1)].reshape(
            _sh, _sw, 3
        )
        small_rgb_decontam[edge_small] = nearest[edge_small]

    output_rgb = original_rgb.copy()
    edge = (alpha > 0.05) & (alpha < 0.95)
    if np.any(edge):
        decontam_full = (
            cv2.resize(small_rgb_decontam, (width, height), interpolation=cv2.INTER_LINEAR)
            if scale < 1.0
            else small_rgb_decontam
        )
        output_rgb[edge] = decontam_full[edge]

    # Shadow pixels keep their original RGB: at ~12% alpha they composite as
    # a soft shadow on light backgrounds and stay near-invisible on dark ones.

    result = Image.fromarray(np.dstack((output_rgb, alpha_8)), mode="RGBA")
    logger.info(
        f"Background removed: {width}x{height}, mode={mode}, route={route}, "
        f"color={bg_color}, radius={radius:.1f}, edge={edge_width:.1f}, "
        f"ambiguous_color={ambiguous_background}, "
        f"transparent_pixels={int(np.count_nonzero(alpha_8 == 0))}, "
        f"shadow_pixels={int(np.count_nonzero(shadow_small))}"
    )
    return result
