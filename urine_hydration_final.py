"""
Urine Hydration Analysis System
EGBI 443 Image Processing in Medicine - Final Project

A patient uploads photos of a urine sample. The system checks photo quality,
calibrates the color, finds the urine region, measures its color, and classifies
hydration status. Results are tracked throughout the day.

Sections
    0. Settings
    1. Image loading and quality check
    2. Color calibration (white card white balance)
    3. Orientation and urine segmentation
    4. Color feature extraction
    5. Hydration classification (Armstrong level + color category)
    6. Daily hydration tracking (log + timeline + distribution)
    7. User interface (Streamlit web app)
    Demo / test functions + main

How to run the APP (VS Code terminal, needs: pip install streamlit):
    streamlit run urine_hydration.py

How to run the demos (VS Code terminal or notebook %run):
    python urine_hydration.py                -> demo on generated sample images
    python urine_hydration.py my_photo.jpg   -> run on your own photo(s)
"""

import os
import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# >>> YOUR INPUT: PASTE YOUR PHOTO OR FOLDER PATH HERE <<<
# =============================================================================
# - One photo  : INPUT_PATH = r"C:\Users\you\Desktop\urine\365.jpg"
# - A folder   : INPUT_PATH = r"C:\Users\you\Desktop\urine"
#                (all .jpg / .png photos inside it are used)
# - Leave empty ("") to run the demos on generated sample images.
# Keep the r before the quotes: it makes Windows backslashes work.
INPUT_PATH = r""

# A folder may contain hundreds of photos. All of them are processed in the
# batch summary, but only this many are drawn in each result figure.
MAX_PHOTOS_IN_FIGURE = 6


# =============================================================================
# SECTION 0 - SETTINGS
# All tunable values in one place.
# =============================================================================

# ---------- Image loading ----------
# Phone photos are large (e.g. 4000x3000). We resize so the longest side
# is this many pixels. This keeps processing fast AND makes thresholds
# (like blur score) consistent between different cameras.
MAX_IMAGE_SIZE = 1000

# ---------- Dataset frame removal ----------
# Dataset photos have a thin colored frame around them. A border line is
# treated as frame if its color is within this distance of the outermost
# line's color.
FRAME_COLOR_TOLERANCE = 40
# Fraction of edge pixels that must share one color to count as a frame.
FRAME_MIN_UNIFORMITY = 0.90
# Never crop more than this fraction of the image from one side.
FRAME_MAX_RATIO = 0.05
# Extra pixels removed after the frame (anti-aliased edge).
FRAME_SAFETY_MARGIN = 3

# ---------- Quality check: blur ----------
# Variance of the Laplacian, measured in a grid of tiles. The score is the
# 90th percentile over tiles (= how sharp the most detailed areas are).
# Re-tune BLUR_THRESHOLD once the full dataset is available.
BLUR_GRID = 8
BLUR_THRESHOLD = 30.0

# ---------- Quality check: exposure ----------
# Mean grayscale brightness (0-255) must be inside this range.
MIN_BRIGHTNESS = 50
MAX_BRIGHTNESS = 210

# A pixel is "clipped" if it is almost pure black or pure white.
DARK_PIXEL_VALUE = 10
BRIGHT_PIXEL_VALUE = 245
# If more than this fraction of pixels is clipped, the photo is rejected.
MAX_CLIPPED_RATIO = 0.30

# ---------- Quality check: glare ----------
# Glare = very bright (high V) and almost colorless (low S) pixels in HSV.
GLARE_V_MIN = 240
GLARE_S_MAX = 30
# If more than this fraction of the checked region is glare, warn the user.
MAX_GLARE_RATIO = 0.05

# ---------- Color calibration (white reference card) ----------
# The user places a plain WHITE card (e.g. white paper) next to the cup.
# Card pixels are bright (high V) and have little color (low S) in HSV.
# S max is not very strict, because under a yellow room lamp the white
# card itself looks slightly yellow.
CARD_S_MAX = 90
CARD_V_MIN = 150
# The card must cover between these fractions of the image to be accepted.
CARD_MIN_AREA_RATIO = 0.01
CARD_MAX_AREA_RATIO = 0.50
# At least this fraction of the region must be white pixels (a solid card,
# not just a white outline such as the rim of a cup).
CARD_MIN_FILL_RATIO = 0.85
# Pixels shrunk away from the card border (avoids shadows / edges).
CARD_ERODE_SIZE = 15
# Neutral-background reference (used when there is no card):
# pixels of the wall / tissue / table that are almost colorless.
NEUTRAL_S_MAX = 40
NEUTRAL_V_MIN = 60
NEUTRAL_V_MAX = 245          # brighter pixels are glare / clipped, excluded
NEUTRAL_MIN_RATIO = 0.05     # need at least 5% of the image to be neutral
# After calibration, the white card will have this value in every channel.
# 230 (not 255) leaves headroom so bright colors do not clip.
WHITE_TARGET = 230
# If any card channel is above this, the card is over-exposed (clipped)
# and its true color cannot be measured reliably.
CARD_CLIPPED_VALUE = 250

# ---------- Segmentation: lid / orientation ----------
# The urine cup has a bright yellow lid: yellow hue, very saturated, bright.
# (OpenCV hue is 0-180.) Measured on real photos: lid hue is 26-27, while
# concentrated (orange-yellow) urine is 13-21 -> a narrow hue range keeps
# saturated urine from being mistaken for the lid.
LID_H_MIN, LID_H_MAX = 24, 34
LID_S_MIN = 170
LID_V_MIN = 170
LID_MIN_AREA_RATIO = 0.005

# ---------- Segmentation: liquid region ----------
# Only the central part of the cup width is used (avoids the cup walls,
# where reflections and refraction distort the color).
STRIP_MARGIN = 0.20             # skip 20% of the lid width on each side
# Window (fraction of image height) used to compare above / below a row.
PROFILE_WINDOW = 0.04
# Minimum yellowness jump (Lab b*) to accept a liquid surface.
MIN_SURFACE_JUMP = 5.0
# Marker text on the cup is dark AND blue/black (not yellow). Dark urine is
# dark but yellow-orange, so both conditions are needed to tell them apart.
TEXT_DARK_VALUE = 90
TEXT_MAX_YELLOWNESS = 5         # Lab b* below this = not yellow
# Max distance (pixels) to snap the surface to a Hough line.
HOUGH_SNAP_DISTANCE = 12
# Pixels removed inside the liquid region at top/bottom (meniscus, cup base).
LIQUID_INNER_MARGIN = 0.10

# ---------- Classification: Armstrong urine color chart ----------
# Approximate RGB of the 8 Armstrong chart levels (1 = very pale, 8 = brown).
# The printed chart has no official RGB values; these approximations can be
# refined later using the labeled dataset.
ARMSTRONG_CHART_RGB = {
    1: (250, 248, 215),
    2: (248, 240, 175),
    3: (245, 228, 135),
    4: (240, 210, 95),
    5: (228, 188, 65),
    6: (210, 160, 45),
    7: (185, 130, 35),
    8: (150, 95, 25),
}
# Hydration status for each Armstrong level.
HYDRATION_STATUS = {
    1: "Hydrated", 2: "Hydrated", 3: "Hydrated",
    4: "Mildly dehydrated", 5: "Mildly dehydrated",
    6: "Dehydrated", 7: "Dehydrated", 8: "Dehydrated",
}
# Weight of lightness (L*) in the color distance. With a white card the
# brightness is calibrated, so L* is trusted fully. Without a card only the
# color balance is corrected, so L* is trusted less.
L_WEIGHT_WITH_CARD = 1.0
L_WEIGHT_WITHOUT_CARD = 0.3

# ---------- Classification: color category (extends beyond the chart) ----
# The Armstrong chart only covers pale yellow -> brown-amber (Lab hue angle
# about 107 deg down to 70 deg). Darker / redder urine goes past level 8.
# Color categories use the Lab hue angle (90 = yellow, lower = more orange/red)
# and lightness L*. Each entry: (name, min hue, max hue, note).
# Checked in order; the first matching row is used.
COLORLESS_CHROMA = 12          # below this chroma the urine is almost colorless
DARK_LIGHTNESS = 50            # L* below this counts as "dark"
COLOR_CATEGORIES = [
    ("Green / blue",       115, 360, "Unusual color - can come from food dyes, some medicines or infection"),
    ("Pale straw",          97, 115, "Normal pale color"),
    ("Yellow",              85,  97, "Normal yellow color"),
    ("Amber",               68,  85, "Concentrated urine - drink more water"),
    ("Orange-brown",        45,  68, "Very concentrated - severe dehydration likely; can also be caused "
                                     "by some medicines or liver problems if it persists"),
    ("Red / reddish brown",  0,  45, "Not typical for dehydration - can be caused by blood, beetroot or "
                                     "medicines. See a doctor if it persists"),
]
# Categories that should be shown as a warning in the result.
CONCERNING_CATEGORIES = {"Green / blue", "Red / reddish brown"}
# Past the chart: sample hue this many degrees below chart level 8.
BEYOND_CHART_HUE_MARGIN = 8

# ---------- Daily tracking ----------
# Every analysed photo is added to this CSV file (opens in Excel).
LOG_PATH = "hydration_log.csv"
# Parts of the day used for the distribution chart: (name, start hour, end hour)
DAY_PERIODS = [
    ("Night", 0, 6),
    ("Morning", 6, 12),
    ("Afternoon", 12, 18),
    ("Evening", 18, 24),
]
# Folder used by the app for the log files (one log file per user).
# Uploaded photos are NOT kept: each photo is deleted right after analysis.
APP_LOG_DIR = "logs"

# Colors used for the hydration statuses in charts.
STATUS_COLORS = {
    "Hydrated": "#4caf50",
    "Mildly dehydrated": "#ffb300",
    "Dehydrated": "#e53935",
}


# =============================================================================
# SECTION 1 - IMAGE LOADING AND QUALITY CHECK
# =============================================================================

# ---------- 1a. Loading ----------

def load_image(path):
    """
    Load an image from disk in BGR format (OpenCV default).
    Raises an error with a clear message if the file cannot be read.
    """
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not load image: {path}. "
                         "Check the file name and location.")
    return img


def resize_image(img, max_size=MAX_IMAGE_SIZE):
    """
    Resize so the longest side equals max_size, keeping the aspect ratio.
    Small images are left unchanged (we never enlarge).
    """
    h, w = img.shape[:2]
    scale = max_size / max(h, w)
    if scale >= 1:
        return img
    new_size = (int(w * scale), int(h * scale))
    # INTER_AREA is the recommended interpolation for shrinking images
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def to_rgb(img):
    """Convert BGR (OpenCV) to RGB (Matplotlib) for correct display colors."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_gray(img):
    """Convert BGR to a single-channel grayscale image."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def remove_frame(img):
    """
    Remove a uniform colored frame around the photo (dataset annotation).

    1. Take the color of the outermost pixel lines (median of all 4 edges).
    2. If the edges are NOT uniform, the photo has no frame -> return as is.
    3. Otherwise step inward from each side while the line still has the
       frame color, then crop a few extra pixels for safety.
    4. A real frame is thin and present on all 4 sides. If the color goes
       on too far (plain background) or a side has none, do not crop.

    Also returns the frame color (BGR), which in the dataset equals the
    measured urine color - useful later for checking accuracy.
    """
    h, w = img.shape[:2]
    edges = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.float32)
    frame_color = np.median(edges, axis=0)

    close = np.linalg.norm(edges - frame_color, axis=1) < FRAME_COLOR_TOLERANCE
    if close.mean() < FRAME_MIN_UNIFORMITY:
        return img, None

    def is_frame_line(line):
        dist = np.linalg.norm(line.astype(np.float32) - frame_color, axis=1)
        return np.median(dist) < FRAME_COLOR_TOLERANCE

    max_h, max_w = int(h * FRAME_MAX_RATIO), int(w * FRAME_MAX_RATIO)
    top = 0
    while top < max_h and is_frame_line(img[top]):
        top += 1
    bottom = 0
    while bottom < max_h and is_frame_line(img[h - 1 - bottom]):
        bottom += 1
    left = 0
    while left < max_w and is_frame_line(img[:, left]):
        left += 1
    right = 0
    while right < max_w and is_frame_line(img[:, w - 1 - right]):
        right += 1

    # A real frame is thin. If the "frame" color continues up to the limit,
    # it is actually a plain background, not a frame -> do not crop.
    if top >= max_h or bottom >= max_h or left >= max_w or right >= max_w:
        return img, None
    if min(top, bottom, left, right) == 0:
        return img, None

    m = FRAME_SAFETY_MARGIN
    cropped = img[top + m: h - bottom - m, left + m: w - right - m]
    return cropped, frame_color


def prepare_image(path):
    """
    Load -> remove dataset frame -> resize.
    This is the entry point for the pipeline.
    """
    img = load_image(path)
    img, _ = remove_frame(img)
    return resize_image(img)


# ---------- 1b. Quality check ----------
# A blurry, too dark or over-exposed photo would give a wrong hydration result,
# so the system rejects it and tells the user why.

def check_blur(img):
    """
    Blur detection using the variance of the Laplacian, measured per tile.

    The Laplacian highlights rapid intensity changes (edges).
    - Sharp region  -> strong edges -> large spread of values -> high variance
    - Blurry region -> weak edges   -> values close to 0      -> low variance

    Real photos contain large plain areas (wall, tissue) that have no edges
    even when the photo is sharp. Measuring the whole image at once would
    wrongly call it blurry. So the image is split into a grid of tiles, the
    variance is computed in each tile, and the score is taken from the
    sharpest tiles (90th percentile). A photo is sharp if its most detailed
    areas (cup edge, text, liquid surface) are sharp.
    """
    gray = to_gray(img)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    h, w = gray.shape
    th, tw = h // BLUR_GRID, w // BLUR_GRID
    tile_scores = [
        laplacian[r * th:(r + 1) * th, c * tw:(c + 1) * tw].var()
        for r in range(BLUR_GRID) for c in range(BLUR_GRID)
    ]
    score = float(np.percentile(tile_scores, 90))
    passed = score >= BLUR_THRESHOLD
    return {
        "passed": bool(passed),
        "score": score,
        "message": "Sharp" if passed else "Image is blurry - hold the camera still and refocus",
    }


def check_exposure(img):
    """
    Exposure check using the grayscale histogram.

    1. Mean brightness must be in a reasonable range.
    2. The fraction of clipped pixels (pure black / pure white) must be small,
       because clipped pixels have lost their real color information.
    """
    gray = to_gray(img)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    total = hist.sum()

    mean_brightness = float(gray.mean())
    dark_ratio = hist[:DARK_PIXEL_VALUE + 1].sum() / total
    bright_ratio = hist[BRIGHT_PIXEL_VALUE:].sum() / total

    if mean_brightness < MIN_BRIGHTNESS or dark_ratio > MAX_CLIPPED_RATIO:
        passed, message = False, "Image is too dark - use better lighting"
    elif mean_brightness > MAX_BRIGHTNESS or bright_ratio > MAX_CLIPPED_RATIO:
        passed, message = False, "Image is over-exposed - avoid direct strong light"
    else:
        passed, message = True, "Good exposure"

    return {
        "passed": passed,
        "mean_brightness": mean_brightness,
        "dark_ratio": float(dark_ratio),
        "bright_ratio": float(bright_ratio),
        "histogram": hist,
        "message": message,
    }


def check_glare(img, mask=None):
    """
    Glare detection in HSV color space.

    Glare (light reflection) appears as pixels that are very bright (high V)
    but almost colorless (low S).

    mask: optional binary mask (255 = region to check). Later, in Section 3,
    we will pass the urine-region mask so that the white calibration card
    is NOT counted as glare. Without a mask the whole image is checked,
    so the result is only a warning, not a rejection.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    glare_map = ((v >= GLARE_V_MIN) & (s <= GLARE_S_MAX)).astype(np.uint8) * 255

    if mask is not None:
        glare_map = cv2.bitwise_and(glare_map, glare_map, mask=mask)
        region_size = np.count_nonzero(mask)
    else:
        region_size = glare_map.size

    glare_ratio = np.count_nonzero(glare_map) / max(region_size, 1)
    passed = glare_ratio <= MAX_GLARE_RATIO

    return {
        "passed": bool(passed),
        "glare_ratio": float(glare_ratio),
        "glare_map": glare_map,
        "message": "No significant glare" if passed else "Glare detected - change the angle to avoid reflections",
    }


def assess_quality(img):
    """
    Run all quality checks.
    Blur and exposure decide pass/fail. Glare (whole image) is a warning only.
    """
    blur = check_blur(img)
    exposure = check_exposure(img)
    glare = check_glare(img)

    passed = blur["passed"] and exposure["passed"]
    problems = [r["message"] for r in (blur, exposure) if not r["passed"]]
    warnings = [] if glare["passed"] else [glare["message"]]

    return {
        "passed": passed,
        "problems": problems,
        "warnings": warnings,
        "blur": blur,
        "exposure": exposure,
        "glare": glare,
    }


# =============================================================================
# SECTION 2 - COLOR CALIBRATION (WHITE BALANCE)
# =============================================================================
# Problem: the same urine looks more yellow under a warm lamp and more blue
# under fluorescent light. Color alone would then give a wrong result.
#
# Solution: a white reference card is photographed next to the sample.
# We know the card is truly white (R = G = B), so any color it shows in the
# photo comes from the lighting. We measure that color cast and remove it
# from the whole image (von Kries / diagonal white balance):
#
#     gain_c = WHITE_TARGET / card_color_c          for c in B, G, R
#     calibrated_c = original_c * gain_c
#
# If no card is found, we fall back to:
#   1. Neutral background - the wall / tissue / table is usually colorless,
#      so its tint also shows the lighting color cast.
#   2. Gray World - last resort, assumes the average scene color is gray.
#      Inaccurate for urine photos because the yellow urine biases the average.

def find_white_card(img):
    """
    Locate the white reference card.

    Steps:
      1. HSV threshold  -> bright, low-saturation pixels
      2. Morphology     -> opening removes small specks (e.g. glare dots),
                           closing fills small holes inside the card
      3. Contours       -> keep regions that are roughly a rectangle
                           (4-6 corners after polygon approximation), not
                           touching the image border (that would be the
                           background), solidly white inside (not just a
                           white outline), and choose the WHITEST one
                           (highest mean V) as the card
      4. Erosion        -> shrink the mask so only the clean center of the
                           card is used for measuring color

    Returns (card_mask, card_contour) or (None, None) if not found.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    candidate = ((s <= CARD_S_MAX) & (v >= CARD_V_MIN)).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_h, img_w = img.shape[:2]
    min_area = CARD_MIN_AREA_RATIO * img_h * img_w
    max_area = CARD_MAX_AREA_RATIO * img_h * img_w

    best = None
    best_brightness = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        # Reject regions touching the image border (usually background)
        x, y, w, h = cv2.boundingRect(cnt)
        if x <= 2 or y <= 2 or x + w >= img_w - 2 or y + h >= img_h - 2:
            continue

        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
        # A rectangle has 4 corners. Allow 4-6 for slightly bent paper.
        if not 4 <= len(approx) <= 6:
            continue

        # The card must be SOLID white inside, not only a white border
        region = np.zeros((img_h, img_w), np.uint8)
        cv2.drawContours(region, [cnt], -1, 255, thickness=-1)
        fill_ratio = cv2.mean(candidate, mask=region)[0] / 255
        if fill_ratio < CARD_MIN_FILL_RATIO:
            continue

        # Among valid candidates, the card is the whitest (brightest) one
        brightness = cv2.mean(v, mask=region)[0]
        if brightness > best_brightness:
            best, best_brightness = cnt, brightness

    if best is None:
        return None, None

    card_mask = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(card_mask, [best], -1, 255, thickness=-1)
    erode_kernel = np.ones((CARD_ERODE_SIZE, CARD_ERODE_SIZE), np.uint8)
    card_mask = cv2.erode(card_mask, erode_kernel)

    if np.count_nonzero(card_mask) == 0:
        return None, None
    return card_mask, best


def white_balance_with_card(img, card_mask):
    """
    Calibrate the image using the white card.
    The median is used instead of the mean so that a few dirty / shadow
    pixels on the card do not change the result.
    """
    card_pixels = img[card_mask > 0].astype(np.float32)   # shape (N, 3) in BGR
    card_color = np.median(card_pixels, axis=0)
    gains = WHITE_TARGET / np.maximum(card_color, 1.0)

    calibrated = img.astype(np.float32) * gains           # broadcast per channel
    calibrated = np.clip(calibrated, 0, 255).astype(np.uint8)
    return calibrated, card_color, gains


def find_neutral_background(img):
    """
    Find almost-colorless background pixels (wall, tissue, table).
    Glare / clipped pixels are excluded because they have lost color info.
    Returns a binary mask (255 = neutral pixel).
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = ((s <= NEUTRAL_S_MAX) & (v >= NEUTRAL_V_MIN) & (v <= NEUTRAL_V_MAX)).astype(np.uint8) * 255
    # Opening removes isolated pixels (e.g. light reflections inside the cup)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask


def white_balance_neutral_background(img, neutral_mask):
    """
    Remove the color cast using the neutral background.

    Unlike the white card, we do NOT know how bright the background really
    is (a gray wall is not white). So we only balance the channels against
    each other and keep the overall brightness unchanged:

        gain_c = mean(B, G, R of background) / background_c
    """
    pixels = img[neutral_mask > 0].astype(np.float32)
    ref = np.median(pixels, axis=0)
    gains = ref.mean() / np.maximum(ref, 1.0)
    calibrated = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return calibrated, ref, gains


def white_balance_gray_world(img):
    """
    Fallback when there is no card: assume the average scene color is gray.
    Each channel is scaled so its mean equals the overall mean.
    """
    means = img.reshape(-1, 3).astype(np.float32).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1.0)
    calibrated = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return calibrated, means, gains


def calibrate_color(img):
    """
    Main calibration function used by the pipeline.
    Returns the calibrated image and information for display / the report.
    """
    card_mask, card_contour = find_white_card(img)

    if card_mask is not None:
        calibrated, card_color, gains = white_balance_with_card(img, card_mask)
        warnings = []
        if np.any(card_color >= CARD_CLIPPED_VALUE):
            warnings.append("White card is over-exposed - color correction may be inaccurate")
        return {
            "image": calibrated,
            "method": "white card",
            "card_found": True,
            "card_mask": card_mask,
            "card_contour": card_contour,
            "reference_color": card_color,
            "gains": gains,
            "warnings": warnings,
        }

    neutral_mask = find_neutral_background(img)
    neutral_ratio = np.count_nonzero(neutral_mask) / neutral_mask.size
    if neutral_ratio >= NEUTRAL_MIN_RATIO:
        calibrated, ref, gains = white_balance_neutral_background(img, neutral_mask)
        return {
            "image": calibrated,
            "method": "neutral background",
            "card_found": False,
            "card_mask": neutral_mask,
            "card_contour": None,
            "reference_color": ref,
            "gains": gains,
            "warnings": ["No white card - color balanced using the background. "
                         "Brightness is not normalized, so keep lighting similar between photos."],
        }

    calibrated, means, gains = white_balance_gray_world(img)
    return {
        "image": calibrated,
        "method": "gray world (fallback)",
        "card_found": False,
        "card_mask": None,
        "card_contour": None,
        "reference_color": means,
        "gains": gains,
        "warnings": ["White card not found - using Gray-World estimate, result is less reliable. "
                     "Place a white card next to the cup."],
    }


# =============================================================================
# SECTION 3 - ORIENTATION AND URINE SEGMENTATION
# =============================================================================
# Goal: find the pixels that are urine, and nothing else (no wall, lid,
# marker text, glare or the dataset's "RGB (...)" label).
#
#   3a. Find the yellow lid (HSV threshold + morphology + largest blob)
#   3b. Rotate the photo so the lid is on top (dataset photos are rotated)
#   3c. Liquid surface: below the surface the cup content becomes yellow, so
#       the Lab b* (blue <-> yellow) row profile jumps up. The best jump is
#       refined by snapping to a horizontal Hough line (Canny edges).
#   3d. Liquid bottom: where the yellowness drops back to the background.
#   3e. Final mask: inner part of the liquid, minus glare and dark text.

def find_lid(img):
    """
    3a. Find the yellow cup lid.

    Very yellow urine can have the same hue as the lid, so there may be TWO
    yellow blobs: the lid at one end of the cup and the urine at the other.
    The lid overhangs the cup rim, so it is always WIDER across the cup than
    the liquid inside. Rule: among the large yellow blobs, the lid is the
    one with the greatest width perpendicular to the cup axis.

    Returns (x, y, w, h) bounding box and the binary lid mask, or (None, None).
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((h >= LID_H_MIN) & (h <= LID_H_MAX) &
            (s >= LID_S_MIN) & (v >= LID_V_MIN)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None, None

    # Candidate blobs: large enough, and at least 30% of the largest blob
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_area = areas.max()
    if largest_area < LID_MIN_AREA_RATIO * mask.size:
        return None, None
    candidates = [i + 1 for i, a in enumerate(areas) if a >= 0.3 * largest_area]
    candidates = sorted(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:2]

    if len(candidates) == 1:
        lid = candidates[0]
    else:
        # Cup axis = direction between the two blobs (lid end <-> urine end)
        (cx1, cy1), (cx2, cy2) = centroids[candidates[0]], centroids[candidates[1]]
        cup_is_vertical = abs(cy2 - cy1) >= abs(cx2 - cx1)
        # Width across the cup: bbox width if the cup is vertical, else height
        dim = cv2.CC_STAT_WIDTH if cup_is_vertical else cv2.CC_STAT_HEIGHT
        lid = max(candidates, key=lambda i: stats[i, dim])

    x, y, w, h = stats[lid, :4]
    lid_mask = (labels == lid).astype(np.uint8) * 255
    return (int(x), int(y), int(w), int(h)), lid_mask


def orient_upright(img):
    """
    3b. Rotate the image so that the lid is at the top.

    The lid is wider than it is tall when the cup stands upright.
    - Lid horizontal (w >= h): cup is upright or upside down.
                               Lid in lower half -> rotate 180 degrees.
    - Lid vertical   (w <  h): cup lies sideways.
                               Lid on the right -> rotate 90 counter-clockwise,
                               lid on the left  -> rotate 90 clockwise.
    Returns (rotated image, rotation description).
    """
    box, _ = find_lid(img)
    if box is None:
        return img, "none (lid not found)"

    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    H, W = img.shape[:2]

    if w >= h:
        if cy > H / 2:
            return cv2.rotate(img, cv2.ROTATE_180), "180"
        return img, "0"
    if cx > W / 2:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), "90 CCW"
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), "90 CW"


def marker_text_mask(img):
    """
    True for pixels that look like marker ink: dark and NOT yellow.
    (Checking only darkness would also remove dark, concentrated urine.)
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_star = lab[:, :, 2] - 128
    return (to_gray(img) <= TEXT_DARK_VALUE) & (b_star < TEXT_MAX_YELLOWNESS)


def yellowness_profile(img, x1, x2, y_start):
    """
    Median Lab b* (yellowness, 0 = neutral) of every row in the strip
    columns x1..x2, from y_start down to the bottom of the image.
    Marker-text pixels are ignored so they do not pull the median.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_star = lab[:, :, 2] - 128
    text = marker_text_mask(img)

    profile = []
    for r in range(y_start, img.shape[0]):
        valid = ~text[r, x1:x2]
        row = b_star[r, x1:x2][valid]
        profile.append(np.median(row) if row.size > 0 else 0.0)
    return np.array(profile)


def find_surface_hough(img, x1, x2, y_guess):
    """
    Refine the surface row with the Hough transform: the liquid surface is
    a horizontal edge. Look for near-horizontal Canny/Hough lines inside the
    strip and snap to the one closest to y_guess.
    Returns (refined y, list of detected horizontal lines).
    """
    gray = cv2.GaussianBlur(to_gray(img), (5, 5), 0)
    edges = cv2.Canny(gray, 30, 90)
    strip = np.zeros_like(edges)
    strip[:, x1:x2] = edges[:, x1:x2]

    lines = cv2.HoughLinesP(strip, rho=1, theta=np.pi / 180, threshold=30,
                            minLineLength=int(0.4 * (x2 - x1)), maxLineGap=10)
    horizontal = []
    if lines is not None:
        for lx1, ly1, lx2, ly2 in lines.reshape(-1, 4):
            angle = abs(np.degrees(np.arctan2(ly2 - ly1, lx2 - lx1)))
            if angle < 8 or angle > 172:
                horizontal.append((int(lx1), int(ly1), int(lx2), int(ly2)))

    best_y = y_guess
    best_dist = HOUGH_SNAP_DISTANCE + 1
    for lx1, ly1, lx2, ly2 in horizontal:
        y_line = (ly1 + ly2) // 2
        if abs(y_line - y_guess) < best_dist:
            best_y, best_dist = y_line, abs(y_line - y_guess)
    return best_y, horizontal


def segment_urine(img):
    """
    Main segmentation function (3a-3e).
    Input: calibrated image (any rotation).
    Returns a dict with the upright image, the urine mask and debug info.
    """
    result = {"found": False, "message": "", "image": img, "mask": None,
              "rotation": None, "lid_box": None, "strip": None,
              "surface_y": None, "bottom_y": None, "profile": None,
              "hough_lines": []}

    upright, rotation = orient_upright(img)
    result["image"], result["rotation"] = upright, rotation

    box, lid_mask = find_lid(upright)
    if box is None:
        result["message"] = "Cup lid not found - make sure the yellow lid is visible"
        return result
    x, y, w, h = box
    result["lid_box"] = box

    # Central strip of the cup, starting just below the lid
    x1, x2 = int(x + STRIP_MARGIN * w), int(x + (1 - STRIP_MARGIN) * w)
    y_start = y + h
    result["strip"] = (x1, x2)

    # 3c. Liquid surface from the yellowness profile
    profile = yellowness_profile(upright, x1, x2, y_start)
    result["profile"] = profile
    win = max(8, int(PROFILE_WINDOW * upright.shape[0]))
    if len(profile) < 3 * win:
        result["message"] = "Cup too close to the image edge"
        return result

    jumps = np.full(len(profile), -np.inf)
    for r in range(win, len(profile) - win):
        jumps[r] = np.median(profile[r:r + win]) - np.median(profile[r - win:r])
    r_surface = int(np.argmax(jumps))
    if jumps[r_surface] < MIN_SURFACE_JUMP:
        result["message"] = "Liquid surface not found - urine may be too pale or cup empty"
        return result

    surface_guess = y_start + r_surface
    surface_y, hough_lines = find_surface_hough(upright, x1, x2, surface_guess)
    result["hough_lines"] = hough_lines

    # 3d. Liquid bottom: yellowness falls back to halfway between the
    # liquid level and the background level above the surface.
    liquid_level = np.median(profile[r_surface:r_surface + win])
    background_level = np.median(profile[max(0, r_surface - win):r_surface])
    half = (liquid_level + background_level) / 2
    r_bottom = len(profile) - 1
    for r in range(r_surface + win, len(profile) - win):
        if np.median(profile[r:r + win // 2]) < half:
            r_bottom = r
            break
    bottom_y = y_start + r_bottom

    result["surface_y"], result["bottom_y"] = surface_y, bottom_y

    # 3e. Final mask: inner part of the liquid region
    height = bottom_y - surface_y
    top = int(surface_y + LIQUID_INNER_MARGIN * height)
    bottom = int(bottom_y - LIQUID_INNER_MARGIN * height)
    if bottom - top < 5:
        result["message"] = "Liquid region too small"
        return result

    mask = np.zeros(upright.shape[:2], np.uint8)
    mask[top:bottom, x1:x2] = 255

    # remove glare (bright colorless) and dark marker text
    hsv = cv2.cvtColor(upright, cv2.COLOR_BGR2HSV)
    glare = (hsv[:, :, 2] >= GLARE_V_MIN) & (hsv[:, :, 1] <= GLARE_S_MAX)
    mask[glare | marker_text_mask(upright)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    result["mask"] = mask
    result["found"] = np.count_nonzero(mask) > 0
    result["message"] = "Urine region found" if result["found"] else "Urine region empty after cleaning"
    return result


# =============================================================================
# SECTION 4 - COLOR FEATURE EXTRACTION
# =============================================================================
# The urine color is the MEDIAN color of the urine mask (robust to a few
# leftover glare or shadow pixels). It is converted to CIE Lab, because
# distances in Lab are close to how different two colors look to a human
# (Delta E), unlike distances in RGB.
#   L* = lightness, a* = green(-) / red(+), b* = blue(-) / yellow(+)
#   chroma = sqrt(a*^2 + b*^2)   how colorful
#   hue    = atan2(b*, a*)        90 deg = yellow, lower = more orange / red

def rgb_to_lab(rgb):
    """Convert one RGB color to CIE Lab (L* 0-100, a*, b* centred on 0)."""
    pixel = np.uint8([[list(rgb)[::-1]]])                 # RGB -> BGR pixel
    lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    return np.array([lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128])


def extract_features(seg):
    """
    Compute the color features from a segmentation result.
    Returns None if no urine region was found.
    """
    if not seg["found"]:
        return None

    img, mask = seg["image"], seg["mask"] > 0

    median_bgr = np.median(img[mask], axis=0)
    rgb = tuple(int(round(v)) for v in median_bgr[::-1])
    L, a, b = rgb_to_lab(rgb)
    chroma = float(np.hypot(a, b))                         # colorfulness
    hue = float(np.degrees(np.arctan2(b, a)) % 360)        # 90 = pure yellow

    return {
        "rgb": rgb,
        "lab": (float(L), float(a), float(b)),
        "chroma": chroma,
        "hue": hue,
        "n_pixels": int(np.count_nonzero(mask)),
    }


# =============================================================================
# SECTION 5 - HYDRATION CLASSIFICATION (ARMSTRONG LEVEL + COLOR CATEGORY)
# =============================================================================
# Hydration: the urine Lab color is compared with each Armstrong chart color
#   using a weighted Delta E (CIE76):
#       dE = sqrt( (wL * dL*)^2 + da*^2 + db*^2 )
#   The closest chart color gives the level (1-8) and the hydration status.
#   A continuous score (e.g. 6.7) and "8+" (past the end of the chart) are
#   also computed.
# Color category: describes colors the chart does not cover (orange, red,
#   brown, green/blue) using the Lab hue angle and lightness.

ARMSTRONG_CHART_LAB = {level: rgb_to_lab(rgb) for level, rgb in ARMSTRONG_CHART_RGB.items()}


def classify_hydration(features, card_found):
    """Match the urine color to the nearest Armstrong level."""
    l_weight = L_WEIGHT_WITH_CARD if card_found else L_WEIGHT_WITHOUT_CARD
    sample = np.array(features["lab"])

    distances = {}
    for level, ref in ARMSTRONG_CHART_LAB.items():
        diff = sample - ref
        distances[level] = float(np.sqrt((l_weight * diff[0]) ** 2 + diff[1] ** 2 + diff[2] ** 2))

    ranked = sorted(distances, key=distances.get)
    best, second = ranked[0], ranked[1]

    # Confidence: how clearly the best level beats the second best (0-1).
    d1, d2 = distances[best], distances[second]
    confidence = float((d2 - d1) / max(d2, 1e-6))

    score = armstrong_score(sample, best, l_weight)

    # Beyond the chart: level 8, but the hue is clearly more orange/red
    # than chart level 8.
    chart8_hue = float(np.degrees(np.arctan2(ARMSTRONG_CHART_LAB[8][2], ARMSTRONG_CHART_LAB[8][1])) % 360)
    beyond_chart = best == 8 and features["hue"] < chart8_hue - BEYOND_CHART_HUE_MARGIN
    level_text = "8+" if beyond_chart else str(best)

    warnings = []
    if d1 > 25:
        warnings.append("Urine color is far from every chart color - check lighting "
                        "or possible unusual color (food, vitamins, medication, blood)")

    return {
        "level": best,
        "level_text": level_text,
        "score": score,
        "beyond_chart": bool(beyond_chart),
        "status": HYDRATION_STATUS[best],
        "delta_e": d1,
        "second_level": second,
        "confidence": confidence,
        "distances": distances,
        "warnings": warnings,
    }


def armstrong_score(sample_lab, best, l_weight):
    """
    Continuous Armstrong score, e.g. 6.7 instead of 7.

    The chart colors form a path in Lab space (level 1 -> 2 -> ... -> 8).
    The sample color is projected onto the chart segment next to the best
    level, which gives its position between two levels:
        t = (s - c_best) . (c_nb - c_best) / |c_nb - c_best|^2
        score = best + t * (nb - best)
    At level 8 the score may go above 8 when the color is past the end of the
    chart (darker / redder), up to 8.9. Useful for smooth daily graphs.
    """
    w = np.array([l_weight, 1.0, 1.0])            # same L* weight as Delta E
    s_vec = np.array(sample_lab) * w

    best_ref = ARMSTRONG_CHART_LAB[best] * w
    candidates = [lv for lv in (best - 1, best + 1) if lv in ARMSTRONG_CHART_LAB]
    nb = min(candidates, key=lambda lv: np.linalg.norm(s_vec - ARMSTRONG_CHART_LAB[lv] * w))
    seg = ARMSTRONG_CHART_LAB[nb] * w - best_ref
    t = float(np.dot(s_vec - best_ref, seg) / max(np.dot(seg, seg), 1e-6))

    # Between levels: at most halfway to the neighbour.
    # At the ends of the chart: allow going past (t < 0 means away from nb).
    t = min(t, 0.5)
    if best in (1, 8):
        t = max(t, -0.9)
    else:
        t = max(t, -0.5)
    score = best + t * (nb - best)
    return float(np.clip(score, 1.0, 8.9))


def color_category(features):
    """
    Describe the urine color by Lab hue angle and lightness. Unlike the
    Armstrong chart, this also covers colors past level 8 (orange, red, brown)
    and unusual colors (green / blue).
    """
    L, chroma, hue = features["lab"][0], features["chroma"], features["hue"]

    if chroma < COLORLESS_CHROMA:
        return {"name": "Colorless / very pale",
                "note": "Very dilute urine - well hydrated (or drinking a lot)",
                "concern": False}

    # Hue angles near 360 (pinkish red) wrap around -> treat as red
    if hue > 300:
        hue = 0
    for name, h_min, h_max, note in COLOR_CATEGORIES:
        if h_min <= hue < h_max:
            if name in ("Amber", "Yellow") and L < DARK_LIGHTNESS:
                name = "Dark " + name.lower()
            return {"name": name, "note": note, "concern": name in CONCERNING_CATEGORIES}
    return {"name": "Unknown", "note": "", "concern": False}


def analyze_photo(path):
    """
    FULL PIPELINE for one photo (Sections 1-5).
    This is the function the user interface will call.
    """
    result = {"photo": os.path.basename(path), "path": path, "ok": False,
              "stage": None, "messages": []}

    img = prepare_image(path)                                   # Section 1
    quality = assess_quality(img)
    result["quality"] = quality
    if not quality["passed"]:
        result["stage"] = "quality"
        result["messages"] += quality["problems"]
        return result
    result["messages"] += quality["warnings"]

    cal = calibrate_color(img)                                  # Section 2
    result["calibration"] = cal
    result["messages"] += cal["warnings"]

    seg = segment_urine(cal["image"])                           # Section 3
    result["segmentation"] = seg
    if not seg["found"]:
        result["stage"] = "segmentation"
        result["messages"].append(seg["message"])
        return result

    features = extract_features(seg)                            # Section 4
    result["features"] = features

    result["hydration"] = classify_hydration(features, cal["card_found"])   # Section 5
    result["color"] = color_category(features)
    result["messages"] += result["hydration"]["warnings"]
    if result["color"]["concern"]:
        result["messages"].append(f"{result['color']['name']}: {result['color']['note']}")
    result["stage"] = "done"
    result["ok"] = True
    return result


# =============================================================================
# SECTION 6 - DAILY HYDRATION TRACKING
# =============================================================================
# Each analysed photo becomes one entry in a CSV log (time + result).
# For a chosen day the system then shows:
#   - a timeline of the Armstrong score (how hydration changed over the day)
#   - the distribution of hydration status per part of the day
#   - a short summary and advice
#
# The time of a photo is taken from (in this order):
#   1. the time given by the user / UI
#   2. the camera time stored in the photo (EXIF "DateTimeOriginal")
#   3. the file's last-modified time

import csv
from datetime import datetime

LOG_COLUMNS = ["timestamp", "photo", "level", "score", "status", "color_category", "r", "g", "b"]


def photo_timestamp(path):
    """Time the photo was taken (EXIF), or the file time if there is none."""
    try:
        from PIL import Image          # Pillow is installed together with matplotlib
        with Image.open(path) as im:
            exif = im.getexif()
            value = exif.get_ifd(0x8769).get(36867) or exif.get(306)   # DateTimeOriginal / DateTime
        if value:
            return datetime.strptime(str(value).strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return datetime.fromtimestamp(os.path.getmtime(path))


def add_to_log(result, timestamp=None, log_path=LOG_PATH):
    """
    Append one analysed photo to the log.
    Skips photos that failed, and photos already logged at the same time.
    Returns the new entry (dict) or None.
    """
    if not result.get("ok"):
        return None
    if timestamp is None:
        timestamp = photo_timestamp(result["path"])

    h, f = result["hydration"], result["features"]
    entry = {
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "photo": result["photo"],
        "level": h["level_text"],
        "score": round(h["score"], 2),
        "status": h["status"],
        "color_category": result["color"]["name"],
        "r": f["rgb"][0], "g": f["rgb"][1], "b": f["rgb"][2],
    }

    existing = load_log(log_path)
    if any(e["photo"] == entry["photo"] and e["timestamp"] == entry["timestamp"] for e in existing):
        return None

    new_file = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(entry)
    return entry


def load_log(log_path=LOG_PATH, day=None):
    """
    Read the log. day: a 'YYYY-MM-DD' string or a date to keep only that day.
    Entries are returned sorted by time, with 'time' as a datetime object.
    """
    if not os.path.exists(log_path):
        return []
    with open(log_path, newline="", encoding="utf-8") as fh:
        entries = list(csv.DictReader(fh))
    for e in entries:
        e["time"] = datetime.strptime(e["timestamp"], "%Y-%m-%d %H:%M:%S")
        e["score"] = float(e["score"])
        e["rgb"] = (int(e["r"]), int(e["g"]), int(e["b"]))
    if day is not None:
        day = str(day)
        entries = [e for e in entries if e["timestamp"].startswith(day)]
    return sorted(entries, key=lambda e: e["time"])


def day_period(hour):
    for name, start, end in DAY_PERIODS:
        if start <= hour < end:
            return name
    return DAY_PERIODS[-1][0]


def daily_summary(entries):
    """
    Summary of one day: counts per status, average / worst score, trend,
    and simple advice based on the latest sample and the trend.
    """
    if not entries:
        return None
    scores = [e["score"] for e in entries]
    counts = {status: sum(e["status"] == status for e in entries) for status in STATUS_COLORS}
    latest = entries[-1]

    # Trend: compare the last sample with the average of the earlier ones
    trend = "not enough samples"
    if len(entries) >= 2:
        change = latest["score"] - np.mean(scores[:-1])
        if change > 0.75:
            trend = "getting MORE dehydrated"
        elif change < -0.75:
            trend = "improving (better hydrated)"
        else:
            trend = "stable"

    if latest["status"] == "Dehydrated":
        advice = "Your latest sample shows dehydration - drink 1-2 glasses of water now."
    elif latest["status"] == "Mildly dehydrated":
        advice = "Mildly dehydrated - drink a glass of water soon."
    else:
        advice = "Well hydrated - keep drinking regularly through the day."
    if trend.startswith("getting MORE"):
        advice += " Your samples are getting darker - increase your water intake."

    return {
        "day": latest["time"].strftime("%Y-%m-%d"),
        "n_samples": len(entries),
        "counts": counts,
        "hydrated_percent": 100 * counts["Hydrated"] / len(entries),
        "average_score": float(np.mean(scores)),
        "worst": max(entries, key=lambda e: e["score"]),
        "latest": latest,
        "trend": trend,
        "advice": advice,
    }


def plot_daily_hydration(entries, title=None, save_path="section6_daily.png", show=True):
    """
    Left : timeline of the Armstrong score over the day. Background bands
           show the hydration zones, each point has the measured urine color.
    Right: hydration status distribution per part of the day.
    """
    if not entries:
        print("No log entries for this day.")
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})
    hours = [e["time"].hour + e["time"].minute / 60 for e in entries]
    scores = [e["score"] for e in entries]

    # ---- timeline ----
    ax1.axhspan(0.5, 3.5, color=STATUS_COLORS["Hydrated"], alpha=0.12)
    ax1.axhspan(3.5, 5.5, color=STATUS_COLORS["Mildly dehydrated"], alpha=0.12)
    ax1.axhspan(5.5, 9.0, color=STATUS_COLORS["Dehydrated"], alpha=0.12)
    ax1.text(0.2, 2.0, "Hydrated", color=STATUS_COLORS["Hydrated"], fontsize=9)
    ax1.text(0.2, 4.5, "Mildly dehydrated", color="#b07800", fontsize=9)
    ax1.text(0.2, 7.2, "Dehydrated", color=STATUS_COLORS["Dehydrated"], fontsize=9)
    ax1.plot(hours, scores, color="gray", linewidth=1.5, zorder=1)
    ax1.scatter(hours, scores, s=180, c=[np.array(e["rgb"]) / 255 for e in entries],
                edgecolors="black", linewidths=1, zorder=2)
    for x, e in zip(hours, entries):
        ax1.annotate(e["level"], (x, e["score"]), textcoords="offset points", xytext=(0, 12),
                     ha="center", fontsize=9)
    ax1.set_xlim(0, 24)
    ax1.set_xticks(range(0, 25, 3))
    ax1.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])
    ax1.set_ylim(0.5, 9.0)
    ax1.set_xlabel("Time of day")
    ax1.set_ylabel("Armstrong score (higher = more dehydrated)")
    ax1.set_title(title or f"Hydration on {entries[0]['time']:%Y-%m-%d}")
    ax1.grid(alpha=0.3)

    # ---- distribution per part of the day ----
    periods = [p[0] for p in DAY_PERIODS]
    bottom = np.zeros(len(periods))
    for status, color in STATUS_COLORS.items():
        counts = np.array([sum(day_period(e["time"].hour) == p and e["status"] == status
                               for e in entries) for p in periods])
        ax2.bar(periods, counts, bottom=bottom, color=color, label=status)
        bottom += counts
    ax2.set_ylabel("Number of samples")
    ax2.set_title("Hydration status by part of the day")
    ax2.yaxis.get_major_locator().set_params(integer=True)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
    if show:
        plt.show()
    return fig


def print_daily_summary(summary):
    if summary is None:
        print("No samples for this day.")
        return
    print(f"\nDAILY SUMMARY - {summary['day']}")
    print(f"  Samples           : {summary['n_samples']}")
    for status, n in summary["counts"].items():
        print(f"  {status:<18}: {n}")
    print(f"  Hydrated samples  : {summary['hydrated_percent']:.0f}%")
    print(f"  Average score     : {summary['average_score']:.1f}")
    w = summary["worst"]
    print(f"  Most dehydrated   : level {w['level']} at {w['time']:%H:%M}")
    l = summary["latest"]
    print(f"  Latest            : level {l['level']} ({l['status']}) at {l['time']:%H:%M}")
    print(f"  Trend             : {summary['trend']}")
    print(f"  Advice            : {summary['advice']}")


def show_day(day=None, log_path=LOG_PATH):
    """Print the summary and draw the charts for one day (default: latest day in the log)."""
    entries = load_log(log_path)
    if not entries:
        print(f"The log is empty: {log_path}")
        return
    if day is None:
        day = entries[-1]["time"].strftime("%Y-%m-%d")
    entries = [e for e in entries if e["timestamp"].startswith(str(day))]
    print_daily_summary(daily_summary(entries))
    plot_daily_hydration(entries)


# =============================================================================
# SECTION 7 - USER INTERFACE (STREAMLIT WEB APP)
# =============================================================================
# Start with:   streamlit run urine_hydration.py
# The app uses the same functions as the demos:
#   analyze_photo()  -> Sections 1-5 (quality, calibration, segmentation,
#                       color, hydration level)
#   add_to_log() / load_log() / daily_summary() / plot_daily_hydration()
#                    -> Section 6 (tracking)
# Streamlit is imported only inside run_app(), so the rest of this file
# works without Streamlit installed.

APP_CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.app-title {font-size: 2.1rem; font-weight: 800; margin-bottom: 0;}
.app-subtitle {color: #6b7280; margin-top: 0.1rem; margin-bottom: 1.2rem;}
.card {background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px;
       padding: 1.1rem 1.3rem; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 0.8rem;}
.result-row {display: flex; align-items: center; gap: 1.1rem;}
.level-badge {width: 96px; height: 96px; border-radius: 50%; display: flex; flex-direction: column;
              align-items: center; justify-content: center; border: 3px solid rgba(0,0,0,0.15);
              flex-shrink: 0;}
.level-badge .num {font-size: 2.1rem; font-weight: 800; line-height: 1;}
.level-badge .lbl {font-size: 0.7rem; font-weight: 600; letter-spacing: 0.05em;}
.status {font-size: 1.45rem; font-weight: 800; margin: 0;}
.subtle {color: #6b7280; font-size: 0.9rem; margin: 0.15rem 0;}
.pill {display: inline-block; padding: 0.15rem 0.65rem; border-radius: 999px; font-size: 0.8rem;
       font-weight: 600; color: white; margin-top: 0.3rem;}
.chart {display: flex; gap: 4px; margin-top: 0.9rem;}
.chart div {flex: 1; height: 38px; border-radius: 6px; display: flex; align-items: center;
            justify-content: center; font-size: 0.8rem; font-weight: 600; color: #444;
            border: 3px solid transparent;}
.chart div.active {border-color: #111827; transform: scale(1.08);}
.advice {background: #f0f9ff; border-left: 5px solid #0ea5e9; border-radius: 10px;
         padding: 0.8rem 1rem; margin-top: 0.8rem;}
.warn {background: #fff7ed; border-left: 5px solid #f97316; border-radius: 10px;
       padding: 0.7rem 1rem; margin-top: 0.6rem; font-size: 0.92rem;}
</style>
"""


def running_in_streamlit():
    """
    True when this file is started with 'streamlit run'.
    Uses Streamlit's public check st.runtime.exists(). Streamlit is only
    imported if it is already loaded, so notebooks are not affected.
    """
    if "streamlit" not in sys.modules:
        return False
    try:
        import streamlit as st
        return bool(st.runtime.exists())
    except Exception:
        return False


def text_color_for(rgb):
    """Black text on light colors, white text on dark colors."""
    r, g, b = rgb
    return "#111827" if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else "#ffffff"


def advice_for_status(status):
    return {
        "Hydrated": "Well hydrated - keep drinking water regularly through the day.",
        "Mildly dehydrated": "Mildly dehydrated - drink a glass of water soon.",
        "Dehydrated": "Dehydrated - drink 1-2 glasses of water now and check again later.",
    }.get(status, "")


def safe_name(name):
    """Turn a user name into a safe file name part."""
    keep = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.strip())
    return keep or "default"


def user_log_path(user):
    os.makedirs(APP_LOG_DIR, exist_ok=True)
    return os.path.join(APP_LOG_DIR, f"hydration_log_{safe_name(user)}.csv")


def remove_last_log_entry(log_path):
    """Delete the most recent entry (by time) from a log file."""
    entries = load_log(log_path)
    if not entries:
        return False
    last = entries[-1]
    with open(log_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for i in range(len(rows) - 1, -1, -1):
        if rows[i]["timestamp"] == last["timestamp"] and rows[i]["photo"] == last["photo"]:
            del rows[i]
            break
    with open(log_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return True


def draw_analysis_overlay(seg):
    """Upright photo with the urine mask (magenta), lid box, surface and bottom lines."""
    vis = seg["image"].copy()
    if seg.get("mask") is not None:
        m = seg["mask"] > 0
        vis[m] = (0.45 * vis[m] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
    if seg.get("lid_box") is not None:
        x, y, w, h = seg["lid_box"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 2)
    if seg.get("surface_y") is not None:
        x1, x2 = seg["strip"]
        cv2.line(vis, (x1, seg["surface_y"]), (x2, seg["surface_y"]), (0, 0, 255), 2)
        cv2.line(vis, (x1, seg["bottom_y"]), (x2, seg["bottom_y"]), (255, 0, 0), 2)
    return to_rgb(vis)


def armstrong_chart_html(level):
    boxes = []
    for lv, rgb in ARMSTRONG_CHART_RGB.items():
        active = " active" if lv == level else ""
        boxes.append(f'<div class="{active.strip()}" style="background: rgb{rgb};">{lv}</div>')
    return '<div class="chart">' + "".join(boxes) + "</div>"


def color_match_label(delta_e):
    """How close the urine color is to the nearest chart color (Delta E)."""
    if delta_e < 10:
        return "good"
    if delta_e < 20:
        return "fair"
    return "poor"


def is_info_message(message):
    """Messages that are just information (shown small), not warnings."""
    return message.startswith("No white card")


def result_card_html(result):
    h, f, c = result["hydration"], result["features"], result["color"]
    rgb = f["rgb"]
    status_color = STATUS_COLORS[h["status"]]
    return f"""
<div class="card">
  <div class="result-row">
    <div class="level-badge" style="background: rgb{rgb}; color: {text_color_for(rgb)};">
      <div class="lbl">LEVEL</div><div class="num">{h['level_text']}</div>
    </div>
    <div>
      <p class="status" style="color:{status_color};">{h['status']}</p>
      <p class="subtle">Armstrong score <b>{h['score']:.1f}</b> / 8 &nbsp;·&nbsp; color: <b>{c['name']}</b></p>
      <p class="subtle">{c['note']}</p>
      <span class="pill" style="background:{status_color};">color match: {color_match_label(h['delta_e'])}</span>
    </div>
  </div>
  {armstrong_chart_html(h['level'])}
  <div class="advice">💧 {advice_for_status(h['status'])}</div>
</div>
"""


def plot_multi_day(entries):
    """Average Armstrong score per day (with min-max range) for the history tab."""
    days = sorted({e["time"].date() for e in entries})
    means = [np.mean([e["score"] for e in entries if e["time"].date() == d]) for d in days]
    lows = [min(e["score"] for e in entries if e["time"].date() == d) for d in days]
    highs = [max(e["score"] for e in entries if e["time"].date() == d) for d in days]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.axhspan(0.5, 3.5, color=STATUS_COLORS["Hydrated"], alpha=0.12)
    ax.axhspan(3.5, 5.5, color=STATUS_COLORS["Mildly dehydrated"], alpha=0.12)
    ax.axhspan(5.5, 9.0, color=STATUS_COLORS["Dehydrated"], alpha=0.12)
    x = np.arange(len(days))
    ax.fill_between(x, lows, highs, color="gray", alpha=0.2, label="min - max")
    ax.plot(x, means, marker="o", color="#0ea5e9", linewidth=2, label="daily average")
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d %b") for d in days])
    ax.set_ylim(0.5, 9.0)
    ax.set_ylabel("Armstrong score")
    ax.set_title("Daily average hydration")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def analyze_uploaded_photo(photo, st):
    """
    Analyse an uploaded photo WITHOUT keeping it (privacy: urine photos are
    health data). The photo is written to a temporary file, analysed, and the
    file is deleted immediately. Only the result is kept, in memory.
    """
    import tempfile
    name = getattr(photo, "name", None) or "camera.jpg"
    suffix = os.path.splitext(name)[1].lower() or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(photo.getbuffer())
        path = tmp.name
    try:
        with st.spinner("Analysing ..."):
            result = analyze_photo(path)
            result["photo_time"] = photo_timestamp(path)    # read before deleting
            if result["ok"]:
                result["loaded_image"] = prepare_image(path)  # for the "steps" view
    except Exception as error:
        result = {"ok": False, "stage": "error",
                  "messages": [f"Could not read the photo: {error}"]}
    finally:
        os.remove(path)                                     # never keep the photo
    result["photo"] = name                                  # show the original name in the log
    result["path"] = None
    return result


def run_app():
    """The Streamlit web app."""
    import streamlit as st
    from datetime import date, time as dtime

    st.set_page_config(page_title="HydraCheck - Urine Hydration Tracker", page_icon="💧", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)

    # ---------------- sidebar ----------------
    with st.sidebar:
        st.markdown("## 💧 HydraCheck")
        user = st.text_input("Your name", value=st.session_state.get("user", "Patient 1"))
        st.session_state["user"] = user
        log_path = user_log_path(user)
        st.caption(f"Your log: `{log_path}`")

        st.markdown("---")
        st.markdown("**Photo tips**")
        st.caption("• Cup with the yellow lid fully visible\n\n"
                   "• Plain white / light background\n\n"
                   "• No direct glare on the cup\n\n"
                   "• Optional: white paper card next to the cup for best color accuracy")

        st.markdown("---")
        if st.button("Load demo day (for presentation)"):
            demo_log = user_log_path("Demo")
            if os.path.exists(demo_log):
                os.remove(demo_log)
            today = date.today().strftime("%Y-%m-%d")
            for (clock, _), path in zip(DEMO_DAY, make_day_samples()):
                when = datetime.strptime(f"{today} {clock}", "%Y-%m-%d %H:%M")
                add_to_log(analyze_photo(path), timestamp=when, log_path=demo_log)
            st.session_state["user"] = "Demo"
            st.rerun()
        if st.button("Delete my last entry"):
            if remove_last_log_entry(log_path):
                st.success("Last entry deleted.")
            else:
                st.info("Your log is empty.")

    st.markdown('<p class="app-title">💧 HydraCheck</p>', unsafe_allow_html=True)
    st.markdown('<p class="app-subtitle">Check your hydration from a photo of your urine sample, '
                'and follow it through the day.</p>', unsafe_allow_html=True)

    tab_check, tab_today, tab_history, tab_about = st.tabs(
        ["📷  Check sample", "📈  Today", "🗂️  History", "ℹ️  How it works"])

    # ---------------- tab 1: check a sample ----------------
    with tab_check:
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            source = st.radio("Photo source", ["Upload photo", "Take photo"], horizontal=True)
            if source == "Upload photo":
                photo = st.file_uploader("Urine sample photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
            else:
                photo = st.camera_input("Take a photo of the cup")

            time_mode = st.radio("Time of the sample", ["Now", "Time stored in photo", "Choose time"],
                                 horizontal=True)
            if time_mode == "Choose time":
                c1, c2 = st.columns(2)
                chosen_day = c1.date_input("Date", value=date.today())
                chosen_time = c2.time_input("Time", value=datetime.now().time().replace(second=0, microsecond=0))

            analyze_clicked = st.button("Analyze sample", type="primary", disabled=photo is None)

        if analyze_clicked and photo is not None:
            st.session_state["result"] = analyze_uploaded_photo(photo, st)
            st.session_state["saved"] = False

        result = st.session_state.get("result")
        with right:
            if result is None:
                st.markdown('<div class="card"><p class="subtle">Upload or take a photo, then press '
                            '<b>Analyze sample</b>. The result appears here.</p></div>',
                            unsafe_allow_html=True)
            elif not result["ok"]:
                st.error("The sample could not be analysed.")
                for m in result["messages"]:
                    st.markdown(f'<div class="warn">⚠️ {m}</div>', unsafe_allow_html=True)
                st.caption("Please retake the photo following the tips in the sidebar.")
            else:
                st.markdown(result_card_html(result), unsafe_allow_html=True)
                for m in result["messages"]:
                    if is_info_message(m):
                        st.caption(f"ℹ️ {m}")
                    else:
                        st.markdown(f'<div class="warn">⚠️ {m}</div>', unsafe_allow_html=True)

                if st.session_state.get("saved"):
                    st.success("Saved to your log ✓  -  see the Today tab.")
                elif st.button("Save to my log"):
                    if time_mode == "Now":
                        when = datetime.now()
                    elif time_mode == "Time stored in photo":
                        when = result["photo_time"]
                    else:
                        when = datetime.combine(chosen_day, chosen_time)
                    entry = add_to_log(result, timestamp=when, log_path=log_path)
                    st.session_state["saved"] = True
                    if entry:
                        st.success(f"Saved at {when:%d %b %Y %H:%M} ✓  -  see the Today tab.")
                    else:
                        st.info("This photo is already in your log at that time.")

        if result is not None and result.get("ok"):
            with st.expander("🔬 Image processing steps (how this result was made)"):
                q, cal, seg, f, h = (result["quality"], result["calibration"], result["segmentation"],
                                     result["features"], result["hydration"])
                c1, c2, c3 = st.columns(3)
                c1.image(to_rgb(result["loaded_image"]), caption="1. Loaded photo (frame removed, resized)")
                c2.image(to_rgb(cal["image"]), caption=f"2. Color calibrated ({cal['method']})")
                c3.image(draw_analysis_overlay(seg),
                         caption=f"3. Rotated {seg['rotation']}° · lid (green), surface (red), bottom (blue), urine (magenta)")
                st.markdown(
                    f"- **Quality:** blur score {q['blur']['score']:.0f} (min {BLUR_THRESHOLD:.0f}), "
                    f"brightness {q['exposure']['mean_brightness']:.0f}, "
                    f"glare {q['glare']['glare_ratio']:.1%}\n"
                    f"- **Calibration:** {cal['method']}, gains B/G/R = "
                    f"{', '.join(f'{g:.2f}' for g in cal['gains'])}\n"
                    f"- **Segmentation:** liquid surface at y = {seg['surface_y']}, bottom at y = "
                    f"{seg['bottom_y']}, {f['n_pixels']} urine pixels\n"
                    f"- **Color:** RGB {f['rgb']}, Lab L*={f['lab'][0]:.1f} a*={f['lab'][1]:.1f} "
                    f"b*={f['lab'][2]:.1f}, hue {f['hue']:.0f}°\n"
                    f"- **Classification:** nearest Armstrong level {h['level']} (ΔE {h['delta_e']:.1f}), "
                    f"second {h['second_level']}, score {h['score']:.2f}")

    # ---------------- tab 2: today ----------------
    with tab_today:
        entries_all = load_log(log_path)
        today = date.today().strftime("%Y-%m-%d")
        entries = [e for e in entries_all if e["timestamp"].startswith(today)]
        if not entries and entries_all:
            last_day = entries_all[-1]["timestamp"][:10]
            st.info(f"No samples today yet - showing your last day with samples ({last_day}).")
            entries = [e for e in entries_all if e["timestamp"].startswith(last_day)]
        if not entries:
            st.info("No samples yet. Check a sample and press **Save to my log**.")
        else:
            show_day_view(st, entries)

    # ---------------- tab 3: history ----------------
    with tab_history:
        entries_all = load_log(log_path)
        if not entries_all:
            st.info("Your history is empty.")
        else:
            days = sorted({e["timestamp"][:10] for e in entries_all}, reverse=True)
            if len(days) > 1:
                fig = plot_multi_day(entries_all)
                st.pyplot(fig)
                plt.close(fig)
            day = st.selectbox("Choose a day", days)
            show_day_view(st, [e for e in entries_all if e["timestamp"].startswith(day)])

    # ---------------- tab 4: about ----------------
    with tab_about:
        st.markdown("""
**How HydraCheck works**

1. **Quality check** – rejects blurry (Laplacian variance), too dark / over-exposed (histogram) photos.
2. **Color calibration** – removes the color of the room light using a white card, or the neutral
   background (wall / tissue) when there is no card.
3. **Segmentation** – finds the yellow lid (HSV threshold + morphology), rotates the cup upright,
   finds the liquid surface (Lab b* profile + Canny / Hough line) and the urine region.
4. **Color** – median color of the urine region in CIE Lab.
5. **Hydration level** – nearest color of the 8-level Armstrong urine color chart (ΔE), plus a
   color category for colors outside the chart.
6. **Tracking** – every saved sample is logged; the app shows your hydration through the day.

**Privacy:** uploaded photos are analysed and deleted immediately - only the result (time, level,
color) is saved in your log.

**Important:** this is a screening tool for hydration only, not a medical diagnosis. Urine color can
also change because of food (e.g. beetroot), vitamins (B2), or medicines. If your urine is red,
brown or unusual for more than a day, see a doctor.
""")
        st.markdown("**Armstrong urine color chart**")
        st.markdown(armstrong_chart_html(None), unsafe_allow_html=True)
        st.caption("1-3 Hydrated · 4-5 Mildly dehydrated · 6-8 Dehydrated")


def show_day_view(st, entries):
    """Summary numbers, advice, charts and table for one day (used by two tabs)."""
    summary = daily_summary(entries)
    latest = summary["latest"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples", summary["n_samples"])
    c2.metric("Hydrated samples", f"{summary['hydrated_percent']:.0f}%")
    c3.metric("Latest level", latest["level"], help=latest["status"])
    c4.metric("Average score", f"{summary['average_score']:.1f}")
    st.markdown(f'<div class="advice">💧 <b>{summary["trend"].capitalize()}.</b> {summary["advice"]}</div>',
                unsafe_allow_html=True)
    fig = plot_daily_hydration(entries, save_path=None, show=False)
    if fig is not None:
        st.pyplot(fig)
        plt.close(fig)               # free memory (the app runs for a long time)
    table = [{"Time": e["time"].strftime("%H:%M"), "Level": e["level"], "Score": round(e["score"], 1),
              "Status": e["status"], "Color": e["color_category"], "Photo": e["photo"]}
             for e in entries]
    st.dataframe(table, hide_index=True)


# =============================================================================
# DEMO / TEST FUNCTIONS
# =============================================================================

SAMPLE_DIR = "samples"


# Position of the urine in the synthetic scene (x1, y1, x2, y2).
# Used by the demos to measure the "true" urine color.
SAMPLE_URINE_BOX = (433, 240, 627, 487)
SAMPLE_URINE_BGR = (60, 190, 230)


def make_synthetic_scene(urine_bgr=SAMPLE_URINE_BGR):
    """
    Create a synthetic test photo under neutral (daylight) lighting:
    gray table + white reference card + yellow urine in a cup.
    """
    rng = np.random.default_rng(0)
    img = np.full((600, 800, 3), (120, 130, 140), dtype=np.uint8)           # gray table (BGR)
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))      # table texture
    cv2.rectangle(img, (60, 200), (260, 400), (245, 245, 245), -1)          # white card
    cv2.rectangle(img, (60, 200), (260, 400), (40, 40, 40), 2)
    cv2.rectangle(img, (420, 120), (640, 500), (200, 200, 200), 3)          # cup outline
    cv2.rectangle(img, (423, 220), (637, 497), urine_bgr, -1)               # urine (BGR)
    return img


def make_sample_images():
    """
    Save the synthetic scene plus blurry / dark / bright versions of it.
    """
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    img = make_synthetic_scene()

    samples = {
        "good.jpg": img,
        "blurry.jpg": cv2.GaussianBlur(img, (31, 31), 0),
        "dark.jpg": (img * 0.15).astype(np.uint8),
        "bright.jpg": cv2.convertScaleAbs(img, alpha=1.0, beta=150),
    }
    paths = []
    for name, im in samples.items():
        path = os.path.join(SAMPLE_DIR, name)
        cv2.imwrite(path, im)
        paths.append(path)
    return paths


def show_quality_results(paths):
    fig, axes = plt.subplots(2, len(paths), figsize=(4 * len(paths), 7))
    axes = np.array(axes).reshape(2, -1)

    for i, path in enumerate(paths):
        img = prepare_image(path)
        result = assess_quality(img)

        status = "PASS" if result["passed"] else "FAIL"
        print(f"\n{os.path.basename(path)}: {status}")
        print(f"  Blur score      : {result['blur']['score']:.1f}")
        print(f"  Mean brightness : {result['exposure']['mean_brightness']:.1f}")
        print(f"  Glare ratio     : {result['glare']['glare_ratio']:.3f}")
        for p in result["problems"]:
            print(f"  Problem : {p}")
        for w in result["warnings"]:
            print(f"  Warning : {w}")

        # Row 1: image with PASS/FAIL title
        axes[0, i].imshow(to_rgb(img))
        axes[0, i].set_title(f"{os.path.basename(path)} - {status}",
                             color="green" if result["passed"] else "red")
        axes[0, i].axis("off")

        # Row 2: grayscale histogram
        axes[1, i].bar(np.arange(256), result["exposure"]["histogram"], width=1)
        axes[1, i].set_title(f"Blur={result['blur']['score']:.0f}  "
                             f"Mean={result['exposure']['mean_brightness']:.0f}")
        axes[1, i].set_xlim([0, 256])
        axes[1, i].set_xlabel("Pixel Intensity")
        axes[1, i].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("section1_result.png", dpi=100)
    plt.show()


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def collect_image_paths(inputs):
    """
    Turn a photo path, a folder path, or a list of them into a sorted list
    of image file paths. Folders are searched including sub-folders.
    Non-image files and Jupyter's own arguments (e.g. --f=kernel.json)
    are ignored.
    """
    if not inputs:
        return []
    if isinstance(inputs, str):
        inputs = [inputs]

    paths = []
    for item in inputs:
        item = str(item).strip().strip('"')
        if os.path.isdir(item):
            for root, _, files in os.walk(item):
                for f in files:
                    if f.lower().endswith(IMAGE_EXTENSIONS):
                        paths.append(os.path.join(root, f))
        elif item.lower().endswith(IMAGE_EXTENSIONS):
            if os.path.isfile(item):
                paths.append(item)
            else:
                print(f"Warning: file not found, skipped: {item}")
        elif item and not item.startswith("-"):
            print(f"Warning: not an image file or folder, skipped: {item}")
    return sorted(paths)


def get_input_paths():
    """
    Where the photos come from, in this order:
      1. Paths typed in the terminal: python urine_hydration.py <photo or folder>
      2. INPUT_PATH at the top of this file
      3. Nothing -> the demos generate sample images
    """
    from_command_line = collect_image_paths(sys.argv[1:])
    if from_command_line:
        return from_command_line
    paths = collect_image_paths(INPUT_PATH)
    if INPUT_PATH and not paths:
        print(f"Warning: no photos found at INPUT_PATH = {INPUT_PATH}")
    return paths


def limit_for_figure(paths):
    """Only the first MAX_PHOTOS_IN_FIGURE photos are drawn in a figure."""
    if len(paths) > MAX_PHOTOS_IN_FIGURE:
        print(f"\n({len(paths)} photos found - showing the first "
              f"{MAX_PHOTOS_IN_FIGURE} in the figure)")
    return paths[:MAX_PHOTOS_IN_FIGURE]


def run_section1_demo(image_paths=None):
    """
    image_paths: a photo path, a folder path, or a list of them.
                 If None or empty, generated sample images are used.
    """
    image_paths = collect_image_paths(image_paths)
    if image_paths:
        show_quality_results(limit_for_figure(image_paths))
    else:
        show_quality_results(make_sample_images())


# ---------- Section 2 demo ----------

# Simulated light sources as per-channel multipliers (B, G, R).
LIGHTING_CONDITIONS = {
    "Daylight": (1.00, 1.00, 1.00),
    "Warm lamp": (0.65, 0.85, 1.00),      # yellow-orange room lamp
    "Fluorescent": (1.00, 0.95, 0.75),    # cool blue-ish tube light
}


def apply_lighting(img, multipliers):
    """Simulate a colored light source by scaling the B, G, R channels."""
    lit = img.astype(np.float32) * np.array(multipliers, dtype=np.float32)
    return np.clip(lit, 0, 255).astype(np.uint8)


def mean_color_in_box(img, box):
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0)


def make_lighting_samples():
    """Save the synthetic scene under each simulated light source."""
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    scene = make_synthetic_scene()
    paths = []
    for name, mult in LIGHTING_CONDITIONS.items():
        path = os.path.join(SAMPLE_DIR, f"light_{name.lower().replace(' ', '_')}.jpg")
        cv2.imwrite(path, apply_lighting(scene, mult))
        paths.append(path)
    return paths


def show_calibration_results(paths, urine_box=None):
    """
    For each photo show: original, detected card, calibrated image.
    If urine_box is given (synthetic demo), also print how far the urine
    color is from the reference daylight photo before and after calibration.
    """
    n = len(paths)
    fig, axes = plt.subplots(n, 3, figsize=(13, 3.6 * n))
    axes = np.array(axes).reshape(n, 3)

    reference_urine = None
    for i, path in enumerate(paths):
        img = prepare_image(path)
        result = calibrate_color(img)
        calibrated = result["image"]
        name = os.path.basename(path)

        print(f"\n{name}")
        print(f"  Method          : {result['method']}")
        print(f"  Reference color : B={result['reference_color'][0]:.0f} "
              f"G={result['reference_color'][1]:.0f} R={result['reference_color'][2]:.0f}")
        print(f"  Gains (B, G, R) : {np.round(result['gains'], 3)}")
        for w in result["warnings"]:
            print(f"  Warning : {w}")

        if urine_box is not None:
            before = mean_color_in_box(img, urine_box)
            after = mean_color_in_box(calibrated, urine_box)
            if reference_urine is None:
                reference_urine = after   # first photo (daylight) = reference
            err_before = np.linalg.norm(before - reference_urine)
            err_after = np.linalg.norm(after - reference_urine)
            print(f"  Urine BGR before: {np.round(before).astype(int)}  "
                  f"(distance to reference = {err_before:.1f})")
            print(f"  Urine BGR after : {np.round(after).astype(int)}  "
                  f"(distance to reference = {err_after:.1f})")

        overlay = img.copy()
        if result["card_contour"] is not None:
            cv2.drawContours(overlay, [result["card_contour"]], -1, (0, 255, 0), 4)
        elif result["card_mask"] is not None:
            # neutral background: tint the reference pixels green
            overlay[result["card_mask"] > 0] = (0.5 * overlay[result["card_mask"] > 0]
                                                + 0.5 * np.array([0, 255, 0])).astype(np.uint8)

        axes[i, 0].imshow(to_rgb(img))
        axes[i, 0].set_title(f"{name} - Original")
        axes[i, 1].imshow(to_rgb(overlay))
        axes[i, 1].set_title(f"Reference: {result['method']}")
        axes[i, 2].imshow(to_rgb(calibrated))
        axes[i, 2].set_title("Calibrated")
        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig("section2_result.png", dpi=100)
    plt.show()


def run_section2_demo(image_paths=None):
    """
    image_paths: a photo path, a folder path, or a list of them. If None or
                 empty, the synthetic scene under 3 simulated lights is used.
    """
    image_paths = collect_image_paths(image_paths)
    if image_paths:
        show_calibration_results(limit_for_figure(image_paths))
    else:
        show_calibration_results(make_lighting_samples(), urine_box=SAMPLE_URINE_BOX)


# ---------- Section 3 demo ----------

def show_segmentation_results(paths):
    """
    For each photo show: upright image with lid / strip / surface / bottom,
    the urine mask overlay, and the yellowness profile used to find them.
    """
    n = len(paths)
    fig, axes = plt.subplots(n, 3, figsize=(14, 3.8 * n))
    axes = np.array(axes).reshape(n, 3)

    for i, path in enumerate(paths):
        img = calibrate_color(prepare_image(path))["image"]
        seg = segment_urine(img)
        up = seg["image"]
        name = os.path.basename(path)

        print(f"\n{name}")
        print(f"  Rotation : {seg['rotation']}")
        print(f"  Result   : {seg['message']}")
        if seg["surface_y"] is not None:
            print(f"  Surface y: {seg['surface_y']}   Bottom y: {seg['bottom_y']}")

        vis = up.copy()
        if seg["lid_box"] is not None:
            x, y, w, h = seg["lid_box"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for lx1, ly1, lx2, ly2 in seg["hough_lines"]:
            cv2.line(vis, (lx1, ly1), (lx2, ly2), (255, 0, 255), 1)
        if seg["surface_y"] is not None:
            x1, x2 = seg["strip"]
            cv2.line(vis, (x1, seg["surface_y"]), (x2, seg["surface_y"]), (0, 0, 255), 3)
            cv2.line(vis, (x1, seg["bottom_y"]), (x2, seg["bottom_y"]), (255, 0, 0), 3)

        overlay = up.copy()
        if seg["mask"] is not None:
            m = seg["mask"] > 0
            overlay[m] = (0.4 * overlay[m] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)

        axes[i, 0].imshow(to_rgb(vis))
        axes[i, 0].set_title(f"{name[:28]}\nrotated {seg['rotation']} | lid, surface, bottom")
        axes[i, 1].imshow(to_rgb(overlay))
        axes[i, 1].set_title("Urine mask")
        for ax in axes[i, :2]:
            ax.axis("off")

        if seg["profile"] is not None:
            y0 = seg["lid_box"][1] + seg["lid_box"][3]
            rows = np.arange(len(seg["profile"])) + y0
            axes[i, 2].plot(rows, seg["profile"])
            if seg["surface_y"] is not None:
                axes[i, 2].axvline(seg["surface_y"], color="red", label="surface")
                axes[i, 2].axvline(seg["bottom_y"], color="blue", label="bottom")
                axes[i, 2].legend()
        axes[i, 2].set_title("Yellowness profile (Lab b*) below lid")
        axes[i, 2].set_xlabel("Row (y)")
        axes[i, 2].set_ylabel("b*")

    plt.tight_layout()
    plt.savefig("section3_result.png", dpi=90)
    plt.show()


def make_rotated_sample():
    """Synthetic scene with a yellow lid, saved upright and upside down."""
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    img = make_synthetic_scene()
    cv2.rectangle(img, (410, 95), (650, 125), (0, 220, 255), -1)   # yellow lid (BGR)
    paths = []
    for name, im in [("cup_upright.jpg", img), ("cup_rotated.jpg", cv2.rotate(img, cv2.ROTATE_180))]:
        path = os.path.join(SAMPLE_DIR, name)
        cv2.imwrite(path, im)
        paths.append(path)
    return paths


def run_section3_demo(image_paths=None):
    """
    image_paths: a photo path, a folder path, or a list of them. If None or
                 empty, a synthetic cup (upright + upside down) is used.
    """
    image_paths = collect_image_paths(image_paths)
    if image_paths:
        show_segmentation_results(limit_for_figure(image_paths))
    else:
        show_segmentation_results(make_rotated_sample())


# ---------- Sections 4-5 demo ----------

def parse_dataset_filename(name):
    """
    Read the true RGB and label from a dataset file name, e.g.
    '370_Samsung-Galaxy-S22-Ultra_L2_RGB-182-181-165-_UTI_jpg.rf.xxx.jpg'
    Returns (rgb tuple or None, label or None).
    """
    import re
    rgb_match = re.search(r"RGB[-_ ]?\(?(\d+)[-_, ]+(\d+)[-_, ]+(\d+)", name)
    label_match = re.search(r"_([A-Z]{2,})(?:_|\.|$)", name)
    rgb = tuple(int(v) for v in rgb_match.groups()) if rgb_match else None
    label = label_match.group(1) if label_match else None
    return rgb, label


def parse_sample_id(name):
    """Sample number at the start of a dataset file name ('370_Honor...' -> '370')."""
    import re
    match = re.match(r"\s*(\d+)", name)
    return match.group(1) if match else name


def draw_armstrong_chart(ax, level=None):
    """Draw the 8 Armstrong colors as a bar and mark the detected level."""
    for lv, rgb in ARMSTRONG_CHART_RGB.items():
        ax.add_patch(plt.Rectangle((lv - 1, 0), 1, 1, color=np.array(rgb) / 255))
        ax.text(lv - 0.5, 0.5, str(lv), ha="center", va="center", fontsize=9)
    if level is not None:
        ax.add_patch(plt.Rectangle((level - 1, 0), 1, 1, fill=False, edgecolor="red", linewidth=3))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1)
    ax.axis("off")


def show_classification_results(paths, save_path="section5_result.png", show=True, verbose=True):
    """
    Draw one result card per photo (image, urine mask, level + chart).
    save_path: where to save the figure. show=False closes it without
    displaying (used when saving many pages).
    """
    n = len(paths)
    fig = plt.figure(figsize=(13, 3.6 * n))
    grid = fig.add_gridspec(n, 3, width_ratios=[1, 1, 1.4])

    for i, path in enumerate(paths):
        res = analyze_photo(path)
        name = os.path.basename(path)
        true_rgb, true_label = parse_dataset_filename(name)

        if not verbose:
            pass
        elif not res["ok"]:
            print(f"\n{name}")
            print(f"  Stopped at {res['stage']}: {'; '.join(res['messages'])}")
        else:
            print(f"\n{name}")
            f, h = res["features"], res["hydration"]
            print(f"  Urine RGB       : {f['rgb']}" + (f"   (file name RGB: {true_rgb})" if true_rgb else ""))
            print(f"  Lab             : L={f['lab'][0]:.1f} a={f['lab'][1]:.1f} b={f['lab'][2]:.1f}")
            c = res["color"]
            print(f"  Hue / chroma    : {f['hue']:.0f} deg / {f['chroma']:.0f}")
            print(f"  Armstrong level : {h['level_text']}  (score {h['score']:.1f}, {h['status']}),  "
                  f"dE={h['delta_e']:.1f},  confidence={h['confidence']:.2f}")
            print(f"  Color category  : {c['name']} - {c['note']}")
            if true_label:
                print(f"  Dataset label   : {true_label}")
            for m in res["messages"]:
                print(f"  Note: {m}")

        ax_img = fig.add_subplot(grid[i, 0])
        ax_mask = fig.add_subplot(grid[i, 1])
        ax_txt = fig.add_subplot(grid[i, 2])

        if "segmentation" in res:
            seg = res["segmentation"]
            ax_img.imshow(to_rgb(seg["image"]))
            overlay = seg["image"].copy()
            if seg["mask"] is not None:
                m = seg["mask"] > 0
                overlay[m] = (0.4 * overlay[m] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
            ax_mask.imshow(to_rgb(overlay))
        else:
            ax_img.imshow(to_rgb(prepare_image(path)))
        ax_img.set_title(name[:30], fontsize=9)
        ax_mask.set_title("Urine region", fontsize=9)
        ax_img.axis("off")
        ax_mask.axis("off")

        ax_txt.axis("off")
        if res["ok"]:
            f, h = res["features"], res["hydration"]
            ax_txt.add_patch(plt.Rectangle((0.0, 0.62), 0.22, 0.33, color=np.array(f["rgb"]) / 255,
                                           transform=ax_txt.transAxes))
            c = res["color"]
            ax_txt.text(0.26, 0.97, f"Level {h['level_text']} ({h['score']:.1f}) - {h['status']}",
                        transform=ax_txt.transAxes, fontsize=12, weight="bold", va="top")
            ax_txt.text(0.26, 0.85, c["name"], transform=ax_txt.transAxes, fontsize=10,
                        color="darkorange" if c["concern"] else "black", va="top")
            ax_txt.text(0.26, 0.73, c["note"], transform=ax_txt.transAxes, fontsize=8,
                        color="gray", va="top", wrap=True)
            if true_label:
                ax_txt.text(0.26, 0.55, f"Dataset label: {true_label}", transform=ax_txt.transAxes,
                            fontsize=9, color="gray", va="top")
            chart_ax = ax_txt.inset_axes([0.0, 0.08, 1.0, 0.3])
            draw_armstrong_chart(chart_ax, h["level"])
        else:
            ax_txt.text(0, 0.5, f"Not analysed:\n{'; '.join(res['messages'])}", fontsize=10,
                        color="red", wrap=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=90)
    if show:
        plt.show()
    else:
        plt.close(fig)


def save_all_result_cards(image_paths, output_dir="all_results", per_page=6):
    """
    Save result cards for EVERY photo as image files, per_page photos per
    page: all_results/results_page_001.png, results_page_002.png, ...
    Nothing is displayed in the notebook (fast and safe for hundreds of photos).
    """
    image_paths = collect_image_paths(image_paths)
    if not image_paths:
        print("No photos to process.")
        return []
    os.makedirs(output_dir, exist_ok=True)
    n_pages = (len(image_paths) + per_page - 1) // per_page
    saved = []
    for page in range(n_pages):
        chunk = image_paths[page * per_page:(page + 1) * per_page]
        path = os.path.join(output_dir, f"results_page_{page + 1:03d}.png")
        show_classification_results(chunk, save_path=path, show=False, verbose=False)
        saved.append(path)
        print(f"  saved page {page + 1}/{n_pages}: {path}  ({len(chunk)} photos)")
    print(f"\nAll {len(image_paths)} result cards saved in: {os.path.abspath(output_dir)}")
    return saved


def run_section5_demo(image_paths=None):
    """
    image_paths: a photo path, a folder path, or a list of them. If None or
                 empty, the synthetic cup is used.
    """
    image_paths = collect_image_paths(image_paths)
    if image_paths:
        show_classification_results(limit_for_figure(image_paths))
    else:
        show_classification_results(make_rotated_sample())


# ---------- Section 6 demo ----------

# A simulated day: (time, Armstrong level of the synthetic urine color)
DEMO_DAY = [("07:10", 6), ("09:30", 4), ("11:45", 3), ("13:20", 2),
            ("15:40", 4), ("17:30", 5), ("19:50", 3), ("22:15", 2)]


def make_day_samples():
    """Synthetic cups whose urine colors follow DEMO_DAY (with a yellow lid)."""
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    paths = []
    for clock, level in DEMO_DAY:
        r, g, b = ARMSTRONG_CHART_RGB[level]
        img = make_synthetic_scene(urine_bgr=(b, g, r))
        cv2.rectangle(img, (410, 95), (650, 125), (0, 220, 255), -1)    # yellow lid
        path = os.path.join(SAMPLE_DIR, f"day_{clock.replace(':', '')}_level{level}.jpg")
        cv2.imwrite(path, img)
        paths.append(path)
    return paths


def run_section6_demo(image_paths=None, day="2026-12-02"):
    """
    Simulate one day of tracking. The photos are analysed with the full
    pipeline and logged at the times in DEMO_DAY (SIMULATED times, because
    dataset photos have no real capture time). A separate demo log is used,
    so your real hydration_log.csv is not changed.
    """
    image_paths = collect_image_paths(image_paths)
    if not image_paths:
        image_paths = make_day_samples()
    image_paths = image_paths[:len(DEMO_DAY)]

    demo_log = "demo_hydration_log.csv"
    if os.path.exists(demo_log):
        os.remove(demo_log)

    print(f"\nSimulating a day with {len(image_paths)} photo(s) (times are simulated):")
    for (clock, _), path in zip(DEMO_DAY, image_paths):
        result = analyze_photo(path)
        when = datetime.strptime(f"{day} {clock}", "%Y-%m-%d %H:%M")
        entry = add_to_log(result, timestamp=when, log_path=demo_log)
        if entry:
            print(f"  {clock}  {os.path.basename(path)[:34]:<35} level {entry['level']:<3} {entry['status']}")
        else:
            print(f"  {clock}  {os.path.basename(path)[:34]:<35} skipped: {'; '.join(result['messages'])[:50]}")

    entries = load_log(demo_log, day=day)
    print_daily_summary(daily_summary(entries))
    plot_daily_hydration(entries, title=f"Hydration on {day} (simulated times)",
                         save_path="section6_result.png")


# ---------- Batch summary (all photos) ----------

def run_batch_summary(image_paths):
    """
    Run the full pipeline on EVERY photo (no figures) and print one line per
    photo plus totals. If file names contain dataset labels, they are shown
    next to the prediction so you can compare.
    """
    image_paths = collect_image_paths(image_paths)
    if not image_paths:
        print("No photos to process.")
        return []

    print(f"\n{'=' * 102}\nBATCH SUMMARY - {len(image_paths)} photo(s)\n{'=' * 102}")
    print(f"{'Photo':<30}{'Urine RGB':<17}{'Level':<11}{'Status':<19}{'Color':<23}{'Label'}")
    rows = []
    for path in image_paths:
        name = os.path.basename(path)
        true_rgb, label = parse_dataset_filename(name)
        try:
            res = analyze_photo(path)
        except Exception as error:          # one bad file must not stop the batch
            res = {"ok": False, "stage": "error", "messages": [str(error)]}

        row = {"photo": name, "path": path, "label": label, "true_rgb": true_rgb, "ok": res["ok"],
               "stage": res["stage"], "message": "; ".join(res["messages"])}
        if res["ok"]:
            row.update({
                "rgb": res["features"]["rgb"],
                "level": res["hydration"]["level"],
                "level_text": res["hydration"]["level_text"],
                "score": res["hydration"]["score"],
                "status": res["hydration"]["status"],
                "color": res["color"]["name"],
                "features": res["features"],
            })
            level = f"{row['level_text']} ({row['score']:.1f})"
            print(f"{name[:29]:<30}{str(row['rgb']):<17}{level:<11}{row['status']:<19}"
                  f"{row['color'][:22]:<23}{label or ''}")
        else:
            print(f"{name[:29]:<30}FAILED at {res['stage']}: {row['message'][:45]:<45}  {label or ''}")
        rows.append(row)

    done = [r for r in rows if r["ok"]]
    print(f"\nAnalysed successfully: {len(done)}/{len(rows)}")
    failed_stages = {}
    for r in rows:
        if not r["ok"]:
            failed_stages[r["stage"]] = failed_stages.get(r["stage"], 0) + 1
    for stage, count in failed_stages.items():
        print(f"  Failed at {stage}: {count}")
    return rows


# ---------- Dataset evaluation (uses labels in file names) ----------

# Which predicted hydration statuses count as "agreeing" with each label.
LABEL_EXPECTED_STATUS = {
    "NORMAL": {"Hydrated"},
    "HYDRATED": {"Hydrated"},
    "DEHYDRATED": {"Mildly dehydrated", "Dehydrated"},
}


def color_difference(rgb1, rgb2):
    """Delta E (CIE76) between two RGB colors."""
    return float(np.linalg.norm(rgb_to_lab(rgb1) - rgb_to_lab(rgb2)))


def evaluate_dataset(image_paths):
    """
    Run the whole pipeline on a labeled dataset folder and report:
      - color accuracy (measured vs file-name RGB)
      - hydration agreement with NORMAL / DEHYDRATED labels
      - Armstrong level distribution per label
    """
    rows = run_batch_summary(image_paths)
    done = [r for r in rows if r["ok"] and r["label"]]
    if not done:
        print("\nNo analysed photos with labels in their file names.")
        return rows

    labels = sorted({r["label"] for r in done})
    print(f"\n{'=' * 70}\nEVALUATION ({len(done)} labeled photos analysed)\n{'=' * 70}")

    # Color accuracy: measured urine color vs the RGB stored in the file name
    pairs = [(r["rgb"], r["true_rgb"]) for r in done if r.get("true_rgb")]
    if pairs:
        diffs = [color_difference(m, t) for m, t in pairs]
        print(f"\nColor accuracy (measured vs file-name RGB, Delta E), {len(diffs)} photos:")
        print(f"  median {np.median(diffs):.1f}   mean {np.mean(diffs):.1f}   max {max(diffs):.1f}")
        print("  (Delta E < 2.3 is barely visible, < 10 is a small difference)")

    print("\nHydration agreement:")
    for lab, expected in LABEL_EXPECTED_STATUS.items():
        sub = [r for r in done if r["label"] == lab]
        if sub:
            agree = sum(r["status"] in expected for r in sub)
            print(f"  {lab:<12} {agree}/{len(sub)} agree ({agree / len(sub):.0%})")

    print("\nArmstrong level counts per label:")
    print(f"  {'Label':<12}" + "".join(f"{lv:>5}" for lv in range(1, 9)))
    for lab in labels:
        counts = [sum(r["level"] == lv for r in done if r["label"] == lab) for lv in range(1, 9)]
        print(f"  {lab:<12}" + "".join(f"{c:>5}" for c in counts))

    print("\nNote: the same sample appears in several photos (phones, angles),")
    print("so these numbers are optimistic. Report them as a first check.")
    return rows


# =============================================================================
# MAIN
# =============================================================================
# APP:     streamlit run urine_hydration.py   (opens the web app in your browser)
#
# DEMOS - EASIEST: set INPUT_PATH at the top of this file, then run the file.
#
# Terminal : python urine_hydration.py                  -> uses INPUT_PATH
#            python urine_hydration.py C:\photos        -> a whole folder
#            python urine_hydration.py photo.jpg         -> one photo
# Notebook : %run urine_hydration.py                    -> uses INPUT_PATH
#            run_section3_demo(r"C:\photos")            -> one demo, a folder
#            run_section3_demo(r"C:\photos\365.jpg")    -> one demo, one photo
#            run_section5_demo(r"C:\photos")            -> hydration result
#            save_all_result_cards(r"C:\photos")        -> result cards of ALL photos as PNG pages
#            run_section6_demo()                         -> simulated day of tracking
#            show_day("2026-12-02")                      -> charts for one day of your log
#            run_batch_summary(r"C:\photos")            -> table of all photos
#            evaluate_dataset(r"C:\photos")             -> accuracy vs labels

if __name__ == "__main__" and running_in_streamlit():
    run_app()                        # started with: streamlit run urine_hydration.py

elif __name__ == "__main__":
    paths = get_input_paths()
    if paths:
        print(f"Using {len(paths)} photo(s)")
    else:
        print("No INPUT_PATH set - running demos on generated sample images")
    if len(paths) > MAX_PHOTOS_IN_FIGURE:
        evaluate_dataset(paths)      # every photo as a table + accuracy vs labels
    run_section1_demo(paths)         # figures: first MAX_PHOTOS_IN_FIGURE photos
    run_section2_demo(paths)
    run_section3_demo(paths)
    run_section5_demo(paths)
    run_section6_demo(paths)
    if len(paths) > MAX_PHOTOS_IN_FIGURE:
        print(f"\nThe figures above show only the first {MAX_PHOTOS_IN_FIGURE} photos.")
        print("Saving result cards for ALL photos ...")
        save_all_result_cards(paths)
