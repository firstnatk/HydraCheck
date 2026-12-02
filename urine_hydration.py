"""
Urine Hydration Analysis System
EGBI 443 Image Processing in Medicine - Final Project
"""
import os
import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt



# - One photo  : INPUT_PATH = r"C:\Users\you\Desktop\urine\365.jpg"
# - A folder   : INPUT_PATH = r"C:\Users\you\Desktop\urine"
#                (all .jpg / .png photos inside it are used)
# - Leave empty ("") to run the demos on generated sample images.
# Keep the r before the quotes: it makes Windows backslashes work.
INPUT_PATH = r"C:\Users\WTNWP\OneDrive\Documents\OneDrive\EGBI443\project test"

MAX_PHOTOS_IN_FIGURE = 6


MAX_IMAGE_SIZE = 1000

FRAME_COLOR_TOLERANCE = 40

FRAME_MIN_UNIFORMITY = 0.90

FRAME_MAX_RATIO = 0.05
FRAME_SAFETY_MARGIN = 3

BLUR_GRID = 8
BLUR_THRESHOLD = 30.0


MIN_BRIGHTNESS = 50
MAX_BRIGHTNESS = 210


DARK_PIXEL_VALUE = 10
BRIGHT_PIXEL_VALUE = 245

MAX_CLIPPED_RATIO = 0.30

GLARE_V_MIN = 240
GLARE_S_MAX = 30

MAX_GLARE_RATIO = 0.05



CARD_S_MAX = 90
CARD_V_MIN = 150

CARD_MIN_AREA_RATIO = 0.01
CARD_MAX_AREA_RATIO = 0.50

CARD_MIN_FILL_RATIO = 0.85

CARD_ERODE_SIZE = 15

NEUTRAL_S_MAX = 40
NEUTRAL_V_MIN = 60
NEUTRAL_V_MAX = 245          # brighter pixels are glare / clipped, excluded
NEUTRAL_MIN_RATIO = 0.05     # need at least 5% of the image to be neutral

WHITE_TARGET = 230

CARD_CLIPPED_VALUE = 250


LID_H_MIN, LID_H_MAX = 24, 34
LID_S_MIN = 170
LID_V_MIN = 170
LID_MIN_AREA_RATIO = 0.005


STRIP_MARGIN = 0.20             # skip 20% of the lid width on each side

PROFILE_WINDOW = 0.04

MIN_SURFACE_JUMP = 5.0

TEXT_DARK_VALUE = 90
TEXT_MAX_YELLOWNESS = 5         # Lab b* below this = not yellow

HOUGH_SNAP_DISTANCE = 12

LIQUID_INNER_MARGIN = 0.10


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

HYDRATION_STATUS = {
    1: "Hydrated", 2: "Hydrated", 3: "Hydrated",
    4: "Mildly dehydrated", 5: "Mildly dehydrated",
    6: "Dehydrated", 7: "Dehydrated", 8: "Dehydrated",
}

L_WEIGHT_WITH_CARD = 1.0
L_WEIGHT_WITHOUT_CARD = 0.3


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

CONCERNING_CATEGORIES = {"Green / blue", "Red / reddish brown"}

BEYOND_CHART_HUE_MARGIN = 8


LOG_PATH = "hydration_log.csv"

DAY_PERIODS = [
    ("Night", 0, 6),
    ("Morning", 6, 12),
    ("Afternoon", 12, 18),
    ("Evening", 18, 24),
]

STATUS_COLORS = {
    "Hydrated": "#4caf50",
    "Mildly dehydrated": "#ffb300",
    "Dehydrated": "#e53935",
}



def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not load image: {path}. "
                         "Check the file name and location.")
    return img


def resize_image(img, max_size=MAX_IMAGE_SIZE):

    h, w = img.shape[:2]
    scale = max_size / max(h, w)
    if scale >= 1:
        return img
    new_size = (int(w * scale), int(h * scale))
    # INTER_AREA is the recommended interpolation for shrinking images
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def to_rgb(img):

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_gray(img):
 
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def remove_frame(img):
 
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


    if top >= max_h or bottom >= max_h or left >= max_w or right >= max_w:
        return img, None
    if min(top, bottom, left, right) == 0:
        return img, None

    m = FRAME_SAFETY_MARGIN
    cropped = img[top + m: h - bottom - m, left + m: w - right - m]
    return cropped, frame_color


def prepare_image(path):

    img = load_image(path)
    img, _ = remove_frame(img)
    return resize_image(img)




def check_blur(img):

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



def find_white_card(img):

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

    card_pixels = img[card_mask > 0].astype(np.float32)   # shape (N, 3) in BGR
    card_color = np.median(card_pixels, axis=0)
    gains = WHITE_TARGET / np.maximum(card_color, 1.0)

    calibrated = img.astype(np.float32) * gains           # broadcast per channel
    calibrated = np.clip(calibrated, 0, 255).astype(np.uint8)
    return calibrated, card_color, gains


def find_neutral_background(img):

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = ((s <= NEUTRAL_S_MAX) & (v >= NEUTRAL_V_MIN) & (v <= NEUTRAL_V_MAX)).astype(np.uint8) * 255
  
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask


def white_balance_neutral_background(img, neutral_mask):

    pixels = img[neutral_mask > 0].astype(np.float32)
    ref = np.median(pixels, axis=0)
    gains = ref.mean() / np.maximum(ref, 1.0)
    calibrated = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return calibrated, ref, gains


def white_balance_gray_world(img):
    means = img.reshape(-1, 3).astype(np.float32).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1.0)
    calibrated = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return calibrated, means, gains


def calibrate_color(img):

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




def find_lid(img):

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((h >= LID_H_MIN) & (h <= LID_H_MAX) &
            (s >= LID_S_MIN) & (v >= LID_V_MIN)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None, None

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_area = areas.max()
    if largest_area < LID_MIN_AREA_RATIO * mask.size:
        return None, None
    candidates = [i + 1 for i, a in enumerate(areas) if a >= 0.3 * largest_area]
    candidates = sorted(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:2]

    if len(candidates) == 1:
        lid = candidates[0]
    else:
        
        (cx1, cy1), (cx2, cy2) = centroids[candidates[0]], centroids[candidates[1]]
        cup_is_vertical = abs(cy2 - cy1) >= abs(cx2 - cx1)
      
        dim = cv2.CC_STAT_WIDTH if cup_is_vertical else cv2.CC_STAT_HEIGHT
        lid = max(candidates, key=lambda i: stats[i, dim])

    x, y, w, h = stats[lid, :4]
    lid_mask = (labels == lid).astype(np.uint8) * 255
    return (int(x), int(y), int(w), int(h)), lid_mask


def orient_upright(img):
 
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

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_star = lab[:, :, 2] - 128
    return (to_gray(img) <= TEXT_DARK_VALUE) & (b_star < TEXT_MAX_YELLOWNESS)


def yellowness_profile(img, x1, x2, y_start):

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

    height = bottom_y - surface_y
    top = int(surface_y + LIQUID_INNER_MARGIN * height)
    bottom = int(bottom_y - LIQUID_INNER_MARGIN * height)
    if bottom - top < 5:
        result["message"] = "Liquid region too small"
        return result

    mask = np.zeros(upright.shape[:2], np.uint8)
    mask[top:bottom, x1:x2] = 255

    hsv = cv2.cvtColor(upright, cv2.COLOR_BGR2HSV)
    glare = (hsv[:, :, 2] >= GLARE_V_MIN) & (hsv[:, :, 1] <= GLARE_S_MAX)
    mask[glare | marker_text_mask(upright)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    result["mask"] = mask
    result["found"] = np.count_nonzero(mask) > 0
    result["message"] = "Urine region found" if result["found"] else "Urine region empty after cleaning"
    return result




def rgb_to_lab(rgb):
   
    pixel = np.uint8([[list(rgb)[::-1]]])                 # RGB -> BGR pixel
    lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    return np.array([lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128])


def extract_features(seg):
 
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




ARMSTRONG_CHART_LAB = {level: rgb_to_lab(rgb) for level, rgb in ARMSTRONG_CHART_RGB.items()}


def classify_hydration(features, card_found):
 
    l_weight = L_WEIGHT_WITH_CARD if card_found else L_WEIGHT_WITHOUT_CARD
    sample = np.array(features["lab"])

    distances = {}
    for level, ref in ARMSTRONG_CHART_LAB.items():
        diff = sample - ref
        distances[level] = float(np.sqrt((l_weight * diff[0]) ** 2 + diff[1] ** 2 + diff[2] ** 2))

    ranked = sorted(distances, key=distances.get)
    best, second = ranked[0], ranked[1]

    d1, d2 = distances[best], distances[second]
    confidence = float((d2 - d1) / max(d2, 1e-6))

    score = armstrong_score(sample, best, l_weight)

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

    w = np.array([l_weight, 1.0, 1.0])            # same L* weight as Delta E
    s_vec = np.array(sample_lab) * w

    best_ref = ARMSTRONG_CHART_LAB[best] * w
    candidates = [lv for lv in (best - 1, best + 1) if lv in ARMSTRONG_CHART_LAB]
    nb = min(candidates, key=lambda lv: np.linalg.norm(s_vec - ARMSTRONG_CHART_LAB[lv] * w))
    seg = ARMSTRONG_CHART_LAB[nb] * w - best_ref
    t = float(np.dot(s_vec - best_ref, seg) / max(np.dot(seg, seg), 1e-6))

    t = min(t, 0.5)
    if best in (1, 8):
        t = max(t, -0.9)
    else:
        t = max(t, -0.5)
    score = best + t * (nb - best)
    return float(np.clip(score, 1.0, 8.9))


def color_category(features):

    L, chroma, hue = features["lab"][0], features["chroma"], features["hue"]

    if chroma < COLORLESS_CHROMA:
        return {"name": "Colorless / very pale",
                "note": "Very dilute urine - well hydrated (or drinking a lot)",
                "concern": False}

    if hue > 300:
        hue = 0
    for name, h_min, h_max, note in COLOR_CATEGORIES:
        if h_min <= hue < h_max:
            if name in ("Amber", "Yellow") and L < DARK_LIGHTNESS:
                name = "Dark " + name.lower()
            return {"name": name, "note": note, "concern": name in CONCERNING_CATEGORIES}
    return {"name": "Unknown", "note": "", "concern": False}


def analyze_photo(path):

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



import csv
from datetime import datetime

LOG_COLUMNS = ["timestamp", "photo", "level", "score", "status", "color_category", "r", "g", "b"]


def photo_timestamp(path):
    """Time the photo was taken (EXIF), or the file time if there is none."""
    try:
        from PIL import Image          
        with Image.open(path) as im:
            exif = im.getexif()
            value = exif.get_ifd(0x8769).get(36867) or exif.get(306)   
        if value:
            return datetime.strptime(str(value).strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return datetime.fromtimestamp(os.path.getmtime(path))


def add_to_log(result, timestamp=None, log_path=LOG_PATH):
 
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

    if not entries:
        return None
    scores = [e["score"] for e in entries]
    counts = {status: sum(e["status"] == status for e in entries) for status in STATUS_COLORS}
    latest = entries[-1]

  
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


def plot_daily_hydration(entries, title=None, save_path="section6_daily.png"):

    if not entries:
        print("No log entries for this day.")
        return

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
    plt.show()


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
  
    entries = load_log(log_path)
    if not entries:
        print(f"The log is empty: {log_path}")
        return
    if day is None:
        day = entries[-1]["time"].strftime("%Y-%m-%d")
    entries = [e for e in entries if e["timestamp"].startswith(str(day))]
    print_daily_summary(daily_summary(entries))
    plot_daily_hydration(entries)




SAMPLE_DIR = "samples"


SAMPLE_URINE_BOX = (433, 240, 627, 487)
SAMPLE_URINE_BGR = (60, 190, 230)


def make_synthetic_scene(urine_bgr=SAMPLE_URINE_BGR):
  
    rng = np.random.default_rng(0)
    img = np.full((600, 800, 3), (120, 130, 140), dtype=np.uint8)           # gray table (BGR)
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))      # table texture
    cv2.rectangle(img, (60, 200), (260, 400), (245, 245, 245), -1)          # white card
    cv2.rectangle(img, (60, 200), (260, 400), (40, 40, 40), 2)
    cv2.rectangle(img, (420, 120), (640, 500), (200, 200, 200), 3)          # cup outline
    cv2.rectangle(img, (423, 220), (637, 497), urine_bgr, -1)               # urine (BGR)
    return img


def make_sample_images():
 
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

   
        axes[0, i].imshow(to_rgb(img))
        axes[0, i].set_title(f"{os.path.basename(path)} - {status}",
                             color="green" if result["passed"] else "red")
        axes[0, i].axis("off")

      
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

    from_command_line = collect_image_paths(sys.argv[1:])
    if from_command_line:
        return from_command_line
    paths = collect_image_paths(INPUT_PATH)
    if INPUT_PATH and not paths:
        print(f"Warning: no photos found at INPUT_PATH = {INPUT_PATH}")
    return paths


def limit_for_figure(paths):
 
    if len(paths) > MAX_PHOTOS_IN_FIGURE:
        print(f"\n({len(paths)} photos found - showing the first "
              f"{MAX_PHOTOS_IN_FIGURE} in the figure)")
    return paths[:MAX_PHOTOS_IN_FIGURE]


def run_section1_demo(image_paths=None):

    image_paths = collect_image_paths(image_paths)
    if image_paths:
        show_quality_results(limit_for_figure(image_paths))
    else:
        show_quality_results(make_sample_images())



LIGHTING_CONDITIONS = {
    "Daylight": (1.00, 1.00, 1.00),
    "Warm lamp": (0.65, 0.85, 1.00),      # yellow-orange room lamp
    "Fluorescent": (1.00, 0.95, 0.75),    # cool blue-ish tube light
}


def apply_lighting(img, multipliers):
    lit = img.astype(np.float32) * np.array(multipliers, dtype=np.float32)
    return np.clip(lit, 0, 255).astype(np.uint8)


def mean_color_in_box(img, box):
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0)


def make_lighting_samples():
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    scene = make_synthetic_scene()
    paths = []
    for name, mult in LIGHTING_CONDITIONS.items():
        path = os.path.join(SAMPLE_DIR, f"light_{name.lower().replace(' ', '_')}.jpg")
        cv2.imwrite(path, apply_lighting(scene, mult))
        paths.append(path)
    return paths


def show_calibration_results(paths, urine_box=None):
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
    image_paths = collect_image_paths(image_paths)
    if image_paths:
        show_calibration_results(limit_for_figure(image_paths))
    else:
        show_calibration_results(make_lighting_samples(), urine_box=SAMPLE_URINE_BOX)



def show_segmentation_results(paths):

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
    image_paths = collect_image_paths(image_paths)
    if image_paths:
        show_segmentation_results(limit_for_figure(image_paths))
    else:
        show_segmentation_results(make_rotated_sample())




def parse_dataset_filename(name):
    import re
    rgb_match = re.search(r"RGB[-_ ]?\(?(\d+)[-_, ]+(\d+)[-_, ]+(\d+)", name)
    label_match = re.search(r"_([A-Z]{2,})(?:_|\.|$)", name)
    rgb = tuple(int(v) for v in rgb_match.groups()) if rgb_match else None
    label = label_match.group(1) if label_match else None
    return rgb, label


def parse_sample_id(name):
    import re
    match = re.match(r"\s*(\d+)", name)
    return match.group(1) if match else name


def draw_armstrong_chart(ax, level=None):
    for lv, rgb in ARMSTRONG_CHART_RGB.items():
        ax.add_patch(plt.Rectangle((lv - 1, 0), 1, 1, color=np.array(rgb) / 255))
        ax.text(lv - 0.5, 0.5, str(lv), ha="center", va="center", fontsize=9)
    if level is not None:
        ax.add_patch(plt.Rectangle((level - 1, 0), 1, 1, fill=False, edgecolor="red", linewidth=3))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1)
    ax.axis("off")


def show_classification_results(paths, save_path="section5_result.png", show=True, verbose=True):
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
    plt.savefig("section5_result.png", dpi=90)
    plt.show()


def run_section5_demo(image_paths=None):
    image_paths = collect_image_paths(image_paths)
    if image_paths:
        show_classification_results(limit_for_figure(image_paths))
    else:
        show_classification_results(make_rotated_sample())


DEMO_DAY = [("07:10", 6), ("09:30", 4), ("11:45", 3), ("13:20", 2),
            ("15:40", 4), ("17:30", 5), ("19:50", 3), ("22:15", 2)]


def make_day_samples():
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



def run_batch_summary(image_paths):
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


LABEL_EXPECTED_STATUS = {
    "NORMAL": {"Hydrated"},
    "HYDRATED": {"Hydrated"},
    "DEHYDRATED": {"Mildly dehydrated", "Dehydrated"},
}


def color_difference(rgb1, rgb2):
    """Delta E (CIE76) between two RGB colors."""
    return float(np.linalg.norm(rgb_to_lab(rgb1) - rgb_to_lab(rgb2)))


def evaluate_dataset(image_paths):

    rows = run_batch_summary(image_paths)
    done = [r for r in rows if r["ok"] and r["label"]]
    if not done:
        print("\nNo analysed photos with labels in their file names.")
        return rows

    labels = sorted({r["label"] for r in done})
    print(f"\n{'=' * 70}\nEVALUATION ({len(done)} labeled photos analysed)\n{'=' * 70}")

    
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



if __name__ == "__main__":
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
