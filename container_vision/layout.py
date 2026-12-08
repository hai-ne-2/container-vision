#!/usr/bin/env python3
"""Traditional, label-free crop layout analysis for the M2.3.2 pilot.

Masks locate text; all stitched glyphs/lines come from the original RGB crop.
No transcript, checksum, or reviewed layout enters these functions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Normalized:
    image: np.ndarray
    success: bool
    reason: str
    layout: str
    segments: int = 0
    box_found: bool = False
    ransac_inliers: int = 0
    homography_used: bool = False
    lines: tuple[np.ndarray, ...] = ()


def gray(rgb: np.ndarray, filter_name: str = "raw") -> np.ndarray:
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if filter_name == "hist_eq":
        out = cv2.equalizeHist(out)
    elif filter_name == "clahe":
        out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(out)
    elif filter_name == "gaussian":
        out = cv2.GaussianBlur(out, (3, 3), 0.8)
    elif filter_name == "median":
        out = cv2.medianBlur(out, 3)
    elif filter_name != "raw":
        raise ValueError(filter_name)
    return out


def foreground(rgb: np.ndarray, filter_name: str = "raw", threshold: str = "otsu",
               morphology: str = "none") -> tuple[np.ndarray, str]:
    g = gray(rgb, filter_name)
    if threshold == "otsu":
        _, dark = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    elif threshold == "adaptive":
        block = max(3, (min(g.shape) // 4) | 1)
        block = min(block, min(g.shape) if min(g.shape) % 2 else min(g.shape) - 1)
        dark = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, 7)
    else:
        raise ValueError(threshold)
    light = cv2.bitwise_not(dark)

    def score(mask: np.ndarray) -> float:
        binary = mask > 0
        occupancy = float(binary.mean())
        border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
        # Reject masks that mostly describe background, then prefer sparse borders.
        return abs(occupancy - 0.22) + 1.5 * float(border.mean())

    mask, polarity = (dark, "dark_on_light") if score(dark) <= score(light) else (light, "light_on_dark")
    if morphology != "none" and min(g.shape) >= 35:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        if morphology in ("open", "open_close"):
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if morphology in ("close", "open_close"):
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask, polarity


def runs(values: np.ndarray, minimum: int, bridge: int = 0) -> list[tuple[int, int]]:
    active = np.flatnonzero(values)
    if not len(active):
        return []
    result = []
    start = previous = int(active[0])
    for index in active[1:]:
        index = int(index)
        if index - previous <= bridge + 1:
            previous = index
        else:
            if previous + 1 - start >= minimum:
                result.append((start, previous + 1))
            start = previous = index
    if previous + 1 - start >= minimum:
        result.append((start, previous + 1))
    return result


def projected_regions(mask: np.ndarray, axis: int = 1, vertical: bool = False) -> list[tuple[int, int]]:
    # axis=1 sums x and returns y bands; axis=0 sums y and returns x bands.
    profile = np.count_nonzero(mask, axis=axis).astype(np.float32)
    n = len(profile)
    if n == 0 or profile.max() == 0:
        return []
    smooth = max(1, n // (100 if vertical else 65))
    if smooth > 1:
        profile = np.convolve(profile, np.ones(smooth) / smooth, mode="same")
    active = profile >= max(1.0, profile.max() * (0.055 if vertical else 0.10))
    return runs(active, max(2, int(n * (0.012 if vertical else 0.025))),
                max(1, int(n * (0.003 if vertical else 0.012))))


def components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    area = mask.shape[0] * mask.shape[1]
    return [(int(x), int(y), int(w), int(h), int(a)) for x, y, w, h, a in stats[1:count]
            if max(2, area * 0.00004) <= a <= area * 0.2 and w >= 1 and h >= 2]


def classify_layout(rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[str, dict]:
    if mask is None:
        mask, _ = foreground(rgb)
    h, w = mask.shape
    cc = components(mask)
    bands = projected_regions(mask, vertical=True)
    if len(cc) < 3 or np.count_nonzero(mask) < 8:
        return "unknown", {"components": len(cc), "row_bands": len(bands), "aspect": w / h}
    centroids = np.array([(x + cw / 2, y + ch / 2) for x, y, cw, ch, _ in cc])
    xspread = float(np.ptp(centroids[:, 0])) / max(1, w)
    yspread = float(np.ptp(centroids[:, 1])) / max(1, h)
    # The geometry gates must agree with row structure and component distribution.
    if h / w > 2.1 and len(cc) >= 6 and yspread > 0.55 and (len(bands) >= 4 or w / h < 0.3):
        label = "vertical_upright"
    elif 2 <= len(bands) <= 4 and 0.55 <= w / h <= 2.5 and yspread > 0.25:
        label = "multi_line"
    elif w / h > 2.1 and xspread > 0.35 and len(bands) <= 4:
        label = "horizontal"
    elif h / w > 1.4 and xspread > 0.32 and len(bands) <= 3:
        label = "sideways_rotated"
    else:
        label = "unknown"
    return label, {"components": len(cc), "row_bands": len(bands),
                   "aspect": round(w / h, 3), "xspread": round(xspread, 3),
                   "yspread": round(yspread, 3)}


def roi(rgb: np.ndarray, y0: int, y1: int, x0: int | None = None,
        x1: int | None = None) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0 = 0 if x0 is None else x0
    x1 = w if x1 is None else x1
    return rgb[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]


def stitch(parts: list[np.ndarray], height: int = 48) -> np.ndarray:
    if not parts:
        raise ValueError("cannot stitch empty list")
    scaled = []
    for part in parts:
        if not part.size:
            continue
        h, w = part.shape[:2]
        target_w = min(256, max(2, round(w * height / max(1, h))))
        scaled.append(cv2.resize(part, (target_w, height), interpolation=cv2.INTER_CUBIC))
    if not scaled:
        raise ValueError("all segments empty")
    margin = max(3, height // 10)
    canvas = np.full((height + 12, sum(x.shape[1] for x in scaled)
                      + margin * (len(scaled) - 1) + 12, 3), 255, np.uint8)
    x = 6
    for part in scaled:
        canvas[6:6 + height, x:x + part.shape[1]] = part
        x += part.shape[1] + margin
    return canvas


def rotate_vertical(rgb: np.ndarray) -> np.ndarray:
    """Map upright top-to-bottom code order to left-to-right without changing its label.

    The whole crop is rotated; each formerly upright glyph becomes sideways.
    This is an input adapter, not a claim that the horizontal recognizer can
    already read rotated glyphs.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("Expected nonempty HWC RGB image")
    return cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)


def two_line_components(mask: np.ndarray) -> tuple[tuple[int, int, int, int], ...]:
    """Find two overlapping-x rows of glyph components without transcript hints.

    Unlike a full-row projection, a container seam can cross both text rows.
    The decision uses substantial connected components, their y separation,
    and shared x coverage; slanted one-line text should have overlapping y
    envelopes and fail the separation gate.
    """
    h, w = mask.shape
    cc = components(mask)
    if len(cc) < 6:
        return ()
    median_area = float(np.median([item[4] for item in cc]))
    glyphs = [item for item in cc if item[4] >= max(4, median_area * .25)
              and item[3] <= h * .7 and item[2] <= w * .35]
    if len(glyphs) < 6:
        return ()
    glyphs.sort(key=lambda item: item[1] + item[3] / 2)
    centers = np.array([y + ch / 2 for _, y, _, ch, _ in glyphs])
    split = min(range(3, len(glyphs) - 2), key=lambda k:
                float(np.sum((centers[:k] - centers[:k].mean()) ** 2)
                      + np.sum((centers[k:] - centers[k:].mean()) ** 2)))
    upper, lower = glyphs[:split], glyphs[split:]
    center_gap = float(centers[split:].mean() - centers[:split].mean())
    spread = float(centers[:split].std() + centers[split:].std())
    median_height = float(np.median([item[3] for item in glyphs]))
    box_gap = min(item[1] for item in lower) - max(item[1] + item[3] for item in upper)
    def bounds(items):
        return (min(item[0] for item in items), min(item[1] for item in items),
                max(item[0] + item[2] for item in items),
                max(item[1] + item[3] for item in items))
    top, bottom = bounds(upper), bounds(lower)
    top_width, bottom_width = top[2] - top[0], bottom[2] - bottom[0]
    horizontal_overlap = max(0, min(top[2], bottom[2]) - max(top[0], bottom[0]))
    if (center_gap < .6 * median_height or center_gap < .27 * h
            or center_gap / (spread + 1) < 2
            or box_gap < -.1 * median_height
            or min(top_width, bottom_width) < .25 * w
            or horizontal_overlap < .6 * min(top_width, bottom_width)):
        return ()
    return top, bottom


def classify_layout_v2(rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[str, dict]:
    """Conservative two-row extension; old classifier and L0–L6 are unchanged."""
    if mask is None:
        mask, _ = foreground(rgb)
    label, details = classify_layout(rgb, mask)
    if label in ("horizontal", "unknown"):
        boxes = two_line_components(mask)
        if boxes:
            details = {**details, "two_line_component_boxes": boxes}
            label = "multi_line"
    return label, details


def vertical_component_regions(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Group overlapping glyph pieces, keeping a real gap between stacked glyphs.

    The output count is not forced to match the known 11-character transcript.
    """
    h, w = mask.shape
    cc = components(mask)
    if not cc:
        return []
    median_area = float(np.median([item[4] for item in cc]))
    glyphs = [item for item in cc if item[4] >= max(4, median_area * .12)
              and max(3, h * .035) <= item[3] <= h * .18
              and item[2] <= w * .9]
    if not glyphs:
        return []
    glyphs.sort(key=lambda item: item[1])
    median_height = float(np.median([item[3] for item in glyphs]))
    bridge = max(0, int(median_height * .04))
    merged = []
    for x, y, cw, ch, _ in glyphs:
        if merged and y <= merged[-1][3] + bridge:
            previous = merged[-1]
            previous[0] = min(previous[0], x)
            previous[1] = min(previous[1], y)
            previous[2] = max(previous[2], x + cw)
            previous[3] = max(previous[3], y + ch)
        else:
            merged.append([x, y, x + cw, y + ch])
    return [(max(0, x0 - 1), max(0, y0 - 1), min(w, x1 + 1), min(h, y1 + 1))
            for x0, y0, x1, y1 in merged]


def normalize_l7(rgb: np.ndarray, predicted_layout: str | None = None) -> Normalized:
    """New CC/projection adaptation; does not modify the frozen L0–L6 code."""
    mask, _ = foreground(rgb)
    layout = predicted_layout or classify_layout_v2(rgb, mask)[0]
    if layout == "horizontal":
        return Normalized(rgb, True, "l7_horizontal_raw", layout)
    h, w = mask.shape
    if layout == "vertical_upright":
        boxes = vertical_component_regions(mask)
        if not 4 <= len(boxes) <= 18:
            # An opening can detach a thin background seam when there is
            # enough width, but is avoided for very narrow character strokes.
            if w >= 25:
                opened, _ = foreground(rgb, morphology="open")
                opened_boxes = vertical_component_regions(opened)
                if 4 <= len(opened_boxes) <= 18:
                    boxes = opened_boxes
        if not 4 <= len(boxes) <= 18:
            return Normalized(rgb, False, f"l7_vertical_components_{len(boxes)}", layout,
                              len(boxes))
        parts = [rgb[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]
        return Normalized(stitch(parts), True, "l7_vertical_cc", layout,
                          len(parts), lines=tuple(parts))
    if layout == "multi_line":
        boxes = two_line_components(mask)
        if boxes:
            parts = [rgb[max(0, y0 - 2):min(h, y1 + 2),
                         max(0, x0 - 2):min(w, x1 + 2)] for x0, y0, x1, y1 in boxes]
            reason = "l7_multiline_cc"
        else:
            bands = projected_regions(mask)
            if not 2 <= len(bands) <= 4:
                return Normalized(rgb, False, f"l7_line_bands_{len(bands)}", layout,
                                  len(bands))
            parts = [roi(rgb, y0 - 2, y1 + 2) for y0, y1 in bands]
            reason = "l7_multiline_projection"
        return Normalized(stitch(parts), True, reason, layout,
                          len(parts), lines=tuple(parts))
    return Normalized(rgb, False, "l7_layout_unknown", layout)


def classify_layout_v3(rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[str, dict]:
    """L8 routing: guard a strong single slanted text axis on wide crops.

    The 1.5 aspect and .70 inlier gates were selected on OCR v1.1 train only:
    they reject six of 31 horizontal->multi-line L7 routes while retaining
    all 129 train multi-line routes. No validation label informed the gates.
    """
    if mask is None:
        mask, _ = foreground(rgb)
    label, details = classify_layout_v2(rgb, mask)
    h, w = mask.shape
    if label == "multi_line" and w / max(1, h) > 1.5:
        _, inliers, total = ransac_axis(mask)
        ratio = inliers / max(1, total)
        details = {**details, "single_axis_inlier_ratio": round(ratio, 4)}
        if total >= 6 and ratio > .70:
            label = "horizontal"
            details["l8_slanted_horizontal_guard"] = True
    return label, details


def vertical_main_column(mask: np.ndarray) -> tuple[int, int] | None:
    """Choose a tall repeated glyph column, avoiding short side labels/logos."""
    h, w = mask.shape
    cc = [item for item in components(mask)
          if .018 * h <= item[3] <= .19 * h and item[2] <= .52 * w]
    if len(cc) < 5:
        return None
    median_width = float(np.median([item[2] for item in cc]))
    half = min(w * .34, max(w * .16, median_width * 1.8))
    candidates = []
    for x, _, cw, _, _ in cc:
        center = x + cw / 2
        chosen = [item for item in cc if abs(item[0] + item[2] / 2 - center) <= half]
        if len(chosen) < 5:
            continue
        ys = np.array([item[1] + item[3] / 2 for item in chosen])
        bins = len(set(np.clip((ys * 16 / h).astype(int), 0, 15)))
        span = float((ys.max() - ys.min()) / h)
        score = bins + 3 * span + .01 * len(chosen)
        candidates.append((score, -center, center))
    if not candidates:
        return None
    center = max(candidates)[2]
    x0, x1 = max(0, int(center - half - 2)), min(w, int(center + half + 3))
    if x1 - x0 < 3:
        return None
    return x0, x1


def normalize_l8(rgb: np.ndarray, predicted_layout: str | None = None) -> Normalized:
    """Train-designed conservative L8; original pixels and order are kept."""
    mask, _ = foreground(rgb)
    layout = predicted_layout or classify_layout_v3(rgb, mask)[0]
    if layout == "horizontal":
        return Normalized(rgb, True, "l8_horizontal_raw", layout)
    if layout == "multi_line":
        result = normalize_l7(rgb, "multi_line")
        return Normalized(result.image, result.success, "l8_" + result.reason,
                          layout, result.segments, lines=result.lines)
    if layout != "vertical_upright":
        return Normalized(rgb, False, "l8_layout_unknown", layout)
    column = vertical_main_column(mask)
    if column is None:
        return Normalized(rgb, False, "l8_no_reliable_text_column", layout)
    x0, x1 = column
    local = mask[:, x0:x1]
    boxes = vertical_component_regions(local)
    reason = "l8_column_components"
    if not 8 <= len(boxes) <= 14:
        # Row valleys can separate several glyphs merged by one component.
        # Never split at fixed transcript positions or force eleven parts.
        bands = projected_regions(local, vertical=True)
        if 8 <= len(bands) <= 14:
            boxes = []
            for y0, y1 in bands:
                ys, xs = np.nonzero(local[y0:y1])
                if len(xs) < 3:
                    continue
                boxes.append((max(0, int(xs.min()) - 1), max(0, y0 - 1),
                              min(x1 - x0, int(xs.max()) + 2), min(mask.shape[0], y1 + 1)))
            reason = "l8_column_projection"
    if not 8 <= len(boxes) <= 14:
        return Normalized(rgb, False, f"l8_unresolved_merged_or_missing_{len(boxes)}",
                          layout, len(boxes))
    boxes.sort(key=lambda box: box[1])
    if (boxes[-1][3] - boxes[0][1]) / mask.shape[0] < .55:
        return Normalized(rgb, False, "l8_column_insufficient_vertical_coverage",
                          layout, len(boxes))
    parts = [rgb[y0:y1, x0 + bx0:x0 + bx1] for bx0, y0, bx1, y1 in boxes]
    if any(not part.size for part in parts):
        return Normalized(rgb, False, "l8_empty_segment", layout, len(parts))
    return Normalized(stitch(parts), True, reason, layout, len(parts), lines=tuple(parts))


def cc_regions(mask: np.ndarray, vertical: bool) -> list[tuple[int, int]]:
    h, w = mask.shape
    cc = components(mask)
    if vertical:
        intervals = sorted((y, y + ch) for x, y, cw, ch, a in cc
                           if a >= max(3, h * w * 0.0001) and ch <= h * 0.18)
        axis_length = h
    else:
        intervals = sorted((y, y + ch) for x, y, cw, ch, a in cc
                           if a >= max(3, h * w * 0.0001) and ch <= h * 0.6)
        axis_length = h
    if not intervals:
        return []
    heights = [b - a for a, b in intervals]
    gap = max(1, int(np.median(heights) * (0.14 if vertical else 0.45)))
    merged = [list(intervals[0])]
    for a, b in intervals[1:]:
        if a <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(max(0, a - 1), min(axis_length, b + 1)) for a, b in merged
            if b - a >= max(2, axis_length * 0.008)]


def ransac_model(mask: np.ndarray, vertical: bool = False) -> tuple[float, float, np.ndarray, np.ndarray]:
    cc = [c for c in components(mask) if c[4] >= 3]
    if len(cc) < 4:
        centers = np.array([(x + w / 2, y + h / 2) for x, y, w, h, _ in cc], dtype=float)
        return 0.0, 0.0, np.zeros(len(cc), dtype=bool), centers
    centers = np.array([(x + w / 2, y + h / 2) for x, y, w, h, _ in cc], dtype=float)
    pts = centers.copy()
    if vertical:
        pts = pts[:, ::-1]  # fit x against y
    best = (0.0, 0.0, np.zeros(len(cc), dtype=bool))
    rng = np.random.default_rng(634632)
    tolerance = max(2.0, (mask.shape[1] if vertical else mask.shape[0]) * 0.035)
    for _ in range(96):
        i, j = rng.choice(len(pts), 2, replace=False)
        dx = pts[j, 0] - pts[i, 0]
        if abs(dx) < 2:
            continue
        slope = (pts[j, 1] - pts[i, 1]) / dx
        if abs(slope) > 0.35:
            continue
        residuals = np.abs(pts[:, 1] - pts[i, 1] - slope * (pts[:, 0] - pts[i, 0]))
        inlier_mask = residuals < tolerance
        if np.count_nonzero(inlier_mask) > np.count_nonzero(best[2]):
            best = (float(slope), float(pts[i, 1] - slope * pts[i, 0]), inlier_mask)
    return best[0], best[1], best[2], centers


def ransac_axis(mask: np.ndarray, vertical: bool = False) -> tuple[float, int, int]:
    slope, _, inliers, centers = ransac_model(mask, vertical)
    return slope, int(np.count_nonzero(inliers)), len(centers)


def geometric_correction(rgb: np.ndarray, mask: np.ndarray, layout: str) -> tuple[np.ndarray, int, bool]:
    vertical = layout == "vertical_upright"
    slope, inliers, total = ransac_axis(mask, vertical)
    if total < 4 or inliers / total < 0.48 or abs(slope) < 0.025:
        return rgb, inliers, False
    h, w = rgb.shape[:2]
    if vertical:
        matrix = np.float32([[1, -slope, slope * h / 2], [0, 1, 0]])
    else:
        angle = math.degrees(math.atan(slope))
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    corrected = cv2.warpAffine(rgb, matrix, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    return corrected, inliers, True


def homography_if_reliable(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    h, w = rgb.shape[:2]
    edges = cv2.Canny(gray(rgb), 60, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if not 0.70 * h * w <= area <= 0.95 * h * w:
            continue
        polygon = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        points = polygon.reshape(4, 2).astype(np.float32)
        sums, diffs = points.sum(1), np.diff(points, axis=1).reshape(-1)
        ordered = np.array([points[np.argmin(sums)], points[np.argmin(diffs)],
                            points[np.argmax(sums)], points[np.argmax(diffs)]], np.float32)
        if len({tuple(p) for p in ordered}) < 4:
            continue
        target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        warped = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(ordered, target),
                                     (w, h), borderMode=cv2.BORDER_REPLICATE)
        return warped, True
    return rgb, False


def check_digit_box(mask: np.ndarray, layout: str) -> tuple[int, int, int, int] | None:
    h, w = mask.shape
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    candidates = []
    for index, contour in enumerate(contours):
        x, y, bw, bh = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if bw < 5 or bh < 5 or not (0.0003 <= bw * bh / (w * h) <= 0.15):
            continue
        if hierarchy[0, index, 2] < 0 or not 0.6 <= area / (bw * bh) <= 1.05:
            continue
        if not 0.45 <= bw / bh <= 1.8:
            continue
        # A drawn frame has straight horizontal/vertical edge coverage and an
        # interior child. Rounded glyph contours (0, O, D) fail edge coverage.
        crop = mask[y:y + bh, x:x + bw]
        thickness = max(1, min(bw, bh) // 8)
        edge_coverage = float(np.mean([np.mean(crop[:thickness] > 0),
                                       np.mean(crop[-thickness:] > 0),
                                       np.mean(crop[:, :thickness] > 0),
                                       np.mean(crop[:, -thickness:] > 0)]))
        if edge_coverage < 0.55:
            continue
        x_relative = (x + bw / 2) / w
        y_relative = (y + bh / 2) / h
        if layout == "vertical_upright":
            at_end = y_relative >= 0.82
            relative = y_relative
        elif layout == "multi_line":
            at_end = x_relative >= 0.65 and y_relative >= 0.45
            relative = (x_relative + y_relative) / 2
        else:
            at_end = x_relative >= 0.84
            relative = x_relative
        if not at_end:
            continue
        candidates.append((relative + edge_coverage * 0.2, (x, y, bw, bh)))
    return max(candidates)[1] if candidates else None


def normalize(rgb: np.ndarray, method: str, predicted_layout: str | None = None) -> Normalized:
    if method == "L7":
        return normalize_l7(rgb, predicted_layout)
    if method == "L8":
        return normalize_l8(rgb, predicted_layout)
    if method == "L0":
        return Normalized(rgb, True, "raw", predicted_layout or "unknown")
    filter_name = "raw"
    threshold = "otsu"
    morphology = "none"
    if method in ("L1_clahe", "L6_clahe_projection", "L6_geo_clahe_projection"):
        filter_name = "clahe"
    elif method == "L1_hist_eq":
        filter_name = "hist_eq"
    elif method == "L1_gaussian":
        filter_name = "gaussian"
    elif method in ("L1_median", "L6_median_cc"):
        filter_name = "median"
    if method == "L1_adaptive":
        threshold = "adaptive"
    if method == "L4":
        morphology = "open_close"
    elif method == "L4_open":
        morphology = "open"
    elif method == "L4_close":
        morphology = "close"
    mask, _ = foreground(rgb, filter_name, threshold, morphology)
    layout = predicted_layout or classify_layout(rgb, mask)[0]
    if layout in ("unknown", "sideways_rotated"):
        if layout == "sideways_rotated":
            # This pilot has no verified sideways crop. Do not guess direction.
            return Normalized(rgb, False, "sideways_direction_unknown", layout)
        return Normalized(rgb, False, "layout_unknown", layout)
    working = rgb
    ransac_inliers = 0
    homography_used = False
    if method in ("L3", "L6_geo_clahe_projection"):
        working, ransac_inliers, _ = geometric_correction(working, mask, layout)
        working, homography_used = homography_if_reliable(working)
        mask, _ = foreground(working, filter_name, threshold, morphology)
    box = check_digit_box(mask, layout) if method == "L5" else None
    if method == "L5" and box is None:
        # Explicit fallback, counted as normalization failure, one OCR call.
        return Normalized(rgb, False, "check_digit_box_absent", layout,
                          box_found=False)
    if layout == "horizontal":
        if method in ("L1", "L2", "L5"):
            return Normalized(working, True, "horizontal_minimal", layout,
                              box_found=box is not None, ransac_inliers=ransac_inliers,
                              homography_used=homography_used)
        if method == "L3" or method == "L6_geo_clahe_projection":
            return Normalized(working, True, "geometric", layout,
                              ransac_inliers=ransac_inliers, homography_used=homography_used)
        # Contrast/filter ablations feed the recognizer directly; masks still
        # serve classification and segmentation for non-horizontal layouts.
        if method in ("L1_clahe", "L1_hist_eq", "L1_gaussian", "L1_median", "L1_adaptive", "L4", "L4_open", "L4_close", "L6_clahe_projection", "L6_median_cc"):
            enhanced = gray(working, filter_name)
            return Normalized(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB), True,
                              "enhanced_horizontal", layout, box_found=box is not None)

    if layout == "vertical_upright":
        if method in ("L2", "L4", "L4_open", "L4_close", "L5", "L6_median_cc"):
            bands = cc_regions(mask, vertical=True)
        else:
            bands = projected_regions(mask, vertical=True)
        if box is not None:
            x, y, bw, bh = box
            bands = [(a, b) for a, b in bands if a < y + bh]
        if not 4 <= len(bands) <= 18:
            return Normalized(rgb, False, f"vertical_segments_{len(bands)}", layout,
                              len(bands), box is not None, ransac_inliers, homography_used)
        parts = [roi(working, a - 2, b + 2) for a, b in bands]
    elif layout == "multi_line":
        bands = (cc_regions(mask, vertical=False) if method in
                 ("L2", "L4", "L4_open", "L4_close", "L5", "L6_median_cc") else projected_regions(mask))
        if not 2 <= len(bands) <= 4:
            return Normalized(rgb, False, f"line_segments_{len(bands)}", layout,
                              len(bands), box is not None, ransac_inliers, homography_used)
        parts = [roi(working, a - 2, b + 2) for a, b in bands]
    else:
        return Normalized(rgb, False, "unhandled_layout", layout)
    result = stitch(parts)
    return Normalized(result, True, "normalized", layout, len(bands), box is not None,
                      ransac_inliers, homography_used, tuple(parts))
