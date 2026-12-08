"""Locate the cube in the wrist view and compute small tabletop corrections."""

import cv2
import numpy as np



WRIST_CAMERA = "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:5.3:1.0-video-index0"
MAX_CORRECTION_MM = 4.0


def face_above_jaws(frame):
    height, width = frame.shape[:2]
    cutoff = round(height * 0.675)
    mask = cv2.inRange(frame[:cutoff], (205, 205, 205), (255, 255, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    hits = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if y + h != cutoff or not width * .08 <= w <= width * .24:
            continue
        if not 0.23 * width <= x + w / 2 <= 0.77 * width or area < w * h * 0.65:
            continue
        columns = range(x + w // 5, x + 4 * w // 5)
        edge = np.array([(u, np.flatnonzero(labels[:, u] == label)[0]) for u in columns])
        slope, offset = np.polyfit(edge[:, 0], edge[:, 1], 1)
        if np.std(edge[:, 1] - (slope * edge[:, 0] + offset)) > 3:
            continue
        center_x = x + (w - 1) / 2
        edge_y = round(slope * center_x + offset)
        side_width = w
        # The gray top of the block stays separate from the bright jaw below it.
        left, right = max(0, x - 10), min(width, x + w + 10)
        top = np.min(frame[max(0, edge_y - 42):max(0, edge_y - 8), left:right], axis=2) > 115
        spans = []
        for row in top:
            points = np.flatnonzero(row)
            if len(points) >= w * .55 and points[-1] - points[0] + 1 <= w * 1.2:
                spans.append((points[0] + left, points[-1] + left))
        if len(spans) >= 6:
            lo, hi = np.median(spans, axis=0)
            center_x, side_width = (lo + hi) / 2, hi - lo + 1
        center_y = slope * center_x + offset + side_width / 2
        hits.append((np.array([center_x, center_y]), float(np.rad2deg(np.arctan(slope)))))
    return hits[0] if len(hits) == 1 else None


def block_feature(frame):
    height, width = frame.shape[:2]
    scale = width * height / (640 * 480)
    mask = cv2.inRange(frame, (175, 175, 175), (255, 255, 255))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for label, ((x, y, w, h, area), center) in enumerate(zip(stats[1:], centers[1:]), 1):
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        if not 2500 * scale <= area <= 15000 * scale:
            continue
        if not 0.6 <= w / h <= 1.8:
            continue
        if not 0.32 * width <= center[0] <= 0.66 * width:
            continue
        candidates.append((label, center))
    above = face_above_jaws(frame)
    if len(candidates) != 1:
        if above is not None:
            return above
        raise ValueError(f"Expected one cube in the wrist view, found {len(candidates)}.")
    label, center = candidates[0]
    contour = cv2.findNonZero((labels == label).astype(np.uint8))
    _, _, angle = cv2.minAreaRect(contour)
    angle = (angle + 45) % 90 - 45
    # A lone blob that passes every shape filter is the whole cube face. A
    # disagreeing face edge is then a brightness boundary inside the face
    # (shading or the top-face edge in perspective), not the jaw line, so the
    # blob measurement wins and the edge is only used when no clean blob exists.
    return center, angle


def correction_mm(response, observed_px, aim_px):
    response = np.asarray(response, dtype=float)
    error = np.asarray(aim_px, dtype=float) - np.asarray(observed_px, dtype=float)
    if (
        response.shape != (2, 2) or error.shape != (2,)
        or not np.isfinite(response).all() or not np.isfinite(error).all()
        or np.linalg.cond(response) > 8
    ):
        raise ValueError("Expected a finite, well-conditioned wrist calibration and image offset.")
    offset = np.linalg.solve(response, error)
    length = np.linalg.norm(offset)
    return offset * (MAX_CORRECTION_MM / max(MAX_CORRECTION_MM, length))
