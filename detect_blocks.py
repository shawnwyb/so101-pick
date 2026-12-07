"""Report candidate white blocks in the overhead camera image."""

import cv2


OVERHEAD_CAMERA = "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:5.2:1.0-video-index0"
FRAME_WIDTH = 640
FRAME_HEIGHT = 480


def capture_frame(device):
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {device}")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        for _ in range(12):
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError(f"Could not read a frame from {device}")
        return frame
    finally:
        camera.release()


def detect_blocks(frame, min_brightness=150):
    height, width = frame.shape[:2]
    # The brightness and area limits are tuned for this camera and dark mat.
    area_scale = (width * height) / (FRAME_WIDTH * FRAME_HEIGHT)
    mask = cv2.inRange(frame, (min_brightness,) * 3, (255, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    blocks = []
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if not 350 * area_scale <= area <= 4500 * area_scale:
            continue
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        blocks.append(
            {"center_px": [round(float(cx), 1), round(float(cy), 1)],
             "bounds_px": [int(x), int(y), int(w), int(h)]}
        )
    return sorted(blocks, key=lambda block: block["center_px"][1])


def detect_block_instances(frame, min_brightness=175):
    """Split bright blobs at narrow contact points, keeping uncertain blobs marked."""
    height, width = frame.shape[:2]
    scale = (width * height) / (FRAME_WIDTH * FRAME_HEIGHT)
    mask = cv2.inRange(frame, (min_brightness,) * 3, (255, 255, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    blocks = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not 350 * scale <= area <= 18000 * scale:
            continue
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        component = (labels[y:y+h, x:x+w] == label).astype("uint8")
        ys, xs = component.nonzero()
        pixels = cv2.merge((xs.astype("float32"), ys.astype("float32"))).reshape(-1, 2)
        centers = []
        for fraction in (0.12, 0.20, 0.28):
            k = max(3, round(min(w, h) * fraction) | 1)
            eroded = cv2.erode(
                component, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
                borderType=cv2.BORDER_CONSTANT, borderValue=0,
            )
            _, _, parts, peaks = cv2.connectedComponentsWithStats(eroded)
            cores = [peak for row, peak in zip(parts[1:], peaks[1:]) if row[-1] >= 125 * scale]
            if 2 <= len(cores) <= 6:
                centers = cores
                break
        if centers:
            distances = ((pixels[:, None, :] - centers) ** 2).sum(axis=2)
            memberships = distances.argmin(axis=1)
            regions = [pixels[memberships == index] for index in range(len(centers))]
        else:
            regions = [pixels]
        for region in regions:
            if len(region) < 350 * scale:
                continue
            left, top = region.min(axis=0).astype(int)
            right, bottom = region.max(axis=0).astype(int)
            ww, hh = right - left + 1, bottom - top + 1
            center = region.mean(axis=0) + [x, y]
            blocks.append({
                "center_px": [round(float(coord), 1) for coord in center],
                "bounds_px": [int(x + left), int(y + top), int(ww), int(hh)],
                "touching": bool(centers) or not 0.65 <= ww / hh <= 1.45,
            })
    return sorted(blocks, key=lambda block: tuple(block["center_px"]))
