"""Fit an overhead camera calibration from measured points on one plane."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def measured_points(rows, label, minimum):
    points = np.asarray(rows, dtype=np.float64)
    if minimum == 0 and points.shape == (0,):
        return points.reshape(0, 4)
    if (
        points.ndim != 2
        or points.shape[1] != 4
        or len(points) < minimum
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"{label} needs at least {minimum} finite [u, v, x, y] rows.")
    return points


def fit_calibration(fit_rows, check_rows=()):
    fit = measured_points(fit_rows, "fit", 4)
    check = measured_points(check_rows, "check", 0)
    if any(
        len(np.unique(points, axis=0)) != len(points)
        for points in (fit[:, :2], fit[:, 2:])
    ):
        raise ValueError("Fit points must be distinct in the image and on the plane.")
    if any(np.any(np.all(fit[:, :2] == row[:2], axis=1)) for row in check):
        raise ValueError("Check points must be measured separately from the fit points.")

    transform, _ = cv2.findHomography(fit[:, :2], fit[:, 2:])
    if transform is None or not np.isfinite(transform).all() or np.linalg.matrix_rank(transform) < 3:
        raise ValueError("Could not fit a plane. Spread the fit points across the workspace.")

    pixels = np.concatenate((fit[:, :2], check[:, :2]))
    homogeneous = np.column_stack((pixels, np.ones(len(pixels)))) @ transform.T
    scale = homogeneous[:, 2]
    if not (np.all(scale > 0) or np.all(scale < 0)):
        raise ValueError("The fitted plane is singular within the measured workspace.")
    projected = homogeneous[:, :2] / scale[:, None]
    errors = np.linalg.norm(projected - np.concatenate((fit[:, 2:], check[:, 2:])), axis=1)
    if not np.isfinite(errors).all():
        raise ValueError("The fitted plane produced invalid distances.")
    return {
        "pixel_to_plane_mm": transform.tolist(),
        "fit_error_mm": errors[:len(fit)].tolist(),
        "check_error_mm": errors[len(fit):].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "measurements",
        type=Path,
        help='JSON with a "fit" list and an optional "check" list of [u_px, v_px, x_mm, y_mm] rows',
    )
    args = parser.parse_args()
    try:
        data = json.loads(args.measurements.read_text())
        result = fit_calibration(data["fit"], data.get("check", ()))
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        parser.exit(1, f"Calibration failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
