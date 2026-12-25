#!/usr/bin/env python3
"""Compare Ingenuity terrain observations with the rover terrain map."""

import numpy as np


def validate_drone_terrain(
    drone_elevation,
    drone_origin,
    drone_resolution,
    rover_elevation,
    rover_axis,
    rover_centre=(0.0, 0.0),
    rover_resolution=0.25,
    threshold=0.10,
):
    """Return a diagnostic validation layer without modifying either map.

    Status values:
        0 = unknown
        1 = validated
        2 = elevation disagreement
    """
    drone_elevation = np.asarray(drone_elevation, dtype=float)
    rover_elevation = np.asarray(rover_elevation, dtype=float)
    drone_origin = np.asarray(drone_origin, dtype=float)
    rover_centre = np.asarray(rover_centre, dtype=float)
    rover_axis = np.asarray(rover_axis, dtype=float)

    if drone_elevation.ndim != 2 or rover_elevation.ndim != 2:
        raise ValueError("Elevation grids must be two-dimensional.")
    if drone_origin.shape != (2,) or rover_centre.shape != (2,):
        raise ValueError("Grid origins and centres must have two coordinates.")
    if not np.isfinite(drone_resolution) or drone_resolution <= 0:
        raise ValueError("Drone resolution must be positive and finite.")
    if not np.isfinite(rover_resolution) or rover_resolution <= 0:
        raise ValueError("Rover resolution must be positive and finite.")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Threshold must be finite and non-negative.")
    if rover_elevation.shape != (len(rover_axis), len(rover_axis)):
        raise ValueError("Rover grid shape does not match its axis.")

    overlap = np.zeros(drone_elevation.shape, dtype=bool)
    difference = np.full(drone_elevation.shape, np.nan, dtype=float)

    ix, iy = np.where(np.isfinite(drone_elevation))
    x = drone_origin[0] + ix * drone_resolution
    y = drone_origin[1] + iy * drone_resolution

    rx = np.rint(
        (x - rover_centre[0] - rover_axis[0]) / rover_resolution
    ).astype(int)
    ry = np.rint(
        (y - rover_centre[1] - rover_axis[0]) / rover_resolution
    ).astype(int)

    valid = (
        (rx >= 0) & (rx < rover_elevation.shape[0]) &
        (ry >= 0) & (ry < rover_elevation.shape[1])
    )
    indices = np.where(valid)[0]
    valid[indices] &= np.isfinite(
        rover_elevation[rx[indices], ry[indices]]
    )

    vx, vy = ix[valid], iy[valid]
    values = drone_elevation[vx, vy] - rover_elevation[rx[valid], ry[valid]]

    overlap[vx, vy] = True
    difference[vx, vy] = values

    disagreement = overlap & (np.abs(difference) > threshold)
    status = np.zeros(drone_elevation.shape, dtype=np.uint8)
    status[overlap] = 1
    status[disagreement] = 2

    return {
        "overlap_mask": overlap,
        "elevation_difference": difference,
        "validation_status": status,
        "disagreement_mask": disagreement,
        "overlap_count": int(values.size),
        "mean_difference": float(np.mean(values)) if values.size else np.nan,
        "mean_absolute_difference": (
            float(np.mean(np.abs(values))) if values.size else np.nan
        ),
        "difference_percentiles": (
            np.percentile(values, [0, 25, 50, 75, 100])
            if values.size else np.full(5, np.nan)
        ),
        "validated_count": int(np.count_nonzero(status == 1)),
        "disagreement_count": int(np.count_nonzero(status == 2)),
        "unknown_count": int(np.count_nonzero(status == 0)),
        "threshold": float(threshold),
    }
