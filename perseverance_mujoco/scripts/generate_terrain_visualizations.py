from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

OUT = Path("docs/images")
OUT.mkdir(parents=True, exist_ok=True)

terrain = np.load("out/ingenuity_terrain_grid.npz")
hazard = np.load("out/hazard_map.npz")

# --------------------------------------------------
# 1. Ingenuity measured terrain elevation
# --------------------------------------------------
elevation = terrain["elevation"].astype(float)
counts = terrain["counts"]
resolution = float(terrain["resolution"])
origin = terrain["origin"]

# Cells without sensor observations remain unknown.
measured = np.isfinite(elevation) & (counts > 0)
elevation_map = np.ma.masked_where(~measured, elevation)

ny, nx = elevation.shape
extent = [
    origin[0],
    origin[0] + nx * resolution,
    origin[1],
    origin[1] + ny * resolution,
]

fig, ax = plt.subplots(figsize=(10, 7))
im = ax.imshow(
    elevation_map,
    origin="lower",
    extent=extent,
    interpolation="nearest",
    cmap="terrain",
    aspect="equal",
)
ax.set_facecolor("#303030")
fig.colorbar(im, ax=ax, label="Measured terrain elevation (m)")
ax.set_title("Ingenuity — Measured Terrain Elevation")
ax.set_xlabel("East / West X (m)")
ax.set_ylabel("North / South Y (m)")
ax.text(
    0.02, 0.98,
    f"Measured cells: {measured.sum()} / {elevation.size}\n"
    f"Grid resolution: {resolution:.3f} m",
    transform=ax.transAxes, va="top",
    bbox=dict(facecolor="white", alpha=0.85),
)
fig.tight_layout()
fig.savefig(OUT / "ingenuity_terrain_map.png", dpi=200)
plt.close(fig)

# --------------------------------------------------
# 2. Rover traversability / hazard map
# --------------------------------------------------
blocked = hazard["blocked"].astype(bool)
axis = hazard["axis"]
res = float(hazard["res"])

# The costmap is square and uses the same coordinate axis
# for X and Y.
map_extent = [
    float(axis[0]) - res / 2,
    float(axis[-1]) + res / 2,
    float(axis[0]) - res / 2,
    float(axis[-1]) + res / 2,
]

# 0 = traversable, 1 = blocked
traversability = np.ma.masked_invalid(blocked.astype(float))

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(
    traversability,
    origin="lower",
    extent=map_extent,
    interpolation="nearest",
    cmap=ListedColormap(["#d9d9d9", "#d95f02"]),
    vmin=0,
    vmax=1,
    aspect="equal",
)
ax.set_title("Perseverance — Rover Traversability Costmap")
ax.set_xlabel("East / West X (m)")
ax.set_ylabel("North / South Y (m)")
cbar = fig.colorbar(im, ax=ax, ticks=[0.25, 0.75])
cbar.ax.set_yticklabels(["Traversable", "Blocked"])
traversable_count = int((~blocked).sum())
ax.text(
    0.02, 0.98,
    f"Traversable: {traversable_count:,} / {blocked.size:,}\n"
    f"Resolution: {res:.2f} m/cell",
    transform=ax.transAxes, va="top",
    bbox=dict(facecolor="white", alpha=0.85),
)
fig.tight_layout()
fig.savefig(OUT / "rover_hazard_map.png", dpi=200)
plt.close(fig)

# --------------------------------------------------
# 3. Drone terrain validation map
# --------------------------------------------------
status = hazard["drone_validation_status"]
drone_origin = hazard["drone_origin"]
drone_res = float(hazard["drone_resolution"])

ny, nx = status.shape
drone_extent = [
    drone_origin[0],
    drone_origin[0] + nx * drone_res,
    drone_origin[1],
    drone_origin[1] + ny * drone_res,
]

# 0 = unknown, 1 = validated, 2 = disagreement
validation_cmap = ListedColormap([
    "#777777",  # Unknown
    "#2ca25f",  # Validated
    "#de2d26",  # Disagreement
])
validation_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3)

fig, ax = plt.subplots(figsize=(10, 7))
im = ax.imshow(
    status,
    origin="lower",
    extent=drone_extent,
    interpolation="nearest",
    cmap=validation_cmap,
    norm=validation_norm,
    aspect="equal",
)
ax.set_title("Ingenuity — Drone/Rover Terrain Validation")
ax.set_xlabel("East / West X (m)")
ax.set_ylabel("North / South Y (m)")

cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
cbar.ax.set_yticklabels(["Unknown", "Validated", "Disagreement"])

overlap = int(hazard["drone_overlap_count"])
validated = int(hazard["drone_validated_count"])
disagreements = int(hazard["drone_disagreement_count"])
unknown = int(hazard["drone_unknown_count"])
mae = float(hazard["drone_mean_absolute_difference"])

ax.text(
    0.02, 0.98,
    f"Overlapping cells: {overlap}\n"
    f"Validated: {validated}\n"
    f"Disagreements: {disagreements}\n"
    f"Unknown: {unknown}\n"
    f"Mean absolute elevation difference: {mae:.6f} m",
    transform=ax.transAxes, va="top",
    bbox=dict(facecolor="white", alpha=0.88),
)
fig.tight_layout()
fig.savefig(OUT / "drone_terrain_validation.png", dpi=200)
plt.close(fig)

print("\nGenerated project-data visualizations:")
for filename in [
    "ingenuity_terrain_map.png",
    "rover_hazard_map.png",
    "drone_terrain_validation.png",
]:
    path = OUT / filename
    print(f"  {path} ({path.stat().st_size:,} bytes)")

print("\nAll images were generated from the project's NPZ simulation data.")
