from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUT = Path("docs/images")
OUT.mkdir(parents=True, exist_ok=True)

data = np.load("out/hazard_map.npz")
Z = data["Z"].astype(float)
axis = data["axis"]
res = float(data["res"])

X, Y = np.meshgrid(axis, axis)
Z = np.ma.masked_invalid(Z)

valid = Z.compressed()
if valid.size == 0:
    raise ValueError("The rover elevation grid contains no valid values.")

zmin = float(valid.min())
zmax = float(valid.max())

# 1. Isometric terrain surface using the original elevation samples
fig = plt.figure(figsize=(13, 10))
ax = fig.add_subplot(111, projection="3d")

# Plot the original 321 x 321 grid without stride-based downsampling.
surface = ax.plot_surface(
    X, Y, Z,
    cmap="terrain",
    linewidth=0,
    antialiased=True,
    shade=True,
    rcount=Z.shape[0],
    ccount=Z.shape[1],
    vmin=zmin,
    vmax=zmax,
)

# Keep vertical scale proportional to the horizontal dimensions.
xrange = float(axis[-1] - axis[0])
yrange = float(axis[-1] - axis[0])
zrange = max(zmax - zmin, 0.01)
ax.set_box_aspect((xrange, yrange, zrange))

ax.view_init(elev=38, azim=-55)
ax.set_title("Perseverance — Simulated Terrain Surface", pad=20)
ax.set_xlabel("X (m)", labelpad=10)
ax.set_ylabel("Y (m)", labelpad=10)
ax.set_zlabel("Elevation (m)", labelpad=10)

# Use actual elevation limits, not an artificially expanded Z range.
ax.set_zlim(zmin, zmax)
fig.colorbar(surface, ax=ax, shrink=0.62, pad=0.12,
             label="Elevation (m)")

fig.tight_layout()
fig.savefig(OUT / "rover_terrain_isometric.png",
            dpi=220, bbox_inches="tight")
plt.close(fig)

# 2. 2D elevation heatmap
fig, ax = plt.subplots(figsize=(11, 9))

im = ax.imshow(
    Z,
    origin="lower",
    extent=[
        axis[0] - res / 2,
        axis[-1] + res / 2,
        axis[0] - res / 2,
        axis[-1] + res / 2,
    ],
    interpolation="nearest",
    cmap="viridis",
    aspect="equal",
    vmin=zmin,
    vmax=zmax,
)

ax.set_title("Perseverance — Terrain Elevation Heatmap")
ax.set_xlabel("East / West X (m)")
ax.set_ylabel("North / South Y (m)")
fig.colorbar(im, ax=ax, label="Elevation (m)")

fig.tight_layout()
fig.savefig(OUT / "rover_elevation_heatmap.png",
            dpi=220, bbox_inches="tight")
plt.close(fig)

print("Generated from out/hazard_map.npz:")
print(f"Elevation range: {zmin:.4f} m to {zmax:.4f} m")
print(f"Grid: {Z.shape[1]} x {Z.shape[0]} cells")
print(f"Resolution: {res:.3f} m/cell")
print(f"Saved: {OUT / 'rover_terrain_isometric.png'}")
print(f"Saved: {OUT / 'rover_elevation_heatmap.png'}")
